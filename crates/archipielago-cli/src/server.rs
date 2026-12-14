use archipielago_core::{ArchipielagoEngine, GpuResidentEngine, LraState, SamplerConfig, Scratch};
use archipielago_hal::ComputeBackend;
use archipielago_tok::{BpeTokenizer, BOS_ID, EOS_ID};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn extract_json_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let start = body.find(&pat)? + pat.len();
    let rest = body[start..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => break,
            },
            '"' => return Some(out),
            other => out.push(other),
        }
    }
    None
}

fn extract_json_f32(body: &str, key: &str) -> Option<f32> {
    let pat = format!("\"{key}\"");
    let start = body.find(&pat)? + pat.len();
    let rest = body[start..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E' && c != '+')
        .unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok()
}

fn extract_json_bool(body: &str, key: &str) -> bool {
    let pat = format!("\"{key}\"");
    if let Some(idx) = body.find(&pat) {
        let rest = body[idx + pat.len()..].trim_start();
        if let Some(after) = rest.strip_prefix(':') {
            return after.trim_start().starts_with("true");
        }
    }
    false
}

fn extract_last_chat_content(body: &str) -> Option<String> {
    // Finds the last `"content": "..."` inside OpenAI messages array
    let pat = "\"content\"";
    let mut last_idx = None;
    let mut search_from = 0;
    while let Some(pos) = body[search_from..].find(pat) {
        last_idx = Some(search_from + pos);
        search_from += pos + pat.len();
    }
    let idx = last_idx?;
    extract_json_str(&body[idx..], "content")
}

fn send_json(stream: &mut TcpStream, status: &str, json: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
        json.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn run_server<B: ComputeBackend>(
    engine: &ArchipielagoEngine<B>,
    tok: &BpeTokenizer,
    port: u16,
    load_ms: f64,
) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr} failed: {e}"))?;
    let cfg = &engine.cart.header.config;
    let model_id = engine.cart.header.abi.clone();
    let backend_name = engine.backend.name();
    let is_mmap = engine.cart.is_mmap();
    let mut st = LraState::new(cfg);
    let mut sc = Scratch::new(cfg);

    println!("=== ARCHIPIELAGO v0.9 OPENAI-COMPATIBLE API SERVER ===");
    println!("  Listen     : http://{addr}");
    println!("  Model      : {model_id} ({}, mmap={is_mmap})", engine.cart.quant_name());
    println!("  Backend    : {backend_name} ({}T)", engine.backend.threads());
    println!("  Endpoints  : GET /health | GET /v1/models | POST /v1/completions | POST /v1/chat/completions");
    let _ = std::io::stdout().flush();

    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut reader = BufReader::new(match stream.try_clone() {
            Ok(s) => s,
            Err(_) => continue,
        });

        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let method = parts[0];
        let path = parts[1];

        let mut content_len: usize = 0;
        loop {
            let mut hline = String::new();
            if reader.read_line(&mut hline).unwrap_or(0) == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            if let Some((k, v)) = hline.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body_bytes = vec![0u8; content_len.min(1024 * 1024)];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body_bytes);
        }
        let body = String::from_utf8_lossy(&body_bytes);

        if method == "OPTIONS" {
            send_json(&mut stream, "204 No Content", "");
            continue;
        }

        match (method, path) {
            ("GET", "/") | ("GET", "/health") => {
                let json = format!(
                    "{{\"status\":\"ok\",\"runtime\":\"archipielago-v0.9\",\"model\":\"{}\",\"backend\":\"{}\",\"mmap\":{},\"load_ms\":{:.2},\"state_bytes\":{}}}",
                    json_escape(&model_id),
                    json_escape(backend_name),
                    is_mmap,
                    load_ms,
                    st.state_bytes()
                );
                send_json(&mut stream, "200 OK", &json);
            }
            ("GET", "/v1/models") => {
                let json = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"deepwater-archipielago\"}}]}}",
                    json_escape(&model_id)
                );
                send_json(&mut stream, "200 OK", &json);
            }
            ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
                let is_chat = path == "/v1/chat/completions";
                let prompt = if is_chat {
                    extract_last_chat_content(&body).unwrap_or_default()
                } else {
                    extract_json_str(&body, "prompt").unwrap_or_default()
                };
                let max_tokens = extract_json_f32(&body, "max_tokens")
                    .map(|v| v.max(1.0) as usize)
                    .unwrap_or(48);
                let temperature = extract_json_f32(&body, "temperature").unwrap_or(0.0);
                let rep_penalty = extract_json_f32(&body, "repetition_penalty").unwrap_or(1.0);
                let want_stream = extract_json_bool(&body, "stream");

                let scfg = SamplerConfig {
                    temperature,
                    rep_penalty,
                    ..Default::default()
                };
                st.reset();
                let mut pids = vec![BOS_ID];
                pids.extend(tok.encode(&prompt));

                if want_stream {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                    if stream.write_all(hdr.as_bytes()).is_err() {
                        continue;
                    }
                    let _ = engine.generate_stream(
                        &pids,
                        &mut st,
                        &mut sc,
                        max_tokens,
                        EOS_ID,
                        scfg,
                        |tid| {
                            let piece = json_escape(&tok.decode(&[tid]));
                            let chunk = if is_chat {
                                format!(
                                    "data: {{\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{piece}\"}},\"finish_reason\":null}}]}}\n\n",
                                    json_escape(&model_id)
                                )
                            } else {
                                format!(
                                    "data: {{\"object\":\"text_completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{piece}\",\"finish_reason\":null}}]}}\n\n",
                                    json_escape(&model_id)
                                )
                            };
                            stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
                        },
                    );
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                } else {
                    match engine.generate_stream(&pids, &mut st, &mut sc, max_tokens, EOS_ID, scfg, |_| true) {
                        Ok((out_ids, stats)) => {
                            let txt = json_escape(&tok.decode(&out_ids));
                            let tps = if stats.decode_ms > 0.01 {
                                (out_ids.len() as f64) / (stats.decode_ms / 1000.0)
                            } else {
                                0.0
                            };
                            let json = if is_chat {
                                format!(
                                    "{{\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{txt}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"decode_tok_s\":{:.1}}}}}",
                                    json_escape(&model_id),
                                    pids.len(),
                                    out_ids.len(),
                                    tps
                                )
                            } else {
                                format!(
                                    "{{\"object\":\"text_completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{txt}\",\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"decode_tok_s\":{:.1}}}}}",
                                    json_escape(&model_id),
                                    pids.len(),
                                    out_ids.len(),
                                    tps
                                )
                            };
                            send_json(&mut stream, "200 OK", &json);
                        }
                        Err(e) => {
                            send_json(&mut stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
                        }
                    }
                }
            }
            _ => {
                send_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}");
            }
        }
    }
    Ok(())
}

#[cfg(any(windows, unix))]
pub fn run_server_gpu(
    gpu: &GpuResidentEngine,
    tok: &BpeTokenizer,
    port: u16,
    load_ms: f64,
) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr} failed: {e}"))?;
    let model_id = gpu.cart.header.abi.clone();
    let backend_name = format!("Full-GPU OpenCL ({})", gpu.device_name);
    let is_mmap = gpu.cart.is_mmap();
    let state_bytes = LraState::new(&gpu.cart.header.config).state_bytes();

    println!("=== ARCHIPIELAGO v0.9 OPENAI-COMPATIBLE API SERVER (FULL-GPU) ===");
    println!("  Listen     : http://{addr}");
    println!("  Model      : {model_id} ({}, mmap={is_mmap})", gpu.cart.quant_name());
    println!("  Backend    : {backend_name} ({} MiB VRAM)", gpu.vram_mib);
    println!("  Endpoints  : GET /health | GET /v1/models | POST /v1/completions | POST /v1/chat/completions");
    let _ = std::io::stdout().flush();

    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut reader = BufReader::new(match stream.try_clone() {
            Ok(s) => s,
            Err(_) => continue,
        });

        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let method = parts[0];
        let path = parts[1];

        let mut content_len: usize = 0;
        loop {
            let mut hline = String::new();
            if reader.read_line(&mut hline).unwrap_or(0) == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            if let Some((k, v)) = hline.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body_bytes = vec![0u8; content_len.min(1024 * 1024)];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body_bytes);
        }
        let body = String::from_utf8_lossy(&body_bytes);

        if method == "OPTIONS" {
            send_json(&mut stream, "204 No Content", "");
            continue;
        }

        match (method, path) {
            ("GET", "/") | ("GET", "/health") => {
                let json = format!(
                    "{{\"status\":\"ok\",\"runtime\":\"archipielago-v0.9\",\"model\":\"{}\",\"backend\":\"{}\",\"mmap\":{},\"load_ms\":{:.2},\"state_bytes\":{}}}",
                    json_escape(&model_id),
                    json_escape(&backend_name),
                    is_mmap,
                    load_ms,
                    state_bytes
                );
                send_json(&mut stream, "200 OK", &json);
            }
            ("GET", "/v1/models") => {
                let json = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"deepwater-archipielago\"}}]}}",
                    json_escape(&model_id)
                );
                send_json(&mut stream, "200 OK", &json);
            }
            ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
                let is_chat = path == "/v1/chat/completions";
                let prompt = if is_chat {
                    extract_last_chat_content(&body).unwrap_or_default()
                } else {
                    extract_json_str(&body, "prompt").unwrap_or_default()
                };
                let max_tokens = extract_json_f32(&body, "max_tokens")
                    .map(|v| v.max(1.0) as usize)
                    .unwrap_or(48);
                let want_stream = extract_json_bool(&body, "stream");

                gpu.reset_state();
                let mut pids = vec![BOS_ID];
                pids.extend(tok.encode(&prompt));

                let mut cur = 0usize;
                for (idx, &tid) in pids.iter().enumerate() {
                    cur = gpu.step_token_argmax(tid, idx + 1 == pids.len());
                }

                if want_stream {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                    if stream.write_all(hdr.as_bytes()).is_err() {
                        continue;
                    }
                    if cur != EOS_ID {
                        for step_i in 0..max_tokens {
                            if step_i > 0 {
                                cur = gpu.step_token_argmax(cur, true);
                                if cur == EOS_ID {
                                    break;
                                }
                            }
                            let piece = json_escape(&tok.decode(&[cur]));
                            let chunk = if is_chat {
                                format!(
                                    "data: {{\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{piece}\"}},\"finish_reason\":null}}]}}\n\n",
                                    json_escape(&model_id)
                                )
                            } else {
                                format!(
                                    "data: {{\"object\":\"text_completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{piece}\",\"finish_reason\":null}}]}}\n\n",
                                    json_escape(&model_id)
                                )
                            };
                            if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                                break;
                            }
                        }
                    }
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                } else {
                    let t_dec = std::time::Instant::now();
                    let mut out_ids = Vec::with_capacity(max_tokens);
                    if cur != EOS_ID {
                        out_ids.push(cur);
                        for _ in 1..max_tokens {
                            cur = gpu.step_token_argmax(cur, true);
                            if cur == EOS_ID {
                                break;
                            }
                            out_ids.push(cur);
                        }
                    }
                    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
                    let tps = (out_ids.len() as f64) / dec_s;
                    let txt = json_escape(&tok.decode(&out_ids));
                    let json = if is_chat {
                        format!(
                            "{{\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{txt}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"decode_tok_s\":{:.1}}}}}",
                            json_escape(&model_id), pids.len(), out_ids.len(), tps
                        )
                    } else {
                        format!(
                            "{{\"object\":\"text_completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{txt}\",\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"decode_tok_s\":{:.1}}}}}",
                            json_escape(&model_id), pids.len(), out_ids.len(), tps
                        )
                    };
                    send_json(&mut stream, "200 OK", &json);
                }
            }
            _ => {
                send_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}");
            }
        }
    }
    Ok(())
}
