//! OpenAI-compatible HTTP server for `serve`, over the CPU engine or the full-GPU engine. Requests are
//! handled one at a time; both engines share the same request loop through [`Generator`].
use archipielago_core::{ArchipielagoEngine, EngineState, GpuResidentEngine, Sampler, SamplerConfig, Scratch};
use archipielago_hal::ComputeBackend;
use archipielago_tok::{BpeTokenizer, Utf8Stream};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::chat;

/// A model `serve` can drive: prefill `ids`, then hand each new token to `on_token` until it returns
/// false, `eos` comes up or `max` tokens are out.
trait Generator {
    fn generate(&mut self, ids: &[usize], max: usize, eos: usize, cfg: SamplerConfig, on_token: &mut dyn FnMut(usize) -> bool) -> Result<(), String>;
}

struct CpuGen<'e, 'a, B: ComputeBackend> {
    engine: &'e ArchipielagoEngine<'a, B>,
    st: EngineState,
    sc: Scratch,
}

impl<B: ComputeBackend> Generator for CpuGen<'_, '_, B> {
    fn generate(&mut self, ids: &[usize], max: usize, eos: usize, cfg: SamplerConfig, on_token: &mut dyn FnMut(usize) -> bool) -> Result<(), String> {
        self.st.reset();
        self.engine.generate_stream(ids, &mut self.st, &mut self.sc, max, eos, cfg, on_token).map(|_| ())
    }
}

struct GpuGen<'e, 'a> {
    gpu: &'e GpuResidentEngine<'a>,
    logits: Vec<f32>,
}

/// Greedy requests pick the next token on the device; sampled ones read the logits back for [`Sampler`].
impl Generator for GpuGen<'_, '_> {
    fn generate(&mut self, ids: &[usize], max: usize, eos: usize, cfg: SamplerConfig, on_token: &mut dyn FnMut(usize) -> bool) -> Result<(), String> {
        if ids.is_empty() || max == 0 {
            return Ok(());
        }
        let gpu = self.gpu;
        gpu.reset_state();
        if cfg.temperature <= 1e-5 && cfg.rep_penalty <= 1.0 {
            let first = gpu.prefill_tokens_argmax(ids, true)?;
            if first != eos && on_token(first) {
                gpu.decode_greedy(max - 1, &mut |t| t != eos && on_token(t))?;
            }
            return Ok(());
        }
        let mut sampler = Sampler::new(cfg);
        let mut history = ids.to_vec();
        gpu.prefill_tokens_logits(ids, &mut self.logits)?;
        for i in 0..max {
            if i > 0 {
                gpu.step_token_logits(history[history.len() - 1], &mut self.logits)?;
            }
            let cur = sampler.sample(&mut self.logits, &history);
            if cur == eos {
                break;
            }
            history.push(cur);
            if !on_token(cur) {
                break;
            }
        }
        Ok(())
    }
}
struct Info {
    model_id: String,
    backend: String,
    is_mmap: bool,
    load_ms: f64,
    state_bytes: usize,
    limit: Option<usize>,
}

pub fn run_server<B: ComputeBackend>(engine: &ArchipielagoEngine<B>, tok: &BpeTokenizer, port: u16, load_ms: f64) -> Result<(), String> {
    let cfg = &engine.cart.header.config;
    let st = EngineState::new(cfg);
    let info = Info {
        model_id: engine.cart.header.abi.clone(),
        backend: engine.backend.name().to_string(),
        is_mmap: engine.cart.is_mmap(),
        load_ms,
        state_bytes: st.state_bytes(),
        limit: chat::context_limit(cfg.layer_types.contains(&3), &cfg.local_windows, usize::MAX),
    };
    let banner = [
        "=== ARCHIPIELAGO v0.9 OPENAI-COMPATIBLE API SERVER ===".to_string(),
        format!("  Model      : {} ({}, mmap={})", info.model_id, engine.cart.quant_name(), info.is_mmap),
        format!("  Backend    : {} ({}T)", info.backend, engine.backend.threads()),
    ];
    serve(tok, port, &info, &banner, &mut CpuGen { engine, st, sc: Scratch::new(cfg) })
}

#[cfg(any(windows, unix))]
pub fn run_server_gpu(gpu: &GpuResidentEngine, tok: &BpeTokenizer, port: u16, load_ms: f64) -> Result<(), String> {
    let cfg = &gpu.cart.header.config;
    let info = Info {
        model_id: gpu.cart.header.abi.clone(),
        backend: format!("Full-GPU OpenCL ({})", gpu.device_name),
        is_mmap: gpu.cart.is_mmap(),
        load_ms,
        state_bytes: EngineState::new(cfg).state_bytes(),
        limit: gpu.max_context(),
    };
    let banner = [
        "=== ARCHIPIELAGO v0.9 OPENAI-COMPATIBLE API SERVER (FULL-GPU) ===".to_string(),
        format!("  Model      : {} ({}, mmap={})", info.model_id, gpu.cart.quant_name(), info.is_mmap),
        format!("  Backend    : {} ({} MiB VRAM)", info.backend, gpu.vram_mib),
    ];
    serve(tok, port, &info, &banner, &mut GpuGen { gpu, logits: vec![0.0; cfg.vocab_size] })
}

fn serve(tok: &BpeTokenizer, port: u16, info: &Info, banner: &[String; 3], gen: &mut dyn Generator) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr} failed: {e}"))?;
    println!("{}", banner[0]);
    println!("  Listen     : http://{addr}");
    println!("{}\n{}", banner[1], banner[2]);
    println!("  Endpoints  : GET /health | GET /v1/models | POST /v1/completions | POST /v1/chat/completions");
    let _ = std::io::stdout().flush();

    for (n, conn) in listener.incoming().enumerate() {
        if let Ok(mut stream) = conn {
            handle(&mut stream, tok, info, gen, n);
        }
    }
    Ok(())
}

fn handle(stream: &mut TcpStream, tok: &BpeTokenizer, info: &Info, gen: &mut dyn Generator, n: usize) {
    let Some((method, path, body)) = read_request(stream) else { return };
    match (method.as_str(), path.as_str()) {
        ("OPTIONS", _) => send_json(stream, "204 No Content", ""),
        ("GET", "/") | ("GET", "/health") => send_json(
            stream,
            "200 OK",
            &format!(
                "{{\"status\":\"ok\",\"runtime\":\"archipielago-v0.9\",\"model\":\"{}\",\"backend\":\"{}\",\"mmap\":{},\"load_ms\":{:.2},\"state_bytes\":{}}}",
                esc(&info.model_id),
                esc(&info.backend),
                info.is_mmap,
                info.load_ms,
                info.state_bytes
            ),
        ),
        ("GET", "/v1/models") => send_json(
            stream,
            "200 OK",
            &format!("{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"deepwater-archipielago\"}}]}}", esc(&info.model_id)),
        ),
        ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => complete(stream, tok, info, gen, &body, path == "/v1/chat/completions", n),
        _ => send_error(stream, "404 Not Found", "invalid_request_error", "not found"),
    }
}

/// Request line, headers (only Content-Length matters) and a body of at most 1 MiB.
fn read_request(stream: &TcpStream) -> Option<(String, String, String)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    reader.read_line(&mut line).ok().filter(|&n| n > 0)?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len.min(1024 * 1024)];
    let _ = reader.read_exact(&mut body);
    Some((method, path, String::from_utf8_lossy(&body).into_owned()))
}

fn complete(stream: &mut TcpStream, tok: &BpeTokenizer, info: &Info, gen: &mut dyn Generator, body: &str, is_chat: bool, n: usize) {
    let num = |k: &str| json_num(body, k).and_then(|v| v.parse::<f64>().ok());
    let max_tokens = num("max_tokens").or_else(|| num("max_completion_tokens")).map_or(48, |v| v.max(1.0) as usize);
    let mut cfg = SamplerConfig { temperature: num("temperature").unwrap_or(0.0) as f32, rep_penalty: num("repetition_penalty").unwrap_or(1.0) as f32, ..Default::default() };
    if let Some(p) = num("top_p") {
        cfg.top_p = p.clamp(0.0, 1.0) as f32;
    }
    if let Some(k) = num("top_k").filter(|&k| k >= 1.0) {
        cfg.top_k = k as usize;
    }
    if let Some(seed) = json_num(body, "seed").and_then(|v| v.parse::<u64>().ok()) {
        cfg.seed = seed;
    }
    let want_stream = json_num(body, "stream") == Some("true");

    let prompt = match chat::build(tok, &info.model_id, body, is_chat, max_tokens, info.limit) {
        Ok(p) => p,
        Err(e) => return send_error(stream, "400 Bad Request", "invalid_request_error", &e),
    };
    let reply = Reply {
        id: format!("{}-{n}", if is_chat { "chatcmpl" } else { "cmpl" }),
        created: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        model: esc(&info.model_id),
        is_chat,
    };
    if want_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        if is_chat {
            let _ = stream.write_all(reply.chunk("\"role\":\"assistant\",\"content\":\"\"", None).as_bytes());
        }
    }

    let mut out = TextOut { stops: chat::stop_strings(body), ..Default::default() };
    let (mut n_tok, mut hit_stop, mut alive) = (0usize, false, true);
    let mut t_first = None;
    let res = gen.generate(&prompt.ids, prompt.max_tokens, prompt.eos, cfg, &mut |tid| {
        if prompt.is_stop(tid) {
            hit_stop = true;
            return false;
        }
        t_first.get_or_insert_with(Instant::now);
        n_tok += 1;
        let (piece, stop) = out.push(&tok.decode_bytes(&[tid]));
        hit_stop |= stop;
        if want_stream && !piece.is_empty() {
            alive = reply.send_piece(stream, &piece);
        }
        !stop && alive
    });
    let rest = out.finish();
    let finish = if n_tok >= prompt.max_tokens && !hit_stop { "length" } else { "stop" };
    let decode_s = t_first.map_or(0.0, |t| t.elapsed().as_secs_f64());
    let tps = if decode_s > 1e-5 && n_tok > 1 { (n_tok - 1) as f64 / decode_s } else { 0.0 };

    if want_stream {
        if !rest.is_empty() && alive {
            reply.send_piece(stream, &rest);
        }
        let end = if is_chat { reply.chunk("", Some(finish)) } else { reply.text_chunk("", Some(finish)) };
        let _ = stream.write_all(end.as_bytes());
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        return;
    }
    if let Err(e) = res {
        return send_error(stream, "500 Internal Server Error", "server_error", &e);
    }
    let txt = esc(&out.text);
    let choice = if is_chat { format!("\"message\":{{\"role\":\"assistant\",\"content\":\"{txt}\"}}") } else { format!("\"text\":\"{txt}\"") };
    let (np, object) = (prompt.ids.len(), if is_chat { "chat.completion" } else { "text_completion" });
    send_json(
        stream,
        "200 OK",
        &format!(
            "{{\"id\":\"{}\",\"object\":\"{object}\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,{choice},\"finish_reason\":\"{finish}\"}}],\"usage\":{{\"prompt_tokens\":{np},\"completion_tokens\":{n_tok},\"total_tokens\":{},\"decode_tok_s\":{tps:.1}}}}}",
            reply.id,
            reply.created,
            reply.model,
            np + n_tok
        ),
    );
}

/// The fields every response or chunk of one request shares.
struct Reply {
    id: String,
    created: u64,
    model: String,
    is_chat: bool,
}

impl Reply {
    fn chunk(&self, delta: &str, finish: Option<&str>) -> String {
        format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{{delta}}},\"finish_reason\":{}}}]}}\n\n",
            self.id,
            self.created,
            self.model,
            finish.map_or("null".into(), |f| format!("\"{f}\""))
        )
    }

    fn text_chunk(&self, text: &str, finish: Option<&str>) -> String {
        format!(
            "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{text}\",\"finish_reason\":{}}}]}}\n\n",
            self.id,
            self.created,
            self.model,
            finish.map_or("null".into(), |f| format!("\"{f}\""))
        )
    }

    /// Streams one piece of text; false once the client is gone.
    fn send_piece(&self, stream: &mut TcpStream, piece: &str) -> bool {
        let piece = esc(piece);
        let chunk = if self.is_chat { self.chunk(&format!("\"content\":\"{piece}\""), None) } else { self.text_chunk(&piece, None) };
        stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
    }
}

/// Generated text, decoded across token boundaries, cut at the first `stop` sequence. Text that could
/// still turn into a stop sequence is held back so a stream never shows part of one.
#[derive(Default)]
struct TextOut {
    utf8: Utf8Stream,
    text: String,
    sent: usize,
    stops: Vec<String>,
}

impl TextOut {
    /// Adds one token's bytes; returns the text now safe to send and whether a stop sequence ended it.
    fn push(&mut self, bytes: &[u8]) -> (String, bool) {
        let piece = self.utf8.push(bytes);
        self.text.push_str(&piece);
        if self.cut_at_stop() {
            return (self.take(self.text.len()), true);
        }
        let tail = &self.text[self.sent..];
        let hold = tail.char_indices().map(|(i, _)| &tail[i..]).find(|suf| self.stops.iter().any(|s| s.starts_with(suf))).map_or(0, str::len);
        (self.take(self.text.len() - hold), false)
    }

    /// Flushes the decoder and whatever was held back.
    fn finish(&mut self) -> String {
        let tail = self.utf8.finish();
        self.text.push_str(&tail);
        self.cut_at_stop();
        self.take(self.text.len())
    }

    fn cut_at_stop(&mut self) -> bool {
        match self.stops.iter().filter_map(|s| self.text.find(s.as_str())).min() {
            Some(pos) => {
                self.text.truncate(pos.max(self.sent));
                true
            }
            None => false,
        }
    }

    fn take(&mut self, upto: usize) -> String {
        let s = self.text[self.sent..upto].to_string();
        self.sent = upto;
        s
    }
}

/// The raw text of the number or literal that follows the first `"key":`.
fn json_num<'b>(body: &'b str, key: &str) -> Option<&'b str> {
    let pat = format!("\"{key}\"");
    let rest = body[body.find(&pat)? + pat.len()..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+'))).unwrap_or(rest.len());
    Some(&rest[..end]).filter(|v| !v.is_empty())
}

fn esc(s: &str) -> String {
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

fn send_json(stream: &mut TcpStream, status: &str, json: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
        json.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn send_error(stream: &mut TcpStream, status: &str, kind: &str, msg: &str) {
    send_json(stream, status, &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"{kind}\"}}}}", esc(msg)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], pieces: &[&[u8]]) -> (Vec<String>, String, bool) {
        let mut out = TextOut { stops: stops.iter().map(|s| s.to_string()).collect(), ..Default::default() };
        let mut sent = Vec::new();
        let mut hit = false;
        for p in pieces {
            let (s, stop) = out.push(p);
            sent.push(s);
            if stop {
                hit = true;
                break;
            }
        }
        sent.push(out.finish());
        (sent, out.text, hit)
    }

    #[test]
    fn stop_sequence_is_cut_and_never_partly_streamed() {
        let (sent, text, hit) = run(&["END"], &[b"hello E", b"N", b"D tail"]);
        assert!(hit);
        assert_eq!(text, "hello ");
        assert_eq!(sent.concat(), "hello ");
        assert_eq!(sent[0], "hello ", "the 'E' that may start END is held back");
        // a false start is released once it can no longer match
        let (sent, text, hit) = run(&["END"], &[b"E", b"N", b"x"]);
        assert!(!hit);
        assert_eq!((sent.concat(), text), ("ENx".to_string(), "ENx".to_string()));
    }

    #[test]
    fn utf8_split_across_tokens_streams_whole_characters() {
        let bytes = "año 😀".as_bytes();
        let pieces: Vec<&[u8]> = bytes.chunks(1).collect();
        let (sent, text, _) = run(&[], &pieces);
        assert_eq!(text, "año 😀");
        assert!(sent.iter().all(|s| !s.contains('\u{FFFD}')));
    }

    #[test]
    fn reads_numbers_and_literals() {
        let b = r#"{"temperature": 0.7, "seed":12345678901234,"stream":true,"top_k":5}"#;
        assert_eq!(json_num(b, "temperature"), Some("0.7"));
        assert_eq!(json_num(b, "seed"), Some("12345678901234"));
        assert_eq!(json_num(b, "stream"), Some("true"));
        assert_eq!(json_num(b, "top_k"), Some("5"));
        assert_eq!(json_num(b, "top_p"), None);
    }
}
