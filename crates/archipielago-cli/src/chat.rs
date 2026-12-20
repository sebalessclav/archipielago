//! Turns an OpenAI-style request body into token ids for `serve`.
//!
//! Cartridges whose tokenizer carries the ChatML markers (Qwen) get a chat template and stop on
//! `<|im_end|>`. Every other cartridge keeps the plain `<bos>` + text prompt.

use archipielago_tok::{BpeTokenizer, BOS_ID, EOS_ID};

const QWEN_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

pub struct Prompt {
    pub ids: Vec<usize>,
    /// Requested tokens, lowered if the context window cannot hold them.
    pub max_tokens: usize,
    pub eos: usize,
    eot: usize,
}

impl Prompt {
    pub fn is_stop(&self, id: usize) -> bool {
        id == self.eos || id == self.eot
    }

}

/// Positions a GQA cartridge can hold before its cache overflows. `None` for other architectures.
pub fn context_limit(has_gqa: bool, windows: &[usize], cap: usize) -> Option<usize> {
    has_gqa.then(|| windows.iter().copied().min().unwrap_or(0).max(256).min(cap))
}

pub fn build(
    tok: &BpeTokenizer,
    model_id: &str,
    body: &str,
    is_chat: bool,
    max_tokens: usize,
    limit: Option<usize>,
) -> Result<Prompt, String> {
    let chatml = tok.special_id("<|im_start|>").zip(tok.special_id("<|im_end|>"));
    let text = || {
        if is_chat {
            last_content(body)
        } else {
            json_str(body, "prompt")
        }
        .unwrap_or_default()
    };

    let (ids, eos, eot) = match chatml {
        Some((start, end)) => {
            let endoftext = tok.special_id("<|endoftext|>").unwrap_or(end);
            if is_chat {
                let mut messages = parse_messages(body);
                if messages.is_empty() {
                    return Err("\"messages\" must hold at least one message".into());
                }
                if model_id.contains("QWEN") && messages[0].0 != "system" {
                    messages.insert(0, ("system".into(), QWEN_SYSTEM.into()));
                }
                let ids = chatml_ids(&messages, start, end, |t| tok.encode(t));
                (ids, end, endoftext)
            } else {
                (tok.encode(&text()), endoftext, end)
            }
        }
        None => {
            if is_chat && parse_messages(body).is_empty() {
                return Err("\"messages\" must hold at least one message".into());
            }
            let mut ids = vec![BOS_ID];
            ids.extend(tok.encode(&text()));
            (ids, EOS_ID, EOS_ID)
        }
    };

    if ids.is_empty() {
        return Err("empty prompt".into());
    }
    let max_tokens = match limit {
        Some(limit) if ids.len() >= limit => {
            return Err(format!("prompt has {} tokens; this cartridge holds {limit}", ids.len()));
        }
        Some(limit) => max_tokens.min(limit - ids.len()),
        None => max_tokens,
    };
    Ok(Prompt { ids, max_tokens, eos, eot })
}

/// `<|im_start|>role\ncontent<|im_end|>\n` per message, then an open assistant turn. Markers are
/// pushed as ids, so text typed by a user can never turn into one.
fn chatml_ids(
    messages: &[(String, String)],
    start: usize,
    end: usize,
    encode: impl Fn(&str) -> Vec<usize>,
) -> Vec<usize> {
    let mut ids = Vec::new();
    for (role, content) in messages {
        ids.push(start);
        ids.extend(encode(&format!("{role}\n{content}")));
        ids.push(end);
        ids.extend(encode("\n"));
    }
    ids.push(start);
    ids.extend(encode("assistant\n"));
    ids
}

/// Decodes the JSON string whose opening quote is at byte `at`; also returns the index after it.
fn read_string(s: &str, at: usize) -> Option<(String, usize)> {
    let mut out = String::new();
    let mut high = None;
    let mut chars = s[at + 1..].char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Some((out, at + i + 2)),
            '\\' => match chars.next()?.1 {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'u' => {
                    let mut code = 0u32;
                    for _ in 0..4 {
                        code = code * 16 + chars.next()?.1.to_digit(16)?;
                    }
                    match (high.take(), code) {
                        (_, 0xD800..=0xDBFF) => high = Some(code),
                        (Some(h), 0xDC00..=0xDFFF) => {
                            out.extend(char::from_u32(0x10000 + ((h - 0xD800) << 10) + (code - 0xDC00)))
                        }
                        _ => out.extend(char::from_u32(code)),
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

/// The string value that follows the first `"key":`.
fn json_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let after = body.find(&pat)? + pat.len();
    let rest = body[after..].trim_start().strip_prefix(':')?.trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    read_string(body, body.len() - rest.len()).map(|(s, _)| s)
}

/// The request's `"stop"` sequences: a single string or an array of strings (empty ones dropped).
pub fn stop_strings(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let Some(at) = body.find("\"stop\"") else { return out };
    let rest = body[at + 6..].trim_start();
    let Some(rest) = rest.strip_prefix(':').map(str::trim_start) else { return out };
    let mut i = body.len() - rest.len();
    if rest.starts_with('[') {
        i += 1;
        loop {
            let tail = body[i..].trim_start();
            i = body.len() - tail.len();
            match tail.as_bytes().first() {
                Some(b'"') => match read_string(body, i) {
                    Some((s, next)) => {
                        out.push(s);
                        i = next;
                    }
                    None => break,
                },
                Some(b',') => i += 1,
                _ => break,
            }
        }
    } else if rest.starts_with('"') {
        out.extend(read_string(body, i).map(|(s, _)| s));
    }
    out.retain(|s| !s.is_empty());
    out
}

fn last_content(body: &str) -> Option<String> {
    let idx = body.rfind("\"content\"")?;
    json_str(&body[idx..], "content")
}

/// `(role, content)` for every object in `"messages"`. Content may be a string or a list of
/// `{"type":"text","text":…}` parts.
fn parse_messages(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(key) = body.find("\"messages\"") else { return out };
    let Some(open) = body[key..].find('[') else { return out };
    let bytes = body.as_bytes();
    let mut i = key + open + 1;
    let mut depth = 0usize;
    let mut field = String::new();
    let mut in_text_part = false;
    let (mut role, mut content) = (String::new(), String::new());

    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let Some((value, next)) = read_string(body, i) else { break };
                if body[next..].trim_start().starts_with(':') {
                    if depth == 1 {
                        field = value;
                    } else {
                        in_text_part = value == "text";
                    }
                } else {
                    match field.as_str() {
                        "role" if depth == 1 => role = value,
                        "content" if depth == 1 => content = value,
                        "content" if in_text_part => content.push_str(&value),
                        _ => {}
                    }
                    in_text_part = false;
                }
                i = next;
                continue;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
                if depth == 0 {
                    if !role.is_empty() {
                        out.push((std::mem::take(&mut role), std::mem::take(&mut content)));
                    }
                    field.clear();
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(role: &str, content: &str) -> (String, String) {
        (role.into(), content.into())
    }

    #[test]
    fn reads_every_message_with_escapes_and_braces() {
        let body = r#"{"model":"x","messages":[
            {"role":"system","content":"Be brief."},
            {"content":"a \"quote\" and {braces] ñ 😀\n","role":"user"},
            {"role":"assistant","content":null},
            {"role":"user","content":[{"type":"text","text":"two "},{"type":"text","text":"parts"}]}
        ],"max_tokens":8}"#;
        assert_eq!(
            parse_messages(body),
            vec![
                pair("system", "Be brief."),
                pair("user", "a \"quote\" and {braces] ñ 😀\n"),
                pair("assistant", ""),
                pair("user", "two parts"),
            ]
        );
    }

    #[test]
    fn lays_out_chatml_and_opens_the_assistant_turn() {
        let encode = |t: &str| t.bytes().map(usize::from).collect::<Vec<_>>();
        let ids = chatml_ids(&[pair("user", "hi")], 1000, 1001, encode);
        let mut expected = vec![1000];
        expected.extend(encode("user\nhi"));
        expected.push(1001);
        expected.extend(encode("\n"));
        expected.push(1000);
        expected.extend(encode("assistant\n"));
        assert_eq!(ids, expected);
    }

    #[test]
    fn reads_stop_as_string_or_array() {
        assert_eq!(stop_strings(r#"{"stop":"\n\n"}"#), vec!["\n\n".to_string()]);
        assert_eq!(stop_strings(r#"{"stop" : ["END", "", "a\"b"], "x":1}"#), vec!["END".to_string(), "a\"b".to_string()]);
        assert!(stop_strings(r#"{"stop":null}"#).is_empty());
        assert!(stop_strings(r#"{"prompt":"hi"}"#).is_empty());
    }

    #[test]
    fn stops_on_both_end_markers_and_limits_only_gqa() {
        let prompt = Prompt { ids: vec![1], max_tokens: 2, eos: 9, eot: 8 };
        assert!(prompt.is_stop(9) && prompt.is_stop(8) && !prompt.is_stop(4));
        assert_eq!(context_limit(true, &[4096, 4096], 2048), Some(2048));
        assert_eq!(context_limit(false, &[16], 2048), None);
    }
}
