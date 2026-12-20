use std::collections::HashMap;

pub const BOS_ID: usize = 2;
pub const EOS_ID: usize = 3;

/// Pure-Rust zero-dependency ByteLevel BPE Tokenizer (loads TOK1 binary in <2ms).
pub struct BpeTokenizer {
    id_to_tok: Vec<String>,
    tok_to_id: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (a, b) -> (rank, merged_id)
    specials: HashMap<String, usize>,
    special_ids: Vec<bool>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_byte_level_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' { bs.push(b); }
    for b in 0xA1u8..=0xACu8 { bs.push(b); }
    for b in 0xAEu8..=0xFFu8 { bs.push(b); }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

fn read_u16(b: &[u8], pos: &mut usize) -> Result<u16, String> {
    if *pos + 2 > b.len() { return Err("TOK1 EOF u16".into()); }
    let v = u16::from_le_bytes([b[*pos], b[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32(b: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > b.len() { return Err("TOK1 EOF u32".into()); }
    let v = u32::from_le_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

mod json;

impl BpeTokenizer {
    /// Loads an embedded tokenizer: the compact TOK1 binary or a HuggingFace `tokenizer.json`
    /// (ByteLevel BPE), told apart by their first byte. The name is kept for API compatibility.
    pub fn from_tok1_bytes(b: &[u8]) -> Result<Self, String> {
        if b.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{') {
            return Self::from_hf_json(b);
        }
        if b.len() < 8 || &b[0..4] != b"TOK1" {
            return Err("Invalid tokenizer: neither TOK1 binary nor tokenizer.json".into());
        }
        let mut pos = 4usize;
        let vocab_size = read_u32(b, &mut pos)? as usize;
        let mut id_to_tok = Vec::with_capacity(vocab_size);
        let mut tok_to_id = HashMap::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let slen = read_u16(b, &mut pos)? as usize;
            let s = String::from_utf8_lossy(&b[pos..pos + slen]).to_string();
            pos += slen;
            tok_to_id.insert(s.clone(), id as u32);
            id_to_tok.push(s);
        }

        let num_merges = read_u32(b, &mut pos)? as usize;
        let mut merges = HashMap::with_capacity(num_merges);
        for rank in 0..num_merges {
            let a = read_u32(b, &mut pos)?;
            let bb = read_u32(b, &mut pos)?;
            let m = read_u32(b, &mut pos)?;
            merges.insert((a, bb), (rank as u32, m));
        }

        let num_spec = read_u32(b, &mut pos)? as usize;
        let mut specials = HashMap::with_capacity(num_spec);
        let mut special_ids = vec![false; vocab_size];
        for _ in 0..num_spec {
            let sid = read_u32(b, &mut pos)? as usize;
            let slen = read_u16(b, &mut pos)? as usize;
            let s = String::from_utf8_lossy(&b[pos..pos + slen]).to_string();
            pos += slen;
            specials.insert(s, sid);
            if sid < vocab_size {
                special_ids[sid] = true;
            }
        }

        let (byte_to_char, char_to_byte) = build_byte_level_tables();
        Ok(Self {
            id_to_tok,
            tok_to_id,
            merges,
            specials,
            special_ids,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Loads a HuggingFace `tokenizer.json` with a ByteLevel BPE model: `model.vocab`, `model.merges`
    /// (as `"a b"` strings or `["a", "b"]` pairs) and `added_tokens` (all of them become specials).
    /// Encoding uses the same pre-tokenizer as the TOK1 path.
    pub fn from_hf_json(b: &[u8]) -> Result<Self, String> {
        let text = std::str::from_utf8(b).map_err(|_| "tokenizer.json is not UTF-8".to_string())?;
        let root = json::parse(text)?;
        let model = root.get("model").ok_or("tokenizer.json: missing model")?;
        if let Some(t) = model.get("type").and_then(json::Value::as_str) {
            if t != "BPE" {
                return Err(format!("tokenizer.json: unsupported model type {t} (BPE only)"));
            }
        }
        let vocab = model.get("vocab").and_then(json::Value::as_obj).ok_or("tokenizer.json: missing model.vocab")?;
        let added: Vec<(usize, &str)> = root
            .get("added_tokens")
            .and_then(json::Value::as_arr)
            .unwrap_or(&[])
            .iter()
            .filter_map(|t| Some((t.get("id")?.as_usize()?, t.get("content")?.as_str()?)))
            .collect();
        let mut entries: Vec<(usize, &str)> = Vec::with_capacity(vocab.len() + added.len());
        for (s, id) in vocab {
            entries.push((id.as_usize().ok_or("tokenizer.json: bad vocab id")?, s.as_str()));
        }
        entries.extend(added.iter().copied());
        let vocab_size = entries.iter().map(|&(id, _)| id + 1).max().unwrap_or(0);
        if vocab_size > 1 << 24 {
            return Err("tokenizer.json: vocab id out of range".into());
        }
        let mut id_to_tok = vec![String::new(); vocab_size];
        let mut tok_to_id = HashMap::with_capacity(vocab_size);
        for &(id, s) in &entries {
            id_to_tok[id] = s.to_string();
            tok_to_id.insert(s.to_string(), id as u32);
        }

        let merge_list = model.get("merges").and_then(json::Value::as_arr).ok_or("tokenizer.json: missing model.merges")?;
        let mut merges = HashMap::with_capacity(merge_list.len());
        for (rank, m) in merge_list.iter().enumerate() {
            let (a, b) = match m {
                json::Value::Str(s) => s.split_once(' ').ok_or("tokenizer.json: bad merge")?,
                json::Value::Arr(p) if p.len() == 2 => (p[0].as_str().ok_or("tokenizer.json: bad merge")?, p[1].as_str().ok_or("tokenizer.json: bad merge")?),
                _ => return Err("tokenizer.json: bad merge".into()),
            };
            if let (Some(&ia), Some(&ib), Some(&im)) = (tok_to_id.get(a), tok_to_id.get(b), tok_to_id.get(&format!("{a}{b}"))) {
                merges.entry((ia, ib)).or_insert((rank as u32, im));
            }
        }

        let mut specials = HashMap::with_capacity(added.len());
        let mut special_ids = vec![false; vocab_size];
        for &(id, s) in &added {
            specials.insert(s.to_string(), id);
            special_ids[id] = true;
        }
        let (byte_to_char, char_to_byte) = build_byte_level_tables();
        Ok(Self { id_to_tok, tok_to_id, merges, specials, special_ids, byte_to_char, char_to_byte })
    }

    pub fn special_id(&self, token: &str) -> Option<usize> {
        self.specials.get(token).copied()
    }

    /// Pre-tokenizer equivalent to the Qwen2 / Qwen2.5 split pattern:
    ///
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    ///
    /// Hand-written (no regex dependency). `\p{L}` is approximated by `char::is_alphabetic`,
    /// `\p{N}` by `char::is_numeric` and `\s` by `char::is_whitespace`.
    /// The reference tokenizer also applies Unicode NFC normalization first; this one expects NFC input.
    fn pretokenize(text: &str) -> Vec<&str> {
        let cs: Vec<(usize, char)> = text.char_indices().collect();
        let n = cs.len();
        let byte_at = |k: usize| if k < n { cs[k].0 } else { text.len() };
        let is_l = |c: char| c.is_alphabetic();
        let is_n = |c: char| c.is_numeric();
        let is_nl = |c: char| c == '\r' || c == '\n';

        let mut out = Vec::new();
        let mut i = 0usize;
        while i < n {
            let c = cs[i].1;
            let end;

            // 1. English contractions, case-insensitive: 's 't 're 've 'm 'll 'd
            let contraction = if c == '\'' && i + 1 < n {
                let c1 = cs[i + 1].1.to_ascii_lowercase();
                let c2 = if i + 2 < n { cs[i + 2].1.to_ascii_lowercase() } else { '\0' };
                match (c1, c2) {
                    ('r', 'e') | ('v', 'e') | ('l', 'l') => Some(i + 3),
                    ('s', _) | ('t', _) | ('m', _) | ('d', _) => Some(i + 2),
                    _ => None,
                }
            } else {
                None
            };

            if let Some(e) = contraction {
                end = e;
            } else if is_l(c) || (!is_nl(c) && !is_n(c) && i + 1 < n && is_l(cs[i + 1].1)) {
                // 2. One optional non-letter/digit/newline prefix, then a run of letters
                let mut j = if is_l(c) { i } else { i + 1 };
                while j < n && is_l(cs[j].1) {
                    j += 1;
                }
                end = j;
            } else if is_n(c) {
                // 3. Digits are split one by one
                end = i + 1;
            } else if (!c.is_whitespace() && !is_l(c) && !is_n(c))
                || (c == ' ' && i + 1 < n && {
                    let d = cs[i + 1].1;
                    !d.is_whitespace() && !is_l(d) && !is_n(d)
                })
            {
                // 4. Optional space, a run of punctuation/symbols, then trailing newlines
                let mut j = if c == ' ' { i + 1 } else { i };
                while j < n {
                    let d = cs[j].1;
                    if d.is_whitespace() || is_l(d) || is_n(d) {
                        break;
                    }
                    j += 1;
                }
                while j < n && is_nl(cs[j].1) {
                    j += 1;
                }
                end = j;
            } else {
                // Here `c` is whitespace.
                let mut run = i;
                while run < n && cs[run].1.is_whitespace() {
                    run += 1;
                }
                // 5. Whitespace ending in at least one newline
                let mut last_nl = None;
                for k in i..run {
                    if is_nl(cs[k].1) {
                        last_nl = Some(k);
                    }
                }
                if let Some(k) = last_nl {
                    end = k + 1;
                } else if run == n {
                    // 6. Trailing whitespace at the end of the text
                    end = run;
                } else if run - i >= 2 {
                    // 6. Whitespace not followed by non-space: leave the last one to the next word
                    end = run - 1;
                } else {
                    // 7. A single whitespace before a non-space character
                    end = run;
                }
            }

            out.push(&text[byte_at(i)..byte_at(end)]);
            i = end;
        }
        out
    }

    fn bpe_chunk(&self, chunk: &str, out: &mut Vec<usize>) {
        let mut ids: Vec<u32> = Vec::with_capacity(chunk.len());
        let mut s_buf = String::with_capacity(4);
        for &byte in chunk.as_bytes() {
            s_buf.clear();
            s_buf.push(self.byte_to_char[byte as usize]);
            if let Some(&tid) = self.tok_to_id.get(&s_buf) {
                ids.push(tid);
            }
        }
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            ids[best_idx] = best_merged;
            ids.remove(best_idx + 1);
        }
        for id in ids {
            out.push(id as usize);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        for chunk in Self::pretokenize(text) {
            self.bpe_chunk(chunk, &mut out);
        }
        out
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// The raw bytes of `ids` (special tokens skipped). One token can end in the middle of a UTF-8
    /// character, so streaming callers should feed these to a [`Utf8Stream`] instead of decoding
    /// token by token.
    pub fn decode_bytes(&self, ids: &[usize]) -> Vec<u8> {
        let mut raw_bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id >= self.id_to_tok.len() || self.special_ids[id] {
                continue;
            }
            for ch in self.id_to_tok[id].chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        raw_bytes
    }
}

/// Trains a ByteLevel BPE tokenizer on `text` and returns it as a TOK1 binary (loadable with
/// [`BpeTokenizer::from_tok1_bytes`]). Ids: `specials` first (so `<pad>, <unk>, <bos>, <eos>` puts
/// BOS/EOS at [`BOS_ID`]/[`EOS_ID`]), then the 256 bytes, then one token per merge until
/// `vocab_size` (or until no pair occurs twice). Words come from the same pre-tokenizer `encode`
/// uses; ties between equally frequent pairs go to the lowest ids, so the result is deterministic.
pub fn train_tok1(text: &str, vocab_size: usize, specials: &[&str]) -> Result<Vec<u8>, String> {
    let ns = specials.len();
    if vocab_size < ns + 256 {
        return Err(format!("vocab_size must be at least {} (specials + 256 bytes)", ns + 256));
    }
    let (b2c, _) = build_byte_level_tables();
    let mut vocab: Vec<String> = specials.iter().map(|s| s.to_string()).collect();
    vocab.extend((0..256).map(|b| b2c[b].to_string()));

    let mut freq: HashMap<&str, u64> = HashMap::new();
    for para in text.split_inclusive("\n\n") {
        for w in BpeTokenizer::pretokenize(para) {
            *freq.entry(w).or_insert(0) += 1;
        }
    }
    let mut words: Vec<(Vec<u32>, i64)> = freq.into_iter().map(|(w, f)| (w.bytes().map(|b| (ns + b as usize) as u32).collect(), f as i64)).collect();
    words.sort_unstable();
    let mut pairs: HashMap<(u32, u32), i64> = HashMap::new();
    for (w, f) in &words {
        for p in w.windows(2) {
            *pairs.entry((p[0], p[1])).or_insert(0) += f;
        }
    }

    let mut merges: Vec<(u32, u32, u32)> = Vec::new();
    while vocab.len() < vocab_size {
        let best = pairs.iter().max_by(|x, y| x.1.cmp(y.1).then(y.0.cmp(x.0))).map(|(&p, &c)| (p, c));
        let Some(((a, b), cnt)) = best else { break };
        if cnt < 2 {
            break;
        }
        let id = vocab.len() as u32;
        vocab.push(format!("{}{}", vocab[a as usize], vocab[b as usize]));
        merges.push((a, b, id));
        for (w, f) in words.iter_mut() {
            if !w.windows(2).any(|p| p[0] == a && p[1] == b) {
                continue;
            }
            for p in w.windows(2) {
                *pairs.get_mut(&(p[0], p[1])).unwrap() -= *f;
            }
            let mut out = Vec::with_capacity(w.len());
            let mut i = 0;
            while i < w.len() {
                if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                    out.push(id);
                    i += 2;
                } else {
                    out.push(w[i]);
                    i += 1;
                }
            }
            *w = out;
            for p in w.windows(2) {
                *pairs.entry((p[0], p[1])).or_insert(0) += *f;
            }
        }
        pairs.retain(|_, c| *c > 0);
    }

    let mut buf = Vec::with_capacity(vocab.len() * 8 + merges.len() * 12 + 64);
    buf.extend_from_slice(b"TOK1");
    buf.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
    for s in &vocab {
        buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    buf.extend_from_slice(&(merges.len() as u32).to_le_bytes());
    for &(a, b, m) in &merges {
        for v in [a, b, m] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf.extend_from_slice(&(ns as u32).to_le_bytes());
    for (i, s) in specials.iter().enumerate() {
        buf.extend_from_slice(&(i as u32).to_le_bytes());
        buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    Ok(buf)
}

/// Incremental UTF-8 decoder for streamed tokens: holds back an incomplete trailing character until
/// the bytes that finish it arrive, so a character split across tokens is never printed as U+FFFD.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Appends `bytes` and returns every character they complete (invalid bytes become U+FFFD).
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..good]).unwrap_or_default());
                    match e.error_len() {
                        None => {
                            self.pending.drain(..good);
                            return out;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..good + bad);
                        }
                    }
                }
            }
        }
    }

    /// Flushes whatever is still held back (an unfinished character becomes U+FFFD).
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_tok1() -> Vec<u8> {
        // Minimal ByteLevel BPE vocab:
        // 0: <pad>, 1: <unk>, 2: <bos>, 3: <eos>, 4: <fim_prefix>
        // 5..=14: ASCII chars 'a','b','c','d','e','f',' ','1','2','\n' (mapped via byte_to_char)
        // 15: "de", 16: "def"
        let (b2c, _) = build_byte_level_tables();
        let mut vocab: Vec<String> = vec![
            "<pad>".into(),
            "<unk>".into(),
            "<bos>".into(),
            "<eos>".into(),
            "<fim_prefix>".into(),
        ];
        let raw_chars = [b'a', b'b', b'c', b'd', b'e', b'f', b' ', b'1', b'2', b'\n'];
        for &b in &raw_chars {
            vocab.push(b2c[b as usize].to_string());
        }
        vocab.push(format!("{}{}", b2c[b'd' as usize], b2c[b'e' as usize])); // 15: "de"
        vocab.push(format!("{}{}{}", b2c[b'd' as usize], b2c[b'e' as usize], b2c[b'f' as usize])); // 16: "def"

        let mut buf = Vec::new();
        buf.extend_from_slice(b"TOK1");
        buf.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
        for s in &vocab {
            let sb = s.as_bytes();
            buf.extend_from_slice(&(sb.len() as u16).to_le_bytes());
            buf.extend_from_slice(sb);
        }
        // 2 merges: ('d'=8, 'e'=9) -> 15; (15, 'f'=10) -> 16
        buf.extend_from_slice(&2u32.to_le_bytes());
        for &(a, b, m) in &[(8u32, 9u32, 15u32), (15u32, 10u32, 16u32)] {
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
            buf.extend_from_slice(&m.to_le_bytes());
        }
        // 3 specials: <bos>=2, <eos>=3, <fim_prefix>=4
        let specials = [(2u32, "<bos>"), (3u32, "<eos>"), (4u32, "<fim_prefix>")];
        buf.extend_from_slice(&(specials.len() as u32).to_le_bytes());
        for &(sid, st) in &specials {
            buf.extend_from_slice(&sid.to_le_bytes());
            buf.extend_from_slice(&(st.len() as u16).to_le_bytes());
            buf.extend_from_slice(st.as_bytes());
        }
        buf
    }

    #[test]
    fn test_tok1_roundtrip_and_merges() {
        let bytes = build_synthetic_tok1();
        let tok = BpeTokenizer::from_tok1_bytes(&bytes).expect("parse TOK1");
        assert_eq!(tok.special_id("<fim_prefix>"), Some(4));

        let ids = tok.encode("def a 12\n");
        // "def" must merge into single token 16; digits '1','2' stay individual
        assert_eq!(ids[0], 16);
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, "def a 12\n");

        // Special tokens are omitted on decode
        let with_spec = vec![BOS_ID, 16, EOS_ID];
        assert_eq!(tok.decode(&with_spec), "def");
    }

    fn synthetic() -> BpeTokenizer {
        BpeTokenizer::from_tok1_bytes(&build_synthetic_tok1()).unwrap()
    }

    #[test]
    fn trained_tok1_roundtrips_and_compresses() {
        let text = "El niño comió pan. El niño bebió agua.\n\n¿Cómo estás? Muy bien, gracias. El pan está rico.\n\n".repeat(20);
        let bytes = train_tok1(&text, 300, &["<pad>", "<unk>", "<bos>", "<eos>"]).unwrap();
        let tok = BpeTokenizer::from_tok1_bytes(&bytes).unwrap();
        assert_eq!(tok.special_id("<bos>"), Some(BOS_ID));
        assert_eq!(tok.special_id("<eos>"), Some(EOS_ID));
        let ids = tok.encode(&text);
        assert!(ids.len() * 2 < text.len(), "{} tokens for {} bytes", ids.len(), text.len());
        assert_eq!(tok.decode(&ids), text);
        assert_eq!(train_tok1(&text, 300, &["<pad>", "<unk>", "<bos>", "<eos>"]).unwrap(), bytes);
        assert!(train_tok1(&text, 100, &[]).is_err());
    }

    #[test]
    fn pretokenize_matches_qwen2_pattern() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("I'm sure you'll say it's fine", &["I", "'m", " sure", " you", "'ll", " say", " it", "'s", " fine"]),
            ("DON'T", &["DON", "'T"]),
            ("¿Cómo estás?", &["¿Cómo", " estás", "?"]),
            ("El niño comió", &["El", " niño", " comió"]),
            ("x = 12.5", &["x", " =", " ", "1", "2", ".", "5"]),
            ("a  b", &["a", " ", " b"]),
            ("a\n\nb", &["a", "\n\n", "b"]),
            ("a \n b", &["a", " \n", " b"]),
            ("end  ", &["end", "  "]),
            ("foo(x)\n", &["foo", "(x", ")\n"]),
            ("日本語 test", &["日本語", " test"]),
            ("a_b", &["a", "_b"]),
            ("...!!!", &["...!!!"]),
            ("tab\tsep", &["tab", "\tsep"]),
        ];
        for (text, want) in cases {
            assert_eq!(&BpeTokenizer::pretokenize(text), want, "pretokenize({text:?})");
        }
    }

    /// Token-for-token parity against the reference HuggingFace tokenizer.
    /// Ignored by default; run with ARCH_TOK1=<qwen.tok1> ARCH_CASES=<cases.txt> (lines: hex(utf8 text)\tids).
    #[test]
    #[ignore]
    fn parity_with_reference_tokenizer() {
        let (Ok(tok1), Ok(cases)) = (std::env::var("ARCH_TOK1"), std::env::var("ARCH_CASES")) else { return };
        let tok = BpeTokenizer::from_tok1_bytes(&std::fs::read(tok1).unwrap()).unwrap();
        let (mut ok, mut bad) = (0usize, 0usize);
        for line in std::fs::read_to_string(cases).unwrap().lines() {
            let (hex, ids) = line.split_once('\t').unwrap();
            let bytes: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
            let text = String::from_utf8(bytes).unwrap();
            let want: Vec<usize> = ids.split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
            let got = tok.encode(&text);
            if got == want {
                ok += 1;
            } else {
                bad += 1;
                if bad <= 5 {
                    eprintln!("MISMATCH {:?}\n  want {:?}\n  got  {:?}", text.chars().take(60).collect::<String>(), &want[..want.len().min(30)], &got[..got.len().min(30)]);
                }
            }
        }
        eprintln!("parity: {ok} ok, {bad} mismatched");
        assert_eq!(bad, 0);
    }

    /// The synthetic vocabulary as a HuggingFace `tokenizer.json` (escapes, both merge spellings).
    fn synthetic_hf_json() -> String {
        let (b2c, _) = build_byte_level_tables();
        let ch = |b: u8| b2c[b as usize].to_string();
        let esc = |s: &str| s.chars().map(|c| if c.is_ascii() && !c.is_ascii_control() { c.to_string() } else { format!("\\u{:04x}", c as u32) }).collect::<String>();
        let raw = [b'a', b'b', b'c', b'd', b'e', b'f', b' ', b'1', b'2', b'\n'];
        let mut vocab: Vec<String> = raw.iter().enumerate().map(|(i, &b)| format!("\"{}\": {}", esc(&ch(b)), 5 + i)).collect();
        vocab.push(format!("\"{}{}\": 15", ch(b'd'), ch(b'e')));
        vocab.push(format!("\"{}{}{}\": 16", ch(b'd'), ch(b'e'), ch(b'f')));
        let added = ["<pad>", "<unk>", "<bos>", "<eos>", "<fim_prefix>"].iter().enumerate().map(|(i, s)| format!("{{\"id\": {i}, \"content\": \"{s}\", \"special\": true}}")).collect::<Vec<_>>();
        format!(
            "{{\"version\": \"1.0\", \"added_tokens\": [{}], \"model\": {{\"type\": \"BPE\", \"vocab\": {{{}}}, \"merges\": [\"{} {}\", [\"{}{}\", \"{}\"]]}}}}",
            added.join(", "), vocab.join(", "), ch(b'd'), ch(b'e'), ch(b'd'), ch(b'e'), ch(b'f')
        )
    }

    #[test]
    fn hf_json_encodes_like_tok1() {
        let json = synthetic_hf_json();
        let (a, b) = (synthetic(), BpeTokenizer::from_tok1_bytes(json.as_bytes()).expect("parse tokenizer.json"));
        assert_eq!(b.special_id("<fim_prefix>"), Some(4));
        for text in ["def a 12\n", "fed cab  def\n\n1", "ddeeff"] {
            assert_eq!(a.encode(text), b.encode(text), "{text:?}");
            assert_eq!(b.decode(&b.encode(text)), text);
        }
        assert!(BpeTokenizer::from_hf_json(b"{\"model\": {\"type\": \"Unigram\"}}").is_err());
        assert!(BpeTokenizer::from_hf_json(b"{\"model\": ").is_err());
    }

    #[test]
    fn test_tok1_invalid_magic() {
        assert!(BpeTokenizer::from_tok1_bytes(b"NOPE1234").is_err());
    }

    #[test]
    fn utf8_stream_joins_characters_split_across_tokens() {
        let text = "ñ日😀a";
        let bytes = text.as_bytes();
        let mut st = Utf8Stream::default();
        let mut out = String::new();
        for b in bytes {
            let piece = st.push(std::slice::from_ref(b));
            assert!(!piece.contains('\u{FFFD}'));
            out.push_str(&piece);
        }
        out.push_str(&st.finish());
        assert_eq!(out, text);
        // invalid bytes still surface, and an unfinished tail is flushed by finish()
        assert_eq!(st.push(&[b'x', 0xFF, b'y', 0xE6, 0x97]), "x\u{FFFD}y");
        assert_eq!(st.finish(), "\u{FFFD}");
    }
}