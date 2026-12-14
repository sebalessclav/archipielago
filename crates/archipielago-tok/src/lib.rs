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

impl BpeTokenizer {
    pub fn from_tok1_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 8 || &b[0..4] != b"TOK1" {
            return Err("Invalid TOK1 binary tokenizer magic".into());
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

    pub fn special_id(&self, token: &str) -> Option<usize> {
        self.specials.get(token).copied()
    }

    /// Pre-tokenizes matching Digits(individual_digits=true) + GPT-2 ByteLevel word/space chunks.
    fn pretokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        while i < n {
            let b = bytes[i];
            // Individual digits
            if b.is_ascii_digit() {
                out.push(&text[i..i + 1]);
                i += 1;
                continue;
            }
            // Newlines / whitespace runs (attach single leading space to following word/punct if non-ws)
            if b == b'\n' || b == b'\r' {
                let start = i;
                while i < n && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                    i += 1;
                }
                out.push(&text[start..i]);
                continue;
            }
            if b == b' ' {
                let start = i;
                if i + 1 < n && bytes[i + 1].is_ascii_alphabetic() {
                    i += 1;
                    while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                        i += 1;
                    }
                    out.push(&text[start..i]);
                    continue;
                }
                while i < n && bytes[i] == b' ' {
                    i += 1;
                }
                out.push(&text[start..i]);
                continue;
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(&text[start..i]);
                continue;
            }
            // UTF-8 multi-byte or punctuation
            let ch_len = text[i..].chars().next().map_or(1, |c| c.len_utf8());
            out.push(&text[i..i + ch_len]);
            i += ch_len;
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
        for chunk in self.pretokenize(text) {
            self.bpe_chunk(chunk, &mut out);
        }
        out
    }

    pub fn decode(&self, ids: &[usize]) -> String {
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
        String::from_utf8_lossy(&raw_bytes).into_owned()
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

    #[test]
    fn test_tok1_invalid_magic() {
        assert!(BpeTokenizer::from_tok1_bytes(b"NOPE1234").is_err());
    }
}
