"""Pack an LRA (.pt) checkpoint + tokenizer into a zero-copy DWC1 binary cartridge for ARCHIPIELAGO."""
import argparse
import json
import struct
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "ZETASIUS_1_0"
sys.path.insert(0, str(ROOT))


def dequant_tensor(qd: dict, key: str) -> torch.Tensor:
    v = qd[key]
    if isinstance(v, dict) and "q" in v:
        return (v["q"].float() * v["s"].float().unsqueeze(-1)).contiguous()
    return v.float().contiguous()


def quantize_int8(t: torch.Tensor):
    amax = t.abs().amax(dim=-1).clamp(min=1e-8)
    s = (amax / 127.0).contiguous().to(torch.float32)
    q = torch.clamp(torch.round(t / s.unsqueeze(-1)), -127, 127).to(torch.int8).contiguous()
    return q.numpy().tobytes(), s.numpy().tobytes(), list(q.shape), list(s.shape)


def quantize_q4_0(t: torch.Tensor):
    orig = list(t.shape)
    K = orig[-1]
    assert K % 32 == 0, f"Q4_0 requires K multiple of 32, got {K}"
    nb = K // 32
    tb = t.reshape(*orig[:-1], nb, 32)
    amax = tb.abs().amax(dim=-1).clamp(min=1e-8)
    s = (amax / 7.0).contiguous().to(torch.float32)
    q = torch.clamp(torch.round(tb / s.unsqueeze(-1)), -8, 7).to(torch.int16) + 8
    lo = q[..., :16].to(torch.uint8)
    hi = q[..., 16:].to(torch.uint8)
    packed = (lo | (hi << 4)).reshape(*orig[:-1], nb * 16).contiguous()
    return packed.numpy().tobytes(), s.numpy().tobytes(), list(packed.shape), list(s.shape)


def pack_weight(qd: dict, key: str, quant_mode: str, transpose_last2: bool = False):
    tf = dequant_tensor(qd, key)
    if transpose_last2:
        tf = tf.transpose(-1, -2).contiguous()
    if quant_mode == "int8":
        return quantize_int8(tf)
    return quantize_q4_0(tf)


def pack_cartridge(ckpt_path: Path, tok_path: Path, out_path: Path, quant_mode: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    qd = ck["quantized"] if "quantized" in ck else ck["model"]
    cfg = ck["config"]
    n_layers = int(cfg["n_layers"])
    local_wins_cfg = list(cfg.get("local_windows", (128, 256)))

    tensors_meta = {}
    blobs = bytearray()

    def add_blob(name: str, data: bytes, dtype: str, shape: list[int]):
        # 64-byte align every tensor for SIMD/mmap safety
        pad = (64 - (len(blobs) % 64)) % 64
        if pad:
            blobs.extend(b"\x00" * pad)
        off = len(blobs)
        blobs.extend(data)
        tensors_meta[name] = {"offset": off, "len": len(data), "dtype": dtype, "shape": shape}

    def add_f32(name: str, t: torch.Tensor):
        t = t.float().contiguous()
        add_blob(name, t.numpy().tobytes(), "f32", list(t.shape))

    def add_quant(base_name: str, q_bytes: bytes, s_bytes: bytes, q_shape, s_shape):
        add_blob(f"{base_name}.q", q_bytes, "i8" if quant_mode == "int8" else "u8", q_shape)
        add_blob(f"{base_name}.s", s_bytes, "f32", s_shape)

    # Embeddings (INT8 per-row: 12 MiB instead of 48 MiB FP32!), final norm, LM head
    emb_q, emb_s, emb_qs, emb_ss = quantize_int8(dequant_tensor(qd, "emb.weight"))
    add_blob("emb.q", emb_q, "i8", emb_qs)
    add_blob("emb.s", emb_s, "f32", emb_ss)
    add_f32("norm.w", dequant_tensor(qd, "norm.w"))
    head_key = "head.weight" if "head.weight" in qd else "emb.weight"
    add_quant("head", *pack_weight(qd, head_key, quant_mode))

    layer_types = []
    local_windows = []
    rglru_m, rglru_r = 0, 0
    loc_idx = 0

    for i in range(n_layers):
        p = f"blocks.{i}"
        add_f32(f"L{i}.m_norm", dequant_tensor(qd, f"{p}.mixer.norm.w"))
        if f"{p}.mixer.log_rate" in qd:
            layer_types.append("rglru")
            local_windows.append(0)
            lr_t = dequant_tensor(qd, f"{p}.mixer.log_rate")
            dt1_b = dequant_tensor(qd, f"{p}.mixer.dt1.bias")
            rglru_m = int(lr_t.numel())
            rglru_r = int(dt1_b.numel())
            add_quant(f"L{i}.in", *pack_weight(qd, f"{p}.mixer.in_proj.weight", quant_mode))
            add_f32(f"L{i}.conv_w", dequant_tensor(qd, f"{p}.mixer.conv.weight").squeeze(1))
            add_f32(f"L{i}.conv_b", dequant_tensor(qd, f"{p}.mixer.conv.bias"))
            add_quant(f"L{i}.dt1", *pack_weight(qd, f"{p}.mixer.dt1.weight", quant_mode))
            add_f32(f"L{i}.dt1_b", dt1_b)
            add_quant(f"L{i}.dt2", *pack_weight(qd, f"{p}.mixer.dt2.weight", quant_mode))
            add_f32(f"L{i}.dt2_b", dequant_tensor(qd, f"{p}.mixer.dt2.bias"))
            add_f32(f"L{i}.log_rate", lr_t)
            add_quant(f"L{i}.out", *pack_weight(qd, f"{p}.mixer.out_proj.weight", quant_mode))
        elif f"{p}.mixer.q_norm.w" in qd:
            layer_types.append("localattn")
            w = int(local_wins_cfg[min(loc_idx, len(local_wins_cfg) - 1)])
            loc_idx += 1
            local_windows.append(w)
            add_quant(f"L{i}.qkv", *pack_weight(qd, f"{p}.mixer.qkv.weight", quant_mode))
            add_f32(f"L{i}.qn_w", dequant_tensor(qd, f"{p}.mixer.q_norm.w"))
            add_f32(f"L{i}.kn_w", dequant_tensor(qd, f"{p}.mixer.k_norm.w"))
            add_quant(f"L{i}.out", *pack_weight(qd, f"{p}.mixer.out.weight", quant_mode))
        else:
            layer_types.append("deltanet")
            local_windows.append(0)
            add_quant(f"L{i}.qkv", *pack_weight(qd, f"{p}.mixer.qkv.weight", quant_mode))
            add_f32(f"L{i}.conv_w", dequant_tensor(qd, f"{p}.mixer.conv.weight").squeeze(1))
            add_f32(f"L{i}.conv_b", dequant_tensor(qd, f"{p}.mixer.conv.bias"))
            add_f32(f"L{i}.alpha_w", dequant_tensor(qd, f"{p}.mixer.alpha_proj.weight"))
            add_f32(f"L{i}.alpha_b", dequant_tensor(qd, f"{p}.mixer.alpha_proj.bias"))
            add_f32(f"L{i}.beta_w", dequant_tensor(qd, f"{p}.mixer.beta_proj.weight"))
            add_f32(f"L{i}.beta_b", dequant_tensor(qd, f"{p}.mixer.beta_proj.bias"))
            add_quant(f"L{i}.gate", *pack_weight(qd, f"{p}.mixer.gate_proj.weight", quant_mode))
            add_f32(f"L{i}.out_norm_w", dequant_tensor(qd, f"{p}.mixer.out_norm.w"))
            add_quant(f"L{i}.out", *pack_weight(qd, f"{p}.mixer.out_proj.weight", quant_mode))

        # Sparse MoE + Shared SwiGLU
        add_f32(f"L{i}.f_norm", dequant_tensor(qd, f"{p}.ffn.norm.w"))
        add_quant(f"L{i}.sh_up", *pack_weight(qd, f"{p}.ffn.shared.up.weight", quant_mode))
        add_quant(f"L{i}.sh_dn", *pack_weight(qd, f"{p}.ffn.shared.down.weight", quant_mode))
        add_f32(f"L{i}.router_w", dequant_tensor(qd, f"{p}.ffn.router.weight"))
        add_f32(f"L{i}.exp_bias", dequant_tensor(qd, f"{p}.ffn.expert_bias"))
        add_quant(f"L{i}.w_up", *pack_weight(qd, f"{p}.ffn.w_up", quant_mode, transpose_last2=True))
        add_quant(f"L{i}.w_dn", *pack_weight(qd, f"{p}.ffn.w_down", quant_mode, transpose_last2=True))

    # Embed compact TOK1 binary tokenizer (<2 ms load in pure Rust!)
    tok_bytes = b""
    if tok_path.exists():
        td = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = td["model"]["vocab"]
        vsize = len(vocab)
        id_to_str = [""] * vsize
        for s, idx in vocab.items():
            if 0 <= idx < vsize:
                id_to_str[idx] = s
        tb = bytearray(b"TOK1")
        tb.extend(struct.pack("<I", vsize))
        for s in id_to_str:
            sb = s.encode("utf-8")
            tb.extend(struct.pack("<H", len(sb)))
            tb.extend(sb)
        merges_out = []
        for pair in td["model"]["merges"]:
            a, b_tok = pair if isinstance(pair, list) else pair.split(" ", 1)
            ab = a + b_tok
            if a in vocab and b_tok in vocab and ab in vocab:
                merges_out.append((vocab[a], vocab[b_tok], vocab[ab]))
        tb.extend(struct.pack("<I", len(merges_out)))
        for a, b_id, m_id in merges_out:
            tb.extend(struct.pack("<III", a, b_id, m_id))
        added = [at for at in td.get("added_tokens", []) if at.get("special", False)]
        tb.extend(struct.pack("<I", len(added)))
        for at in added:
            sb = at["content"].encode("utf-8")
            tb.extend(struct.pack("<IH", int(at["id"]), len(sb)))
            tb.extend(sb)
        tok_bytes = bytes(tb)
    pad = (64 - (len(blobs) % 64)) % 64
    if pad:
        blobs.extend(b"\x00" * pad)
    tok_off = len(blobs)
    blobs.extend(tok_bytes)

    # Write DWC1 v2 pure-binary header (zero JSON/serde dependency in Rust!)
    abi_b = str(ck.get("abi", "archipielago.lra.60m")).encode("utf-8")
    qmode_id = 0 if quant_mode == "int8" else 1
    pos_id = 0 if str(cfg.get("pos_mode", "nope")) == "rel_rope" else 1
    ltype_map = {"rglru": 0, "deltanet": 1, "localattn": 2}

    hdr = bytearray()
    hdr.extend(b"DWC1")
    hdr.extend(struct.pack("<IIQ", 2, qmode_id, int(ck.get("step", 0))))
    hdr.extend(struct.pack("<H", len(abi_b)))
    hdr.extend(abi_b)
    hdr.extend(struct.pack(
        "<13I",
        int(cfg["vocab_size"]), int(cfg["d_model"]), n_layers,
        int(cfg["attn_heads"]), int(cfg["delta_heads"]), int(cfg["delta_head_dim"]),
        int(cfg["num_experts"]), int(cfg["top_k"]), int(cfg["h_shared"]), int(cfg["h_expert"]),
        pos_id, rglru_m, rglru_r,
    ))
    hdr.extend(bytes(ltype_map[lt] for lt in layer_types))
    for w in local_windows:
        hdr.extend(struct.pack("<I", w))
    hdr.extend(struct.pack("<I", len(tensors_meta)))
    for name, m in tensors_meta.items():
        nb = name.encode("utf-8")
        hdr.extend(struct.pack("<H", len(nb)))
        hdr.extend(nb)
        hdr.extend(struct.pack("<QQ", int(m["offset"]), int(m["len"])))
    hdr.extend(struct.pack("<QQ", tok_off, len(tok_bytes)))

    data_pad = (64 - (len(hdr) % 64)) % 64
    if data_pad:
        hdr.extend(b"\x00" * data_pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(blobs)

    print(f"[PACKED DWC1 v2] {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MiB, {quant_mode}, layers={layer_types})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tok", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quant", choices=["q4_0", "int8"], default="q4_0")
    args = ap.parse_args()
    pack_cartridge(args.ckpt, args.tok, args.out, args.quant)


if __name__ == "__main__":
    main()
