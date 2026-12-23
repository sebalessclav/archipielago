#!/usr/bin/env python3
"""
Pack a HuggingFace GQA Transformer (Qwen2 / Qwen2.5 / Llama / Mistral)
into a standalone Archipielago DWC1 v2 cartridge (INT8 or Q4_0 + TOK1 BPE).

Usage:
  python tools/pack_hf.py --repo Qwen/Qwen2.5-Coder-0.5B-Instruct --out qwen25_coder_0.5b_int8.dwc
"""
import argparse
import json
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import struct
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def quantize_int8_rowwise(t: torch.Tensor) -> tuple[bytes, bytes]:
    arr = t.detach().to(torch.float32).cpu().numpy()
    amax = np.max(np.abs(arr), axis=1, keepdims=True)
    amax = np.maximum(amax, 1e-8).astype(np.float32)
    scales = (amax / 127.0).astype(np.float32)
    q = np.clip(np.rint(arr / scales), -127, 127).astype(np.int8)
    return q.tobytes(), scales.reshape(-1).tobytes()


def quantize_q4_0(t: torch.Tensor) -> tuple[bytes, bytes]:
    arr = t.detach().to(torch.float32).cpu().numpy()
    rows, cols = arr.shape
    assert cols % 32 == 0, f"Q4_0 requires cols % 32 == 0, got {cols}"
    nb = cols // 32
    blocks = arr.reshape(rows, nb, 32)
    amax = np.maximum(np.max(np.abs(blocks), axis=2, keepdims=True), 1e-8).astype(np.float32)
    scales = (amax / 7.0).astype(np.float32)
    q = np.clip(np.rint(blocks / scales) + 8, 0, 15).astype(np.uint8)
    packed = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    return packed.tobytes(), scales.reshape(-1).tobytes()


def build_tok1_bytes(tok_json_path: Path, vocab_size: int) -> bytes:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    model_vocab: dict[str, int] = tj["model"]["vocab"]
    id_to_tok = [""] * vocab_size
    tok_to_id: dict[str, int] = {}

    for tok, tid in model_vocab.items():
        if 0 <= tid < vocab_size:
            id_to_tok[tid] = tok
            tok_to_id[tok] = tid

    specials: list[tuple[int, str]] = []
    for at in tj.get("added_tokens", []):
        tid = int(at["id"])
        content = str(at["content"])
        if 0 <= tid < vocab_size:
            if not id_to_tok[tid]:
                id_to_tok[tid] = content
            tok_to_id[content] = tid
        specials.append((tid, content))

    raw_merges = tj["model"].get("merges", [])
    merges: list[tuple[int, int, int]] = []
    for m in raw_merges:
        if isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                continue
            a_s, b_s = parts
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            a_s, b_s = m[0], m[1]
        else:
            continue
        merged_s = a_s + b_s
        a_id = tok_to_id.get(a_s)
        b_id = tok_to_id.get(b_s)
        m_id = tok_to_id.get(merged_s)
        if a_id is not None and b_id is not None and m_id is not None:
            merges.append((a_id, b_id, m_id))

    out = bytearray()
    out.extend(b"TOK1")
    out.extend(struct.pack("<I", vocab_size))
    for s in id_to_tok:
        sb = s.encode("utf-8")
        out.extend(struct.pack("<H", len(sb)))
        out.extend(sb)
    out.extend(struct.pack("<I", len(merges)))
    for a_id, b_id, m_id in merges:
        out.extend(struct.pack("<III", a_id, b_id, m_id))
    out.extend(struct.pack("<I", len(specials)))
    for tid, s in specials:
        sb = s.encode("utf-8")
        out.extend(struct.pack("<IH", tid, len(sb)))
        out.extend(sb)
    return bytes(out)


class LazySafetensors:
    """Memory-mapped lazy tensor reader so 3B/7B/14B models pack in <500 MB RAM."""

    def __init__(self, model_dir: Path) -> None:
        self.handles = []
        self.key_to_handle: dict[str, object] = {}
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            shard_files = sorted(set(idx["weight_map"].values()))
            for sf in shard_files:
                h = safe_open(str(model_dir / sf), framework="pt", device="cpu")
                self.handles.append(h)
                for k in h.keys():
                    self.key_to_handle[k] = h
        else:
            sf = model_dir / "model.safetensors"
            if not sf.exists():
                raise FileNotFoundError(f"No model.safetensors found in {model_dir}")
            h = safe_open(str(sf), framework="pt", device="cpu")
            self.handles.append(h)
            for k in h.keys():
                self.key_to_handle[k] = h

    def __contains__(self, key: str) -> bool:
        return key in self.key_to_handle

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.key_to_handle[key].get_tensor(key)

    def get(self, key: str, default=None):
        return self[key] if key in self.key_to_handle else default


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack HF GQA Transformer into Archipielago DWC1 v2")
    ap.add_argument("--repo", required=True, help="HF repo id or local directory")
    ap.add_argument("--out", required=True, help="Output .dwc file path")
    ap.add_argument("--quant", choices=["int8", "q4"], default="int8", help="Linear weight quantization (default: int8)")
    ap.add_argument("--window", type=int, default=2048, help="KV cache window size (default: 2048)")
    args = ap.parse_args()
    quant_mode = 1 if args.quant == "q4" else 0

    t0 = time.time()
    repo_path = Path(args.repo)
    if repo_path.is_dir():
        model_dir = repo_path
    else:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        print(f"[pack_hf] Downloading {args.repo} ...")
        model_dir = Path(
            snapshot_download(
                repo_id=args.repo,
                allow_patterns=["config.json", "tokenizer.json", "*.safetensors", "*.safetensors.index.json"],
            )
        )

    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    attn_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads", attn_heads))
    head_dim = int(cfg.get("head_dim", d_model // attn_heads))
    h_shared = int(cfg["intermediate_size"])
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    pos_mode = 2 if rope_theta >= 500000.0 else 0
    window = int(args.window)

    print(
        f"[pack_hf] Arch: {cfg.get('model_type', 'gqa')} | L={n_layers} d={d_model} "
        f"H={attn_heads} KV={kv_heads} hd={head_dim} FFN={h_shared} V={vocab_size} "
        f"rope_theta={rope_theta:.0f} (pos_mode={pos_mode})"
    )

    weights = LazySafetensors(model_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob_tmp = out_path.with_suffix(".blobs.tmp")
    meta: list[tuple[str, int, int]] = []
    blob_pos = 0
    bf = open(blob_tmp, "wb")

    def add_blob(name: str, data: bytes) -> None:
        nonlocal blob_pos
        pad = (64 - (blob_pos % 64)) % 64
        if pad:
            bf.write(b"\x00" * pad)
            blob_pos += pad
        off = blob_pos
        bf.write(data)
        blob_pos += len(data)
        meta.append((name, off, len(data)))

    def add_f32(name: str, t: torch.Tensor) -> None:
        add_blob(name, t.detach().to(torch.float32).cpu().numpy().tobytes())

    def add_quant(name: str, t: torch.Tensor) -> None:
        qb, sb = quantize_q4_0(t) if quant_mode == 1 else quantize_int8_rowwise(t)
        add_blob(f"{name}.q", qb)
        add_blob(f"{name}.s", sb)

    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    no_rope_layers = cfg.get("no_rope_layers")
    emb_mult = float(cfg.get("embedding_multiplier", 1.0))
    res_mult = float(cfg.get("residual_multiplier", 1.0))
    attn_mult = float(cfg.get("attention_multiplier", 0.0))
    logits_scale = float(cfg.get("logits_scaling", 1.0))
    if any(x != 1.0 for x in (emb_mult, res_mult, logits_scale)) or attn_mult != 0.0:
        print(
            f"[pack_hf] Note: custom arch scales detected "
            f"(emb={emb_mult}, res={res_mult}, attn={attn_mult}, logits={logits_scale})"
        )
    if no_rope_layers:
        print(f"[pack_hf] Note: no_rope_layers detected ({sum(1 for x in no_rope_layers if x == 0)}/{len(no_rope_layers)} NoPE layers)")

    # Store optional architecture metadata tensors (100% backwards-compatible with DWC1 v2)
    add_blob("rope.theta", struct.pack("<f", rope_theta))
    add_blob("rms.eps", struct.pack("<f", rms_eps))
    add_blob("arch.scales", struct.pack("<4f", emb_mult, res_mult, attn_mult, logits_scale))
    if no_rope_layers and len(no_rope_layers) == n_layers:
        mask_f32 = np.array([float(x) for x in no_rope_layers], dtype=np.float32)
        add_blob("no_rope.mask", mask_f32.tobytes())

    emb_w = weights["model.embed_tokens.weight"]
    # Embeddings always stay INT8 row-wise (1 row lookup per token, preserves quality)
    emb_qb, emb_sb = quantize_int8_rowwise(emb_w)
    add_blob("emb.q", emb_qb)
    add_blob("emb.s", emb_sb)
    add_f32("norm.w", weights["model.norm.weight"])
    head_w = weights.get("lm_head.weight", emb_w)
    add_quant("head", head_w)

    q_dim = attn_heads * head_dim
    kv_dim = kv_heads * head_dim

    for i in range(n_layers):
        p = f"model.layers.{i}"
        add_f32(f"L{i}.m_norm", weights[f"{p}.input_layernorm.weight"])
        if f"{p}.self_attn.qkv_proj.weight" in weights:
            qkv = weights[f"{p}.self_attn.qkv_proj.weight"]
            qw, kw, vw = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=0)
            add_quant(f"L{i}.q", qw)
            add_quant(f"L{i}.k", kw)
            add_quant(f"L{i}.v", vw)
            if f"{p}.self_attn.qkv_proj.bias" in weights:
                qkv_b = weights[f"{p}.self_attn.qkv_proj.bias"]
                qb, kb, vb = torch.split(qkv_b, [q_dim, kv_dim, kv_dim], dim=0)
                add_f32(f"L{i}.q.b", qb)
                add_f32(f"L{i}.k.b", kb)
                add_f32(f"L{i}.v.b", vb)
        else:
            add_quant(f"L{i}.q", weights[f"{p}.self_attn.q_proj.weight"])
            if f"{p}.self_attn.q_proj.bias" in weights:
                add_f32(f"L{i}.q.b", weights[f"{p}.self_attn.q_proj.bias"])
            add_quant(f"L{i}.k", weights[f"{p}.self_attn.k_proj.weight"])
            if f"{p}.self_attn.k_proj.bias" in weights:
                add_f32(f"L{i}.k.b", weights[f"{p}.self_attn.k_proj.bias"])
            add_quant(f"L{i}.v", weights[f"{p}.self_attn.v_proj.weight"])
            if f"{p}.self_attn.v_proj.bias" in weights:
                add_f32(f"L{i}.v.b", weights[f"{p}.self_attn.v_proj.bias"])
        add_quant(f"L{i}.out", weights[f"{p}.self_attn.o_proj.weight"])
        add_f32(f"L{i}.f_norm", weights[f"{p}.post_attention_layernorm.weight"])

        if f"{p}.mlp.gate_up_proj.weight" in weights:
            add_quant(f"L{i}.sh_up", weights[f"{p}.mlp.gate_up_proj.weight"])
        else:
            gate_w = weights[f"{p}.mlp.gate_proj.weight"]
            up_w = weights[f"{p}.mlp.up_proj.weight"]
            sh_up = torch.cat([gate_w, up_w], dim=0)
            add_quant(f"L{i}.sh_up", sh_up)
        add_quant(f"L{i}.sh_dn", weights[f"{p}.mlp.down_proj.weight"])

    tok_bytes = build_tok1_bytes(model_dir / "tokenizer.json", vocab_size)
    pad = (64 - (blob_pos % 64)) % 64
    if pad:
        bf.write(b"\x00" * pad)
        blob_pos += pad
    tok_off = blob_pos
    bf.write(tok_bytes)
    blob_pos += len(tok_bytes)
    tok_len = len(tok_bytes)
    bf.close()

    abi_str = f"ARCHIPIELAGO-GQA-{cfg.get('model_type', 'transformer').upper()}"
    abi_b = abi_str.encode("utf-8")

    hdr = bytearray()
    hdr.extend(b"DWC1")
    hdr.extend(struct.pack("<IIQ", 2, quant_mode, 0))  # version=2, quant_mode=0 (INT8) or 1 (Q4_0), step=0
    hdr.extend(struct.pack("<H", len(abi_b)))
    hdr.extend(abi_b)
    hdr.extend(
        struct.pack(
            "<13I",
            vocab_size,
            d_model,
            n_layers,
            attn_heads,
            kv_heads,
            head_dim,
            0,         # num_experts = 0 (dense SwiGLU)
            0,         # top_k = 0
            h_shared,
            0,         # h_expert = 0
            pos_mode,
            0,         # rglru_m
            0,         # rglru_r
        )
    )
    hdr.extend(bytes([3] * n_layers))  # layer_type = 3 (GQA Transformer)
    for _ in range(n_layers):
        hdr.extend(struct.pack("<I", window))

    hdr.extend(struct.pack("<I", len(meta)))
    for name, off, length in meta:
        nb = name.encode("utf-8")
        hdr.extend(struct.pack("<H", len(nb)))
        hdr.extend(nb)
        hdr.extend(struct.pack("<QQ", off, length))
    hdr.extend(struct.pack("<QQ", tok_off, tok_len))

    hdr_pad = (64 - (len(hdr) % 64)) % 64
    if hdr_pad:
        hdr.extend(b"\x00" * hdr_pad)

    with open(out_path, "wb") as f:
        f.write(hdr)
        with open(blob_tmp, "rb") as rf:
            while True:
                chunk = rf.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    blob_tmp.unlink(missing_ok=True)

    size_mib = (len(hdr) + blob_pos) / (1024 * 1024)
    print(f"[pack_hf] Wrote {out_path} ({size_mib:.2f} MiB, {len(meta)} tensors, TOK1={tok_len/1024:.1f} KiB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
