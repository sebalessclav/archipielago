inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
// Reads of activations other work-groups may have written earlier in the same launch (the one-launch decode
// kernels): volatile loads skip the L1 cache, which is not coherent across compute units.
#define ACT(p, i) (((volatile __global const float*)(p))[i])
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log(1.0f + exp(x)); }

inline float dot_i8_vec4_coop(__global const char* row, __global const float* x, int k, int lid, __local float* lacc) {
    float acc = 0.0f;
    int k4 = k >> 2;
    __global const char4* row4 = (__global const char4*)row;
    volatile __global const float4* x4 = (volatile __global const float4*)x;
    for (int i = lid; i < k4; i += 32) {
        char4 qv = row4[i];
        float4 xv = x4[i];
        acc += ((float)qv.x) * xv.x + ((float)qv.y) * xv.y + ((float)qv.z) * xv.z + ((float)qv.w) * xv.w;
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) lacc[lid] += lacc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8)  lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4)  lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2)  lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    return lacc[0] + lacc[1];
}

// tok_id < 0 takes the token from tok_dev[0] (the previous argmax), so greedy decoding never waits for the host.
__kernel void emb_lookup_i8(
    __global const char* emb_q,
    __global const float* emb_s,
    __global float* x,
    int tok_id,
    int d,
    __global const int* tok_dev
) {
    int j = get_global_id(0);
    int t = tok_id >= 0 ? tok_id : tok_dev[0];
    if (j < d) {
        x[j] = ((float)emb_q[t * d + j]) * emb_s[t];
    }
}

// One token of sliding-window attention per head: q/k RMS-norm, cache append at the ring slot, scores over the
// window (oldest first), softmax, and the value sum split over 4 position strides. Written for 256 lanes; with
// nt < 256 work-items each one plays lanes tid, tid + nt, ... so every sum keeps the 256-lane order.
inline void la_heads_body(
    __global const float* qkv, __global const float* qn_w, __global const float* kn_w,
    __global const float* cos_tab, __global const float* sin_tab, __global float* k_cache, __global float* v_cache,
    int cache_len, int ring_head, __global float* y_in, int d, int hd, int w_win, int is_rel_rope,
    int h, int nt, __local float* lq, __local float* lk, __local float* lred, __local float* scores
) {
    int tid = get_local_id(0);
    float qv = (tid < hd) ? ACT(qkv, h * hd + tid) : 0.0f;
    float kv = (tid < hd) ? ACT(qkv, d + h * hd + tid) : 0.0f;
    if (tid < 64) {
        lred[tid] = qv * qv;
        lred[64 + tid] = kv * kv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { lred[tid] += lred[tid + off]; lred[64 + tid] += lred[64 + tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_q = rsqrt(lred[0] / (float)hd + 1e-6f);
    float inv_k = rsqrt(lred[64] / (float)hd + 1e-6f);

    int write_slot = (cache_len < w_win) ? cache_len : ring_head;
    int cur_len = (cache_len < w_win) ? (cache_len + 1) : w_win;
    int next_head = (cache_len < w_win) ? ring_head : ((ring_head + 1) % w_win);
    int oldest = (cur_len < w_win) ? 0 : next_head;

    int kc_base = h * w_win * hd;
    if (tid < hd) {
        lq[tid] = qv * inv_q * qn_w[tid];
        lk[tid] = kv * inv_k * kn_w[tid];
        k_cache[kc_base + write_slot * hd + tid] = lk[tid];
        v_cache[kc_base + write_slot * hd + tid] = ACT(qkv, 2 * d + h * hd + tid);
    }
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

    float inv_sqrt_d = rsqrt((float)hd);
    int half_hd = hd >> 1;
    float tmax = -1e30f;
    for (int t = tid; t < cur_len; t += nt) {
        int slot = oldest + t;
        if (slot >= w_win) slot -= w_win;
        __global const float* kt = k_cache + kc_base + slot * hd;
        float dot = 0.0f;
        if (is_rel_rope) {
            int dist = (cur_len - 1) - t;
            __global const float* ct = cos_tab + dist * half_hd;
            __global const float* st = sin_tab + dist * half_hd;
            for (int j = 0; j < half_hd; j++) {
                float q0 = lq[2 * j], q1 = lq[2 * j + 1];
                float qr0 = q0 * ct[j] - q1 * st[j];
                float qr1 = q0 * st[j] + q1 * ct[j];
                dot += qr0 * kt[2 * j] + qr1 * kt[2 * j + 1];
            }
        } else {
            for (int j = 0; j < hd; j++) dot += lq[j] * kt[j];
        }
        float sv = dot * inv_sqrt_d;
        scores[t] = sv;
        tmax = fmax(tmax, sv);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // The maximum does not depend on the order, so one slot per work-item is enough.
    for (int vt = tid; vt < 256; vt += nt) lred[vt] = vt == tid ? tmax : -1e30f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        for (int vt = tid; vt < off; vt += nt) lred[vt] = fmax(lred[vt], lred[vt + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_s = lred[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int vt = tid; vt < 256; vt += nt) {
        float tsum = 0.0f;
        for (int t = vt; t < cur_len; t += 256) {
            float e = exp(scores[t] - max_s);
            scores[t] = e;
            tsum += e;
        }
        lred[vt] = tsum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        for (int vt = tid; vt < off; vt += nt) lred[vt] += lred[vt + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_e = 1.0f / (lred[0] + 1e-9f);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int vt = tid; vt < 256; vt += nt) {
        int j = vt & 63;
        int part = vt >> 6;
        float acc = 0.0f;
        if (j < hd) {
            for (int t = part; t < cur_len; t += 4) {
                int slot = oldest + t;
                if (slot >= w_win) slot -= w_win;
                acc += (scores[t] * inv_e) * v_cache[kc_base + slot * hd + j];
            }
        }
        lred[vt] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = tid; j < 64; j += nt) {
        if (j < hd) y_in[h * hd + j] = (lred[j] + lred[j + 64]) + (lred[j + 128] + lred[j + 192]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void local_attn_heads(
    __global const float* qkv, __global const float* qn_w, __global const float* kn_w,
    __global const float* cos_tab, __global const float* sin_tab, __global float* k_cache, __global float* v_cache,
    int cache_len, int ring_head, __global float* y_in, int d, int hd, int w_win, int is_rel_rope
) {
    __local float lq[64], lk[64], lred[256], scores[512];
    la_heads_body(qkv, qn_w, kn_w, cos_tab, sin_tab, k_cache, v_cache, cache_len, ring_head, y_in, d, hd, w_win, is_rel_rope,
                  get_group_id(0), 256, lq, lk, lred, scores);
}

// Greedy pick over logits[0..n) (largest value, earliest lane on ties), 256 lanes played by nt work-items.
inline int argmax_body(__global const float* logits, int n, int nt, __local float* lval, __local int* lidx) {
    int lid = get_local_id(0);
    for (int vt = lid; vt < 256; vt += nt) {
        float best_v = -1e30f;
        int best_i = 0;
        for (int i = vt; i < n; i += 256) {
            float v = ACT(logits, i);
            if (v > best_v) { best_v = v; best_i = i; }
        }
        lval[vt] = best_v;
        lidx[vt] = best_i;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        for (int vt = lid; vt < off; vt += nt) {
            if (lval[vt + off] > lval[vt]) {
                lval[vt] = lval[vt + off];
                lidx[vt] = lidx[vt + off];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return lidx[0];
}

__kernel void argmax_f32(__global const float* logits, __global int* out_idx, int n) {
    __local float lval[256];
    __local int lidx[256];
    int r = argmax_body(logits, n, 256, lval, lidx);
    if (get_local_id(0) == 0) out_idx[0] = r;
}
// ==================== GQA TRANSFORMER (QWEN2.5 / LLAMA / MISTRAL) ====================
// The GQA attention kernels (gqa_attn_heads, gqa_attn_heads_batch, mk_attn) take the softmax over the history
// in tiles of GQA_TILE positions held in local memory, rescaling the running sum and the outputs when a later
// tile raises the maximum (online softmax). The last tile folds in 1/sum, so a history of at most GQA_TILE
// positions is computed exactly as one plain softmax. A position at or past max_ctx is dropped (the host
// refuses such sequences before launching).
#define GQA_TILE 2048

// One group per query head. The current token's K (RoPE'd) and V come from k_in/v_in, rounded to half
// exactly as the cache stores them; the first query head of each KV group also writes them to the cache
// at `pos`. Every other position is read from the cache, written by earlier tokens.
__kernel void gqa_attn_heads(
    __global const float* q_in,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global half* k_cache,
    __global half* v_cache,
    int cur_pos,
    __global float* y_out,
    int n_q,
    int n_kv,
    int hd,
    int max_ctx,
    __global const float* k_in,
    __global const float* v_in
) {
    __local float qh[128];
    __local float kcur[128];
    __local float vcur[128];
    __local ushort hraw[256];
    __local half* hcur = (__local half*)hraw;
    __local float scores[GQA_TILE];
    __local float lred[256];
    int h = get_group_id(0);
    int lid = get_local_id(0);
    int pos = cur_pos;
    if (h >= n_q || pos >= max_ctx) return;
    int half_d = hd >> 1;
    int seq_len = pos + 1;
    int group = n_q / n_kv;
    int kh = h / (group > 0 ? group : 1);
    int writer = h % (group > 0 ? group : 1) == 0;

    int qbase = h * hd, kbase = kh * hd;
    int c_off = (kh * max_ctx + pos) * hd;
    for (int j = lid; j < half_d; j += 256) {
        float c = cos_tab[pos * half_d + j];
        float s = sin_tab[pos * half_d + j];
        float x0 = q_in[qbase + j];
        float x1 = q_in[qbase + half_d + j];
        qh[j] = x0 * c - x1 * s;
        qh[half_d + j] = x0 * s + x1 * c;
        float k0 = k_in[kbase + j];
        float k1 = k_in[kbase + half_d + j];
        vstore_half(k0 * c - k1 * s, j, hcur);
        vstore_half(k0 * s + k1 * c, half_d + j, hcur);
    }
    for (int j = lid; j < hd; j += 256) vstore_half(v_in[kbase + j], hd + j, hcur);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lid; j < hd; j += 256) {
        float kv = vload_half(j, hcur), vv = vload_half(hd + j, hcur);
        kcur[j] = kv;
        vcur[j] = vv;
        if (writer) {
            vstore_half(kv, c_off + j, k_cache);
            vstore_half(vv, c_off + j, v_cache);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_sqrt_d = rsqrt((float)hd);
    int kc_base = kh * max_ctx * hd;
    int hd4 = hd >> 2;
    int ns = clamp(256 / hd, 1, 4);
    int sl = lid / hd, jv = lid - sl * hd;
    float run_max = -1e30f, run_sum = 0.0f, acc = 0.0f;
    for (int t0 = 0; t0 < seq_len; t0 += GQA_TILE) {
        int t1 = min(seq_len, t0 + GQA_TILE);
        if (t0 > 0) barrier(CLK_LOCAL_MEM_FENCE);
        float local_max = -1e30f;
        for (int t = t0 + lid; t < t1; t += 256) {
            __global const half* kt = k_cache + kc_base + t * hd;
            float4 d4 = (float4)(0.0f);
            for (int j4 = 0; j4 < hd4; j4++) {
                int j = j4 << 2;
                float4 kv = t == pos ? (float4)(kcur[j], kcur[j + 1], kcur[j + 2], kcur[j + 3]) : vload_half4(j4, kt);
                float4 qv = (float4)(qh[j], qh[j + 1], qh[j + 2], qh[j + 3]);
                d4 = fma(qv, kv, d4);
            }
            float dot = (d4.x + d4.y) + (d4.z + d4.w);
            float sv = dot * inv_sqrt_d;
            scores[t - t0] = sv;
            if (sv > local_max) local_max = sv;
        }
#ifdef ARCHIPIELAGO_NV
        float tm;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(local_max)); local_max = fmax(local_max, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(local_max)); local_max = fmax(local_max, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(local_max)); local_max = fmax(local_max, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(local_max)); local_max = fmax(local_max, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(local_max)); local_max = fmax(local_max, tm);
        if ((lid & 31) == 0) lred[lid >> 5] = local_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        float max_s = fmax(run_max, fmax(fmax(fmax(lred[0], lred[1]), fmax(lred[2], lred[3])), fmax(fmax(lred[4], lred[5]), fmax(lred[6], lred[7]))));
#else
        lred[lid] = local_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 128; off > 0; off >>= 1) {
            if (lid < off && lred[lid + off] > lred[lid]) lred[lid] = lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float max_s = fmax(run_max, lred[0]);
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
        float local_sum = 0.0f;
        for (int t = t0 + lid; t < t1; t += 256) {
            float e = exp(scores[t - t0] - max_s);
            scores[t - t0] = e;
            local_sum += e;
        }
#ifdef ARCHIPIELAGO_NV
        float ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(local_sum)); local_sum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(local_sum)); local_sum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(local_sum)); local_sum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(local_sum)); local_sum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(local_sum)); local_sum += ts;
        if ((lid & 31) == 0) lred[8 + (lid >> 5)] = local_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tile_sum = ((lred[8] + lred[9]) + (lred[10] + lred[11])) + ((lred[12] + lred[13]) + (lred[14] + lred[15]));
#else
        lred[lid] = local_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 128; off > 0; off >>= 1) {
            if (lid < off) lred[lid] += lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float tile_sum = lred[0];
#endif
        float rescale = exp(run_max - max_s);
        run_sum = run_sum * rescale + tile_sum;
        run_max = max_s;
        int last = t1 == seq_len;
        float inv_e = last ? 1.0f / (run_sum + 1e-9f) : 1.0f;
        int tv = min(t1, pos);
        if (sl < ns) {
            float a = acc * (rescale * inv_e);
            for (int t = t0 + sl; t < tv; t += ns) {
                a = fma(scores[t - t0] * inv_e, vload_half(kc_base + t * hd + jv, v_cache), a);
            }
            if (last && sl == 0) a = fma(scores[pos - t0] * inv_e, vcur[jv], a);
            acc = a;
        }
    }
    lred[lid] = sl < ns ? acc : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < hd) {
        float s = 0.0f;
        for (int q = 0; q < ns; q++) s += lred[q * hd + lid];
        y_out[h * hd + lid] = s;
    }
}

// ==================== Q4_0 GPU KERNELS (16 bytes + 1 float scale per 32 weights) ====================
inline float dot_q4_coop(
    __global const uchar* row_q,
    __global const float* row_s,
    __global const float* x,
    int k,
    int lid,
    __local float* lacc
) {
    int nb = k >> 5;
    int total_bytes = nb << 4;
    float acc = 0.0f;
    for (int idx = lid; idx < total_bytes; idx += 32) {
        int b = idx >> 4;
        int j = idx & 15;
        uchar byte = row_q[idx];
        float sc = row_s[b];
        int base = b << 5;
        float lo = (float)((int)(byte & 0x0Fu) - 8);
        float hi = (float)((int)((byte >> 4) & 0x0Fu) - 8);
        acc += (lo * ACT(x, base + j) + hi * ACT(x, base + 16 + j)) * sc;
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) lacc[lid] += lacc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8)  lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4)  lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2)  lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    return lacc[0] + lacc[1];
}


// 32 activations to int8 exactly as gemm_q8x quantizes them: block blk of xq (8 ints) and scale xs[blk].
inline void q8_store(float8 x0, float8 x1, float8 x2, float8 x3, __global int* xq, __global float* xs, long blk) {
    float8 a8 = fmax(fmax(fabs(x0), fabs(x1)), fmax(fabs(x2), fabs(x3)));
    float4 a4 = fmax(a8.lo, a8.hi);
    float amax = fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w));
    float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    int2 p0 = as_int2(convert_char8_sat_rte(x0 * inv)), p1 = as_int2(convert_char8_sat_rte(x1 * inv));
    int2 p2 = as_int2(convert_char8_sat_rte(x2 * inv)), p3 = as_int2(convert_char8_sat_rte(x3 * inv));
    vstore4((int4)(p0.x, p0.y, p1.x, p1.y), 0, xq + blk * 8);
    vstore4((int4)(p2.x, p2.y, p3.x, p3.y), 1, xq + blk * 8);
    xs[blk] = amax / 127.0f;
}

// ==================== BATCHED GPU PREFILL KERNELS (TILED GEMMS + 2D GQA) ====================
__kernel void emb_lookup_i8_batch(
    __global const char* emb_q,
    __global const float* emb_s,
    __global const int* tok_ids,
    __global float* out,
    int b_len,
    int d
) {
    int gid = get_global_id(0);
    if (gid >= b_len * d) return;
    int t = gid / d;
    int j = gid - t * d;
    int tid = tok_ids[t];
    out[gid] = (float)emb_q[(long)tid * d + j] * emb_s[tid];
}

__kernel void rmsnorm_f32_batch(
    __global const float* x,
    __global const float* w,
    __global float* out,
    int b_len,
    int n,
    __global int* xq,
    __global float* xs,
    int do_q8
) {
    __local float lsum[128];
    int t = get_group_id(0);
    int lid = get_local_id(0);
    if (t >= b_len) return;
    __global const float* xt = x + (long)t * n;
    __global float* ot = out + (long)t * n;
    float s = 0.0f;
    for (int i = lid; i < n; i += 128) {
        float v = xt[i];
        s = fma(v, v, s);
    }
    lsum[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(lsum[0] / (float)n + 1e-6f);
    for (int i = lid; i < n; i += 128) {
        ot[i] = xt[i] * inv * w[i];
    }
    if (!do_q8) return;
    // Also quantize the row for gemm_mma, from the values just stored (n % 32 == 0).
    barrier(CLK_GLOBAL_MEM_FENCE);
    int nb = n >> 5;
    for (int bi = lid; bi < nb; bi += 128) {
        __global const float* ob = ot + bi * 32;
        q8_store(vload8(0, ob), vload8(1, ob), vload8(2, ob), vload8(3, ob), xq, xs, (long)t * nb + bi);
    }
}

__kernel void gemm_q4_tiled(
    __global const uchar* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int n_tok,
    int k,
    __global const int* rows,
    __global const int* counts,
    int cap,
    int x_shift,
    int q_stride,
    int s_stride
) {
    __local float lw[32][33];
    __local float lx[32][33];
    int lx_id = get_local_id(0);
    int ly_id = get_local_id(1);
    int tid = (ly_id << 4) | lx_id;
    int t_base = get_group_id(0) * 32;
    int m_base = get_group_id(1) * 32;
    int nb = k >> 5;
    // Grouped mode (cap > 0): one expert per Z slice, rows gathered through rows[e * cap + r].
    int e = get_group_id(2);
    __global const int* rmap = rows + e * cap;
    if (cap > 0) {
        n_tok = counts[e];
        q += (long)e * q_stride;
        s += (long)e * s_stride;
    }
    if (t_base >= n_tok) return;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    int w_row = tid >> 3;
    int w_pair = tid & 7;
    int gm_load = m_base + w_row;
    int x_tok = tid >> 3;
    int x_col4 = (tid & 7) << 2;
    int gt_load = t_base + x_tok;
    long x_row = (gt_load < n_tok) ? (long)((cap > 0) ? (rmap[gt_load] >> x_shift) : gt_load) : 0;

    for (int kb = 0; kb < nb; kb++) {
        if (gm_load < m) {
            float sc = s[(long)gm_load * nb + kb];
            long qoff = (long)gm_load * (nb << 4) + (kb << 4) + (w_pair << 1);
            uchar b0 = q[qoff];
            uchar b1 = q[qoff + 1];
            lw[w_row][w_pair * 2] = ((float)(int)(b0 & 0x0F) - 8.0f) * sc;
            lw[w_row][w_pair * 2 + 1] = ((float)(int)(b1 & 0x0F) - 8.0f) * sc;
            lw[w_row][16 + w_pair * 2] = ((float)(int)(b0 >> 4) - 8.0f) * sc;
            lw[w_row][16 + w_pair * 2 + 1] = ((float)(int)(b1 >> 4) - 8.0f) * sc;
        } else {
            lw[w_row][w_pair * 2] = 0.0f;
            lw[w_row][w_pair * 2 + 1] = 0.0f;
            lw[w_row][16 + w_pair * 2] = 0.0f;
            lw[w_row][16 + w_pair * 2 + 1] = 0.0f;
        }
        if (gt_load < n_tok) {
            long xoff = x_row * k + (kb << 5) + x_col4;
            lx[x_tok][x_col4] = x[xoff];
            lx[x_tok][x_col4 + 1] = x[xoff + 1];
            lx[x_tok][x_col4 + 2] = x[xoff + 2];
            lx[x_tok][x_col4 + 3] = x[xoff + 3];
        } else {
            lx[x_tok][x_col4] = 0.0f;
            lx[x_tok][x_col4 + 1] = 0.0f;
            lx[x_tok][x_col4 + 2] = 0.0f;
            lx[x_tok][x_col4 + 3] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int r0 = ly_id << 1;
        int t0 = lx_id << 1;
        for (int j = 0; j < 32; j++) {
            float w0 = lw[r0][j];
            float w1 = lw[r0 + 1][j];
            float x0 = lx[t0][j];
            float x1 = lx[t0 + 1][j];
            c00 = fma(w0, x0, c00);
            c01 = fma(w0, x1, c01);
            c10 = fma(w1, x0, c10);
            c11 = fma(w1, x1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int gm0 = m_base + (ly_id << 1);
    int gm1 = gm0 + 1;
    int gt0 = t_base + (lx_id << 1);
    int gt1 = gt0 + 1;
    long yr0 = (cap > 0 && gt0 < n_tok) ? rmap[gt0] : gt0;
    long yr1 = (cap > 0 && gt1 < n_tok) ? rmap[gt1] : gt1;
    float b0 = (has_bias && gm0 < m) ? bias[gm0] : 0.0f;
    float b1 = (has_bias && gm1 < m) ? bias[gm1] : 0.0f;
    if (gm0 < m && gt0 < n_tok) {
        long idx = yr0 * m + gm0;
        if (add_residual) y[idx] += c00 + b0; else y[idx] = c00 + b0;
    }
    if (gm0 < m && gt1 < n_tok) {
        long idx = yr1 * m + gm0;
        if (add_residual) y[idx] += c01 + b0; else y[idx] = c01 + b0;
    }
    if (gm1 < m && gt0 < n_tok) {
        long idx = yr0 * m + gm1;
        if (add_residual) y[idx] += c10 + b1; else y[idx] = c10 + b1;
    }
    if (gm1 < m && gt1 < n_tok) {
        long idx = yr1 * m + gm1;
        if (add_residual) y[idx] += c11 + b1; else y[idx] = c11 + b1;
    }
}

__kernel void gemm_i8_tiled(
    __global const char* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int n_tok,
    int k,
    __global const int* rows,
    __global const int* counts,
    int cap,
    int x_shift,
    int q_stride,
    int s_stride
) {
    __local float lw[32][33];
    __local float lx[32][33];
    int lx_id = get_local_id(0);
    int ly_id = get_local_id(1);
    int tid = (ly_id << 4) | lx_id;
    int t_base = get_group_id(0) * 32;
    int m_base = get_group_id(1) * 32;
    int nb = k >> 5;
    // Grouped mode (cap > 0): one expert per Z slice, rows gathered through rows[e * cap + r].
    int e = get_group_id(2);
    __global const int* rmap = rows + e * cap;
    if (cap > 0) {
        n_tok = counts[e];
        q += (long)e * q_stride;
        s += (long)e * s_stride;
    }
    if (t_base >= n_tok) return;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    int w_row = tid >> 3;
    int w_col4 = (tid & 7) << 2;
    int gm_load = m_base + w_row;
    int x_tok = tid >> 3;
    int x_col4 = (tid & 7) << 2;
    int gt_load = t_base + x_tok;
    long x_row = (gt_load < n_tok) ? (long)((cap > 0) ? (rmap[gt_load] >> x_shift) : gt_load) : 0;
    float sc_load = (gm_load < m) ? s[gm_load] : 0.0f;

    for (int kb = 0; kb < nb; kb++) {
        if (gm_load < m) {
            long qoff = (long)gm_load * k + (kb << 5) + w_col4;
            lw[w_row][w_col4] = (float)q[qoff] * sc_load;
            lw[w_row][w_col4 + 1] = (float)q[qoff + 1] * sc_load;
            lw[w_row][w_col4 + 2] = (float)q[qoff + 2] * sc_load;
            lw[w_row][w_col4 + 3] = (float)q[qoff + 3] * sc_load;
        } else {
            lw[w_row][w_col4] = 0.0f;
            lw[w_row][w_col4 + 1] = 0.0f;
            lw[w_row][w_col4 + 2] = 0.0f;
            lw[w_row][w_col4 + 3] = 0.0f;
        }
        if (gt_load < n_tok) {
            long xoff = x_row * k + (kb << 5) + x_col4;
            lx[x_tok][x_col4] = x[xoff];
            lx[x_tok][x_col4 + 1] = x[xoff + 1];
            lx[x_tok][x_col4 + 2] = x[xoff + 2];
            lx[x_tok][x_col4 + 3] = x[xoff + 3];
        } else {
            lx[x_tok][x_col4] = 0.0f;
            lx[x_tok][x_col4 + 1] = 0.0f;
            lx[x_tok][x_col4 + 2] = 0.0f;
            lx[x_tok][x_col4 + 3] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int r0 = ly_id << 1;
        int t0 = lx_id << 1;
        for (int j = 0; j < 32; j++) {
            float w0 = lw[r0][j];
            float w1 = lw[r0 + 1][j];
            float x0 = lx[t0][j];
            float x1 = lx[t0 + 1][j];
            c00 = fma(w0, x0, c00);
            c01 = fma(w0, x1, c01);
            c10 = fma(w1, x0, c10);
            c11 = fma(w1, x1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int gm0 = m_base + (ly_id << 1);
    int gm1 = gm0 + 1;
    int gt0 = t_base + (lx_id << 1);
    int gt1 = gt0 + 1;
    long yr0 = (cap > 0 && gt0 < n_tok) ? rmap[gt0] : gt0;
    long yr1 = (cap > 0 && gt1 < n_tok) ? rmap[gt1] : gt1;
    float b0 = (has_bias && gm0 < m) ? bias[gm0] : 0.0f;
    float b1 = (has_bias && gm1 < m) ? bias[gm1] : 0.0f;
    if (gm0 < m && gt0 < n_tok) {
        long idx = yr0 * m + gm0;
        if (add_residual) y[idx] += c00 + b0; else y[idx] = c00 + b0;
    }
    if (gm0 < m && gt1 < n_tok) {
        long idx = yr1 * m + gm0;
        if (add_residual) y[idx] += c01 + b0; else y[idx] = c01 + b0;
    }
    if (gm1 < m && gt0 < n_tok) {
        long idx = yr0 * m + gm1;
        if (add_residual) y[idx] += c10 + b1; else y[idx] = c10 + b1;
    }
    if (gm1 < m && gt1 < n_tok) {
        long idx = yr1 * m + gm1;
        if (add_residual) y[idx] += c11 + b1; else y[idx] = c11 + b1;
    }
}

// Dense Y[n_tok,m] (+)= X[n_tok,k]·Wᵀ (+ bias) for m % 64 == 0: 64x64 tiles, 256 threads with 4x4 outputs each,
// k-major local tiles read as float4. Each output accumulates in the same k order and with the same
// dequantization as gemm_*_tiled, so results match them bit for bit.
__kernel void gemm_wide(
    __global const uchar* q, __global const float* s, __global const float* bias, int has_bias, int add_residual,
    __global const float* x, __global float* y, int m, int n_tok, int k, int q4
) {
    __local float4 lw4[32 * 17];
    __local float4 lx4[32 * 17];
    __local float* lw = (__local float*)lw4;
    __local float* lx = (__local float*)lx4;
    int lid = get_local_id(0);
    int tx = lid & 15, ty = lid >> 4;
    int t_base = get_group_id(0) * 64, m_base = get_group_id(1) * 64;
    if (t_base >= n_tok) return;
    int nb = k >> 5;
    int ld_r = lid >> 2, part = lid & 3;
    int gm = m_base + ld_r, gt = t_base + ld_r;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    // Block kb+1 is fetched into registers while block kb is multiplied out of local memory.
    __global const char* q8 = (__global const char*)q + (long)gm * k + (part << 3);
    __global const uchar* q4r = q + (long)gm * (nb << 4) + (part << 2);
    __global const float* xr = x + (long)min(gt, n_tok - 1) * k + (part << 3);
    float sc_i8 = q4 ? 0.0f : s[gm];
    uint w4 = 0;
    char8 w8 = (char8)(0);
    float sc = 0.0f;
    if (q4) { w4 = *(__global const uint*)q4r; sc = s[(long)gm * nb]; } else { w8 = vload8(0, q8); sc = sc_i8; }
    float8 xv = gt < n_tok ? vload8(0, xr) : (float8)(0.0f);
    for (int kb = 0; kb < nb; kb++) {
        if (q4) {
            for (int b = 0; b < 4; b++) {
                uint byte = (w4 >> (8 * b)) & 0xFF;
                int kk = (part << 2) + b;
                lw[kk * 68 + ld_r] = ((float)(int)(byte & 0x0F) - 8.0f) * sc;
                lw[(16 + kk) * 68 + ld_r] = ((float)(int)(byte >> 4) - 8.0f) * sc;
            }
        } else {
            int kk = part << 3;
            lw[(kk + 0) * 68 + ld_r] = (float)w8.s0 * sc; lw[(kk + 1) * 68 + ld_r] = (float)w8.s1 * sc;
            lw[(kk + 2) * 68 + ld_r] = (float)w8.s2 * sc; lw[(kk + 3) * 68 + ld_r] = (float)w8.s3 * sc;
            lw[(kk + 4) * 68 + ld_r] = (float)w8.s4 * sc; lw[(kk + 5) * 68 + ld_r] = (float)w8.s5 * sc;
            lw[(kk + 6) * 68 + ld_r] = (float)w8.s6 * sc; lw[(kk + 7) * 68 + ld_r] = (float)w8.s7 * sc;
        }
        int kx = part << 3;
        lx[(kx + 0) * 68 + ld_r] = xv.s0; lx[(kx + 1) * 68 + ld_r] = xv.s1;
        lx[(kx + 2) * 68 + ld_r] = xv.s2; lx[(kx + 3) * 68 + ld_r] = xv.s3;
        lx[(kx + 4) * 68 + ld_r] = xv.s4; lx[(kx + 5) * 68 + ld_r] = xv.s5;
        lx[(kx + 6) * 68 + ld_r] = xv.s6; lx[(kx + 7) * 68 + ld_r] = xv.s7;
        if (kb + 1 < nb) {
            if (q4) { w4 = *(__global const uint*)(q4r + ((kb + 1) << 4)); sc = s[(long)gm * nb + kb + 1]; }
            else w8 = vload8(0, q8 + ((kb + 1) << 5));
            if (gt < n_tok) xv = vload8(0, xr + ((kb + 1) << 5));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 32; j++) {
            float4 wv = lw4[j * 17 + ty];
            float4 xq = lx4[j * 17 + tx];
            float wr[4] = {wv.x, wv.y, wv.z, wv.w};
            float xr[4] = {xq.x, xq.y, xq.z, xq.w};
            for (int i = 0; i < 4; i++)
                for (int t = 0; t < 4; t++) acc[i][t] = fma(wr[i], xr[t], acc[i][t]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        int o = m_base + ty * 4 + i;
        float b = has_bias ? bias[o] : 0.0f;
        for (int t = 0; t < 4; t++) {
            int tok = t_base + tx * 4 + t;
            if (tok < n_tok) {
                long idx = (long)tok * m + o;
                if (add_residual) y[idx] += acc[i][t] + b; else y[idx] = acc[i][t] + b;
            }
        }
    }
}

// 4-way int8 dot product plus accumulator: the native instruction on NVIDIA, plain arithmetic elsewhere.
#ifdef ARCHIPIELAGO_NV
inline int dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
#else
inline int dp4a(int a, int b, int c) {
    char4 x = as_char4(a), y = as_char4(b);
    return c + x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
}
#endif

// Q4_0 nibbles (0..15, one per byte) to signed bytes n - 8, four at a time.
inline int nib_s8(uint v) { return (int)((v + 0x78787878u) ^ 0x80808080u); }

// gemm_wide with the activations quantized to int8 per 32-wide block (scale amax/127, as llama.cpp's Q8_1)
// and int8 dot products: Y[n_tok,m] (+)= X[n_tok,k]·Wᵀ (+ bias), m % 64 == 0. Not bit-identical to the FP32
// GEMMs; the engine checks it against them at start-up before using it.
__kernel void gemm_q8x(
    __global const uchar* q, __global const float* s, __global const float* bias, int has_bias, int add_residual,
    __global const float* x, __global float* y, int m, int n_tok, int k, int q4
) {
    __local int4 lw4[8 * 17];
    __local int4 lx4[8 * 17];
    __local float lsw[64], lsx[64], lam[256];
    __local int* lw = (__local int*)lw4;
    __local int* lx = (__local int*)lx4;
    int lid = get_local_id(0);
    int tx = lid & 15, ty = lid >> 4;
    int t_base = get_group_id(0) * 64, m_base = get_group_id(1) * 64;
    if (t_base >= n_tok) return;
    int nb = k >> 5;
    int ld_r = lid >> 2, part = lid & 3;
    int gm = m_base + ld_r, gt = t_base + ld_r;
    __global const uchar* qrow = q + (q4 ? (long)gm * (nb << 4) + (part << 2) : (long)gm * k + (part << 3));
    __global const float* xr = x + (long)min(gt, n_tok - 1) * k + (part << 3);
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int kb = 0; kb < nb; kb++) {
        if (q4) {
            uint w = *(__global const uint*)(qrow + (kb << 4));
            lw[part * 68 + ld_r] = nib_s8(w & 0x0F0F0F0Fu);
            lw[(4 + part) * 68 + ld_r] = nib_s8((w >> 4) & 0x0F0F0F0Fu);
            if (part == 0) lsw[ld_r] = s[(long)gm * nb + kb];
        } else {
            uint2 w = *(__global const uint2*)(qrow + (kb << 5));
            lw[(2 * part) * 68 + ld_r] = (int)w.x;
            lw[(2 * part + 1) * 68 + ld_r] = (int)w.y;
            if (part == 0) lsw[ld_r] = 1.0f;
        }
        float8 xv = gt < n_tok ? vload8(0, xr + (kb << 5)) : (float8)(0.0f);
        float8 ax = fabs(xv);
        lam[lid] = fmax(fmax(fmax(ax.s0, ax.s1), fmax(ax.s2, ax.s3)), fmax(fmax(ax.s4, ax.s5), fmax(ax.s6, ax.s7)));
        barrier(CLK_LOCAL_MEM_FENCE);
        int b4 = ld_r << 2;
        float amax = fmax(fmax(lam[b4], lam[b4 + 1]), fmax(lam[b4 + 2], lam[b4 + 3]));
        float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        char8 qx = convert_char8_sat_rte(xv * inv);
        lx[(2 * part) * 68 + ld_r] = as_int(qx.lo);
        lx[(2 * part + 1) * 68 + ld_r] = as_int(qx.hi);
        if (part == 0) lsx[ld_r] = amax / 127.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        int isum[4][4];
        for (int i = 0; i < 4; i++) for (int t = 0; t < 4; t++) isum[i][t] = 0;
        for (int w = 0; w < 8; w++) {
            int4 a = lw4[w * 17 + ty];
            int4 b = lx4[w * 17 + tx];
            int ar[4] = {a.x, a.y, a.z, a.w};
            int br[4] = {b.x, b.y, b.z, b.w};
            for (int i = 0; i < 4; i++)
                for (int t = 0; t < 4; t++) isum[i][t] = dp4a(ar[i], br[t], isum[i][t]);
        }
        for (int i = 0; i < 4; i++) {
            float sw = lsw[ty * 4 + i];
            for (int t = 0; t < 4; t++) acc[i][t] = fma((float)isum[i][t], sw * lsx[tx * 4 + t], acc[i][t]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        int o = m_base + ty * 4 + i;
        float sr = q4 ? 1.0f : s[o];
        float b = has_bias ? bias[o] : 0.0f;
        for (int t = 0; t < 4; t++) {
            int tok = t_base + tx * 4 + t;
            if (tok < n_tok) {
                long idx = (long)tok * m + o;
                float v = acc[i][t] * sr + b;
                if (add_residual) y[idx] += v; else y[idx] = v;
            }
        }
    }
}

// X[n_tok,k] to int8 per 32-wide block (q8_store): xq[t*k + j] and scale xs[t*(k/32) + block].
__kernel void quant_q8_rows(__global const float* x, __global int* xq, __global float* xs, int n_tok, int k) {
    int gid = get_global_id(0);
    if (gid >= n_tok * (k >> 5)) return;
    __global const float* xb = x + (long)gid * 32;
    q8_store(vload8(0, xb), vload8(1, xb), vload8(2, xb), vload8(3, xb), xq, xs, gid);
}
// gemm_q8x on NVIDIA tensor cores (mma.sync m16n8k32 s8), reading activations already quantized by
// quant_q8_rows; same accumulation order, so the results match gemm_q8x bit for bit. A group of 4 warps covers
// 32 weight rows x 128 tokens (each warp 32 tokens), so every weight block is read once per 128-token chunk,
// and each stage stages 4 blocks (k = 128) so a memory round trip feeds 32 MMAs per warp.
// m % 32 == 0, k % 128 == 0. Compiled only for NVIDIA.
#define MMA_S8(C0, C1, C2, C3, A0, A1, A2, A3, B0, B1) \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+r"(C0), "+r"(C1), "+r"(C2), "+r"(C3) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1))
#define MMA_LD 36

#ifdef ARCHIPIELAGO_NV
// One 32-row x 128-token tile starting at weight row m_base; local tiles come from the calling kernel.
inline void mma_tile(
    __global const uchar* q, __global const float* s, __global const float* bias, int has_bias, int add_residual,
    __global const int* xq, __global const float* xs, __global float* y, int m, int n_tok, int k, int q4, int m_base,
    __local int4* lw4, __local int4* lx4, __local float4* lsw4, __local float4* lsx4
) {
    __local int* lw = (__local int*)lw4;
    __local int* lx = (__local int*)lx4;
    __local float* lsw = (__local float*)lsw4;
    __local float* lsx = (__local float*)lsx4;
    int lid = get_local_id(0);
    int warp = lid >> 5, g = (lid & 31) >> 2, qd = lid & 3;
    int t_base = get_group_id(0) * 128;
    if (t_base >= n_tok) return;
    int nb = k >> 5, ns = nb >> 2;
    // Loads: thread lid stages token lid (4 blocks) and block (lid & 3) of weight row (lid >> 2).
    int gt = t_base + lid, tv = gt < n_tok;
    __global const int4* xr = (__global const int4*)(xq + (long)min(gt, n_tok - 1) * (k >> 2));
    __global const float4* xsr = (__global const float4*)(xs + (long)min(gt, n_tok - 1) * nb);
    int wr = lid >> 2, wbk = lid & 3, gm = m_base + wr;
    __global const uint4* qrow = (__global const uint4*)(q + (q4 ? (long)gm * (nb << 4) : (long)gm * k));
    __global const float* srow = s + (long)gm * nb;
    float acc[2][4][4];
    for (int a = 0; a < 2; a++) for (int b = 0; b < 4; b++) for (int j = 0; j < 4; j++) acc[a][b][j] = 0.0f;

    // Stage st+1 is fetched into registers while stage st is multiplied.
    int4 xv[8];
    float4 xsc = (float4)(0.0f);
    uint4 wa = (uint4)(0), wb = wa;
    float sc = 1.0f;
    for (int i = 0; i < 8; i++) xv[i] = tv ? xr[i] : (int4)(0);
    if (tv) xsc = xsr[0];
    if (q4) { wa = qrow[wbk]; sc = srow[wbk]; } else { wa = qrow[2 * wbk]; wb = qrow[2 * wbk + 1]; }
    for (int st = 0; st < ns; st++) {
        {
            __local int* r = lw + wr * MMA_LD + wbk * 8;
            if (q4) {
                const uint M = 0x0F0F0F0Fu;
                ((__local int4*)r)[0] = (int4)(nib_s8(wa.x & M), nib_s8(wa.y & M), nib_s8(wa.z & M), nib_s8(wa.w & M));
                ((__local int4*)r)[1] = (int4)(nib_s8((wa.x >> 4) & M), nib_s8((wa.y >> 4) & M), nib_s8((wa.z >> 4) & M), nib_s8((wa.w >> 4) & M));
            } else {
                ((__local int4*)r)[0] = as_int4(wa);
                ((__local int4*)r)[1] = as_int4(wb);
            }
            lsw[wr * 4 + wbk] = sc;
        }
        for (int i = 0; i < 8; i++) lx4[lid * (MMA_LD / 4) + i] = xv[i];
        lsx4[lid] = xsc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (st + 1 < ns) {
            int nx = st + 1;
            if (tv) { for (int i = 0; i < 8; i++) xv[i] = xr[nx * 8 + i]; xsc = xsr[nx]; }
            int kb = nx * 4 + wbk;
            if (q4) { wa = qrow[kb]; sc = srow[kb]; } else { wa = qrow[2 * kb]; wb = qrow[2 * kb + 1]; }
        }
        for (int bk = 0; bk < 4; bk++) {
            int af[2][4];
            float sw[2][2];
            for (int mi = 0; mi < 2; mi++) {
                int r0 = (mi * 16 + g) * MMA_LD + bk * 8, r1 = r0 + 8 * MMA_LD;
                af[mi][0] = lw[r0 + qd]; af[mi][1] = lw[r1 + qd]; af[mi][2] = lw[r0 + 4 + qd]; af[mi][3] = lw[r1 + 4 + qd];
                sw[mi][0] = lsw[(mi * 16 + g) * 4 + bk]; sw[mi][1] = lsw[(mi * 16 + g + 8) * 4 + bk];
            }
            for (int ni = 0; ni < 4; ni++) {
                int tb = warp * 32 + ni * 8;
                int xo = (tb + g) * MMA_LD + bk * 8;
                int b0 = lx[xo + qd], b1 = lx[xo + 4 + qd];
                float sx0 = lsx[(tb + 2 * qd) * 4 + bk], sx1 = lsx[(tb + 2 * qd + 1) * 4 + bk];
                for (int mi = 0; mi < 2; mi++) {
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    MMA_S8(c0, c1, c2, c3, af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
                    acc[mi][ni][0] = fma((float)c0, sw[mi][0] * sx0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fma((float)c1, sw[mi][0] * sx1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fma((float)c2, sw[mi][1] * sx0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fma((float)c3, sw[mi][1] * sx1, acc[mi][ni][3]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int mi = 0; mi < 2; mi++) {
        for (int j = 0; j < 4; j++) {
            int o = m_base + mi * 16 + g + (j >= 2 ? 8 : 0);
            float sr = q4 ? 1.0f : s[o];
            float b = has_bias ? bias[o] : 0.0f;
            for (int ni = 0; ni < 4; ni++) {
                int tok = t_base + warp * 32 + ni * 8 + 2 * qd + (j & 1);
                if (tok < n_tok) {
                    long idx = (long)tok * m + o;
                    float v = acc[mi][ni][j] * sr + b;
                    if (add_residual) y[idx] += v; else y[idx] = v;
                }
            }
        }
    }
}
// One 64-row x 128-token tile starting at weight row m_base; halves global activation reads vs mma_tile.
inline void mma_tile64(
    __global const uchar* q, __global const float* s, __global const float* bias, int has_bias, int add_residual,
    __global const int* xq, __global const float* xs, __global float* y, int m, int n_tok, int k, int q4, int m_base,
    __local int4* lw4, __local int4* lx4, __local float4* lsw4, __local float4* lsx4
) {
    __local int* lw = (__local int*)lw4;
    __local int* lx = (__local int*)lx4;
    __local float* lsw = (__local float*)lsw4;
    __local float* lsx = (__local float*)lsx4;
    int lid = get_local_id(0);
    int warp = lid >> 5, g = (lid & 31) >> 2, qd = lid & 3;
    int t_base = get_group_id(0) * 128;
    if (t_base >= n_tok) return;
    int nb = k >> 5, ns = nb >> 2;
    int gt = t_base + lid, tv = gt < n_tok;
    __global const int4* xr = (__global const int4*)(xq + (long)min(gt, n_tok - 1) * (k >> 2));
    __global const float4* xsr = (__global const float4*)(xs + (long)min(gt, n_tok - 1) * nb);
    int wr = lid >> 2, wbk = lid & 3;
    int gm0 = m_base + wr, gm1 = gm0 + 32;
    __global const uint4* qrow0 = (__global const uint4*)(q + (q4 ? (long)gm0 * (nb << 4) : (long)gm0 * k));
    __global const uint4* qrow1 = (__global const uint4*)(q + (q4 ? (long)gm1 * (nb << 4) : (long)gm1 * k));
    __global const float* srow0 = s + (long)gm0 * nb;
    __global const float* srow1 = s + (long)gm1 * nb;
    float acc[4][4][4];
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) for (int j = 0; j < 4; j++) acc[a][b][j] = 0.0f;

    int4 xv[8];
    float4 xsc = (float4)(0.0f);
    uint4 wa0 = (uint4)(0), wb0 = wa0, wa1 = wa0, wb1 = wa0;
    float sc0 = 1.0f, sc1 = 1.0f;
    for (int i = 0; i < 8; i++) xv[i] = tv ? xr[i] : (int4)(0);
    if (tv) xsc = xsr[0];
    if (q4) { wa0 = qrow0[wbk]; sc0 = srow0[wbk]; wa1 = qrow1[wbk]; sc1 = srow1[wbk]; }
    else { wa0 = qrow0[2 * wbk]; wb0 = qrow0[2 * wbk + 1]; wa1 = qrow1[2 * wbk]; wb1 = qrow1[2 * wbk + 1]; }

    for (int st = 0; st < ns; st++) {
        {
            const uint M = 0x0F0F0F0Fu;
            __local int* r0 = lw + wr * MMA_LD + wbk * 8;
            __local int* r1 = lw + (wr + 32) * MMA_LD + wbk * 8;
            if (q4) {
                ((__local int4*)r0)[0] = (int4)(nib_s8(wa0.x & M), nib_s8(wa0.y & M), nib_s8(wa0.z & M), nib_s8(wa0.w & M));
                ((__local int4*)r0)[1] = (int4)(nib_s8((wa0.x >> 4) & M), nib_s8((wa0.y >> 4) & M), nib_s8((wa0.z >> 4) & M), nib_s8((wa0.w >> 4) & M));
                ((__local int4*)r1)[0] = (int4)(nib_s8(wa1.x & M), nib_s8(wa1.y & M), nib_s8(wa1.z & M), nib_s8(wa1.w & M));
                ((__local int4*)r1)[1] = (int4)(nib_s8((wa1.x >> 4) & M), nib_s8((wa1.y >> 4) & M), nib_s8((wa1.z >> 4) & M), nib_s8((wa1.w >> 4) & M));
            } else {
                ((__local int4*)r0)[0] = as_int4(wa0); ((__local int4*)r0)[1] = as_int4(wb0);
                ((__local int4*)r1)[0] = as_int4(wa1); ((__local int4*)r1)[1] = as_int4(wb1);
            }
            lsw[wr * 4 + wbk] = sc0;
            lsw[(wr + 32) * 4 + wbk] = sc1;
        }
        for (int i = 0; i < 8; i++) lx4[lid * (MMA_LD / 4) + i] = xv[i];
        lsx4[lid] = xsc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (st + 1 < ns) {
            int nx = st + 1;
            if (tv) { for (int i = 0; i < 8; i++) xv[i] = xr[nx * 8 + i]; xsc = xsr[nx]; }
            int kb = nx * 4 + wbk;
            if (q4) { wa0 = qrow0[kb]; sc0 = srow0[kb]; wa1 = qrow1[kb]; sc1 = srow1[kb]; }
            else { wa0 = qrow0[2 * kb]; wb0 = qrow0[2 * kb + 1]; wa1 = qrow1[2 * kb]; wb1 = qrow1[2 * kb + 1]; }
        }
        for (int bk = 0; bk < 4; bk++) {
            int af[4][4];
            float sw[4][2];
            for (int mi = 0; mi < 4; mi++) {
                int r0 = (mi * 16 + g) * MMA_LD + bk * 8, r1 = r0 + 8 * MMA_LD;
                af[mi][0] = lw[r0 + qd]; af[mi][1] = lw[r1 + qd]; af[mi][2] = lw[r0 + 4 + qd]; af[mi][3] = lw[r1 + 4 + qd];
                sw[mi][0] = lsw[(mi * 16 + g) * 4 + bk]; sw[mi][1] = lsw[(mi * 16 + g + 8) * 4 + bk];
            }
            for (int ni = 0; ni < 4; ni++) {
                int tb = warp * 32 + ni * 8;
                int xo = (tb + g) * MMA_LD + bk * 8;
                int b0 = lx[xo + qd], b1 = lx[xo + 4 + qd];
                float sx0 = lsx[(tb + 2 * qd) * 4 + bk], sx1 = lsx[(tb + 2 * qd + 1) * 4 + bk];
                for (int mi = 0; mi < 4; mi++) {
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    MMA_S8(c0, c1, c2, c3, af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
                    acc[mi][ni][0] = fma((float)c0, sw[mi][0] * sx0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fma((float)c1, sw[mi][0] * sx1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fma((float)c2, sw[mi][1] * sx0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fma((float)c3, sw[mi][1] * sx1, acc[mi][ni][3]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int mi = 0; mi < 4; mi++) {
        for (int j = 0; j < 4; j++) {
            int o = m_base + mi * 16 + g + (j >= 2 ? 8 : 0);
            float sr = q4 ? 1.0f : s[o];
            float b = has_bias ? bias[o] : 0.0f;
            for (int ni = 0; ni < 4; ni++) {
                int tok = t_base + warp * 32 + ni * 8 + 2 * qd + (j & 1);
                if (tok < n_tok) {
                    long idx = (long)tok * m + o;
                    float v = acc[mi][ni][j] * sr + b;
                    if (add_residual) y[idx] += v; else y[idx] = v;
                }
            }
        }
    }
}
#endif

// Rows of 4 blocks x 8 ints, padded to 36 ints so a warp's fragment loads hit 32 different banks.
#define MMA_LOCALS \
    __local int4 lw4[32 * MMA_LD / 4]; \
    __local int4 lx4[128 * MMA_LD / 4]; \
    __local float4 lsw4[32], lsx4[128];

#define MMA_LOCALS64 \
    __local int4 lw4[64 * MMA_LD / 4]; \
    __local int4 lx4[128 * MMA_LD / 4]; \
    __local float4 lsw4[64], lsx4[128];

__kernel void gemm_mma64(
    __global const uchar* q, __global const float* s, __global const float* bias, int has_bias, int add_residual,
    __global const int* xq, __global const float* xs, __global float* y, int m, int n_tok, int k, int q4
) {
#ifdef ARCHIPIELAGO_NV
    MMA_LOCALS64
    mma_tile64(q, s, bias, has_bias, add_residual, xq, xs, y, m, n_tok, k, q4, get_group_id(1) * 64, lw4, lx4, lsw4, lsx4);
#endif
}

__kernel void gemm_mma(
    __global const uchar* q, __global const float* s, __global const float* bias, int has_bias, int add_residual,
    __global const int* xq, __global const float* xs, __global float* y, int m, int n_tok, int k, int q4
) {
#ifdef ARCHIPIELAGO_NV
    MMA_LOCALS
    mma_tile(q, s, bias, has_bias, add_residual, xq, xs, y, m, n_tok, k, q4, get_group_id(1) * 32, lw4, lx4, lsw4, lsx4);
#endif
}

// Three projections of the same activations in one launch (Q, K, V): 64-row tiles [0, m0), [m0, m0+m1), then the rest.
__kernel void gemm_mma3(
    __global const uchar* q0, __global const float* s0, __global const float* b0, int hb0, __global float* y0, int m0,
    __global const uchar* q1, __global const float* s1, __global const float* b1, int hb1, __global float* y1, int m1,
    __global const uchar* q2, __global const float* s2, __global const float* b2, int hb2, __global float* y2, int m2,
    __global const int* xq, __global const float* xs, int n_tok, int k, int q4
) {
#ifdef ARCHIPIELAGO_NV
    MMA_LOCALS64
    int r = get_group_id(1) * 64;
    if (r < m0) mma_tile64(q0, s0, b0, hb0, 0, xq, xs, y0, m0, n_tok, k, q4, r, lw4, lx4, lsw4, lsx4);
    else if (r < m0 + m1) mma_tile64(q1, s1, b1, hb1, 0, xq, xs, y1, m1, n_tok, k, q4, r - m0, lw4, lx4, lsw4, lsx4);
    else mma_tile64(q2, s2, b2, hb2, 0, xq, xs, y2, m2, n_tok, k, q4, r - m0 - m1, lw4, lx4, lsw4, lsx4);
#endif
}
// swiglu_batch over 32-wide blocks that also quantizes them for gemm_mma (h_sh % 32 == 0).
__kernel void swiglu_q8_batch(__global const float* u, __global float* mid, int b_len, int h_sh, __global int* xq, __global float* xs) {
    int gid = get_global_id(0);
    int nb = h_sh >> 5;
    if (gid >= b_len * nb) return;
    int t = gid / nb, j0 = (gid - t * nb) * 32;
    __global const float* ug = u + (long)t * (h_sh << 1) + j0;
    __global const float* uu = ug + h_sh;
    float v[32];
    for (int i = 0; i < 32; i++) v[i] = silu_f(ug[i]) * uu[i];
    __global float* mo = mid + (long)t * h_sh + j0;
    for (int i = 0; i < 32; i++) mo[i] = v[i];
    float8 x0 = (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    float8 x1 = (float8)(v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
    float8 x2 = (float8)(v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23]);
    float8 x3 = (float8)(v[24], v[25], v[26], v[27], v[28], v[29], v[30], v[31]);
    q8_store(x0, x1, x2, x3, xq, xs, gid);
}

__kernel void swiglu_batch(
    __global const float* u,
    __global float* mid,
    int b_len,
    int h_sh
) {
    int gid = get_global_id(0);
    if (gid >= b_len * h_sh) return;
    int t = gid / h_sh;
    int j = gid - t * h_sh;
    long base = (long)t * (h_sh << 1);
    mid[gid] = silu_f(u[base + j]) * u[base + h_sh + j];
}

__kernel void gqa_rope_kv_write_batch(
    __global const float* k_in,
    __global const float* v_in,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global half* k_cache,
    __global half* v_cache,
    int pos0,
    int b_len,
    int n_kv,
    int hd,
    int max_ctx
) {
    int gid = get_global_id(0);
    int kv_dim = n_kv * hd;
    if (gid >= b_len * kv_dim) return;
    int t = gid / kv_dim;
    int rem = gid - t * kv_dim;
    int kh = rem / hd;
    int j = rem - kh * hd;
    int half_d = hd >> 1;
    int pos = pos0 + t;
    if (pos >= max_ctx) return;
    int c_off = (kh * max_ctx + pos) * hd + j;
    vstore_half(v_in[gid], c_off, v_cache);
    int base = t * kv_dim + kh * hd;
    if (j < half_d) {
        float x0 = k_in[base + j];
        float x1 = k_in[base + half_d + j];
        float c = cos_tab[pos * half_d + j];
        float s = sin_tab[pos * half_d + j];
        vstore_half(x0 * c - x1 * s, c_off, k_cache);
    } else {
        int jj = j - half_d;
        float x0 = k_in[base + jj];
        float x1 = k_in[base + half_d + jj];
        float c = cos_tab[pos * half_d + jj];
        float s = sin_tab[pos * half_d + jj];
        vstore_half(x0 * s + x1 * c, c_off, k_cache);
    }
}

__kernel void gqa_attn_heads_batch(
    __global const float* q_in,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global const half* k_cache,
    __global const half* v_cache,
    int pos0,
    int b_len,
    __global float* y_out,
    int n_q,
    int n_kv,
    int hd,
    int max_ctx,
    __global int* xq,
    __global float* xs,
    int do_q8
) {
    __local float qh[128];
    __local float scores[GQA_TILE];
    __local float lred[256];
    __local float yl[128];
    int h = get_group_id(0);
    int t_tok = get_group_id(1);
    int lid = get_local_id(0);
    int pos = pos0 + t_tok;
    if (h >= n_q || t_tok >= b_len || pos >= max_ctx) return;
    int half_d = hd >> 1;
    int seq_len = pos + 1;
    int group = n_q / n_kv;
    int kh = h / (group > 0 ? group : 1);

    int q_dim = n_q * hd;
    int qbase = t_tok * q_dim + h * hd;
    for (int j = lid; j < half_d; j += 64) {
        float x0 = q_in[qbase + j];
        float x1 = q_in[qbase + half_d + j];
        float c = cos_tab[pos * half_d + j];
        float s = sin_tab[pos * half_d + j];
        qh[j] = x0 * c - x1 * s;
        qh[half_d + j] = x0 * s + x1 * c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_sqrt_d = rsqrt((float)hd);
    int kc_base = kh * max_ctx * hd;
    int hd4 = hd >> 2;
    // Online softmax over GQA_TILE-position tiles (see GQA_TILE); this lane's outputs j = lid and lid + 64.
    float run_max = -1e30f, run_sum = 0.0f, acc[2] = {0.0f, 0.0f};
    for (int t0 = 0; t0 < seq_len; t0 += GQA_TILE) {
        int t1 = min(seq_len, t0 + GQA_TILE);
        if (t0 > 0) barrier(CLK_LOCAL_MEM_FENCE); // every lane is done with the previous tile's scores and sum
        float local_max = -1e30f;
        for (int t = t0 + lid; t < t1; t += 64) {
            __global const half* kt = k_cache + kc_base + t * hd;
            float4 d4 = (float4)(0.0f);
            for (int j4 = 0; j4 < hd4; j4++) {
                float4 kv = vload_half4(j4, kt);
                int j = j4 << 2;
                float4 qv = (float4)(qh[j], qh[j + 1], qh[j + 2], qh[j + 3]);
                d4 = fma(qv, kv, d4);
            }
            float dot = (d4.x + d4.y) + (d4.z + d4.w);
            float sv = dot * inv_sqrt_d;
            scores[t - t0] = sv;
            if (sv > local_max) local_max = sv;
        }
        lred[lid] = local_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 32; off > 0; off >>= 1) {
            if (lid < off && lred[lid + off] > lred[lid]) lred[lid] = lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float max_s = fmax(run_max, lred[0]);
        barrier(CLK_LOCAL_MEM_FENCE); // every lane reads the max before lred is reused for the sum

        float local_sum = 0.0f;
        for (int t = t0 + lid; t < t1; t += 64) {
            float e = exp(scores[t - t0] - max_s);
            scores[t - t0] = e;
            local_sum += e;
        }
        lred[lid] = local_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 32; off > 0; off >>= 1) {
            if (lid < off) lred[lid] += lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float rescale = exp(run_max - max_s);
        run_sum = run_sum * rescale + lred[0];
        run_max = max_s;
        float inv_e = t1 == seq_len ? 1.0f / (run_sum + 1e-9f) : 1.0f;
        for (int j = lid, r = 0; j < hd; j += 64, r++) {
            float a = acc[r] * (rescale * inv_e);
            for (int t = t0; t < t1; t++) {
                a = fma(scores[t - t0] * inv_e, vload_half(kc_base + t * hd + j, v_cache), a);
            }
            acc[r] = a;
        }
    }

    int ybase = t_tok * q_dim + h * hd;
    for (int j = lid, r = 0; j < hd; j += 64, r++) {
        y_out[ybase + j] = acc[r];
        yl[j] = acc[r];
    }
    if (!do_q8) return;
    // Also quantize this head's outputs for gemm_mma (hd % 32 == 0).
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < (hd >> 5)) {
        __local const float* yb = yl + lid * 32;
        q8_store(vload8(0, yb), vload8(1, yb), vload8(2, yb), vload8(3, yb), xq, xs, (ybase >> 5) + lid);
    }
}

// Same contract as gqa_attn_heads_batch, tiled flash attention: a group of 256 lanes takes one query head and
// FA_Q = 16 consecutive tokens, and walks the causal history in tiles of FA_KT = 4096 / hd positions whose K and V
// it stages once in local memory for all 16 queries (the per-(head, token) kernel reloads the whole history for
// every token). Lane (r = lid / 16, c = lid % 16) owns query row r: scores of columns c, c + 16, ... and outputs
// j = c, c + 16, ... . hd % 16 == 0, 64 <= hd <= 128 (so a tile is at most 64 positions).
#define FA_Q 16
__kernel void gqa_attn_flash_batch(
    __global const float* q_in, __global const float* cos_tab, __global const float* sin_tab,
    __global const half* k_cache, __global const half* v_cache, int pos0, int b_len, __global float* y_out,
    int n_q, int n_kv, int hd, int max_ctx, __global int* xq, __global float* xs, int do_q8
) {
    __local float4 ks4[1088]; // K rows padded to hd + 4 floats, read as float4 (16 lanes of a row: different banks)
    __local float vs[4096];
    __local float* ks = (__local float*)ks4;
    __local float qs[FA_Q * 132], ps[FA_Q * 81];
    int h = get_group_id(0), tb = get_group_id(1) * FA_Q, lid = get_local_id(0);
    int r = lid >> 4, c = lid & 15;
    int kt_n = 4096 / hd, half_d = hd >> 1, nsc = kt_n >> 4, nout = hd >> 4;
    int group = n_q / n_kv, kh = h / max(group, 1);
    int q_dim = n_q * hd;
    int pos = pos0 + tb + r, valid = tb + r < b_len && pos < max_ctx;
    for (int i = lid; i < FA_Q * half_d; i += 256) {
        int rr = i / half_d, j = i - rr * half_d, pr = pos0 + tb + rr;
        float x0 = 0.0f, x1 = 0.0f, cs = 1.0f, sn = 0.0f;
        if (tb + rr < b_len && pr < max_ctx) {
            int qb = (tb + rr) * q_dim + h * hd;
            x0 = q_in[qb + j]; x1 = q_in[qb + half_d + j];
            cs = cos_tab[pr * half_d + j]; sn = sin_tab[pr * half_d + j];
        }
        qs[rr * 132 + j] = x0 * cs - x1 * sn;
        qs[rr * 132 + half_d + j] = x0 * sn + x1 * cs;
    }
    float inv_sqrt_d = rsqrt((float)hd);
    int kc_base = kh * max_ctx * hd;
    int last = min(pos0 + min(tb + FA_Q, b_len), max_ctx); // positions [0, last) are visible to some row
    float run_max = -1e30f, run_sum = 0.0f, acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int t0 = 0; t0 < last; t0 += kt_n) {
        int tn = min(kt_n, last - t0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = lid; i < tn * hd; i += 256) {
            ks[(i / hd) * (hd + 4) + i % hd] = vload_half(kc_base + t0 * hd + i, k_cache);
            vs[i] = vload_half(kc_base + t0 * hd + i, v_cache);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float s[8], tmax = -1e30f;
        for (int u = 0; u < nsc; u++) {
            int t = c + (u << 4);
            float d = -1e30f;
            if (t < tn && t0 + t <= pos && valid) {
                float4 a4 = (float4)(0.0f);
                __local const float4* kr = ks4 + t * ((hd + 4) >> 2);
                __local const float* qr = qs + r * 132;
                for (int j4 = 0; j4 < (hd >> 2); j4++) a4 = fma(vload4(j4, qr), kr[j4], a4);
                d = ((a4.x + a4.y) + (a4.z + a4.w)) * inv_sqrt_d;
            }
            s[u] = d;
            tmax = fmax(tmax, d);
        }
        // Row max / sum across the 16 lanes of row r, through ps.
        ps[r * 81 + c] = tmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float m = -1e30f;
        for (int q = 0; q < 16; q++) m = fmax(m, ps[r * 81 + q]);
        float new_max = fmax(run_max, m);
        barrier(CLK_LOCAL_MEM_FENCE);
        float lsum = 0.0f;
        for (int u = 0; u < nsc; u++) {
            float e = s[u] > -1e29f ? exp(s[u] - new_max) : 0.0f;
            ps[r * 81 + 16 + c + (u << 4)] = e;
            lsum += e;
        }
        ps[r * 81 + c] = lsum;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tsum = 0.0f;
        for (int q = 0; q < 16; q++) tsum += ps[r * 81 + q];
        float rescale = exp(run_max - new_max);
        run_sum = run_sum * rescale + tsum;
        run_max = new_max;
        for (int o = 0; o < nout; o++) acc[o] *= rescale;
        for (int t = 0; t < tn; t++) {
            float pv = ps[r * 81 + 16 + t];
            __local const float* vr = vs + t * hd + c;
            for (int o = 0; o < nout; o++) acc[o] = fma(pv, vr[o << 4], acc[o]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = 1.0f / (run_sum + 1e-9f);
    int ybase = (tb + r) * q_dim + h * hd;
    for (int o = 0; o < nout; o++) {
        int j = c + (o << 4);
        float v = acc[o] * inv;
        qs[r * 132 + j] = v;
        if (valid) y_out[ybase + j] = v;
    }
    if (!do_q8) return;
    barrier(CLK_LOCAL_MEM_FENCE);
    int nb = hd >> 5;
    if (lid < FA_Q * nb) {
        int rr = lid / nb, bk = lid - rr * nb;
        if (tb + rr < b_len && pos0 + tb + rr < max_ctx) {
            __local const float* yb = qs + rr * 132 + bk * 32;
            q8_store(vload8(0, yb), vload8(1, yb), vload8(2, yb), vload8(3, yb), xq, xs, (((tb + rr) * q_dim + h * hd) >> 5) + bk);
        }
    }
}
// gqa_attn_flash_batch on NVIDIA tensor cores (hd == 64): 4 warps take one query head and 64 consecutive tokens
// (16 rows each), walk the causal history in 64-position tiles, and compute S = Q K^T and O += P V with
// mma.sync m16n8k16 (FP16 operands: the KV cache is already FP16; Q and P are rounded to FP16; FP32 sums and
// softmax). The S accumulators are reused in registers as the A fragments of P V (FlashAttention-2 layout).
// Local tiles are FP16 rows padded to 72 halves (36 words) so fragment loads hit 32 different banks.
#define FT_LD 72
#ifdef ARCHIPIELAGO_NV
#define MMA_F16(C, A0, A1, A2, A3, B0, B1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1))
inline float shfl_xor_f(float v, int m) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(m));
    return r;
}
inline uint pack_h2(float lo, float hi) {
    ushort2 r;
    vstore_half_rte(lo, 0, (half*)&r);
    vstore_half_rte(hi, 1, (half*)&r);
    return as_uint(r);
}
#endif
__kernel void gqa_attn_flash_tc(
    __global const float* q_in, __global const float* cos_tab, __global const float* sin_tab,
    __global const half* k_cache, __global const half* v_cache, int pos0, int b_len, __global float* y_out,
    int n_q, int n_kv, int hd, int max_ctx, __global int* xq, __global float* xs, int do_q8
) {
#ifdef ARCHIPIELAGO_NV
    __local uint qs[64 * FT_LD / 2], ks[64 * FT_LD / 2], vt[64 * FT_LD / 2];
    __local ushort* qh = (__local ushort*)qs;
    __local ushort* kh16 = (__local ushort*)ks;
    __local ushort* vh = (__local ushort*)vt;
    __global const ushort* kg = (__global const ushort*)k_cache;
    __global const ushort* vg = (__global const ushort*)v_cache;
    int h = get_group_id(0), tb = get_group_id(1) * 64, lid = get_local_id(0);
    int warp = lid >> 5, lane = lid & 31, g = lane >> 2, q = lane & 3;
    int group = n_q / n_kv, kh = h / max(group, 1);
    int q_dim = n_q * hd;
    for (int i = lid; i < 64 * 32; i += 128) {
        int r = i >> 5, j = i & 31, pr = pos0 + tb + r;
        float x0 = 0.0f, x1 = 0.0f, cs = 1.0f, sn = 0.0f;
        if (tb + r < b_len && pr < max_ctx) {
            int qb = (tb + r) * q_dim + h * 64;
            x0 = q_in[qb + j]; x1 = q_in[qb + 32 + j];
            cs = cos_tab[pr * 32 + j]; sn = sin_tab[pr * 32 + j];
        }
        vstore_half_rte(x0 * cs - x1 * sn, r * FT_LD + j, (__local half*)qh);
        vstore_half_rte(x0 * sn + x1 * cs, r * FT_LD + 32 + j, (__local half*)qh);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int r0 = warp * 16 + g;
    uint qa[4][4];
    for (int kk = 0; kk < 4; kk++) {
        int w0 = (r0 * FT_LD + kk * 16) / 2 + q, w1 = w0 + 8 * FT_LD / 2;
        qa[kk][0] = qs[w0]; qa[kk][1] = qs[w1]; qa[kk][2] = qs[w0 + 4]; qa[kk][3] = qs[w1 + 4];
    }
    int p_lo = pos0 + tb + r0, p_hi = p_lo + 8;
    float sc = 0.125f; // 1 / sqrt(64)
    float m_lo = -1e30f, m_hi = -1e30f, l_lo = 0.0f, l_hi = 0.0f;
    float o[8][4];
    for (int a = 0; a < 8; a++) for (int e = 0; e < 4; e++) o[a][e] = 0.0f;
    int kc_base = kh * max_ctx * 64;
    int last = min(pos0 + min(tb + 64, b_len), max_ctx);
    for (int t0 = 0; t0 < last; t0 += 64) {
        int tn = min(64, last - t0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = lid; i < 64 * 64; i += 128) {
            int t = i >> 6, j = i & 63;
            ushort kv = 0, vv = 0;
            if (t < tn) { kv = kg[kc_base + (t0 + t) * 64 + j]; vv = vg[kc_base + (t0 + t) * 64 + j]; }
            kh16[t * FT_LD + j] = kv;
            vh[j * FT_LD + t] = vv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float s[8][4];
        for (int ni = 0; ni < 8; ni++) {
            for (int e = 0; e < 4; e++) s[ni][e] = 0.0f;
            int wb = ((ni * 8 + g) * FT_LD) / 2 + q;
            for (int kk = 0; kk < 4; kk++) MMA_F16(s[ni], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], ks[wb + kk * 8], ks[wb + kk * 8 + 4]);
        }
        float mx_lo = -1e30f, mx_hi = -1e30f;
        for (int ni = 0; ni < 8; ni++) for (int e = 0; e < 4; e++) {
            int t = t0 + ni * 8 + 2 * q + (e & 1);
            int pr = e < 2 ? p_lo : p_hi;
            float v = (t <= pr && t < last) ? s[ni][e] * sc : -1e30f;
            s[ni][e] = v;
            if (e < 2) mx_lo = fmax(mx_lo, v); else mx_hi = fmax(mx_hi, v);
        }
        mx_lo = fmax(mx_lo, shfl_xor_f(mx_lo, 1)); mx_lo = fmax(mx_lo, shfl_xor_f(mx_lo, 2));
        mx_hi = fmax(mx_hi, shfl_xor_f(mx_hi, 1)); mx_hi = fmax(mx_hi, shfl_xor_f(mx_hi, 2));
        float nm_lo = fmax(m_lo, mx_lo), nm_hi = fmax(m_hi, mx_hi);
        float rs_lo = exp(m_lo - nm_lo), rs_hi = exp(m_hi - nm_hi);
        m_lo = nm_lo; m_hi = nm_hi;
        l_lo *= rs_lo; l_hi *= rs_hi;
        for (int a = 0; a < 8; a++) { o[a][0] *= rs_lo; o[a][1] *= rs_lo; o[a][2] *= rs_hi; o[a][3] *= rs_hi; }
        for (int ni = 0; ni < 8; ni++) for (int e = 0; e < 4; e++) {
            float v = s[ni][e];
            float pe = v > -1e29f ? exp(v - (e < 2 ? m_lo : m_hi)) : 0.0f;
            s[ni][e] = pe;
            if (e < 2) l_lo += pe; else l_hi += pe;
        }
        for (int kk = 0; kk < 4; kk++) {
            uint a0 = pack_h2(s[2 * kk][0], s[2 * kk][1]), a1 = pack_h2(s[2 * kk][2], s[2 * kk][3]);
            uint a2 = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            for (int nj = 0; nj < 8; nj++) {
                int wb = ((nj * 8 + g) * FT_LD + kk * 16) / 2 + q;
                MMA_F16(o[nj], a0, a1, a2, a3, vt[wb], vt[wb + 4]);
            }
        }
    }
    l_lo += shfl_xor_f(l_lo, 1); l_lo += shfl_xor_f(l_lo, 2);
    l_hi += shfl_xor_f(l_hi, 1); l_hi += shfl_xor_f(l_hi, 2);
    float i_lo = 1.0f / (l_lo + 1e-9f), i_hi = 1.0f / (l_hi + 1e-9f);
    int ok_lo = tb + r0 < b_len && p_lo < max_ctx, ok_hi = tb + r0 + 8 < b_len && p_hi < max_ctx;
    for (int nj = 0; nj < 8; nj++) {
        int j = nj * 8 + 2 * q;
        if (ok_lo) { long b = (long)(tb + r0) * q_dim + h * 64 + j; y_out[b] = o[nj][0] * i_lo; y_out[b + 1] = o[nj][1] * i_lo; }
        if (ok_hi) { long b = (long)(tb + r0 + 8) * q_dim + h * 64 + j; y_out[b] = o[nj][2] * i_hi; y_out[b + 1] = o[nj][3] * i_hi; }
    }
    if (!do_q8) return;
    barrier(CLK_GLOBAL_MEM_FENCE);
    // 64 rows x 2 blocks of 32: lane -> (row lid >> 1, block lid & 1).
    int rr = lid >> 1, bk = lid & 1;
    if (tb + rr < b_len && pos0 + tb + rr < max_ctx) {
        __global const float* yb = y_out + (long)(tb + rr) * q_dim + h * 64 + bk * 32;
        q8_store(vload8(0, yb), vload8(1, yb), vload8(2, yb), vload8(3, yb), xq, xs, (((tb + rr) * q_dim + h * 64) >> 5) + bk);
    }
#endif
}
__kernel void copy_row_f32(__global const float* src, __global float* dst, int row_idx, int d) {
    int j = get_global_id(0);
    if (j < d) dst[j] = src[(long)row_idx * d + j];
}

// ==================== BATCHED HYBRID PREFILL (RG-LRU / DeltaNet / local attention / MoE) ====================
// Projections run as tiled GEMMs over the whole chunk; the recurrences walk the chunk in token order inside one
// launch, carrying their state in registers, with the same arithmetic as the single-token kernels above.

__kernel void silu_inplace(__global float* y, int n) {
    int i = get_global_id(0);
    if (i < n) y[i] = silu_f(y[i]);
}

__kernel void rglru_conv_silu_batch(
    __global const float* vg, __global const float* conv_w, __global const float* conv_b,
    __global float* c_state, __global float* vc, int m, int b_len
) {
    int j = get_global_id(0);
    if (j >= m) return;
    int cw = j * 4, cs = j * 3;
    float w0 = conv_w[cw], w1 = conv_w[cw + 1], w2 = conv_w[cw + 2], w3 = conv_w[cw + 3], b = conv_b[j];
    float c0 = c_state[cs], c1 = c_state[cs + 1], c2 = c_state[cs + 2];
    for (int t = 0; t < b_len; t++) {
        float u = vg[(long)t * 2 * m + j];
        float val = c0 * w0 + c1 * w1 + c2 * w2 + u * w3 + b;
        vc[(long)t * m + j] = silu_f(val);
        c0 = c1; c1 = c2; c2 = u;
    }
    c_state[cs] = c0; c_state[cs + 1] = c1; c_state[cs + 2] = c2;
}

__kernel void rglru_recurrence_batch(
    __global const float* vg, __global const float* vc, __global const float* dt2,
    __global const float* log_rate, __global float* h_state, __global float* y, int m, int b_len
) {
    int j = get_global_id(0);
    if (j >= m) return;
    float rate = softplus_f(log_rate[j]);
    float h = h_state[j];
    for (int t = 0; t < b_len; t++) {
        float dt = softplus_f(dt2[(long)t * m + j]);
        float a = clamp(exp(-dt * rate), 1e-4f, 0.99995f);
        float om = fmax(1.0f - a * a, 1e-6f);
        h = a * h + sqrt(om) * vc[(long)t * m + j];
        y[(long)t * m + j] = h * silu_f(vg[(long)t * 2 * m + m + j]);
    }
    h_state[j] = h;
}

__kernel void deltanet_conv_silu_batch(
    __global const float* qkv, __global const float* conv_w, __global const float* conv_b,
    __global float* c_state, __global float* k_conv, int inner, int b_len
) {
    int j = get_global_id(0);
    if (j >= inner) return;
    int cw = j * 4, cs = j * 3;
    float w0 = conv_w[cw], w1 = conv_w[cw + 1], w2 = conv_w[cw + 2], w3 = conv_w[cw + 3], b = conv_b[j];
    float c0 = c_state[cs], c1 = c_state[cs + 1], c2 = c_state[cs + 2];
    for (int t = 0; t < b_len; t++) {
        float kv = qkv[(long)t * 3 * inner + inner + j];
        float val = c0 * w0 + c1 * w1 + c2 * w2 + kv * w3 + b;
        k_conv[(long)t * inner + j] = silu_f(val);
        c0 = c1; c1 = c2; c2 = kv;
    }
    c_state[cs] = c0; c_state[cs + 1] = c1; c_state[cs + 2] = c2;
}

__kernel void deltanet_alpha_beta_batch(
    __global const float* alpha_w, __global const float* alpha_b,
    __global const float* beta_w, __global const float* beta_b,
    __global const float* z, __global float* alpha, __global float* beta,
    int h_cnt, int d, int b_len
) {
    int gid = get_global_id(0);
    if (gid >= b_len * h_cnt) return;
    int t = gid / h_cnt;
    int h = gid - t * h_cnt;
    __global const float* zt = z + (long)t * d;
    __global const float* aw = alpha_w + h * d;
    __global const float* bw = beta_w + h * d;
    float a = alpha_b[h];
    float b = beta_b[h];
    for (int i = 0; i < d; i++) {
        float zi = zt[i];
        a += aw[i] * zi;
        b += bw[i] * zi;
    }
    alpha[gid] = a;
    beta[gid] = b;
}

// One work-group (64) per head walks the chunk; work-item r keeps row r of the head's state in registers.
__kernel void deltanet_heads_batch(
    __global const float* qkv, __global const float* k_conv,
    __global const float* alpha, __global const float* beta,
    __global const float* gate, __global const float* out_norm_w,
    __global float* s_state, __global float* y_in,
    int inner, int hd, int b_len
) {
    __local float lq[64];
    __local float lk[64];
    __local float lred[64];
    int h = get_group_id(0);
    int tid = get_local_id(0);
    int nh = inner / hd;
    int sh_base = h * hd * hd;
    float srow[64];
    #pragma unroll
    for (int c = 0; c < 64; c++) srow[c] = (tid < hd && c < hd) ? s_state[sh_base + c * hd + tid] : 0.0f;
    float onw = (tid < hd) ? out_norm_w[tid] : 0.0f;

    for (int t = 0; t < b_len; t++) {
        __global const float* qt = qkv + (long)t * 3 * inner;
        float qv = (tid < hd) ? silu_f(qt[h * hd + tid]) : 0.0f;
        float kv = (tid < hd) ? k_conv[(long)t * inner + h * hd + tid] : 0.0f;
        float vv = (tid < hd) ? qt[2 * inner + h * hd + tid] : 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);
        lred[tid] = qv * qv;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) lred[tid] += lred[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float iq = 1.0f / fmax(sqrt(lred[0]), 1e-6f);
        barrier(CLK_LOCAL_MEM_FENCE);
        lred[tid] = kv * kv;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) lred[tid] += lred[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float ik = 1.0f / fmax(sqrt(lred[0]), 1e-6f);
        if (tid < hd) {
            lq[tid] = qv * iq;
            lk[tid] = kv * ik;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float at = sigmoid_f(alpha[t * nh + h]);
        float bt = sigmoid_f(beta[t * nh + h]);
        float dq = 0.0f;
        if (tid < hd) {
            float dk = 0.0f;
            #pragma unroll
            for (int c = 0; c < 64; c++) {
                if (c < hd) {
                    float rv = srow[c] * at;
                    srow[c] = rv;
                    dk += rv * lk[c];
                }
            }
            float err = bt * (vv - dk);
            #pragma unroll
            for (int c = 0; c < 64; c++) {
                if (c < hd) {
                    float rv = srow[c] + err * lk[c];
                    srow[c] = rv;
                    dq += rv * lq[c];
                }
            }
        }
        lred[tid] = dq * dq;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) lred[tid] += lred[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv_y = rsqrt(lred[0] / (float)hd + 1e-6f);
        if (tid < hd) {
            long o = (long)t * inner + h * hd + tid;
            y_in[o] = (dq * inv_y * onw) * silu_f(gate[o]);
        }
    }
    #pragma unroll
    for (int c = 0; c < 64; c++) if (tid < hd && c < hd) s_state[sh_base + c * hd + tid] = srow[c];
}

// q/k RMS-norm for every (head, token) of the chunk. Grid [n_heads * 64, b_len], local [64, 1].
__kernel void local_attn_norm_batch(
    __global const float* qkv, __global const float* qn_w, __global const float* kn_w,
    __global float* qn, __global float* kn, int d, int hd
) {
    __local float lred[64];
    int h = get_group_id(0);
    int t = get_group_id(1);
    int tid = get_local_id(0);
    __global const float* row = qkv + (long)t * 3 * d;
    float qv = (tid < hd) ? row[h * hd + tid] : 0.0f;
    float kv = (tid < hd) ? row[d + h * hd + tid] : 0.0f;
    lred[tid] = qv * qv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_q = rsqrt(lred[0] / (float)hd + 1e-6f);
    barrier(CLK_LOCAL_MEM_FENCE);
    lred[tid] = kv * kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_k = rsqrt(lred[0] / (float)hd + 1e-6f);
    if (tid < hd) {
        long o = (long)t * d + h * hd + tid;
        qn[o] = qv * inv_q * qn_w[tid];
        kn[o] = kv * inv_k * kn_w[tid];
    }
}

// Sliding-window attention for every (head, token) of the chunk. Keys older than the chunk come from the ring
// cache as it stood before the chunk, the rest from the chunk itself, in the single-token kernel's oldest-first order.
__kernel void local_attn_batch(
    __global const float* qn, __global const float* kn, __global const float* qkv,
    __global const float* cos_tab, __global const float* sin_tab,
    __global const float* k_cache, __global const float* v_cache, int cache_len, int ring_head,
    __global float* y_in, int d, int hd, int w_win, int is_rel_rope
) {
    __local float lq[64];
    __local float lred[64];
    __local float scores[512];
    int h = get_group_id(0);
    int t = get_group_id(1);
    int tid = get_local_id(0);
    int o0 = (cache_len < w_win) ? 0 : ring_head;
    int n_new = min(t + 1, w_win);
    int cur_len = min(cache_len + t + 1, w_win);
    int n_old = cur_len - n_new;
    int old0 = o0 + cache_len - n_old;
    int new0 = t + 1 - n_new;
    int kc_base = h * w_win * hd;
    if (tid < hd) lq[tid] = qn[(long)t * d + h * hd + tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_sqrt_d = rsqrt((float)hd);
    int half_hd = hd >> 1;
    for (int i = tid; i < cur_len; i += 64) {
        __global const float* kt;
        if (i < n_old) {
            int slot = old0 + i;
            if (slot >= w_win) slot -= w_win;
            kt = k_cache + kc_base + slot * hd;
        } else {
            kt = kn + (long)(new0 + i - n_old) * d + h * hd;
        }
        float dot = 0.0f;
        if (is_rel_rope) {
            int dist = (cur_len - 1) - i;
            __global const float* ct = cos_tab + dist * half_hd;
            __global const float* st = sin_tab + dist * half_hd;
            for (int j = 0; j < half_hd; j++) {
                float q0 = lq[2 * j], q1 = lq[2 * j + 1];
                float qr0 = q0 * ct[j] - q1 * st[j];
                float qr1 = q0 * st[j] + q1 * ct[j];
                dot += qr0 * kt[2 * j] + qr1 * kt[2 * j + 1];
            }
        } else {
            for (int j = 0; j < hd; j++) dot += lq[j] * kt[j];
        }
        scores[i] = dot * inv_sqrt_d;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float tmax = -1e30f;
    for (int i = tid; i < cur_len; i += 64) tmax = fmax(tmax, scores[i]);
    lred[tid] = tmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] = fmax(lred[tid], lred[tid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_s = lred[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float tsum = 0.0f;
    for (int i = tid; i < cur_len; i += 64) {
        float e = exp(scores[i] - max_s);
        scores[i] = e;
        tsum += e;
    }
    lred[tid] = tsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_e = 1.0f / (lred[0] + 1e-9f);

    if (tid < hd) {
        float acc = 0.0f;
        for (int i = 0; i < cur_len; i++) {
            float v;
            if (i < n_old) {
                int slot = old0 + i;
                if (slot >= w_win) slot -= w_win;
                v = v_cache[kc_base + slot * hd + tid];
            } else {
                v = qkv[(long)(new0 + i - n_old) * 3 * d + 2 * d + h * hd + tid];
            }
            acc += (scores[i] * inv_e) * v;
        }
        y_in[(long)t * d + h * hd + tid] = acc;
    }
}

// Appends the chunk's normalized keys and raw values to the ring cache, replaying the single-token slot order.
__kernel void local_attn_commit_batch(
    __global const float* kn, __global const float* qkv, __global float* k_cache, __global float* v_cache,
    int cl, int rh, int d, int hd, int w_win, int b_len
) {
    int gid = get_global_id(0);
    if (gid >= d) return;
    int h = gid / hd;
    int j = gid - h * hd;
    int kc_base = h * w_win * hd;
    int t_keep = (b_len > w_win) ? b_len - w_win : 0;
    for (int t = 0; t < b_len; t++) {
        int slot = (cl < w_win) ? cl : rh;
        if (t >= t_keep) {
            k_cache[kc_base + slot * hd + j] = kn[(long)t * d + gid];
            v_cache[kc_base + slot * hd + j] = qkv[(long)t * 3 * d + 2 * d + gid];
        }
        if (cl < w_win) cl++; else rh = (rh + 1 == w_win) ? 0 : rh + 1;
    }
}

// Router + top-2 softmax for every token of the chunk (z already RMS-normed). One work-group of 128 per token.
__kernel void moe_router_batch(
    __global const float* z, __global const float* router_w, __global const float* exp_bias,
    __global int* route_idx, __global float* route_prob, int d, int n_exp
) {
    __local float lsc[128];
    int t = get_group_id(0);
    int lid = get_local_id(0);
    __global const float* zt = z + (long)t * d;
    if (lid < n_exp) {
        __global const float* row = router_w + lid * d;
        float acc = exp_bias[lid];
        for (int i = 0; i < d; i++) acc += row[i] * zt[i];
        lsc[lid] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int e0 = 0, e1 = 1;
        float s0 = -1e30f, s1 = -1e30f;
        for (int e = 0; e < n_exp; e++) {
            float v = lsc[e];
            if (v > s0) { s1 = s0; e1 = e0; s0 = v; e0 = e; }
            else if (v > s1) { s1 = v; e1 = e; }
        }
        float mx = fmax(s0, s1);
        float p0 = exp(s0 - mx);
        float p1 = exp(s1 - mx);
        float inv_p = 1.0f / (p0 + p1 + 1e-9f);
        route_idx[2 * t] = e0;
        route_idx[2 * t + 1] = e1;
        route_prob[2 * t] = p0 * inv_p;
        route_prob[2 * t + 1] = p1 * inv_p;
    }
}

// Buckets the chunk's (token, slot) pairs by expert in token order: rows[e * cap + i] = 2 * t + slot.
__kernel void moe_bucket(__global const int* route_idx, __global int* rows, __global int* counts, int n_exp, int cap, int b_len) {
    if (get_global_id(0) != 0) return;
    int cnt[128];
    for (int e = 0; e < n_exp; e++) cnt[e] = 0;
    for (int i = 0; i < 2 * b_len; i++) {
        int e = route_idx[i];
        rows[e * cap + cnt[e]] = i;
        cnt[e]++;
    }
    for (int e = 0; e < n_exp; e++) counts[e] = cnt[e];
}

// x[t] += shared[t] + p0 * expert0[t] + p1 * expert1[t]
__kernel void moe_combine_batch(
    __global const float* sh_out, __global const float* ex_out, __global const float* route_prob,
    __global float* x, int d, int b_len
) {
    int gid = get_global_id(0);
    if (gid >= b_len * d) return;
    int t = gid / d;
    int o = gid - t * d;
    float p0 = route_prob[2 * t];
    float p1 = route_prob[2 * t + 1];
    x[gid] += sh_out[gid] + p0 * ex_out[(long)(2 * t) * d + o] + p1 * ex_out[(long)(2 * t + 1) * d + o];
}
// ==================== FUSED SINGLE-TOKEN KERNELS (one launch per projection group) ====================
// Kernel launches dominate single-token latency, so each kernel below does the work of several: RMS-norm is
// folded into the GEMV that consumes it, projections of the same input share one launch, and the small
// per-channel steps ride along with the GEMV that feeds them. INT8 and Q4_0 share each kernel (q4 flag).

// RMS-norm scale of x[0..n) from 64 work-items, summed in the same order as a 128-wide reduction.
inline float rms_inv64(__global const float* x, int n, int lid, __local float* lsum) {
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll 4
    for (int i = lid; i < n; i += 128) { float v = ACT(x, i); sa += v * v; }
    #pragma unroll 4
    for (int i = lid + 64; i < n; i += 128) { float v = ACT(x, i); sb += v * v; }
    lsum[lid] = sa;
    lsum[lid + 64] = sb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(lsum[0] / (float)n + 1e-6f);
    barrier(CLK_LOCAL_MEM_FENCE);
    return inv;
}

// Cache-streaming 128-bit load (ld.global.cs.v4.u32) on NVIDIA Ampere: evict-first in L2 so one-shot
// weights do not evict activations or KV cache from the 2 MB L2.
#ifdef ARCHIPIELAGO_NV
inline uint4 ld_nc_u4(__global const uint4* p) {
    uint x, y, z, w;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(p));
    return (uint4)(x, y, z, w);
}
inline float ld_nc_f32(__global const float* p) {
    float r;
    asm("ld.global.cs.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}
inline float ld_cs_f16(__global const ushort* p) {
    ushort h;
    float r;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(h) : "l"(p));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}
#endif

// Adds this lane's share of row o, columns [k0, k0 + kc) (held in lx), to acc. INT8 rows are k bytes scaled
// once at the end; Q4_0 rows are k/32 blocks of 16 bytes, each with its own scale.
inline float row_dot_acc(float acc, __global const uchar* q, __global const float* s, long o, int k, int k0, int kc,
                         __local const float* lx, int lane, int q4) {
    if (q4) {
        int nb = k >> 5;
        __global const uchar* row_q = q + o * (nb << 4);
        __global const float* row_s = s + o * nb;
        int b0 = k0 >> 5;
        int nb_c = kc >> 5;
#ifndef ARCHIPIELAGO_HYB_ONLY
        int b_grp = lane >> 2;
        int u_off = lane & 3;
        int j0 = u_off << 2;
        int b = 0;
        for (; b + 4 <= nb_c; b += 4) {
            int bi = b0 + b + b_grp;
            uint w = ((__global const uint*)row_q)[(bi << 2) + u_off];
            float sc = row_s[bi];
            int base = ((b + b_grp) << 5) + j0;
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                uint byte = (w >> (u << 3)) & 0xFFu;
                dot = fma((float)((int)(byte & 0x0Fu) - 8), lx[base + u], dot);
                dot = fma((float)((int)(byte >> 4) - 8), lx[base + 16 + u], dot);
            }
            acc = fma(dot, sc, acc);
        }
        for (; b < nb_c; b++) {
            int bi = b0 + b;
            uchar byte = row_q[(bi << 4) + lane];
            float sc = row_s[bi];
            int base = b << 5;
            acc = fma(fma((float)((int)(byte & 0x0Fu) - 8), lx[base + lane], (float)((int)(byte >> 4) - 8) * lx[base + 16 + lane]), sc, acc);
        }
#else
        for (int b = 0; b < nb_c; b++) {
            int bi = b0 + b;
            uchar byte = row_q[(bi << 4) + lane];
            float sc = row_s[bi];
            int base = b << 5;
            float lo = (float)((int)(byte & 0x0Fu) - 8);
            float hi = (float)((int)((byte >> 4) & 0x0Fu) - 8);
            acc = fma(fma(lo, lx[base + lane], hi * lx[base + 16 + lane]), sc, acc);
        }
#endif
    } else {
        __global const char4* row4 = (__global const char4*)(q + o * k);
        int k0_4 = k0 >> 2;
        int kc_4 = kc >> 2;
        for (int i = lane; i < kc_4; i += 16) {
            char4 qv = row4[k0_4 + i];
            int idx = i << 2;
            acc += ((float)qv.x) * lx[idx] + ((float)qv.y) * lx[idx + 1]
                 + ((float)qv.z) * lx[idx + 2] + ((float)qv.w) * lx[idx + 3];
        }
    }
    return acc;
}

// Sums the 16 lanes of each row (4 rows per 64-wide group); the total is valid in lane 0.
inline float lanes16_sum(__local float* lacc, int lid, float acc) {
#ifdef ARCHIPIELAGO_NV
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    return acc;
#else
    int lane = lid & 15;
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    float r = lacc[lid] + lacc[lid + 1];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
#endif
}

// Up to three GEMVs of the same input in one launch, 4 rows per 64-wide group. With use_norm the input is
// RMS-normed on the fly (group 0 also stores the normed vector in z_out when write_z).
// Output flags: 1 = add bias, 2 = accumulate into y (residual), 4 = SiLU.
// Every decode kernel below is an inline body taking its work-group index (vg) and local buffers, wrapped by
// a one-group-per-index __kernel; hyb_token runs the same bodies over persistent groups, so both decode paths
// do identical arithmetic.
inline void gemv_multi_body(
    __global const float* x, __global const float* norm_w, int use_norm, __global float* z_out, int write_z,
    int k, int q4,
    __global const uchar* q0, __global const float* s0, __global const float* b0, __global float* y0, int m0, int f0,
    __global const uchar* q1, __global const float* s1, __global const float* b1, __global float* y1, int m1, int f1,
    __global const uchar* q2, __global const float* s2, __global const float* b2, __global float* y2, int m2, int f2,
    int vg, __local float* lx, __local float* lacc
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int g = vg;
    int g0 = (m0 + 3) >> 2;
    int g1 = (m1 + 3) >> 2;
    __global const uchar* q = q0;
    __global const float* s = s0;
    __global const float* b = b0;
    __global float* y = y0;
    int m = m0, f = f0;
    if (g >= g0 + g1) { g -= g0 + g1; q = q2; s = s2; b = b2; y = y2; m = m2; f = f2; }
    else if (g >= g0) { g -= g0; q = q1; s = s1; b = b1; y = y1; m = m1; f = f1; }
    int o = g * 4 + (lid >> 4);

    float inv = use_norm ? rms_inv64(x, k, lid, lacc) : 1.0f;
    if (use_norm && write_z && vg == 0) {
        for (int i = lid; i < k; i += 64) z_out[i] = ACT(x, i) * inv * norm_w[i];
    }
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 1024) {
        int kc = min(1024, k - k0);
        for (int i = lid; i < kc; i += 64) lx[i] = use_norm ? ACT(x, k0 + i) * inv * norm_w[k0 + i] : ACT(x, k0 + i);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (o < m) acc = row_dot_acc(acc, q, s, o, k, k0, kc, lx, lane, q4);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float v = lanes16_sum(lacc, lid, acc);
    if (lane == 0 && o < m) {
        if (!q4) v *= s[o];
        if (f & 1) v += b[o];
        if (f & 4) v = silu_f(v);
        if (f & 2) y[o] = ACT(y, o) + v; else y[o] = v;
    }
}

__kernel void gemv_multi(
    __global const float* x, __global const float* norm_w, int use_norm, __global float* z_out, int write_z,
    int k, int q4,
    __global const uchar* q0, __global const float* s0, __global const float* b0, __global float* y0, int m0, int f0,
    __global const uchar* q1, __global const float* s1, __global const float* b1, __global float* y1, int m1, int f1,
    __global const uchar* q2, __global const float* s2, __global const float* b2, __global float* y2, int m2, int f2
) {
    __local float lx[1024];
    __local float lacc[128];
    gemv_multi_body(x, norm_w, use_norm, z_out, write_z, k, q4, q0, s0, b0, y0, m0, f0, q1, s1, b1, y1, m1, f1,
                    q2, s2, b2, y2, m2, f2, get_group_id(0), lx, lacc);
}

// Single-token RMSNorm + Q8_1 quantization (1 workgroup of 256 threads = ~3 us).
// Quantizes x[0..k) ONCE into global xq/xs (2-11 KB, 100% L1-resident across all GEMV workgroups).
__kernel void rmsnorm_q8_1tok(
    __global const float* x, __global const float* norm_w, int use_norm,
    __global int* xq, __global float* xs, int k
) {
#ifdef ARCHIPIELAGO_NV
    __local float lred[8];
    int lid = get_local_id(0);
    float inv = 1.0f;
    if (use_norm) {
        float s = 0.0f;
        for (int i = lid; i < k; i += 256) { float v = x[i]; s = fma(v, v, s); }
        float ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        if ((lid & 31) == 0) lred[lid >> 5] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = ((lred[0] + lred[1]) + (lred[2] + lred[3])) + ((lred[4] + lred[5]) + (lred[6] + lred[7]));
        inv = rsqrt(tot / (float)k + 1e-6f);
    }
    int nb = k >> 5;
    int warp = lid >> 5, lane = lid & 31;
    __global char* xqc = (__global char*)xq;
    for (int b = warp; b < nb; b += 8) {
        int idx = (b << 5) + lane;
        float v = use_norm ? x[idx] * inv * norm_w[idx] : x[idx];
        float am = fabs(v), tm;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        float inv_a = am > 0.0f ? (127.0f / am) : 0.0f;
        xqc[idx] = convert_char_sat_rte(v * inv_a);
        if (lane == 0) xs[b] = am * (1.0f / 127.0f);
    }
#endif
}

// Zero-SMEM, zero-barrier Q4_0 x Q8_1 dp4a multi-GEMV: 256 threads/group (32 rows, 8 lanes/row = 128B cache line).
__kernel void gemv_multi_q4_dp4a(
    __global const int* xq, __global const float* xs, int k,
    __global const uchar* q0, __global const float* s0, __global const float* b0, __global float* y0, int m0, int f0,
    __global const uchar* q1, __global const float* s1, __global const float* b1, __global float* y1, int m1, int f1,
    __global const uchar* q2, __global const float* s2, __global const float* b2, __global float* y2, int m2, int f2
) {
#ifdef ARCHIPIELAGO_NV
    int lid = get_local_id(0), wid = lid >> 3, lane = lid & 7;
    int g = get_group_id(0);
    int g0 = (m0 + 31) >> 5;
    int g1 = (m1 + 31) >> 5;
    __global const uchar* q = q0;
    __global const float* s = s0;
    __global const float* b = b0;
    __global float* y = y0;
    int m = m0, f = f0;
    if (g >= g0 + g1) { g -= g0 + g1; q = q2; s = s2; b = b2; y = y2; m = m2; f = f2; }
    else if (g >= g0) { g -= g0; q = q1; s = s1; b = b1; y = y1; m = m1; f = f1; }
    int o = g * 32 + wid;
    int nb = k >> 5;
    float acc = 0.0f;
    if (o < m) {
        __global const uint4* rq = (__global const uint4*)(q + (long)o * (nb << 4));
        __global const float* rs = s + (long)o * nb;
        __global const int4* xq4 = (__global const int4*)xq;
        const uint M = 0x0F0F0F0Fu;
        for (int bi = lane; bi < nb; bi += 8) {
            uint4 w = ld_nc_u4(rq + bi);
            float sw = ld_nc_f32(rs + bi);
            int4 x_lo = xq4[bi << 1];
            int4 x_hi = xq4[(bi << 1) + 1];
            float sx = xs[bi];
            int is = 0;
            is = dp4a(nib_s8(w.x & M), x_lo.x, is);
            is = dp4a(nib_s8(w.y & M), x_lo.y, is);
            is = dp4a(nib_s8(w.z & M), x_lo.z, is);
            is = dp4a(nib_s8(w.w & M), x_lo.w, is);
            is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
            is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
            is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
            is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
            acc = fma((float)is, sw * sx, acc);
        }
    }
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    if (lane == 0 && o < m) {
        if (f & 1) acc += b[o];
        if (f & 4) acc = silu_f(acc);
        if (f & 2) y[o] += acc; else y[o] = acc;
    }
#endif
}

// Zero-SMEM, zero-barrier Q4_0 x Q8_1 dp4a dense SwiGLU up-projection: 256 threads/group (32 rows, 8 lanes/row).
__kernel void ffn_up_q4_dp4a(
    __global const int* xq, __global const float* xs,
    __global const uchar* sh_q, __global const float* sh_s,
    __global float* sh_mid, int h_sh, int d
) {
#ifdef ARCHIPIELAGO_NV
    int lid = get_local_id(0), wid = lid >> 3, lane = lid & 7;
    int o = get_group_id(0) * 32 + wid;
    int nb = d >> 5;
    float ag = 0.0f, au = 0.0f;
    if (o < h_sh) {
        __global const uint4* rqg = (__global const uint4*)(sh_q + (long)o * (nb << 4));
        __global const float* rsg = sh_s + (long)o * nb;
        __global const uint4* rqu = (__global const uint4*)(sh_q + (long)(h_sh + o) * (nb << 4));
        __global const float* rsu = sh_s + (long)(h_sh + o) * nb;
        __global const int4* xq4 = (__global const int4*)xq;
        const uint M = 0x0F0F0F0Fu;
        for (int bi = lane; bi < nb; bi += 8) {
            int4 x_lo = xq4[bi << 1];
            int4 x_hi = xq4[(bi << 1) + 1];
            float sx = xs[bi];
            {
                uint4 w = ld_nc_u4(rqg + bi);
                float sw = ld_nc_f32(rsg + bi);
                int is = 0;
                is = dp4a(nib_s8(w.x & M), x_lo.x, is);
                is = dp4a(nib_s8(w.y & M), x_lo.y, is);
                is = dp4a(nib_s8(w.z & M), x_lo.z, is);
                is = dp4a(nib_s8(w.w & M), x_lo.w, is);
                is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
                is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
                is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
                is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
                ag = fma((float)is, sw * sx, ag);
            }
            {
                uint4 w = ld_nc_u4(rqu + bi);
                float sw = ld_nc_f32(rsu + bi);
                int is = 0;
                is = dp4a(nib_s8(w.x & M), x_lo.x, is);
                is = dp4a(nib_s8(w.y & M), x_lo.y, is);
                is = dp4a(nib_s8(w.z & M), x_lo.z, is);
                is = dp4a(nib_s8(w.w & M), x_lo.w, is);
                is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
                is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
                is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
                is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
                au = fma((float)is, sw * sx, au);
            }
        }
    }
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(ag)); ag += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(ag)); ag += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(ag)); ag += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(au)); au += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(au)); au += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(au)); au += t;
    if (lane == 0 && o < h_sh) sh_mid[o] = silu_f(ag) * au;
#endif
}

// RG-LRU dt1 = SiLU(W·vc + b), with vc = SiLU(causal conv of vg) evaluated on the fly (state advanced later).
inline void rglru_dt1_body(
    __global const float* vg, __global const float* conv_w, __global const float* conv_b, __global const float* c_state,
    __global const uchar* q, __global const float* s, __global const float* bias, __global float* dt1,
    int r, int m, int q4, int vgi, __local float* lx, __local float* lacc
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int o = vgi * 4 + (lid >> 4);
    float acc = 0.0f;
    for (int k0 = 0; k0 < m; k0 += 1024) {
        int kc = min(1024, m - k0);
        for (int i = lid; i < kc; i += 64) {
            int j = k0 + i;
            int cw = j * 4, cs = j * 3;
            float val = c_state[cs] * conv_w[cw] + c_state[cs + 1] * conv_w[cw + 1]
                      + c_state[cs + 2] * conv_w[cw + 2] + ACT(vg, j) * conv_w[cw + 3] + conv_b[j];
            lx[i] = silu_f(val);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (o < r) acc = row_dot_acc(acc, q, s, o, m, k0, kc, lx, lane, q4);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float v = lanes16_sum(lacc, lid, acc);
    if (lane == 0 && o < r) {
        if (!q4) v *= s[o];
        dt1[o] = silu_f(v + bias[o]);
    }
}

__kernel void rglru_dt1(
    __global const float* vg, __global const float* conv_w, __global const float* conv_b, __global const float* c_state,
    __global const uchar* q, __global const float* s, __global const float* bias, __global float* dt1,
    int r, int m, int q4
) {
    __local float lx[1024];
    __local float lacc[64];
    rglru_dt1_body(vg, conv_w, conv_b, c_state, q, s, bias, dt1, r, m, q4, get_group_id(0), lx, lacc);
}

// RG-LRU dt2 = W·dt1 + b for 4 channels per group, then each channel's conv step and gated recurrence.
inline void rglru_dt2_rec_body(
    __global const float* dt1, __global const uchar* q, __global const float* s, __global const float* bias,
    __global const float* vg, __global const float* conv_w, __global const float* conv_b, __global float* c_state,
    __global const float* log_rate, __global float* h_state, __global float* y_rg, int m, int r, int q4,
    int vgi, __local float* lx, __local float* lacc
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int o = vgi * 4 + (lid >> 4);
    float acc = 0.0f;
    for (int k0 = 0; k0 < r; k0 += 1024) {
        int kc = min(1024, r - k0);
        for (int i = lid; i < kc; i += 64) lx[i] = ACT(dt1, k0 + i);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (o < m) acc = row_dot_acc(acc, q, s, o, r, k0, kc, lx, lane, q4);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float v = lanes16_sum(lacc, lid, acc);
    if (lane == 0 && o < m) {
        if (!q4) v *= s[o];
        float d2 = v + bias[o];
        int j = o;
        int cw = j * 4, cs = j * 3;
        float u = ACT(vg, j);
        float val = c_state[cs] * conv_w[cw] + c_state[cs + 1] * conv_w[cw + 1]
                  + c_state[cs + 2] * conv_w[cw + 2] + u * conv_w[cw + 3] + conv_b[j];
        float vc = silu_f(val);
        c_state[cs] = c_state[cs + 1];
        c_state[cs + 1] = c_state[cs + 2];
        c_state[cs + 2] = u;
        float dt = softplus_f(d2);
        float rate = softplus_f(log_rate[j]);
        float a = clamp(exp(-dt * rate), 1e-4f, 0.99995f);
        float om = fmax(1.0f - a * a, 1e-6f);
        float hn = a * h_state[j] + sqrt(om) * vc;
        h_state[j] = hn;
        y_rg[j] = hn * silu_f(ACT(vg, m + j));
    }
}

__kernel void rglru_dt2_rec(
    __global const float* dt1, __global const uchar* q, __global const float* s, __global const float* bias,
    __global const float* vg, __global const float* conv_w, __global const float* conv_b, __global float* c_state,
    __global const float* log_rate, __global float* h_state, __global float* y_rg, int m, int r, int q4
) {
    __local float lx[1024];
    __local float lacc[64];
    rglru_dt2_rec_body(dt1, q, s, bias, vg, conv_w, conv_b, c_state, log_rate, h_state, y_rg, m, r, q4, get_group_id(0), lx, lacc);
}

// One DeltaNet token per head (64-wide group): key conv step, alpha/beta gates from the normed input z, then
// the delta-rule state update, output RMS-norm and SiLU gate.
inline void deltanet_step_body(
    __global const float* qkv, __global const float* z,
    __global const float* conv_w, __global const float* conv_b, __global float* c_state,
    __global const float* alpha_w, __global const float* alpha_b, __global const float* beta_w, __global const float* beta_b,
    __global const float* gate, __global const float* out_norm_w, __global float* s_state, __global float* y_in,
    int inner, int hd, int d, int h, __local float* lq, __local float* lk, __local float* lred, __local float* lred2
) {
    int tid = get_local_id(0);

    float kv = 0.0f;
    if (tid < hd) {
        int j = h * hd + tid;
        int cw = j * 4, cs = j * 3;
        float kr = ACT(qkv, inner + j);
        float val = c_state[cs] * conv_w[cw] + c_state[cs + 1] * conv_w[cw + 1]
                  + c_state[cs + 2] * conv_w[cw + 2] + kr * conv_w[cw + 3] + conv_b[j];
        kv = silu_f(val);
        c_state[cs] = c_state[cs + 1];
        c_state[cs + 1] = c_state[cs + 2];
        c_state[cs + 2] = kr;
    }
    float pa = 0.0f, pb = 0.0f;
    for (int i = tid; i < d; i += 64) {
        float zi = ACT(z, i);
        pa += alpha_w[h * d + i] * zi;
        pb += beta_w[h * d + i] * zi;
    }
    lred[tid] = pa;
    lred2[tid] = pb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { lred[tid] += lred[tid + off]; lred2[tid] += lred2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float at = sigmoid_f(alpha_b[h] + lred[0]);
    float bt = sigmoid_f(beta_b[h] + lred2[0]);
    barrier(CLK_LOCAL_MEM_FENCE);

    float qv = (tid < hd) ? silu_f(ACT(qkv, h * hd + tid)) : 0.0f;
    float vv = (tid < hd) ? ACT(qkv, 2 * inner + h * hd + tid) : 0.0f;
    lred[tid] = qv * qv;
    lred2[tid] = kv * kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { lred[tid] += lred[tid + off]; lred2[tid] += lred2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float iq = 1.0f / fmax(sqrt(lred[0]), 1e-6f);
    float ik = 1.0f / fmax(sqrt(lred2[0]), 1e-6f);
    if (tid < hd) {
        lq[tid] = qv * iq;
        lk[tid] = kv * ik;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Lane tid owns state row tid, stored column-major (element (r, c) at c * hd + r) so that a column of the head's
    // rows is one contiguous access; the row is walked in 16-wide register chunks whose loads are in flight together.
    float dq = 0.0f;
    if (tid < hd) {
        __global float* col = s_state + h * hd * hd + tid;
        float r[16];
        float dk = 0.0f;
        for (int c0 = 0; c0 < hd; c0 += 16) {
            #pragma unroll
            for (int j = 0; j < 16; j++) r[j] = c0 + j < hd ? col[(c0 + j) * hd] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                if (c0 + j < hd) {
                    r[j] = r[j] * at;
                    dk += r[j] * lk[c0 + j];
                }
            }
            #pragma unroll
            for (int j = 0; j < 16; j++) if (c0 + j < hd) col[(c0 + j) * hd] = r[j];
        }
        float err = bt * (vv - dk);
        for (int c0 = 0; c0 < hd; c0 += 16) {
            #pragma unroll
            for (int j = 0; j < 16; j++) r[j] = c0 + j < hd ? col[(c0 + j) * hd] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                if (c0 + j < hd) {
                    r[j] = r[j] + err * lk[c0 + j];
                    dq += r[j] * lq[c0 + j];
                }
            }
            #pragma unroll
            for (int j = 0; j < 16; j++) if (c0 + j < hd) col[(c0 + j) * hd] = r[j];
        }
    }
    lred[tid] = dq * dq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_y = rsqrt(lred[0] / (float)hd + 1e-6f);
    if (tid < hd) {
        y_in[h * hd + tid] = (dq * inv_y * out_norm_w[tid]) * silu_f(ACT(gate, h * hd + tid));
    }
}

__kernel void deltanet_step(
    __global const float* qkv, __global const float* z,
    __global const float* conv_w, __global const float* conv_b, __global float* c_state,
    __global const float* alpha_w, __global const float* alpha_b, __global const float* beta_w, __global const float* beta_b,
    __global const float* gate, __global const float* out_norm_w, __global float* s_state, __global float* y_in,
    int inner, int hd, int d
) {
    __local float lq[64], lk[64], lred[64], lred2[64];
    deltanet_step_body(qkv, z, conv_w, conv_b, c_state, alpha_w, alpha_b, beta_w, beta_b, gate, out_norm_w, s_state, y_in,
                       inner, hd, d, get_group_id(0), lq, lk, lred, lred2);
}

// MoE router for the RMS-normed x (inv): top-2 experts of the biased logits; with store, their softmaxed weights
// and ids go to route_prob / route_idx.
inline int2 ffn_router(
    __global const float* x, float inv, __global const float* f_norm, __global const float* router_w, __global const float* exp_bias,
    __global int* route_idx, __global float* route_prob, int d, int n_exp, int store,
    __local float* lx, __local float* lacc, __local int* lsel
) {
    int lid = get_local_id(0);
    // Router logits into lacc[0..n_exp): up to 64 experts share the group's lanes (lpe lanes each, partial
    // sums reduced in local memory); beyond that each lane walks two experts serially.
    int lpe = 1;
    while (lpe * 2 * n_exp <= 64) lpe *= 2;
    int e_lane = lid / lpe, sub = lid - e_lane * lpe;
    float ra = 0.0f, rb = 0.0f;
    for (int k0 = 0; k0 < d; k0 += 1024) {
        int kc = min(1024, d - k0);
        for (int i = lid; i < kc; i += 64) lx[i] = ACT(x, k0 + i) * inv * f_norm[k0 + i];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (n_exp <= 64) {
            if (e_lane < n_exp) {
                // Loads 8 terms ahead of the (still sequential) sum, so they are in flight together.
                __global const float* row = router_w + e_lane * d + k0;
                int i = sub;
                for (; i + 7 * lpe < kc; i += 8 * lpe) {
                    float w[8], v[8];
                    #pragma unroll
                    for (int u = 0; u < 8; u++) { w[u] = row[i + u * lpe]; v[u] = lx[i + u * lpe]; }
                    #pragma unroll
                    for (int u = 0; u < 8; u++) ra += w[u] * v[u];
                }
                for (; i < kc; i += lpe) ra += row[i] * lx[i];
            }
        } else {
            if (lid < n_exp) {
                __global const float* row = router_w + lid * d + k0;
                for (int i = 0; i < kc; i++) ra += row[i] * lx[i];
            }
            if (lid + 64 < n_exp) {
                __global const float* row = router_w + (lid + 64) * d + k0;
                for (int i = 0; i < kc; i++) rb += row[i] * lx[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    lacc[lid] = ra;
    lacc[lid + 64] = rb;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n_exp <= 64) {
        for (int off = lpe >> 1; off > 0; off >>= 1) {
            if (sub < off) lacc[lid] += lacc[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float v = (sub == 0 && e_lane < n_exp) ? lacc[lid] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub == 0 && e_lane < n_exp) lacc[e_lane] = v + exp_bias[e_lane];
    } else {
        if (lid < n_exp) lacc[lid] += exp_bias[lid];
        if (lid + 64 < n_exp) lacc[lid + 64] += exp_bias[lid + 64];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int b0 = 0, b1 = 1;
        float s0 = -1e30f, s1 = -1e30f;
        for (int e = 0; e < n_exp; e++) {
            float v = lacc[e];
            if (v > s0) { s1 = s0; b1 = b0; s0 = v; b0 = e; }
            else if (v > s1) { s1 = v; b1 = e; }
        }
        lsel[0] = b0;
        lsel[1] = b1;
        if (store) {
            float mx = fmax(s0, s1);
            float p0 = exp(s0 - mx);
            float p1 = exp(s1 - mx);
            float inv_p = 1.0f / (p0 + p1 + 1e-9f);
            route_idx[0] = b0;
            route_idx[1] = b1;
            route_prob[0] = p0 * inv_p;
            route_prob[1] = p1 * inv_p;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int2 r = (int2)(lsel[0], lsel[1]);
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

// FFN up-projection for one token: RMS-norm, then (MoE) router + top-2 softmax, recomputed by every group and
// stored by group 0, then 4 SwiGLU outputs per group over [shared | expert e0 | expert e1]. n_exp = 0: dense FFN.
inline void ffn_up_body(
    __global const float* x, __global const float* f_norm, __global const float* router_w, __global const float* exp_bias,
    __global const uchar* sh_q, __global const float* sh_s, __global const uchar* ex_q, __global const float* ex_s,
    int ex_q_stride, int ex_s_stride, __global int* route_idx, __global float* route_prob,
    __global float* sh_mid, __global float* ex_m0, __global float* ex_m1,
    int h_sh, int h_ex, int d, int n_exp, int q4, int vg, __local float* lx, __local float* lacc, __local int* lsel
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    float inv = rms_inv64(x, d, lid, lacc);

    int2 e = n_exp > 0 ? ffn_router(x, inv, f_norm, router_w, exp_bias, route_idx, route_prob, d, n_exp, vg == 0, lx, lacc, lsel) : (int2)(0, 0);
    int e0 = e.x, e1 = e.y;

    int g = vg;
    int gs = (h_sh + 3) >> 2;
    int ge = (h_ex + 3) >> 2;
    __global const uchar* q = sh_q;
    __global const float* s = sh_s;
    __global float* dst = sh_mid;
    int rows = h_sh;
    if (g >= gs) {
        int second = (g >= gs + ge);
        int e = second ? e1 : e0;
        g -= second ? gs + ge : gs;
        q = ex_q + (long)e * ex_q_stride;
        s = ex_s + (long)e * ex_s_stride;
        dst = second ? ex_m1 : ex_m0;
        rows = h_ex;
    }
    int o = g * 4 + (lid >> 4);
    float ag = 0.0f, au = 0.0f;
    for (int k0 = 0; k0 < d; k0 += 1024) {
        int kc = min(1024, d - k0);
        for (int i = lid; i < kc; i += 64) lx[i] = ACT(x, k0 + i) * inv * f_norm[k0 + i];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (o < rows) {
            ag = row_dot_acc(ag, q, s, o, d, k0, kc, lx, lane, q4);
            au = row_dot_acc(au, q, s, rows + o, d, k0, kc, lx, lane, q4);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float gv = lanes16_sum(lacc, lid, ag);
    float vu = lanes16_sum(lacc, lid, au);
    if (lane == 0 && o < rows) {
        if (!q4) { gv *= s[o]; vu *= s[rows + o]; }
        dst[o] = silu_f(gv) * vu;
    }
}

__kernel void ffn_up(
    __global const float* x, __global const float* f_norm, __global const float* router_w, __global const float* exp_bias,
    __global const uchar* sh_q, __global const float* sh_s, __global const uchar* ex_q, __global const float* ex_s,
    int ex_q_stride, int ex_s_stride, __global int* route_idx, __global float* route_prob,
    __global float* sh_mid, __global float* ex_m0, __global float* ex_m1,
    int h_sh, int h_ex, int d, int n_exp, int q4
) {
    __local float lx[1024];
    __local float lacc[128];
    __local int lsel[2];
    ffn_up_body(x, f_norm, router_w, exp_bias, sh_q, sh_s, ex_q, ex_s, ex_q_stride, ex_s_stride, route_idx, route_prob,
                sh_mid, ex_m0, ex_m1, h_sh, h_ex, d, n_exp, q4, get_group_id(0), lx, lacc, lsel);
}

// MoE down-projection + combine for one token: x[o] += shared[o] + p0 * expert0[o] + p1 * expert1[o].
// 32 lanes (lid) per output o; with valid false the lanes still reach every barrier but write nothing.
inline void moe_dn_body(
    __global const uchar* sh_q, __global const float* sh_s,
    __global const uchar* ex_q, __global const float* ex_s,
    __global const int* route_idx, __global const float* route_prob,
    int ex_q_stride, int ex_s_stride,
    __global const float* sh_mid, __global const float* ex_m0, __global const float* ex_m1,
    __global float* x, int d, int h_sh, int h_ex, int q4, int o, int lid, int valid, __local float* lacc
) {
    volatile __global const int* ridx = (volatile __global const int*)route_idx;
    int e0 = ridx[0];
    int e1 = ridx[1];
    if (q4) {
        int nb_sh = h_sh >> 5;
        int nb_ex = h_ex >> 5;
        float s_sh = dot_q4_coop(sh_q + (long)o * (nb_sh << 4), sh_s + (long)o * nb_sh, sh_mid, h_sh, lid, lacc);
        float s_e0 = dot_q4_coop(ex_q + (long)e0 * ex_q_stride + (long)o * (nb_ex << 4), ex_s + (long)e0 * ex_s_stride + (long)o * nb_ex, ex_m0, h_ex, lid, lacc);
        float s_e1 = dot_q4_coop(ex_q + (long)e1 * ex_q_stride + (long)o * (nb_ex << 4), ex_s + (long)e1 * ex_s_stride + (long)o * nb_ex, ex_m1, h_ex, lid, lacc);
        if (lid == 0 && valid) x[o] = ACT(x, o) + (s_sh + ACT(route_prob, 0) * s_e0 + ACT(route_prob, 1) * s_e1);
    } else {
        __global const char* shq = (__global const char*)sh_q;
        __global const char* exq = (__global const char*)ex_q;
        float v_sh = dot_i8_vec4_coop(shq + o * h_sh, sh_mid, h_sh, lid, lacc);
        float v_e0 = dot_i8_vec4_coop(exq + e0 * ex_q_stride + o * h_ex, ex_m0, h_ex, lid, lacc);
        float v_e1 = dot_i8_vec4_coop(exq + e1 * ex_q_stride + o * h_ex, ex_m1, h_ex, lid, lacc);
        if (lid == 0 && valid) {
            float res = v_sh * sh_s[o]
                      + ACT(route_prob, 0) * (v_e0 * ex_s[e0 * ex_s_stride + o])
                      + ACT(route_prob, 1) * (v_e1 * ex_s[e1 * ex_s_stride + o]);
            x[o] = ACT(x, o) + res;
        }
    }
}

__kernel void moe_dn_combine(
    __global const uchar* sh_q, __global const float* sh_s,
    __global const uchar* ex_q, __global const float* ex_s,
    __global const int* route_idx, __global const float* route_prob,
    int ex_q_stride, int ex_s_stride,
    __global const float* sh_mid, __global const float* ex_m0, __global const float* ex_m1,
    __global float* x, int d, int h_sh, int h_ex, int q4
) {
    __local float lacc[32];
    int o = get_group_id(0);
    if (o >= d) return;
    moe_dn_body(sh_q, sh_s, ex_q, ex_s, route_idx, route_prob, ex_q_stride, ex_s_stride, sh_mid, ex_m0, ex_m1, x, d, h_sh, h_ex, q4,
                o, get_local_id(0), 1, lacc);
}

// ==================== ONE LAUNCH PER TOKEN (dense GQA models: Qwen2.5 / Llama / Mistral) ====================
// A persistent kernel: G work-groups of 256, all resident at once, run every phase of a decode step (embedding,
// per layer: norm+QKV, attention, output projection, norm+SwiGLU up, down projection; then LM head and argmax)
// and wait for each other between phases on a global counter. Launch overhead on Windows OpenCL (~35 us each)
// cost more than the GPU work of the ~125 small kernels this replaces. Values other groups wrote during the
// launch are read through volatile pointers, which bypass the non-coherent L1. A barrier that waits too long
// sets *err and lets every group through, so a device that cannot keep all groups resident fails fast
// instead of hanging (the engine's start-up self-test then keeps the multi-launch path).
#define MK_LX 5120
#define MK_SPIN (1 << 18)
#define VLD(p, i) (((volatile __global const float*)(p))[i])

inline void mk_sync(volatile __global int* bar, int target, volatile __global int* err) {
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (get_local_id(0) == 0) {
        mem_fence(CLK_GLOBAL_MEM_FENCE);
        atomic_inc(bar);
        int spins = 0;
        // Waiting groups poll with plain (L1-bypassing) loads and back off, so they leave the memory system to the
        // groups still working.
        while (bar[0] < target && !err[0]) {
#ifdef ARCHIPIELAGO_NV
            __asm__ volatile("nanosleep.u32 32;");
#endif
            if (++spins > MK_SPIN) err[0] = 1;
        }
        mem_fence(CLK_GLOBAL_MEM_FENCE);
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

// lx[0..n) = x, RMS-normed and scaled by w when use_w.
inline void mk_load(__global const float* x, __global const float* w, int use_w, int n, __local float* lx, __local float* lred) {
    int lid = get_local_id(0);
    float inv = 1.0f;
    if (use_w) {
        float s = 0.0f;
        for (int i = lid; i < n; i += 256) { float v = VLD(x, i); s += v * v; }
#ifdef ARCHIPIELAGO_NV
        float ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        if ((lid & 31) == 0) lred[lid >> 5] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = lred[0] + lred[1] + lred[2] + lred[3] + lred[4] + lred[5] + lred[6] + lred[7];
        inv = rsqrt(tot / (float)n + 1e-6f);
#else
        lred[lid] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 128; off > 0; off >>= 1) {
            if (lid < off) lred[lid] += lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        inv = rsqrt(lred[0] / (float)n + 1e-6f);
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
    }
    for (int i = lid; i < n; i += 256) lx[i] = use_w ? VLD(x, i) * inv * w[i] : VLD(x, i);
    barrier(CLK_LOCAL_MEM_FENCE);
}

#ifdef ARCHIPIELAGO_NV
// Quantizes x[0..n) (RMS-normed by w when use_w) directly into Q8_1 blocks (32 int8 + 1 float scale)
// using warp-shuffle reductions. Requires n % 32 == 0.
inline void mk_load_q8(__global const float* x, __global const float* w, int use_w, int n,
                       __local int* lxq, __local float* lxs, __local float* lred) {
    int lid = get_local_id(0);
    float inv = 1.0f;
    if (use_w) {
        float s = 0.0f;
        for (int i = lid; i < n; i += 256) { float v = VLD(x, i); s += v * v; }
        float ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
        if ((lid & 31) == 0) lred[lid >> 5] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = lred[0] + lred[1] + lred[2] + lred[3] + lred[4] + lred[5] + lred[6] + lred[7];
        inv = rsqrt(tot / (float)n + 1e-6f);
    }
    int nb = n >> 5;
    int warp = lid >> 5, lane = lid & 31;
    __local char* lxc = (__local char*)lxq;
    for (int b = warp; b < nb; b += 8) {
        int idx = (b << 5) + lane;
        float v = use_w ? VLD(x, idx) * inv * w[idx] : VLD(x, idx);
        float am = fabs(v), tm;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        float inv_a = am > 0.0f ? (127.0f / am) : 0.0f;
        lxc[idx] = convert_char_sat_rte(v * inv_a);
        if (lane == 0) lxs[b] = am * (1.0f / 127.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Quantizes attention output directly into Q8_1 blocks (lxq, lxs) without touching float lx.
inline void mk_attn_combine_q8(__global const float* part, int n_q, int nc, int hd, __local int* lxq, __local float* lxs) {
    int lid = get_local_id(0);
    int d = n_q * hd;
    int nb = d >> 5;
    int warp = lid >> 5, lane = lid & 31;
    __local char* lxc = (__local char*)lxq;
    for (int b = warp; b < nb; b += 8) {
        int i = (b << 5) + lane;
        int h = i / hd, j = i - h * hd;
        __global const float* pp = part + (long)h * nc * (hd + 2);
        float m = -1e30f;
        for (int c = 0; c < nc; c++) m = fmax(m, VLD(pp, c * (hd + 2)));
        float num = 0.0f, den = 0.0f;
        for (int c = 0; c < nc; c++) {
            float w = exp(VLD(pp, c * (hd + 2)) - m);
            den = fma(w, VLD(pp, c * (hd + 2) + 1), den);
            num = fma(w, VLD(pp, c * (hd + 2) + 2 + j), num);
        }
        float v = num / (den + 1e-9f);
        float am = fabs(v), tm;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(am)); am = fmax(am, tm);
        float inv_a = am > 0.0f ? (127.0f / am) : 0.0f;
        lxc[i] = convert_char_sat_rte(v * inv_a);
        if (lane == 0) lxs[b] = am * (1.0f / 127.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// 4-lane warp-shuffle reduction (64 rows per 256-thread block, 0% idle lanes when nb % 4 == 0, e.g. d=896 -> nb=28).
inline float lanes4_sum(float acc) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    return acc;
}

// 8-lane warp-shuffle reduction (32 rows per 256-thread block, 8 lanes x 16B = 128B cache line).
inline float lanes8_sum(float acc) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(acc)); acc += t;
    return acc;
}

// 128-bit cache-streaming Q4_0 x Q8_1 dp4a GEMV: adapts 4 lanes/row (64 rows/block) for nb < 64
// and 8 lanes/row (32 rows/block) for wide k (e.g. down_proj).
inline void mk_gemv_q4_dp4a(__global const uchar* q, __global const float* s, __global const float* b, int has_b,
                            int m, int k, int add, __global float* y, __local const int* lxq, __local const float* lxs,
                            int G) {
    int lid = get_local_id(0);
    int nb = k >> 5;
    __local const int4* lxq4 = (__local const int4*)lxq;
    const uint M = 0x0F0F0F0Fu;
    if (nb < 64 && m >= G * 32) {
        int wid = lid >> 2, lane = lid & 3;
        for (int r0 = get_group_id(0) * 64; r0 < m; r0 += G * 64) {
            int o = r0 + wid;
            float acc = 0.0f;
            if (o < m) {
                __global const uint4* rq = (__global const uint4*)(q + (long)o * (nb << 4));
                __global const ushort* rs = (__global const ushort*)s + (long)o * nb;
                for (int bi = lane; bi < nb; bi += 4) {
                    uint4 w = ld_nc_u4(rq + bi);
                    float sw = ld_cs_f16(rs + bi);
                    int4 x_lo = lxq4[bi << 1];
                    int4 x_hi = lxq4[(bi << 1) + 1];
                    float sx = lxs[bi];
                    int is = 0;
                    is = dp4a(nib_s8(w.x & M), x_lo.x, is);
                    is = dp4a(nib_s8(w.y & M), x_lo.y, is);
                    is = dp4a(nib_s8(w.z & M), x_lo.z, is);
                    is = dp4a(nib_s8(w.w & M), x_lo.w, is);
                    is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
                    is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
                    is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
                    is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
                    acc = fma((float)is, sw * sx, acc);
                }
            }
            float v = lanes4_sum(acc);
            if (lane == 0 && o < m) {
                if (has_b) v += b[o];
                if (add) v = VLD(y, o) + v;
                y[o] = v;
            }
        }
        return;
    }
    int wid = lid >> 3, lane = lid & 7;
    for (int r0 = get_group_id(0) * 32; r0 < m; r0 += G * 32) {
        int o = r0 + wid;
        float acc = 0.0f;
        if (o < m) {
            __global const uint4* rq = (__global const uint4*)(q + (long)o * (nb << 4));
            __global const ushort* rs = (__global const ushort*)s + (long)o * nb;
            for (int bi = lane; bi < nb; bi += 8) {
                uint4 w = ld_nc_u4(rq + bi);
                float sw = ld_cs_f16(rs + bi);
                int4 x_lo = lxq4[bi << 1];
                int4 x_hi = lxq4[(bi << 1) + 1];
                float sx = lxs[bi];
                int is = 0;
                is = dp4a(nib_s8(w.x & M), x_lo.x, is);
                is = dp4a(nib_s8(w.y & M), x_lo.y, is);
                is = dp4a(nib_s8(w.z & M), x_lo.z, is);
                is = dp4a(nib_s8(w.w & M), x_lo.w, is);
                is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
                is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
                is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
                is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
                acc = fma((float)is, sw * sx, acc);
            }
        }
        float v = lanes8_sum(acc);
        if (lane == 0 && o < m) {
            if (has_b) v += b[o];
            if (add) v = VLD(y, o) + v;
            y[o] = v;
        }
    }
}

// 128-bit cache-streaming Q4_0 x Q8_1 dp4a SwiGLU up-projection: 4 lanes/row (64 rows/block) when nb < 64.
inline void mk_up_q4_dp4a(__global const uchar* q, __global const float* s, int h, int k, __global float* mid,
                          __local const int* lxq, __local const float* lxs, int G) {
    int lid = get_local_id(0);
    int nb = k >> 5;
    __local const int4* lxq4 = (__local const int4*)lxq;
    const uint M = 0x0F0F0F0Fu;
    int wid = lid >> 2, lane = lid & 3;
    for (int r0 = get_group_id(0) * 64; r0 < h; r0 += G * 64) {
        int o = r0 + wid;
        float ag = 0.0f, au = 0.0f;
        if (o < h) {
            __global const uint4* rqg = (__global const uint4*)(q + (long)o * (nb << 4));
            __global const ushort* rsg = (__global const ushort*)s + (long)o * nb;
            __global const uint4* rqu = (__global const uint4*)(q + (long)(h + o) * (nb << 4));
            __global const ushort* rsu = (__global const ushort*)s + (long)(h + o) * nb;
            for (int bi = lane; bi < nb; bi += 4) {
                int4 x_lo = lxq4[bi << 1];
                int4 x_hi = lxq4[(bi << 1) + 1];
                float sx = lxs[bi];
                {
                    uint4 w = ld_nc_u4(rqg + bi);
                    float sw = ld_cs_f16(rsg + bi);
                    int is = 0;
                    is = dp4a(nib_s8(w.x & M), x_lo.x, is);
                    is = dp4a(nib_s8(w.y & M), x_lo.y, is);
                    is = dp4a(nib_s8(w.z & M), x_lo.z, is);
                    is = dp4a(nib_s8(w.w & M), x_lo.w, is);
                    is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
                    is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
                    is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
                    is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
                    ag = fma((float)is, sw * sx, ag);
                }
                {
                    uint4 w = ld_nc_u4(rqu + bi);
                    float sw = ld_cs_f16(rsu + bi);
                    int is = 0;
                    is = dp4a(nib_s8(w.x & M), x_lo.x, is);
                    is = dp4a(nib_s8(w.y & M), x_lo.y, is);
                    is = dp4a(nib_s8(w.z & M), x_lo.z, is);
                    is = dp4a(nib_s8(w.w & M), x_lo.w, is);
                    is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
                    is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
                    is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
                    is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
                    au = fma((float)is, sw * sx, au);
                }
            }
        }
        float vg = lanes4_sum(ag);
        float vu = lanes4_sum(au);
        if (lane == 0 && o < h) mid[o] = silu_f(vg) * vu;
    }
}
#endif

// y[o] = W[o].lx (+ b[o]) (+ y[o] when add) for o < m; 16 rows per group per pass, groups strided.
inline void mk_gemv(__global const uchar* q, __global const float* s, __global const float* b, int has_b, int m, int k, int q4,
                    int add, __global float* y, __local const float* lx, __local float* lacc, int G) {
    int lid = get_local_id(0), lane = lid & 15;
    for (int r0 = get_group_id(0) * 16; r0 < m; r0 += G * 16) {
        int o = r0 + (lid >> 4);
        float acc = o < m ? row_dot_acc(0.0f, q, s, o, k, 0, k, lx, lane, q4) : 0.0f;
        float v = lanes16_sum(lacc, lid, acc);
        if (lane == 0 && o < m) {
            if (!q4) v *= s[o];
            if (has_b) v += b[o];
            if (add) v = VLD(y, o) + v;
            y[o] = v;
        }
    }
}

// mid[o] = SiLU(gate_o.lx) * (up_o.lx), gate rows [0, h) and up rows [h, 2h) of one matrix.
inline void mk_up(__global const uchar* q, __global const float* s, int h, int k, int q4, __global float* mid,
                  __local const float* lx, __local float* lacc, int G) {
    int lid = get_local_id(0), lane = lid & 15;
    for (int r0 = get_group_id(0) * 16; r0 < h; r0 += G * 16) {
        int o = r0 + (lid >> 4);
        float ag = 0.0f, au = 0.0f;
        if (o < h) {
            ag = row_dot_acc(0.0f, q, s, o, k, 0, k, lx, lane, q4);
            au = row_dot_acc(0.0f, q, s, h + o, k, 0, k, lx, lane, q4);
        }
        float vg = lanes16_sum(lacc, lid, ag);
        float vu = lanes16_sum(lacc, lid, au);
        if (lane == 0 && o < h) {
            if (!q4) { vg *= s[o]; vu *= s[h + o]; }
            mid[o] = silu_f(vg) * vu;
        }
    }
}

// Split-sequence attention ("flash decoding"). Unit (h, ch) covers positions [ch*span, ch*span + span) of query head
// h at position pos and stores its unnormalized partial (running max, sum of exponentials, sum of weighted values)
// in part + (h*nc + ch)*(hd + 2); mk_attn_combine merges the chunks. Spreading n_q*nc units over every group keeps
// all of them busy (n_q alone is often smaller than the group count), and the 256 lanes share the value sum
// (256/hd position slices, reduced at the end) instead of hd lanes walking the whole history alone.
inline void mk_attn_part(int h, int ch, int nc, __global const float* qb, __global const float* kb, __global const float* vb,
                         __global const float* cos_tab, __global const float* sin_tab, __global half* kc, __global half* vc,
                         int pos, int max_ctx, int n_q, int n_kv, int hd, __global float* part,
                         __local float* sc, __local float* qh, __local float* kcur, __local float* vcur, __local half* hcur, __local float* lred) {
    int lid = get_local_id(0);
    int half_d = hd >> 1, seq_len = pos + 1;
    int group = n_q / n_kv;
    int kh = h / group;
    int span = (seq_len + nc - 1) / nc;
    int cb = ch * span, ce = min(seq_len, cb + span);
    int has_cur = cb <= pos && pos < ce;
    int qbase = h * hd, kbase = kh * hd, c_off = (kh * max_ctx + pos) * hd;
    for (int j = lid; j < half_d; j += 256) {
        float c = cos_tab[pos * half_d + j], s = sin_tab[pos * half_d + j];
        float x0 = VLD(qb, qbase + j), x1 = VLD(qb, qbase + half_d + j);
        qh[j] = x0 * c - x1 * s;
        qh[half_d + j] = x0 * s + x1 * c;
        if (has_cur) {
            float k0 = VLD(kb, kbase + j), k1 = VLD(kb, kbase + half_d + j);
            vstore_half(k0 * c - k1 * s, j, hcur);
            vstore_half(k0 * s + k1 * c, half_d + j, hcur);
        }
    }
    if (has_cur) for (int j = lid; j < hd; j += 256) vstore_half(VLD(vb, kbase + j), hd + j, hcur);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (has_cur) {
        for (int j = lid; j < hd; j += 256) {
            float kv = vload_half(j, hcur), vv = vload_half(hd + j, hcur);
            kcur[j] = kv;
            vcur[j] = vv;
            if (h % group == 0) {
                vstore_half(kv, c_off + j, kc);
                vstore_half(vv, c_off + j, vc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sqrt_d = rsqrt((float)hd);
    int kc_base = kh * max_ctx * hd, hd4 = hd >> 2;
    int ns = 256 / hd, sl = lid / hd, j = lid - sl * hd; // value slices: lane (sl, j) sums positions sl, sl+ns, ...
    float run_max = -1e30f, run_sum = 0.0f, acc = 0.0f;
    for (int t0 = cb; t0 < ce; t0 += GQA_TILE) {
        int t1 = min(ce, t0 + GQA_TILE);
        if (t0 > cb) barrier(CLK_LOCAL_MEM_FENCE);
        float lmax = -1e30f;
        for (int t = t0 + lid; t < t1; t += 256) {
            __global const half* kt = kc + kc_base + t * hd;
            float4 d4 = (float4)(0.0f);
            for (int j4 = 0; j4 < hd4; j4++) {
                int jj = j4 << 2;
                float4 kv = t == pos ? (float4)(kcur[jj], kcur[jj + 1], kcur[jj + 2], kcur[jj + 3]) : vload_half4(j4, kt);
                d4 = fma((float4)(qh[jj], qh[jj + 1], qh[jj + 2], qh[jj + 3]), kv, d4);
            }
            float sv = ((d4.x + d4.y) + (d4.z + d4.w)) * inv_sqrt_d;
            sc[t - t0] = sv;
            lmax = fmax(lmax, sv);
        }
        lred[lid] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 128; off > 0; off >>= 1) {
            if (lid < off && lred[lid + off] > lred[lid]) lred[lid] = lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float max_s = fmax(run_max, lred[0]);
        barrier(CLK_LOCAL_MEM_FENCE);
        float lsum = 0.0f;
        for (int t = t0 + lid; t < t1; t += 256) {
            float e = exp(sc[t - t0] - max_s);
            sc[t - t0] = e;
            lsum += e;
        }
        lred[lid] = lsum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 128; off > 0; off >>= 1) {
            if (lid < off) lred[lid] += lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float rescale = exp(run_max - max_s);
        run_sum = run_sum * rescale + lred[0];
        run_max = max_s;
        acc *= rescale;
        if (sl < ns) {
            for (int t = t0 + sl; t < t1; t += ns) {
                float v = t == pos ? vcur[j] : vload_half(kc_base + t * hd + j, vc);
                acc = fma(sc[t - t0], v, acc);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    lred[lid] = sl < ns ? acc : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    __global float* pp = part + (long)(h * nc + ch) * (hd + 2);
    if (lid < hd) {
        float s = 0.0f;
        for (int q = 0; q < ns; q++) s += lred[q * hd + lid];
        pp[2 + lid] = s;
    }
    if (lid == 0) { pp[0] = run_max; pp[1] = run_sum; }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Like mk_attn_part, but unit (kh, ch) serves every query head of KV head kh, so each K/V row of the chunk is read
// by one group (from L1 after the first head) instead of by `group` groups. The whole chunk is one softmax tile:
// gqa_token picks nc so that group * span <= MK_LX. Partials land where mk_attn_combine expects them.
inline void mk_attn_kvpart(int kh, int ch, int nc, __global const float* qb, __global const float* kb, __global const float* vb,
                           __global const float* cos_tab, __global const float* sin_tab, __global half* kc, __global half* vc,
                           int pos, int max_ctx, int n_q, int n_kv, int hd, __global float* part,
                           __local float* sc, __local float* qg, __local float* kcur, __local float* vcur, __local half* hcur,
                           __local float* lred, __local float* hm) {
    int lid = get_local_id(0);
    int half_d = hd >> 1, seq_len = pos + 1;
    int group = n_q / n_kv;
    int span = (seq_len + nc - 1) / nc;
    int cb = ch * span, ce = min(seq_len, cb + span), n = max(ce - cb, 0);
    int has_cur = cb <= pos && pos < ce;
    for (int i = lid; i < group * half_d; i += 256) {
        int hh = i / half_d, j = i - hh * half_d, qbase = (kh * group + hh) * hd;
        float cs = cos_tab[pos * half_d + j], sn = sin_tab[pos * half_d + j];
        float x0 = VLD(qb, qbase + j), x1 = VLD(qb, qbase + half_d + j);
        qg[hh * hd + j] = x0 * cs - x1 * sn;
        qg[hh * hd + half_d + j] = x0 * sn + x1 * cs;
    }
    int kbase = kh * hd, c_off = (kh * max_ctx + pos) * hd;
    if (has_cur) {
        for (int j = lid; j < half_d; j += 256) {
            float cs = cos_tab[pos * half_d + j], sn = sin_tab[pos * half_d + j];
            float k0 = VLD(kb, kbase + j), k1 = VLD(kb, kbase + half_d + j);
            vstore_half(k0 * cs - k1 * sn, j, hcur);
            vstore_half(k0 * sn + k1 * cs, half_d + j, hcur);
        }
        for (int j = lid; j < hd; j += 256) vstore_half(VLD(vb, kbase + j), hd + j, hcur);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (has_cur) {
        for (int j = lid; j < hd; j += 256) {
            float kv = vload_half(j, hcur), vv = vload_half(hd + j, hcur);
            kcur[j] = kv;
            vcur[j] = vv;
            vstore_half(kv, c_off + j, kc);
            vstore_half(vv, c_off + j, vc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sqrt_d = rsqrt((float)hd);
    int kc_base = kh * max_ctx * hd, hd4 = hd >> 2;
    // Scores: each lane owns position(s) t, loads K[t] ONCE into registers, and dots against all `group` heads!
    for (int t_off = lid; t_off < n; t_off += 256) {
        int t = cb + t_off;
        __global const half* kt = kc + kc_base + t * hd;
        float4 d4[16];
        int g_lim = min(group, 16);
        for (int hh = 0; hh < g_lim; hh++) d4[hh] = (float4)(0.0f);
        for (int j4 = 0; j4 < hd4; j4++) {
            int jj = j4 << 2;
            float4 kv = t == pos ? (float4)(kcur[jj], kcur[jj + 1], kcur[jj + 2], kcur[jj + 3]) : vload_half4(j4, kt);
            for (int hh = 0; hh < g_lim; hh++) {
                d4[hh] = fma(vload4(j4, qg + hh * hd), kv, d4[hh]);
            }
        }
        for (int hh = 0; hh < g_lim; hh++) {
            sc[hh * n + t_off] = ((d4[hh].x + d4[hh].y) + (d4[hh].z + d4[hh].w)) * inv_sqrt_d;
        }
        for (int hh = 16; hh < group; hh++) {
            float4 ds = (float4)(0.0f);
            for (int j4 = 0; j4 < hd4; j4++) {
                int jj = j4 << 2;
                float4 kv = t == pos ? (float4)(kcur[jj], kcur[jj + 1], kcur[jj + 2], kcur[jj + 3]) : vload_half4(j4, kt);
                ds = fma(vload4(j4, qg + hh * hd), kv, ds);
            }
            sc[hh * n + t_off] = ((ds.x + ds.y) + (ds.z + ds.w)) * inv_sqrt_d;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Per-head max and sum of exponentials: 8 heads per pass, 32 lanes per head.
    int w = lid >> 5, k = lid & 31;
    for (int hp = 0; hp < group; hp += 8) {
        int hh = hp + w, on = hh < group;
        float mx = -1e30f;
        if (on) for (int t = k; t < n; t += 32) mx = fmax(mx, sc[hh * n + t]);
#ifdef ARCHIPIELAGO_NV
        float tm;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(mx)); mx = fmax(mx, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(mx)); mx = fmax(mx, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(mx)); mx = fmax(mx, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(mx)); mx = fmax(mx, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(mx)); mx = fmax(mx, tm);
        float m = mx;
#else
        lred[lid] = mx;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (k < off) lred[lid] = fmax(lred[lid], lred[lid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float m = lred[w << 5];
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
        float sm = 0.0f;
        if (on) for (int t = k; t < n; t += 32) { float e = exp(sc[hh * n + t] - m); sc[hh * n + t] = e; sm += e; }
#ifdef ARCHIPIELAGO_NV
        float ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(sm)); sm += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(sm)); sm += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(sm)); sm += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(sm)); sm += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(sm)); sm += ts;
        if (on && k == 0) { hm[2 * hh] = m; hm[2 * hh + 1] = sm; }
#else
        lred[lid] = sm;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (k < off) lred[lid] += lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (on && k == 0) { hm[2 * hh] = m; hm[2 * hh + 1] = lred[lid]; }
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Value accumulation: each lane owns dimension j (vectorized over hd), loads V[t, j] ONCE, and updates ALL group heads!
    // When group <= 16, 4 position slices (256 / hd) share the loop in parallel!
    int ns = min(256 / hd, 4);
    int sl = lid / hd, j = lid - sl * hd;
    if (group <= 16 && hd <= 128 && ns >= 1 && (ns * hd) <= 256) {
        float acc[16];
        for (int hh = 0; hh < group; hh++) acc[hh] = 0.0f;
        if (sl < ns) {
            for (int t = sl; t < n; t += ns) {
                int tt = cb + t;
                float vv = tt == pos ? vcur[j] : vload_half(kc_base + tt * hd + j, vc);
                for (int hh = 0; hh < group; hh++) {
                    acc[hh] = fma(sc[hh * n + t], vv, acc[hh]);
                }
            }
        }
        for (int hh = 0; hh < group; hh++) {
            lred[lid] = sl < ns ? acc[hh] : 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < hd) {
                float s = 0.0f;
                for (int q = 0; q < ns; q++) s += lred[q * hd + lid];
                __global float* pp = part + (long)((kh * group + hh) * nc + ch) * (hd + 2);
                pp[2 + lid] = s;
                if (lid == 0) { pp[0] = n > 0 ? hm[2 * hh] : -1e30f; pp[1] = n > 0 ? hm[2 * hh + 1] : 0.0f; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    } else {
        for (int o = lid; o < group * hd; o += 256) {
            int hh = o / hd, jj = o - hh * hd;
            __local const float* pr = sc + hh * n;
            float a = 0.0f;
            for (int t = 0; t < n; t++) {
                int tt = cb + t;
                float v = tt == pos ? vcur[jj] : vload_half(kc_base + tt * hd + jj, vc);
                a = fma(pr[t], v, a);
            }
            __global float* pp = part + (long)((kh * group + hh) * nc + ch) * (hd + 2);
            pp[2 + jj] = a;
            if (jj == 0) { pp[0] = n > 0 ? hm[2 * hh] : -1e30f; pp[1] = n > 0 ? hm[2 * hh + 1] : 0.0f; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// lx[0..n_q*hd) = attention output, merging the nc chunk partials of every head.
inline void mk_attn_combine(__global const float* part, int n_q, int nc, int hd, __local float* lx) {
    for (int i = get_local_id(0); i < n_q * hd; i += 256) {
        int h = i / hd, j = i - h * hd;
        __global const float* pp = part + (long)h * nc * (hd + 2);
        float m = -1e30f;
        for (int c = 0; c < nc; c++) m = fmax(m, VLD(pp, c * (hd + 2)));
        float num = 0.0f, den = 0.0f;
        for (int c = 0; c < nc; c++) {
            float w = exp(VLD(pp, c * (hd + 2)) - m);
            den = fma(w, VLD(pp, c * (hd + 2) + 1), den);
            num = fma(w, VLD(pp, c * (hd + 2) + 2 + j), num);
        }
        lx[i] = num / (den + 1e-9f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
// offs: 17 ints per layer, byte offsets into wq / float offsets into wf (-1: no bias):
// q.q q.s q.b k.q k.s k.b v.q v.s v.b out.q out.s up.q up.s down.q down.s m_norm f_norm.
#ifndef ARCHIPIELAGO_HYB_ONLY
__kernel void gqa_token(
    __global const char* emb_q, __global const float* emb_s, int tok_id, __global int* top_tok,
    __global const uchar* wq, __global const float* wf, __global const int* offs,
    __global half* k_cache, __global half* v_cache, int kv_stride, int cur_pos, int max_ctx,
    __global const float* cos_tab, __global const float* sin_tab,
    __global const float* norm_w, __global const uchar* head_q, __global const float* head_s,
    __global float* x, __global float* qb, __global float* kb, __global float* vb, __global float* yb, __global float* mid,
    __global float* logits, __global float* part_v, __global int* part_i,
    volatile __global int* bar, int bar_base, volatile __global int* err,
    int n_layers, int d, int n_q, int n_kv, int hd, int h_sh, int vocab, int q4, int do_head
) {
#if defined(ARCHIPIELAGO_NV) && defined(ARCHIPIELAGO_GQA_Q4_DP4A)
#define MK_SC 2048
    __local int4 lx_buf[MK_SC / 4];
    __local float* lx = (__local float*)lx_buf;
    __local int* lxq = (__local int*)lx_buf;
    __local float* lxs = lx + (MK_LX / 4);
#else
#define MK_SC MK_LX
    __local int4 lx_buf[MK_LX / 4];
    __local float* lx = (__local float*)lx_buf;
#endif
    __local float lacc[256];
    __local float qh[128], kcur[128], vcur[128];
    __local float qg[1024], hm[128];
    __local ushort hraw[256];
    __local int lidx[256];
    __local half* hcur = (__local half*)hraw;
    int G = get_num_groups(0), g = get_group_id(0), lid = get_local_id(0);
    int ns = 0;
    int tok = tok_id >= 0 ? tok_id : top_tok[0];
    for (int j = g * 256 + lid; j < d; j += G * 256) x[j] = ((float)emb_q[(long)tok * d + j]) * emb_s[tok];
    mk_sync(bar, bar_base + (++ns) * G, err);
    int kv_dim = n_kv * hd;
    int pos = cur_pos; // < max_ctx: the host refuses longer sequences
    for (int l = 0; l < n_layers; l++) {
        __global const int* o = offs + l * 17;
#if defined(ARCHIPIELAGO_NV) && defined(ARCHIPIELAGO_GQA_Q4_DP4A)
        mk_load_q8(x, wf + o[15], 1, d, lxq, lxs, lacc);
        mk_gemv_q4_dp4a(wq + o[0], wf + o[1], wf + max(o[2], 0), o[2] >= 0, d, d, 0, qb, lxq, lxs, G);
        mk_gemv_q4_dp4a(wq + o[3], wf + o[4], wf + max(o[5], 0), o[5] >= 0, kv_dim, d, 0, kb, lxq, lxs, G);
        mk_gemv_q4_dp4a(wq + o[6], wf + o[7], wf + max(o[8], 0), o[8] >= 0, kv_dim, d, 0, vb, lxq, lxs, G);
#else
        mk_load(x, wf + o[15], 1, d, lx, lacc);
        mk_gemv(wq + o[0], wf + o[1], wf + max(o[2], 0), o[2] >= 0, d, d, q4, 0, qb, lx, lacc, G);
        mk_gemv(wq + o[3], wf + o[4], wf + max(o[5], 0), o[5] >= 0, kv_dim, d, q4, 0, kb, lx, lacc, G);
        mk_gemv(wq + o[6], wf + o[7], wf + max(o[8], 0), o[8] >= 0, kv_dim, d, q4, 0, vb, lx, lacc, G);
#endif
        mk_sync(bar, bar_base + (++ns) * G, err);
        // Chunks per head: about one unit per group (shared-KV) or two (per query head), each at least 32 / 64 positions.
        int grp = n_q / n_kv, cap = vocab / (n_q * (hd + 2)); // partials live in logits (free until the LM head)
        // Shared-KV units need group * span <= MK_SC scores in local memory and group * hd <= 1024 query values.
        int need = (grp * (pos + 1) + MK_SC - 1) / MK_SC;
        int nc;
        if (grp * hd <= 1024 && grp <= 64 && need <= cap) {
            nc = clamp(max(need, min((G + n_kv - 1) / n_kv, (pos + 32) / 32)), 1, cap);
            for (int u = g; u < n_kv * nc; u += G)
                mk_attn_kvpart(u / nc, u % nc, nc, qb, kb, vb, cos_tab, sin_tab, k_cache + (long)l * kv_stride, v_cache + (long)l * kv_stride,
                               pos, max_ctx, n_q, n_kv, hd, logits, lx, qg, kcur, vcur, hcur, lacc, hm);
        } else {
            nc = clamp(min((2 * G + n_q - 1) / n_q, (pos + 64) / 64), 1, cap);
            for (int u = g; u < n_q * nc; u += G)
                mk_attn_part(u / nc, u % nc, nc, qb, kb, vb, cos_tab, sin_tab, k_cache + (long)l * kv_stride, v_cache + (long)l * kv_stride,
                             pos, max_ctx, n_q, n_kv, hd, logits, lx, qh, kcur, vcur, hcur, lacc);
        }
        mk_sync(bar, bar_base + (++ns) * G, err);
#if defined(ARCHIPIELAGO_NV) && defined(ARCHIPIELAGO_GQA_Q4_DP4A)
        mk_attn_combine_q8(logits, n_q, nc, hd, lxq, lxs);
        mk_gemv_q4_dp4a(wq + o[9], wf + o[10], wf, 0, d, d, 1, x, lxq, lxs, G);
        mk_sync(bar, bar_base + (++ns) * G, err);
        mk_load_q8(x, wf + o[16], 1, d, lxq, lxs, lacc);
        mk_up_q4_dp4a(wq + o[11], wf + o[12], h_sh, d, mid, lxq, lxs, G);
        mk_sync(bar, bar_base + (++ns) * G, err);
        mk_load_q8(mid, wf, 0, h_sh, lxq, lxs, lacc);
        mk_gemv_q4_dp4a(wq + o[13], wf + o[14], wf, 0, d, h_sh, 1, x, lxq, lxs, G);
#else
        mk_attn_combine(logits, n_q, nc, hd, lx);
        mk_gemv(wq + o[9], wf + o[10], wf, 0, d, d, q4, 1, x, lx, lacc, G);
        mk_sync(bar, bar_base + (++ns) * G, err);
        mk_load(x, wf + o[16], 1, d, lx, lacc);
        mk_up(wq + o[11], wf + o[12], h_sh, d, q4, mid, lx, lacc, G);
        mk_sync(bar, bar_base + (++ns) * G, err);
        mk_load(mid, wf, 0, h_sh, lx, lacc);
        mk_gemv(wq + o[13], wf + o[14], wf, 0, d, h_sh, q4, 1, x, lx, lacc, G);
#endif
        mk_sync(bar, bar_base + (++ns) * G, err);
    }
    if (!do_head) return;
    // Fused LM head + greedy argmax: do_head == 1 skips global logits stores (saves 1.2 MB VRAM traffic + 1 grid barrier);
    // do_head == 2 also writes logits[o] for callers that need the full logit vector.
    float bv = -1e30f;
    int bi = 0x7fffffff;
#if defined(ARCHIPIELAGO_NV) && defined(ARCHIPIELAGO_GQA_Q4_DP4A)
    int wid = lid >> 2, lane = lid & 3;
    mk_load_q8(x, norm_w, 1, d, lxq, lxs, lacc);
    int nb = d >> 5;
    __local const int4* lxq4 = (__local const int4*)lxq;
    const uint M = 0x0F0F0F0Fu;
    for (int r0 = g * 64; r0 < vocab; r0 += G * 64) {
        int o = r0 + wid;
        float acc = 0.0f;
        if (o < vocab) {
            __global const uint4* rq = (__global const uint4*)(head_q + (long)o * (nb << 4));
            __global const ushort* rs = (__global const ushort*)head_s + (long)o * nb;
            for (int bi_k = lane; bi_k < nb; bi_k += 4) {
                uint4 w = ld_nc_u4(rq + bi_k);
                float sw = ld_cs_f16(rs + bi_k);
                int4 x_lo = lxq4[bi_k << 1];
                int4 x_hi = lxq4[(bi_k << 1) + 1];
                float sx = lxs[bi_k];
                int is = 0;
                is = dp4a(nib_s8(w.x & M), x_lo.x, is);
                is = dp4a(nib_s8(w.y & M), x_lo.y, is);
                is = dp4a(nib_s8(w.z & M), x_lo.z, is);
                is = dp4a(nib_s8(w.w & M), x_lo.w, is);
                is = dp4a(nib_s8((w.x >> 4) & M), x_hi.x, is);
                is = dp4a(nib_s8((w.y >> 4) & M), x_hi.y, is);
                is = dp4a(nib_s8((w.z >> 4) & M), x_hi.z, is);
                is = dp4a(nib_s8((w.w >> 4) & M), x_hi.w, is);
                acc = fma((float)is, sw * sx, acc);
            }
        }
        float v = lanes4_sum(acc);
        if (lane == 0 && o < vocab) {
            if (do_head == 2) logits[o] = v;
            if (v > bv || (v == bv && o < bi)) { bv = v; bi = o; }
        }
    }
    if (lane == 0) { lacc[wid] = bv; lidx[wid] = bi; }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (lid < off && (lacc[lid + off] > lacc[lid] || (lacc[lid + off] == lacc[lid] && lidx[lid + off] < lidx[lid]))) {
            lacc[lid] = lacc[lid + off];
            lidx[lid] = lidx[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#else
    int wid = lid >> 4, lane = lid & 15;
    mk_load(x, norm_w, 1, d, lx, lacc);
    for (int r0 = g * 16; r0 < vocab; r0 += G * 16) {
        int o = r0 + wid;
        float acc = o < vocab ? row_dot_acc(0.0f, head_q, head_s, o, d, 0, d, lx, lane, q4) : 0.0f;
        float v = lanes16_sum(lacc, lid, acc);
        if (lane == 0 && o < vocab) {
            if (!q4) v *= head_s[o];
            if (do_head == 2) logits[o] = v;
            if (v > bv || (v == bv && o < bi)) { bv = v; bi = o; }
        }
    }
    if (lane == 0) { lacc[wid] = bv; lidx[wid] = bi; }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 8; off > 0; off >>= 1) {
        if (lid < off && (lacc[lid + off] > lacc[lid] || (lacc[lid + off] == lacc[lid] && lidx[lid + off] < lidx[lid]))) {
            lacc[lid] = lacc[lid + off];
            lidx[lid] = lidx[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#endif
    if (lid == 0) { part_v[g] = lacc[0]; part_i[g] = lidx[0]; }
    mk_sync(bar, bar_base + (++ns) * G, err);
    if (g == 0 && lid == 0) {
        float best = -1e30f;
        int idx = 0x7fffffff;
        for (int i = 0; i < G; i++) {
            float v = VLD(part_v, i);
            int ii = ((volatile __global const int*)part_i)[i];
            if (v > best || (v == best && ii < idx)) { best = v; idx = ii; }
        }
        top_tok[0] = idx;
    }
}
#endif

#ifndef ARCHIPIELAGO_GQA_ONLY
// ==================== ONE LAUNCH PER TOKEN (hybrid models: RG-LRU / DeltaNet / sliding-window attention, MoE) ====
// The same idea as gqa_token for the other layer types: persistent 64-wide groups run every decode phase with the
// decode kernels' own bodies, strided over their work-group indices, and meet at mk_sync between phases.
// Weights come packed (wq bytes, wf floats) and recurrent state / window caches from st, which the engine also
// hands out to the multi-launch path as sub-buffers. offs holds HY_SLOTS offsets per layer:
//   0 m_norm  1 f_norm  2 router_w  3 exp_bias  4 sh_up.q  5 sh_up.s  6 sh_dn.q  7 sh_dn.s  8 w_up.q  9 w_up.s
//   10 w_dn.q  11 w_dn.s  12 layer type, then per type:
//   RG-LRU    13 in.q 14 in.s 15 conv_w 16 conv_b 17 dt1.q 18 dt1.s 19 dt1_b 20 dt2.q 21 dt2.s 22 dt2_b
//             23 log_rate 24 out.q 25 out.s 26 h_state 27 c_state
//   DeltaNet  13 qkv.q 14 qkv.s 15 conv_w 16 conv_b 17 alpha_w 18 alpha_b 19 beta_w 20 beta_b 21 gate.q 22 gate.s
//             23 out_norm_w 24 out.q 25 out.s 26 s_state 27 c_state
//   Window    13 qkv.q 14 qkv.s 15 qn_w 16 kn_w 17 out.q 18 out.s 19 k_cache 20 v_cache 21 window
#define HY_SLOTS 28

// row_dot_acc (whole k from a staged lx) for 4 rows at once, each with its own matrix: the loads of the 4 rows
// are issued together, and every row keeps row_dot_acc's order of operations. Rows with ok[r] == 0 give 0.
// U is the k-loop unroll: more loads in flight against more registers (the LM head prefers fewer).
#define HY_PRAGMA(x) _Pragma(#x)
#define ROW_DOT_X4(NAME, U) \
inline void NAME(float* acc, __global const uchar** q, __global const float** s, const long* o, const int* ok, \
                       int k, __local const float* lx, int lane, int q4) { \
    HY_PRAGMA(unroll) \
    for (int r = 0; r < 4; r++) acc[r] = 0.0f; \
    if (q4) { \
        int nb = k >> 5; \
        __global const uchar* rq[4]; \
        __global const float* rs[4]; \
        HY_PRAGMA(unroll) \
        for (int r = 0; r < 4; r++) { rq[r] = q[r] + (ok[r] ? o[r] : 0) * (nb << 4); rs[r] = s[r] + (ok[r] ? o[r] : 0) * nb; } \
        HY_PRAGMA(unroll U) \
        for (int b = 0; b < nb; b++) { \
            int base = b << 5; \
            float xl = lx[base + lane], xh = lx[base + 16 + lane]; \
            uchar by[4]; \
            float sc[4]; \
            HY_PRAGMA(unroll) \
            for (int r = 0; r < 4; r++) { by[r] = rq[r][(b << 4) + lane]; sc[r] = rs[r][b]; } \
            HY_PRAGMA(unroll) \
            for (int r = 0; r < 4; r++) { \
                float lo = (float)((int)(by[r] & 0x0Fu) - 8); \
                float hi = (float)((int)((by[r] >> 4) & 0x0Fu) - 8); \
                acc[r] = fma(fma(lo, xl, hi * xh), sc[r], acc[r]); \
            } \
        } \
    } else { \
        __global const char4* r4[4]; \
        HY_PRAGMA(unroll) \
        for (int r = 0; r < 4; r++) r4[r] = (__global const char4*)(q[r] + (ok[r] ? o[r] : 0) * k); \
        int k4 = k >> 2; \
        HY_PRAGMA(unroll U) \
        for (int i = lane; i < k4; i += 16) { \
            char4 qv[4]; \
            HY_PRAGMA(unroll) \
            for (int r = 0; r < 4; r++) qv[r] = r4[r][i]; \
            int idx = i << 2; \
            float x0 = lx[idx], x1 = lx[idx + 1], x2 = lx[idx + 2], x3 = lx[idx + 3]; \
            HY_PRAGMA(unroll) \
            for (int r = 0; r < 4; r++) \
                acc[r] += ((float)qv[r].x) * x0 + ((float)qv[r].y) * x1 + ((float)qv[r].z) * x2 + ((float)qv[r].w) * x3; \
        } \
    } \
    HY_PRAGMA(unroll) \
    for (int r = 0; r < 4; r++) if (!ok[r]) acc[r] = 0.0f; \
}
ROW_DOT_X4(row_dot_x4, 4)
ROW_DOT_X4(row_dot_x4_head, 3)
#undef ROW_DOT_X4

// gemv_multi over persistent groups: each group RMS-norms and stages the input once, then takes every G-th block
// of 4 rows. Per row the arithmetic is gemv_multi's (one k-chunk), so the outputs are bit-identical; k > 1024
// runs gemv_multi_body block by block instead.
inline void hy_gemv3(
    __global const float* x, __global const float* norm_w, int use_norm, __global float* z_out, int write_z, int k, int q4,
    __global const uchar* q0, __global const float* s0, __global const float* b0, __global float* y0, int m0, int f0,
    __global const uchar* q1, __global const float* s1, __global const float* b1, __global float* y1, int m1, int f1,
    __global const uchar* q2, __global const float* s2, __global const float* b2, __global float* y2, int m2, int f2,
    int g, int G, __local float* lx, __local float* lacc
) {
    int n0 = (m0 + 3) >> 2, n1 = (m1 + 3) >> 2, n2 = (m2 + 3) >> 2;
    if (k > 1024) {
        for (int v = g; v < n0 + n1 + n2; v += G)
            gemv_multi_body(x, norm_w, use_norm, z_out, write_z, k, q4, q0, s0, b0, y0, m0, f0, q1, s1, b1, y1, m1, f1,
                            q2, s2, b2, y2, m2, f2, v, lx, lacc);
        return;
    }
    int lid = get_local_id(0), lane = lid & 15;
    float inv = use_norm ? rms_inv64(x, k, lid, lacc) : 1.0f;
    if (use_norm && write_z && g == 0) {
        for (int i = lid; i < k; i += 64) z_out[i] = ACT(x, i) * inv * norm_w[i];
    }
    for (int i = lid; i < k; i += 64) lx[i] = use_norm ? ACT(x, i) * inv * norm_w[i] : ACT(x, i);
    barrier(CLK_LOCAL_MEM_FENCE);
    int nt = n0 + n1 + n2;
    for (int v0 = g; v0 < nt; v0 += 4 * G) {
        __global const uchar* q[4]; __global const float* s[4]; __global const float* b[4]; __global float* y[4];
        long o[4]; int ok[4], f[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int vv = v0 + r * G;
            q[r] = q0; s[r] = s0; b[r] = b0; y[r] = y0;
            int m = m0;
            f[r] = f0;
            if (vv >= n0) {
                vv -= n0;
                if (vv < n1) { q[r] = q1; s[r] = s1; b[r] = b1; y[r] = y1; m = m1; f[r] = f1; }
                else { vv -= n1; q[r] = q2; s[r] = s2; b[r] = b2; y[r] = y2; m = m2; f[r] = f2; }
            }
            o[r] = vv * 4 + (lid >> 4);
            ok[r] = v0 + r * G < nt && o[r] < m;
        }
        float acc[4];
        row_dot_x4(acc, q, s, o, ok, k, lx, lane, q4);
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (v0 + r * G >= nt) break;
            float v = lanes16_sum(lacc, lid, acc[r]);
            if (lane == 0 && ok[r]) {
                long oo = o[r];
                if (!q4) v *= s[r][oo];
                if (f[r] & 1) v += b[r][oo];
                if (f[r] & 4) v = silu_f(v);
                if (f[r] & 2) y[r][oo] = ACT(y[r], oo) + v; else y[r][oo] = v;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// LM head over persistent groups (hy_gemv3 for one projection, k <= 1024) that also keeps each group's best logit
// (largest, lowest index on ties) in part_v / part_i[g].
inline void hy_head(
    __global const float* x, __global const float* norm_w, int k, int q4, __global const uchar* q, __global const float* s,
    __global float* y, int m, int g, int G, __local float* lx, __local float* lacc,
    __global float* part_v, __global int* part_i
) {
    int lid = get_local_id(0), lane = lid & 15;
    float inv = rms_inv64(x, k, lid, lacc);
    for (int i = lid; i < k; i += 64) lx[i] = ACT(x, i) * inv * norm_w[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    int nt = (m + 3) >> 2;
    for (int v0 = g; v0 < nt; v0 += 4 * G) {
        __global const uchar* qq[4] = { q, q, q, q };
        __global const float* ss[4] = { s, s, s, s };
        long o[4]; int ok[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) { o[r] = (long)(v0 + r * G) * 4 + (lid >> 4); ok[r] = v0 + r * G < nt && o[r] < m; }
        float acc[4];
        row_dot_x4_head(acc, qq, ss, o, ok, k, lx, lane, q4);
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (v0 + r * G >= nt) break;
            float v = lanes16_sum(lacc, lid, acc[r]);
            if (lane == 0 && ok[r]) {
                if (!q4) v *= s[o[r]];
                y[o[r]] = v;
                if (v > best_v) { best_v = v; best_i = (int)o[r]; }
            }
        }
    }
    __local int* li = (__local int*)(lacc + 64);
    if (lane == 0) { lacc[lid >> 4] = best_v; li[lid >> 4] = best_i; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        for (int j = 1; j < 4; j++) {
            if (lacc[j] > best_v || (lacc[j] == best_v && li[j] < best_i)) { best_v = lacc[j]; best_i = li[j]; }
        }
        part_v[g] = best_v;
        part_i[g] = best_i;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
// ffn_up over persistent groups: norm and router once per group, then every G-th block of 4 SwiGLU outputs.
inline void hy_ffn_up(
    __global const float* x, __global const float* f_norm, __global const float* router_w, __global const float* exp_bias,
    __global const uchar* sh_q, __global const float* sh_s, __global const uchar* ex_q, __global const float* ex_s,
    int ex_q_stride, int ex_s_stride, __global int* route_idx, __global float* route_prob,
    __global float* sh_mid, __global float* ex_m0, __global float* ex_m1,
    int h_sh, int h_ex, int d, int n_exp, int q4, int g, int G, __local float* lx, __local float* lacc, __local int* lsel
) {
    int gs = (h_sh + 3) >> 2, ge = (h_ex + 3) >> 2;
    int nu = gs + (n_exp > 0 ? 2 * ge : 0);
    if (d > 1024) {
        for (int v = g; v < nu; v += G)
            ffn_up_body(x, f_norm, router_w, exp_bias, sh_q, sh_s, ex_q, ex_s, ex_q_stride, ex_s_stride, route_idx, route_prob,
                        sh_mid, ex_m0, ex_m1, h_sh, h_ex, d, n_exp, q4, v, lx, lacc, lsel);
        return;
    }
    if (g >= nu) return;
    int lid = get_local_id(0), lane = lid & 15;
    float inv = rms_inv64(x, d, lid, lacc);
    int2 e = n_exp > 0 ? ffn_router(x, inv, f_norm, router_w, exp_bias, route_idx, route_prob, d, n_exp, g == 0, lx, lacc, lsel) : (int2)(0, 0);
    for (int i = lid; i < d; i += 64) lx[i] = ACT(x, i) * inv * f_norm[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    // Two blocks per pass (v0 and v0 + G), each a gate row and an up row: 4 rows through row_dot_x4.
    for (int v0 = g; v0 < nu; v0 += 2 * G) {
        __global const uchar* q[4]; __global const float* s[4]; __global float* dst[2];
        long o[4]; int ok[4], rows[2];
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int vv = v0 + p * G;
            __global const uchar* qp = sh_q; __global const float* sp = sh_s;
            dst[p] = sh_mid;
            rows[p] = h_sh;
            if (vv >= gs) {
                int second = vv >= gs + ge;
                int ex = second ? e.y : e.x;
                vv -= second ? gs + ge : gs;
                qp = ex_q + (long)ex * ex_q_stride;
                sp = ex_s + (long)ex * ex_s_stride;
                dst[p] = second ? ex_m1 : ex_m0;
                rows[p] = h_ex;
            }
            long oo = vv * 4 + (lid >> 4);
            int okp = v0 + p * G < nu && oo < rows[p];
            q[2 * p] = qp; q[2 * p + 1] = qp; s[2 * p] = sp; s[2 * p + 1] = sp;
            o[2 * p] = oo; o[2 * p + 1] = rows[p] + oo;
            ok[2 * p] = okp; ok[2 * p + 1] = okp;
        }
        float acc[4];
        row_dot_x4(acc, q, s, o, ok, d, lx, lane, q4);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            if (v0 + p * G >= nu) break;
            float gv = lanes16_sum(lacc, lid, acc[2 * p]);
            float vu = lanes16_sum(lacc, lid, acc[2 * p + 1]);
            if (lane == 0 && ok[2 * p]) {
                if (!q4) { gv *= s[2 * p][o[2 * p]]; vu *= s[2 * p][o[2 * p + 1]]; }
                dst[p][o[2 * p]] = silu_f(gv) * vu;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void hyb_token(
    __global const char* emb_q, __global const float* emb_s, int tok_id, __global int* top_tok,
    __global const uchar* wq, __global const float* wf, __global float* st, __global const int* offs,
    __global const float* cos_tab, __global const float* sin_tab,
    __global const float* norm_w, __global const uchar* head_q, __global const float* head_s,
    __global float* x, __global float* z, __global float* vgb, __global float* dt1, __global float* y_rg,
    __global float* qkv, __global float* gate, __global float* y_in,
    __global float* sh_mid, __global float* ex_m0, __global float* ex_m1, __global int* route_idx, __global float* route_prob,
    __global float* logits, __global float* part_v, __global int* part_i, volatile __global int* bar, int bar_base, volatile __global int* err,
    int n_layers, int d, int m_rg, int r_rg, int nh, int dn_hd, int n_heads, int h_sh, int h_ex, int n_exp,
    int up_qs, int up_ss, int dn_qs, int dn_ss, int vocab, int q4, int n_seen, int is_rel, int do_head
) {
    // Phases never overlap, so the attention scores / reductions and the argmax reuse lx.
    __local float lx[1024];
    __local float lacc[128];
    __local float lq[64], lk[64];
    __local int lsel[2];
    __local float* scores = lx;
    __local float* lred = lx + 512;
    int G = get_num_groups(0), g = get_group_id(0), lid = get_local_id(0);
    int ns = 0;
    int inner = nh * dn_hd, hd = d / n_heads;
    __global const uchar* nq = wq;
    __global const float* nf = wf;
#define HY_SYNC mk_sync(bar, bar_base + (++ns) * G, err)
#define HY_G4(m) (((m) + 3) >> 2)
// One GEMV of k-long input xin (RMS-normed by nw when nw_on) into y: m rows, flags as gemv_multi.
#define HY_GEMV(xin, nw, nw_on, zo, z_on, k, Q, S, B, Y, M, F) \
    hy_gemv3(xin, nw, nw_on, zo, z_on, k, q4, Q, S, B, Y, M, F, nq, nf, nf, z, 0, 0, nq, nf, nf, z, 0, 0, g, G, lx, lacc)

    int tok = tok_id >= 0 ? tok_id : top_tok[0];
    for (int j = g * 64 + lid; j < d; j += G * 64) x[j] = ((float)emb_q[tok * d + j]) * emb_s[tok];
    HY_SYNC;
    for (int l = 0; l < n_layers; l++) {
        __global const int* o = offs + l * HY_SLOTS;
        int type = o[12];
        if (type == 0) {
            HY_GEMV(x, wf + o[0], 1, z, 0, d, wq + o[13], wf + o[14], nf, vgb, 2 * m_rg, 0);
            HY_SYNC;
            for (int v = g; v < HY_G4(r_rg); v += G)
                rglru_dt1_body(vgb, wf + o[15], wf + o[16], st + o[27], wq + o[17], wf + o[18], wf + o[19], dt1, r_rg, m_rg, q4, v, lx, lacc);
            HY_SYNC;
            for (int v = g; v < HY_G4(m_rg); v += G)
                rglru_dt2_rec_body(dt1, wq + o[20], wf + o[21], wf + o[22], vgb, wf + o[15], wf + o[16], st + o[27], wf + o[23],
                                   st + o[26], y_rg, m_rg, r_rg, q4, v, lx, lacc);
            HY_SYNC;
            HY_GEMV(y_rg, nf, 0, z, 0, m_rg, wq + o[24], wf + o[25], nf, x, d, 2);
        } else if (type == 1) {
            hy_gemv3(x, wf + o[0], 1, z, 1, d, q4, wq + o[13], wf + o[14], nf, qkv, 3 * inner, 0,
                     wq + o[21], wf + o[22], nf, gate, inner, 0, nq, nf, nf, z, 0, 0, g, G, lx, lacc);
            HY_SYNC;
            for (int v = g; v < nh; v += G)
                deltanet_step_body(qkv, z, wf + o[15], wf + o[16], st + o[27], wf + o[17], wf + o[18], wf + o[19], wf + o[20],
                                   gate, wf + o[23], st + o[26], y_in, inner, dn_hd, d, v, lq, lk, lred, lred + 64);
            HY_SYNC;
            HY_GEMV(y_in, nf, 0, z, 0, inner, wq + o[24], wf + o[25], nf, x, d, 2);
        } else {
            int w_win = o[21];
            int cache_len = min(n_seen, w_win), ring_head = n_seen > w_win ? (n_seen - w_win) % w_win : 0;
            HY_GEMV(x, wf + o[0], 1, z, 0, d, wq + o[13], wf + o[14], nf, qkv, 3 * d, 0);
            HY_SYNC;
            for (int v = g; v < n_heads; v += G)
                la_heads_body(qkv, wf + o[15], wf + o[16], cos_tab, sin_tab, st + o[19], st + o[20], cache_len, ring_head, y_in,
                              d, hd, w_win, is_rel, v, 64, lq, lk, lred, scores);
            HY_SYNC;
            HY_GEMV(y_in, nf, 0, z, 0, d, wq + o[17], wf + o[18], nf, x, d, 2);
        }
        HY_SYNC;
        hy_ffn_up(x, wf + o[1], wf + o[2], wf + o[3], wq + o[4], wf + o[5], wq + o[8], wf + o[9], up_qs, up_ss, route_idx, route_prob,
                  sh_mid, ex_m0, ex_m1, h_sh, h_ex, d, n_exp, q4, g, G, lx, lacc, lsel);
        HY_SYNC;
        if (n_exp == 0) {
            HY_GEMV(sh_mid, nf, 0, z, 0, h_sh, wq + o[6], wf + o[7], nf, x, d, 2);
        } else {
            // moe_dn_combine uses 32 lanes per output: two outputs per 64-wide group.
            for (int v = g; v < (d + 1) >> 1; v += G) {
                int oo = v * 2 + (lid >> 5);
                moe_dn_body(wq + o[6], wf + o[7], wq + o[10], wf + o[11], route_idx, route_prob, dn_qs, dn_ss, sh_mid, ex_m0, ex_m1, x,
                            d, h_sh, h_ex, q4, min(oo, d - 1), lid & 31, oo < d, lacc + (lid & 32));
            }
        }
        HY_SYNC;
    }
    if (!do_head) return;
    if (d <= 1024) {
        hy_head(x, norm_w, d, q4, head_q, head_s, logits, vocab, g, G, lx, lacc, part_v, part_i);
        HY_SYNC;
        if (g == 0) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int j = lid; j < G; j += 64) {
                float v = VLD(part_v, j);
                int i = ((volatile __global const int*)part_i)[j];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            __local int* li = (__local int*)(lacc + 64);
            lacc[lid] = bv;
            li[lid] = bi;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid == 0) {
                for (int j = 1; j < 64; j++) {
                    if (lacc[j] > bv || (lacc[j] == bv && li[j] < bi)) { bv = lacc[j]; bi = li[j]; }
                }
                top_tok[0] = bi;
            }
        }
    } else {
        HY_GEMV(x, norm_w, 1, z, 0, d, head_q, head_s, nf, logits, vocab, 0);
        HY_SYNC;
        if (g == 0) {
            int r = argmax_body(logits, vocab, 64, lx, (__local int*)(lx + 256));
            if (lid == 0) top_tok[0] = r;
        }
    }
#undef HY_GEMV
#undef HY_G4
#undef HY_SYNC
}
#endif