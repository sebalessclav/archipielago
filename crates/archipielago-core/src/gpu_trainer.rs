use archipielago_format::DwcCartridge;
use archipielago_hal::cl::{ClKernel, ClMem, ClRuntime};
use std::ffi::c_void;
use std::os::raw::c_int;
use std::path::Path;

const CL_TRUE: u32 = 1;
const CL_FALSE: u32 = 0;

const TRAIN_CL_SRC: &str = r#"
// ==================== BF16 Tensor-Core GEMM (NVIDIA mma.sync m16n8k16, FP32 accumulation) + Split-K ====================
__kernel void splitk_reduce(__global const float* P, __global float* C, int MN, int S, int add_c) {
    int i = get_global_id(0);
    if (i >= MN) return;
    float s = add_c ? C[i] : 0.0f;
    for (int z = 0; z < S; z++) s += P[(long)z * MN + i];
    C[i] = s;
}

#define FETCH_ROWS_K(SRC, LD, R0, RMAX, VEC, REG) { \
    int rr = R0 + (tid & 127), kq = k0 + ((tid >> 7) << 3); \
    __global const float* p = SRC + (long)rr * LD + kq; \
    if (VEC && rr < RMAX && kq + 8 <= KL) { \
        float4 x = *(__global const float4*)p, y = *(__global const float4*)(p + 4); \
        REG[0] = x.x; REG[1] = x.y; REG[2] = x.z; REG[3] = x.w; REG[4] = y.x; REG[5] = y.y; REG[6] = y.z; REG[7] = y.w; \
    } else { \
        for (int u = 0; u < 8; u++) REG[u] = (rr < RMAX && kq + u < KL) ? p[u] : 0.0f; \
    } }
#define FETCH_K_COLS(SRC, LD, C0, CMAX, VEC, REG) { \
    int cq = C0 + ((tid & 31) << 2); \
    for (int h2 = 0; h2 < 2; h2++) { \
        int kk = k0 + (tid >> 5) + (h2 << 3); \
        __global const float* p = SRC + (long)kk * LD + cq; \
        if (VEC && kk < KL && cq + 4 <= CMAX) { \
            float4 x = *(__global const float4*)p; \
            REG[4 * h2] = x.x; REG[4 * h2 + 1] = x.y; REG[4 * h2 + 2] = x.z; REG[4 * h2 + 3] = x.w; \
        } else { \
            for (int u = 0; u < 4; u++) REG[4 * h2 + u] = (kk < KL && cq + u < CMAX) ? p[u] : 0.0f; \
        } \
    } }
#define TC_LD 12
inline uint bf16_bits(float x) {
    uint u = as_uint(x);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
inline uint bf16_pack(float lo, float hi) { return bf16_bits(lo) | (bf16_bits(hi) << 16); }
#define TC_STORE_ROWS_K(DST, REG) { \
    int rr = tid & 127, kw = (tid >> 7) << 2; \
    vstore4((uint4)(bf16_pack(REG[0], REG[1]), bf16_pack(REG[2], REG[3]), bf16_pack(REG[4], REG[5]), bf16_pack(REG[6], REG[7])), 0, DST + rr * TC_LD + kw); }
#define TC_STORE_K_COLS(DST, REG) { \
    __local ushort* h = (__local ushort*)(DST); \
    int cc = (tid & 31) << 2, kr = tid >> 5; \
    for (int h2 = 0; h2 < 2; h2++) for (int u = 0; u < 4; u++) \
        h[(cc + u) * (2 * TC_LD) + kr + (h2 << 3)] = (ushort)bf16_bits(REG[4 * h2 + u]); }

#ifdef ARCHIPIELAGO_NV
#define MMA_BF16(C, A0, A1, A2, A3, B0, B1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1))
inline float shfl_bfly_f32(float v, int mask) {
    float out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(out) : "f"(v), "r"(mask));
    return out;
}
inline float quad_max(float v) {
    v = fmax(v, shfl_bfly_f32(v, 1));
    return fmax(v, shfl_bfly_f32(v, 2));
}
inline float quad_sum(float v) {
    v += shfl_bfly_f32(v, 1);
    return v + shfl_bfly_f32(v, 2);
}
#define TC_GEMM_BODY(FETCH_A, STORE_A, FETCH_B, STORE_B, A_KSTRIDE, B_KSTRIDE) \
    int kz = get_group_id(2), kbeg = kz * kc, KL = min(kc, K - kbeg); \
    A += (long)kbeg * (A_KSTRIDE); B += (long)kbeg * (B_KSTRIDE); \
    __global float* O = (get_num_groups(2) > 1 && add_c != 2) ? P + (long)kz * M * N : C; \
    if (get_num_groups(2) > 1 && add_c != 2) add_c = 0; \
    __local uint As[2][128 * TC_LD]; \
    __local uint Bs[2][128 * TC_LD]; \
    int tid = (get_local_id(1) << 4) | get_local_id(0); \
    int lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3; \
    int wm = (warp >> 2) << 6, wn = (warp & 3) << 5; \
    int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128; \
    float acc[4][4][4]; \
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f; \
    float ra[8], rb[8]; \
    int k0 = 0; \
    FETCH_A; FETCH_B; \
    STORE_A(As[0], ra); STORE_B(Bs[0], rb); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int cur = 0; \
    for (k0 = 16; ; k0 += 16) { \
        int more = k0 < KL; \
        if (more) { FETCH_A; FETCH_B; } \
        uint bf[4][2]; \
        for (int ni = 0; ni < 4; ni++) { \
            int r = (wn + ni * 8 + g) * TC_LD; \
            bf[ni][0] = Bs[cur][r + q]; bf[ni][1] = Bs[cur][r + 4 + q]; \
        } \
        for (int mi = 0; mi < 4; mi++) { \
            int r0 = (wm + mi * 16 + g) * TC_LD, r1 = r0 + 8 * TC_LD; \
            uint a0 = As[cur][r0 + q], a1 = As[cur][r1 + q], a2 = As[cur][r0 + 4 + q], a3 = As[cur][r1 + 4 + q]; \
            for (int ni = 0; ni < 4; ni++) MMA_BF16(acc[mi][ni], a0, a1, a2, a3, bf[ni][0], bf[ni][1]); \
        } \
        if (!more) break; \
        cur ^= 1; \
        STORE_A(As[cur], ra); STORE_B(Bs[cur], rb); \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    for (int mi = 0; mi < 4; mi++) for (int e = 0; e < 4; e++) { \
        int om = m0 + wm + mi * 16 + g + ((e >> 1) << 3); \
        if (om >= M) continue; \
        for (int ni = 0; ni < 4; ni++) { \
            int on = n0 + wn + ni * 8 + 2 * q + (e & 1); \
            if (on < N) { \
                long idx = (long)om * N + on; \
                if (add_c == 2) { \
                    __global float* dst = C + idx; \
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(acc[mi][ni][e])); \
                } else { \
                    O[idx] = add_c ? O[idx] + acc[mi][ni][e] : acc[mi][ni][e]; \
                } \
            } \
        } \
    }
#else
#define TC_GEMM_BODY(FETCH_A, STORE_A, FETCH_B, STORE_B, A_KSTRIDE, B_KSTRIDE)
#endif

__kernel void gemm_nt_tc(__global const float* A, __global const float* B, __global float* C,
                         int M, int N, int K, int add_c, int vec_a, int vec_b, int kc, __global float* P) {
    TC_GEMM_BODY(FETCH_ROWS_K(A, K, m0, M, vec_a, ra), TC_STORE_ROWS_K, FETCH_ROWS_K(B, K, n0, N, vec_b, rb), TC_STORE_ROWS_K, 1, 1)
}
__kernel void gemm_nn_tc(__global const float* A, __global const float* B, __global float* C,
                         int M, int N, int K, int add_c, int vec_a, int vec_b, int kc, __global float* P) {
    TC_GEMM_BODY(FETCH_ROWS_K(A, K, m0, M, vec_a, ra), TC_STORE_ROWS_K, FETCH_K_COLS(B, N, n0, N, vec_b, rb), TC_STORE_K_COLS, 1, N)
}
__kernel void gemm_tn_tc(__global const float* A, __global const float* B, __global float* C,
                         int M, int N, int K, int add_c, int vec_a, int vec_b, int kc, __global float* P) {
    TC_GEMM_BODY(FETCH_K_COLS(A, M, m0, M, vec_a, ra), TC_STORE_K_COLS, FETCH_K_COLS(B, N, n0, N, vec_b, rb), TC_STORE_K_COLS, M, N)
}

// ==================== BF16 Tensor-Core FlashAttention-2 (NVIDIA mma.sync m16n8k16, HD <= 64, HD % 16 == 0) ====================
// 4 warps (128 threads) per workgroup: Br=64 queries (16/warp), Bc=32 keys/values.
// Zero shared-memory score matrix; softmax uses 2-instruction quad warp shuffles; P stays in registers for P@V!
#define FA_LD 36  // 64 BF16s = 32 uints, padded to 36 uints for conflict-free access
#define FA_VLD 20 // 32 BF16s = 16 uints, padded to 20 uints

__kernel void causal_attn_fwd_tc(
    __global const float* Q, __global const float* K, __global const float* V,
    __global float* O, __global float* lse,
    int B, int T, int H, int H_kv, int HD
) {
#ifdef ARCHIPIELAGO_NV
    __local uint lq[64 * FA_LD];
    __local uint lk[32 * FA_LD];
    __local uint lvt[64 * FA_VLD];
    __local ushort* lq16 = (__local ushort*)lq;
    __local ushort* lk16 = (__local ushort*)lk;
    __local ushort* lvt16 = (__local ushort*)lvt;

    int bh = get_group_id(0);
    int t0 = get_group_id(1) * 64;
    int lid = get_local_id(0);
    if (bh >= B * H || t0 >= T) return;

    int warp = lid >> 5, lane = lid & 31, g = lane >> 2, q = lane & 3;
    int b = bh / H, h = bh - b * H, kvh = h / (H / H_kv);
    int D = H * HD, D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    int k_steps = HD >> 4;
    int o_tiles = HD >> 3;

    // Load Q[t0..t0+64, 0..HD] * scale into lq
    int q_el = 64 * HD;
    for (int idx = lid; idx < q_el; idx += 128) {
        int r = idx / HD, j = idx - r * HD, t = t0 + r;
        float v = (t < T) ? Q[(long)(b * T + t) * D + h * HD + j] * scale : 0.0f;
        lq16[r * (2 * FA_LD) + j] = (ushort)bf16_bits(v);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Preload this warp's 16 rows of Q into registers (qa[k_step][4])
    uint qa[4][4];
    int wr0 = warp * 16 + g;
    for (int ks = 0; ks < k_steps; ks++) {
        int r0 = wr0 * FA_LD + ks * 8, r1 = r0 + 8 * FA_LD;
        qa[ks][0] = lq[r0 + q]; qa[ks][1] = lq[r1 + q];
        qa[ks][2] = lq[r0 + 4 + q]; qa[ks][3] = lq[r1 + 4 + q];
    }

    float o_acc[8][4];
    for (int ot = 0; ot < 8; ot++) for (int e = 0; e < 4; e++) o_acc[ot][e] = 0.0f;
    float m_lo = -1e30f, m_hi = -1e30f, l_lo = 0.0f, l_hi = 0.0f;
    int t_lo = t0 + wr0, t_hi = t_lo + 8;
    int kv_el = 32 * HD;
    int s_end = min(t0 + 64, T);

    for (int s0 = 0; s0 < s_end; s0 += 32) {
        for (int idx = lid; idx < kv_el; idx += 128) {
            int r = idx / HD, j = idx - r * HD, s = s0 + r;
            float kv = 0.0f, vv = 0.0f;
            if (s < T) {
                long off = (long)(b * T + s) * D_kv + kvh * HD + j;
                kv = K[off]; vv = V[off];
            }
            lk16[r * (2 * FA_LD) + j] = (ushort)bf16_bits(kv);
            lvt16[j * (2 * FA_VLD) + r] = (ushort)bf16_bits(vv);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // S[16, 32] = Q_warp[16, HD] @ K_tile[32, HD]^T
        float sc[4][4];
        for (int ni = 0; ni < 4; ni++) for (int e = 0; e < 4; e++) sc[ni][e] = 0.0f;
        for (int ks = 0; ks < k_steps; ks++) {
            for (int ni = 0; ni < 4; ni++) {
                int kr = (ni * 8 + g) * FA_LD + ks * 8;
                uint b0 = lk[kr + q], b1 = lk[kr + 4 + q];
                MMA_BF16(sc[ni], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            }
        }

        // Causal mask + quad-shuffle online softmax
        float mt_lo = -1e30f, mt_hi = -1e30f;
        for (int ni = 0; ni < 4; ni++) {
            int c0 = s0 + ni * 8 + 2 * q, c1 = c0 + 1;
            if (c0 > t_lo || c0 >= T) sc[ni][0] = -1e30f;
            if (c1 > t_lo || c1 >= T) sc[ni][1] = -1e30f;
            if (c0 > t_hi || c0 >= T) sc[ni][2] = -1e30f;
            if (c1 > t_hi || c1 >= T) sc[ni][3] = -1e30f;
            mt_lo = fmax(mt_lo, fmax(sc[ni][0], sc[ni][1]));
            mt_hi = fmax(mt_hi, fmax(sc[ni][2], sc[ni][3]));
        }
        mt_lo = quad_max(mt_lo);
        mt_hi = quad_max(mt_hi);
        float nm_lo = fmax(m_lo, mt_lo), nm_hi = fmax(m_hi, mt_hi);
        float al_lo = (m_lo > -1e20f) ? exp(m_lo - nm_lo) : 0.0f;
        float al_hi = (m_hi > -1e20f) ? exp(m_hi - nm_hi) : 0.0f;
        m_lo = nm_lo; m_hi = nm_hi;

        for (int ot = 0; ot < o_tiles; ot++) {
            o_acc[ot][0] *= al_lo; o_acc[ot][1] *= al_lo;
            o_acc[ot][2] *= al_hi; o_acc[ot][3] *= al_hi;
        }
        float lt_lo = 0.0f, lt_hi = 0.0f;
        for (int ni = 0; ni < 4; ni++) {
            sc[ni][0] = (sc[ni][0] > -1e20f) ? exp(sc[ni][0] - m_lo) : 0.0f;
            sc[ni][1] = (sc[ni][1] > -1e20f) ? exp(sc[ni][1] - m_lo) : 0.0f;
            sc[ni][2] = (sc[ni][2] > -1e20f) ? exp(sc[ni][2] - m_hi) : 0.0f;
            sc[ni][3] = (sc[ni][3] > -1e20f) ? exp(sc[ni][3] - m_hi) : 0.0f;
            lt_lo += sc[ni][0] + sc[ni][1];
            lt_hi += sc[ni][2] + sc[ni][3];
        }
        l_lo = l_lo * al_lo + quad_sum(lt_lo);
        l_hi = l_hi * al_hi + quad_sum(lt_hi);

        // O += P[16, 32] @ V[32, HD] directly from registers!
        uint pa0_0 = bf16_pack(sc[0][0], sc[0][1]), pa0_1 = bf16_pack(sc[0][2], sc[0][3]);
        uint pa0_2 = bf16_pack(sc[1][0], sc[1][1]), pa0_3 = bf16_pack(sc[1][2], sc[1][3]);
        uint pa1_0 = bf16_pack(sc[2][0], sc[2][1]), pa1_1 = bf16_pack(sc[2][2], sc[2][3]);
        uint pa1_2 = bf16_pack(sc[3][0], sc[3][1]), pa1_3 = bf16_pack(sc[3][2], sc[3][3]);
        for (int ot = 0; ot < o_tiles; ot++) {
            int vr = (ot * 8 + g) * FA_VLD;
            MMA_BF16(o_acc[ot], pa0_0, pa0_1, pa0_2, pa0_3, lvt[vr + q], lvt[vr + 4 + q]);
            MMA_BF16(o_acc[ot], pa1_0, pa1_1, pa1_2, pa1_3, lvt[vr + 8 + q], lvt[vr + 12 + q]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (q == 0) {
        if (t_lo < T) lse[(long)bh * T + t_lo] = m_lo + log(l_lo + 1e-9f);
        if (t_hi < T) lse[(long)bh * T + t_hi] = m_hi + log(l_hi + 1e-9f);
    }
    float inv_lo = 1.0f / (l_lo + 1e-9f), inv_hi = 1.0f / (l_hi + 1e-9f);
    for (int ot = 0; ot < o_tiles; ot++) {
        int c0 = ot * 8 + 2 * q, c1 = c0 + 1;
        if (t_lo < T) {
            long off = (long)(b * T + t_lo) * D + h * HD;
            O[off + c0] = o_acc[ot][0] * inv_lo;
            O[off + c1] = o_acc[ot][1] * inv_lo;
        }
        if (t_hi < T) {
            long off = (long)(b * T + t_hi) * D + h * HD;
            O[off + c0] = o_acc[ot][2] * inv_hi;
            O[off + c1] = o_acc[ot][3] * inv_hi;
        }
    }
#endif
}

__kernel void causal_attn_bwd_dq_tc(
    __global const float* dO, __global const float* Q, __global const float* K, __global const float* V,
    __global const float* O, __global const float* lse, __global float* dQ, __global float* D_buf,
    int B, int T, int H, int H_kv, int HD
) {
#ifdef ARCHIPIELAGO_NV
    __local uint lq[64 * FA_LD];
    __local uint ldo[64 * FA_LD];
    __local uint lk[32 * FA_LD];
    __local uint lv[32 * FA_LD];
    __local uint lkt[64 * FA_VLD];
    __local ushort* lq16 = (__local ushort*)lq;
    __local ushort* ldo16 = (__local ushort*)ldo;
    __local ushort* lk16 = (__local ushort*)lk;
    __local ushort* lv16 = (__local ushort*)lv;
    __local ushort* lkt16 = (__local ushort*)lkt;

    int bh = get_group_id(0);
    int t0 = get_group_id(1) * 64;
    int lid = get_local_id(0);
    if (bh >= B * H || t0 >= T) return;

    int warp = lid >> 5, lane = lid & 31, g = lane >> 2, q = lane & 3;
    int b = bh / H, h = bh - b * H, kvh = h / (H / H_kv);
    int D = H * HD, D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    int k_steps = HD >> 4;
    int o_tiles = HD >> 3;
    int wr0 = warp * 16 + g;
    int t_lo = t0 + wr0, t_hi = t_lo + 8;

    // Load Q*scale and dO into local memory
    int q_el = 64 * HD;
    for (int idx = lid; idx < q_el; idx += 128) {
        int r = idx / HD, j = idx - r * HD, t = t0 + r;
        float qv = 0.0f, dov = 0.0f;
        if (t < T) {
            long off = (long)(b * T + t) * D + h * HD + j;
            qv = Q[off] * scale; dov = dO[off];
        }
        lq16[r * (2 * FA_LD) + j] = (ushort)bf16_bits(qv);
        ldo16[r * (2 * FA_LD) + j] = (ushort)bf16_bits(dov);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Compute Di = dot(dO, O) for t_lo and t_hi using quad_sum
    float di_lo = 0.0f, di_hi = 0.0f;
    for (int j = q; j < HD; j += 4) {
        if (t_lo < T) { long off = (long)(b * T + t_lo) * D + h * HD + j; di_lo = fma(dO[off], O[off], di_lo); }
        if (t_hi < T) { long off = (long)(b * T + t_hi) * D + h * HD + j; di_hi = fma(dO[off], O[off], di_hi); }
    }
    di_lo = quad_sum(di_lo);
    di_hi = quad_sum(di_hi);
    if (q == 0) {
        if (t_lo < T) D_buf[(long)bh * T + t_lo] = di_lo;
        if (t_hi < T) D_buf[(long)bh * T + t_hi] = di_hi;
    }
    float lse_lo = (t_lo < T) ? lse[(long)bh * T + t_lo] : 0.0f;
    float lse_hi = (t_hi < T) ? lse[(long)bh * T + t_hi] : 0.0f;

    uint qa[4][4], doa[4][4];
    for (int ks = 0; ks < k_steps; ks++) {
        int r0 = wr0 * FA_LD + ks * 8, r1 = r0 + 8 * FA_LD;
        qa[ks][0] = lq[r0 + q]; qa[ks][1] = lq[r1 + q]; qa[ks][2] = lq[r0 + 4 + q]; qa[ks][3] = lq[r1 + 4 + q];
        doa[ks][0] = ldo[r0 + q]; doa[ks][1] = ldo[r1 + q]; doa[ks][2] = ldo[r0 + 4 + q]; doa[ks][3] = ldo[r1 + 4 + q];
    }

    float dq_acc[8][4];
    for (int ot = 0; ot < 8; ot++) for (int e = 0; e < 4; e++) dq_acc[ot][e] = 0.0f;
    int kv_el = 32 * HD;
    int s_end = min(t0 + 64, T);

    for (int s0 = 0; s0 < s_end; s0 += 32) {
        for (int idx = lid; idx < kv_el; idx += 128) {
            int r = idx / HD, j = idx - r * HD, s = s0 + r;
            float kv = 0.0f, vv = 0.0f;
            if (s < T) {
                long off = (long)(b * T + s) * D_kv + kvh * HD + j;
                kv = K[off]; vv = V[off];
            }
            ushort kb = (ushort)bf16_bits(kv);
            lk16[r * (2 * FA_LD) + j] = kb;
            lkt16[j * (2 * FA_VLD) + r] = kb;
            lv16[r * (2 * FA_LD) + j] = (ushort)bf16_bits(vv);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float qk[4][4], dp[4][4];
        for (int ni = 0; ni < 4; ni++) for (int e = 0; e < 4; e++) { qk[ni][e] = 0.0f; dp[ni][e] = 0.0f; }
        for (int ks = 0; ks < k_steps; ks++) {
            for (int ni = 0; ni < 4; ni++) {
                int kr = (ni * 8 + g) * FA_LD + ks * 8;
                MMA_BF16(qk[ni], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], lk[kr + q], lk[kr + 4 + q]);
                MMA_BF16(dp[ni], doa[ks][0], doa[ks][1], doa[ks][2], doa[ks][3], lv[kr + q], lv[kr + 4 + q]);
            }
        }

        for (int ni = 0; ni < 4; ni++) {
            int c0 = s0 + ni * 8 + 2 * q, c1 = c0 + 1;
            float p0 = (t_lo < T && c0 <= t_lo && c0 < T) ? exp(qk[ni][0] - lse_lo) : 0.0f;
            float p1 = (t_lo < T && c1 <= t_lo && c1 < T) ? exp(qk[ni][1] - lse_lo) : 0.0f;
            float p2 = (t_hi < T && c0 <= t_hi && c0 < T) ? exp(qk[ni][2] - lse_hi) : 0.0f;
            float p3 = (t_hi < T && c1 <= t_hi && c1 < T) ? exp(qk[ni][3] - lse_hi) : 0.0f;
            qk[ni][0] = p0 * (dp[ni][0] - di_lo) * scale;
            qk[ni][1] = p1 * (dp[ni][1] - di_lo) * scale;
            qk[ni][2] = p2 * (dp[ni][2] - di_hi) * scale;
            qk[ni][3] = p3 * (dp[ni][3] - di_hi) * scale;
        }

        uint ds0_0 = bf16_pack(qk[0][0], qk[0][1]), ds0_1 = bf16_pack(qk[0][2], qk[0][3]);
        uint ds0_2 = bf16_pack(qk[1][0], qk[1][1]), ds0_3 = bf16_pack(qk[1][2], qk[1][3]);
        uint ds1_0 = bf16_pack(qk[2][0], qk[2][1]), ds1_1 = bf16_pack(qk[2][2], qk[2][3]);
        uint ds1_2 = bf16_pack(qk[3][0], qk[3][1]), ds1_3 = bf16_pack(qk[3][2], qk[3][3]);
        for (int ot = 0; ot < o_tiles; ot++) {
            int kr = (ot * 8 + g) * FA_VLD;
            MMA_BF16(dq_acc[ot], ds0_0, ds0_1, ds0_2, ds0_3, lkt[kr + q], lkt[kr + 4 + q]);
            MMA_BF16(dq_acc[ot], ds1_0, ds1_1, ds1_2, ds1_3, lkt[kr + 8 + q], lkt[kr + 12 + q]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int ot = 0; ot < o_tiles; ot++) {
        int c0 = ot * 8 + 2 * q, c1 = c0 + 1;
        if (t_lo < T) { long off = (long)(b * T + t_lo) * D + h * HD; dQ[off + c0] = dq_acc[ot][0]; dQ[off + c1] = dq_acc[ot][1]; }
        if (t_hi < T) { long off = (long)(b * T + t_hi) * D + h * HD; dQ[off + c0] = dq_acc[ot][2]; dQ[off + c1] = dq_acc[ot][3]; }
    }
#endif
}

__kernel void causal_attn_bwd_dkv_tc(
    __global const float* dO, __global const float* Q, __global const float* K, __global const float* V,
    __global const float* lse, __global const float* D_buf, __global float* dK, __global float* dV,
    int B, int T, int H, int H_kv, int HD
) {
#ifdef ARCHIPIELAGO_NV
    __local uint lk[64 * FA_LD];
    __local uint lv[64 * FA_LD];
    __local uint lq[32 * FA_LD];
    __local uint ldo[32 * FA_LD];
    __local uint lqt[64 * FA_VLD];
    __local uint ldot[64 * FA_VLD];
    __local ushort* lk16 = (__local ushort*)lk;
    __local ushort* lv16 = (__local ushort*)lv;
    __local ushort* lq16 = (__local ushort*)lq;
    __local ushort* ldo16 = (__local ushort*)ldo;
    __local ushort* lqt16 = (__local ushort*)lqt;
    __local ushort* ldot16 = (__local ushort*)ldot;
    __local float llse[32];
    __local float ldi[32];

    int bkv = get_group_id(0);
    int s0 = get_group_id(1) * 64;
    int lid = get_local_id(0);
    if (bkv >= B * H_kv || s0 >= T) return;

    int warp = lid >> 5, lane = lid & 31, g = lane >> 2, q = lane & 3;
    int b = bkv / H_kv, kvh = bkv - b * H_kv, group = H / H_kv;
    int D = H * HD, D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    int k_steps = HD >> 4;
    int o_tiles = HD >> 3;
    int wr0 = warp * 16 + g;
    int s_lo = s0 + wr0, s_hi = s_lo + 8;

    int kv_el = 64 * HD;
    for (int idx = lid; idx < kv_el; idx += 128) {
        int r = idx / HD, j = idx - r * HD, s = s0 + r;
        float kv = 0.0f, vv = 0.0f;
        if (s < T) {
            long off = (long)(b * T + s) * D_kv + kvh * HD + j;
            kv = K[off] * scale; vv = V[off];
        }
        lk16[r * (2 * FA_LD) + j] = (ushort)bf16_bits(kv);
        lv16[r * (2 * FA_LD) + j] = (ushort)bf16_bits(vv);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint ka[4][4], va[4][4];
    for (int ks = 0; ks < k_steps; ks++) {
        int r0 = wr0 * FA_LD + ks * 8, r1 = r0 + 8 * FA_LD;
        ka[ks][0] = lk[r0 + q]; ka[ks][1] = lk[r1 + q]; ka[ks][2] = lk[r0 + 4 + q]; ka[ks][3] = lk[r1 + 4 + q];
        va[ks][0] = lv[r0 + q]; va[ks][1] = lv[r1 + q]; va[ks][2] = lv[r0 + 4 + q]; va[ks][3] = lv[r1 + 4 + q];
    }

    float dk_acc[8][4], dv_acc[8][4];
    for (int ot = 0; ot < 8; ot++) for (int e = 0; e < 4; e++) { dk_acc[ot][e] = 0.0f; dv_acc[ot][e] = 0.0f; }
    int q_el = 32 * HD;

    for (int gi = 0; gi < group; gi++) {
        int h = kvh * group + gi, bh = b * H + h;
        for (int t0 = s0; t0 < T; t0 += 32) {
            if (lid < 32) {
                int tt = t0 + lid;
                llse[lid] = (tt < T) ? lse[(long)bh * T + tt] : 0.0f;
                ldi[lid] = (tt < T) ? D_buf[(long)bh * T + tt] : 0.0f;
            }
            for (int idx = lid; idx < q_el; idx += 128) {
                int r = idx / HD, j = idx - r * HD, tt = t0 + r;
                float qv = 0.0f, dov = 0.0f;
                if (tt < T) {
                    long off = (long)(b * T + tt) * D + h * HD + j;
                    qv = Q[off]; dov = dO[off];
                }
                ushort qb = (ushort)bf16_bits(qv), dob = (ushort)bf16_bits(dov);
                lq16[r * (2 * FA_LD) + j] = qb;
                lqt16[j * (2 * FA_VLD) + r] = qb;
                ldo16[r * (2 * FA_LD) + j] = dob;
                ldot16[j * (2 * FA_VLD) + r] = dob;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // S^T[16, 32] = K_warp[16, HD] @ Q_tile[32, HD]^T
            // dP^T[16, 32] = V_warp[16, HD] @ dO_tile[32, HD]^T
            float st[4][4], dpt[4][4];
            for (int ni = 0; ni < 4; ni++) for (int e = 0; e < 4; e++) { st[ni][e] = 0.0f; dpt[ni][e] = 0.0f; }
            for (int ks = 0; ks < k_steps; ks++) {
                for (int ni = 0; ni < 4; ni++) {
                    int qr = (ni * 8 + g) * FA_LD + ks * 8;
                    MMA_BF16(st[ni], ka[ks][0], ka[ks][1], ka[ks][2], ka[ks][3], lq[qr + q], lq[qr + 4 + q]);
                    MMA_BF16(dpt[ni], va[ks][0], va[ks][1], va[ks][2], va[ks][3], ldo[qr + q], ldo[qr + 4 + q]);
                }
            }

            float pt[4][4], dst[4][4];
            for (int ni = 0; ni < 4; ni++) {
                int c0 = ni * 8 + 2 * q, c1 = c0 + 1;
                int t_c0 = t0 + c0, t_c1 = t0 + c1;
                float p0 = (s_lo < T && t_c0 < T && t_c0 >= s_lo) ? exp(st[ni][0] - llse[c0]) : 0.0f;
                float p1 = (s_lo < T && t_c1 < T && t_c1 >= s_lo) ? exp(st[ni][1] - llse[c1]) : 0.0f;
                float p2 = (s_hi < T && t_c0 < T && t_c0 >= s_hi) ? exp(st[ni][2] - llse[c0]) : 0.0f;
                float p3 = (s_hi < T && t_c1 < T && t_c1 >= s_hi) ? exp(st[ni][3] - llse[c1]) : 0.0f;
                pt[ni][0] = p0; pt[ni][1] = p1; pt[ni][2] = p2; pt[ni][3] = p3;
                dst[ni][0] = p0 * (dpt[ni][0] - ldi[c0]) * scale;
                dst[ni][1] = p1 * (dpt[ni][1] - ldi[c1]) * scale;
                dst[ni][2] = p2 * (dpt[ni][2] - ldi[c0]) * scale;
                dst[ni][3] = p3 * (dpt[ni][3] - ldi[c1]) * scale;
            }

            uint p0_0 = bf16_pack(pt[0][0], pt[0][1]), p0_1 = bf16_pack(pt[0][2], pt[0][3]);
            uint p0_2 = bf16_pack(pt[1][0], pt[1][1]), p0_3 = bf16_pack(pt[1][2], pt[1][3]);
            uint p1_0 = bf16_pack(pt[2][0], pt[2][1]), p1_1 = bf16_pack(pt[2][2], pt[2][3]);
            uint p1_2 = bf16_pack(pt[3][0], pt[3][1]), p1_3 = bf16_pack(pt[3][2], pt[3][3]);
            uint d0_0 = bf16_pack(dst[0][0], dst[0][1]), d0_1 = bf16_pack(dst[0][2], dst[0][3]);
            uint d0_2 = bf16_pack(dst[1][0], dst[1][1]), d0_3 = bf16_pack(dst[1][2], dst[1][3]);
            uint d1_0 = bf16_pack(dst[2][0], dst[2][1]), d1_1 = bf16_pack(dst[2][2], dst[2][3]);
            uint d1_2 = bf16_pack(dst[3][0], dst[3][1]), d1_3 = bf16_pack(dst[3][2], dst[3][3]);
            for (int ot = 0; ot < o_tiles; ot++) {
                int vr = (ot * 8 + g) * FA_VLD;
                MMA_BF16(dv_acc[ot], p0_0, p0_1, p0_2, p0_3, ldot[vr + q], ldot[vr + 4 + q]);
                MMA_BF16(dv_acc[ot], p1_0, p1_1, p1_2, p1_3, ldot[vr + 8 + q], ldot[vr + 12 + q]);
                MMA_BF16(dk_acc[ot], d0_0, d0_1, d0_2, d0_3, lqt[vr + q], lqt[vr + 4 + q]);
                MMA_BF16(dk_acc[ot], d1_0, d1_1, d1_2, d1_3, lqt[vr + 8 + q], lqt[vr + 12 + q]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    for (int ot = 0; ot < o_tiles; ot++) {
        int c0 = ot * 8 + 2 * q, c1 = c0 + 1;
        if (s_lo < T) { long off = (long)(b * T + s_lo) * D_kv + kvh * HD; dK[off + c0] = dk_acc[ot][0]; dK[off + c1] = dk_acc[ot][1]; dV[off + c0] = dv_acc[ot][0]; dV[off + c1] = dv_acc[ot][1]; }
        if (s_hi < T) { long off = (long)(b * T + s_hi) * D_kv + kvh * HD; dK[off + c0] = dk_acc[ot][2]; dK[off + c1] = dk_acc[ot][3]; dV[off + c0] = dv_acc[ot][2]; dV[off + c1] = dv_acc[ot][3]; }
    }
#endif
}

// 64x64 register-blocked (4x4/thread) tiled SGEMM: C[M, N] = A[M, K] @ B[N, K]^T (forward Y = X @ W^T)
__kernel void sgemm_nt_tiled(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int N, int K,
    int add_c
) {
    __local float la[16][65];
    __local float lb[16][65];
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 64;
    int m0 = get_group_id(1) * 64;

    float c00=0,c01=0,c02=0,c03=0;
    float c10=0,c11=0,c12=0,c13=0;
    float c20=0,c21=0,c22=0,c23=0;
    float c30=0,c31=0,c32=0,c33=0;

    int r_ld = tid >> 2;        // 0..63
    int c_ld = (tid & 3) << 2;  // 0, 4, 8, 12
    int gm = m0 + r_ld;
    int gn = n0 + r_ld;
    int mr = ly << 2;
    int nr = lx << 2;

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int kc = k0 + c_ld + u;
            la[c_ld + u][r_ld] = (gm < M && kc < K) ? A[(long)gm * K + kc] : 0.0f;
            lb[c_ld + u][r_ld] = (gn < N && kc < K) ? B[(long)gn * K + kc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            float a0 = la[j][mr], a1 = la[j][mr + 1], a2 = la[j][mr + 2], a3 = la[j][mr + 3];
            float b0 = lb[j][nr], b1 = lb[j][nr + 1], b2 = lb[j][nr + 2], b3 = lb[j][nr + 3];
            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01); c02 = fma(a0, b2, c02); c03 = fma(a0, b3, c03);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11); c12 = fma(a1, b2, c12); c13 = fma(a1, b3, c13);
            c20 = fma(a2, b0, c20); c21 = fma(a2, b1, c21); c22 = fma(a2, b2, c22); c23 = fma(a2, b3, c23);
            c30 = fma(a3, b0, c30); c31 = fma(a3, b1, c31); c32 = fma(a3, b2, c32); c33 = fma(a3, b3, c33);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float vals[4][4] = {{c00,c01,c02,c03},{c10,c11,c12,c13},{c20,c21,c22,c23},{c30,c31,c32,c33}};
    #pragma unroll
    for (int dr = 0; dr < 4; dr++) {
        int om = m0 + mr + dr;
        if (om < M) {
            #pragma unroll
            for (int dc = 0; dc < 4; dc++) {
                int on = n0 + nr + dc;
                if (on < N) {
                    long idx = (long)om * N + on;
                    if (add_c) C[idx] += vals[dr][dc]; else C[idx] = vals[dr][dc];
                }
            }
        }
    }
}

// 64x64 register-blocked (4x4/thread) tiled SGEMM: C[M, N] = A[M, K] @ B[K, N] (backward dX = dY @ W)
__kernel void sgemm_nn_tiled(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int N, int K,
    int add_c
) {
    __local float la[16][65];
    __local float lb[16][65];
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 64;
    int m0 = get_group_id(1) * 64;

    float c00=0,c01=0,c02=0,c03=0;
    float c10=0,c11=0,c12=0,c13=0;
    float c20=0,c21=0,c22=0,c23=0;
    float c30=0,c31=0,c32=0,c33=0;

    int ra = tid >> 2;          // 0..63
    int ca = (tid & 3) << 2;    // 0, 4, 8, 12
    int rb = tid >> 4;          // 0..15
    int cb = (tid & 15) << 2;   // 0, 4, ..., 60
    int gm = m0 + ra;
    int mr = ly << 2;
    int nr = lx << 2;

    for (int k0 = 0; k0 < K; k0 += 16) {
        int bk = k0 + rb;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int kc = k0 + ca + u;
            la[ca + u][ra] = (gm < M && kc < K) ? A[(long)gm * K + kc] : 0.0f;
            int bn = n0 + cb + u;
            lb[rb][cb + u] = (bk < K && bn < N) ? B[(long)bk * N + bn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            float a0 = la[j][mr], a1 = la[j][mr + 1], a2 = la[j][mr + 2], a3 = la[j][mr + 3];
            float b0 = lb[j][nr], b1 = lb[j][nr + 1], b2 = lb[j][nr + 2], b3 = lb[j][nr + 3];
            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01); c02 = fma(a0, b2, c02); c03 = fma(a0, b3, c03);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11); c12 = fma(a1, b2, c12); c13 = fma(a1, b3, c13);
            c20 = fma(a2, b0, c20); c21 = fma(a2, b1, c21); c22 = fma(a2, b2, c22); c23 = fma(a2, b3, c23);
            c30 = fma(a3, b0, c30); c31 = fma(a3, b1, c31); c32 = fma(a3, b2, c32); c33 = fma(a3, b3, c33);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float vals[4][4] = {{c00,c01,c02,c03},{c10,c11,c12,c13},{c20,c21,c22,c23},{c30,c31,c32,c33}};
    #pragma unroll
    for (int dr = 0; dr < 4; dr++) {
        int om = m0 + mr + dr;
        if (om < M) {
            #pragma unroll
            for (int dc = 0; dc < 4; dc++) {
                int on = n0 + nr + dc;
                if (on < N) {
                    long idx = (long)om * N + on;
                    if (add_c) C[idx] += vals[dr][dc]; else C[idx] = vals[dr][dc];
                }
            }
        }
    }
}

// 32x32 tiled SGEMM: C[M, N] = A[K, M]^T @ B[K, N] (backward dW = dY^T @ X)
__kernel void sgemm_tn_tiled(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int N, int K,
    int add_c
) {
    __local float la[32][33];
    __local float lb[32][33];
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 32;
    int m0 = get_group_id(1) * 32;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    int r_ld = tid >> 3;
    int col4 = (tid & 7) << 2;

    for (int k0 = 0; k0 < K; k0 += 32) {
        int bk = k0 + r_ld;
        for (int u = 0; u < 4; u++) {
            int am = m0 + col4 + u;
            int bn = n0 + col4 + u;
            la[r_ld][col4 + u] = (bk < K && am < M) ? A[(long)bk * M + am] : 0.0f;
            lb[r_ld][col4 + u] = (bk < K && bn < N) ? B[(long)bk * N + bn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int mr = ly << 1;
        int nr = lx << 1;
        for (int j = 0; j < 32; j++) {
            float a0 = la[j][mr], a1 = la[j][mr + 1];
            float b0 = lb[j][nr], b1 = lb[j][nr + 1];
            c00 = fma(a0, b0, c00);
            c01 = fma(a0, b1, c01);
            c10 = fma(a1, b0, c10);
            c11 = fma(a1, b1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int om0 = m0 + (ly << 1), om1 = om0 + 1;
    int on0 = n0 + (lx << 1), on1 = on0 + 1;
    if (om0 < M && on0 < N) { long i = (long)om0 * N + on0; if (add_c) C[i] += c00; else C[i] = c00; }
    if (om0 < M && on1 < N) { long i = (long)om0 * N + on1; if (add_c) C[i] += c01; else C[i] = c01; }
    if (om1 < M && on0 < N) { long i = (long)om1 * N + on0; if (add_c) C[i] += c10; else C[i] = c10; }
    if (om1 < M && on1 < N) { long i = (long)om1 * N + on1; if (add_c) C[i] += c11; else C[i] = c11; }
}

__kernel void emb_fwd(__global const float* E, __global const int* toks, __global float* X, int N, int D) {
    int gid = get_global_id(0);
    if (gid >= N * D) return;
    int n = gid / D;
    int d = gid - n * D;
    X[gid] = E[(long)toks[n] * D + d];
}

__kernel void emb_bwd(__global const float* dX, __global const int* toks, __global float* dE, int N, int D) {
    int gid = get_global_id(0);
    if (gid >= N * D) return;
    int n = gid / D;
    int d = gid - n * D;
    int tok = toks[n];
    float val = dX[gid];
#ifdef ARCHIPIELAGO_NV
    __global float* dst = dE + (long)tok * D + d;
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(val));
#else
    __global volatile uint* p = (__global volatile uint*)(dE + (long)tok * D + d);
    uint old = *p, expected;
    do {
        expected = old;
        uint next = as_uint(as_float(expected) + val);
        old = atomic_cmpxchg(p, expected, next);
    } while (old != expected);
#endif
}

__kernel void reduce_mean(__global float* buf, int N) {
    __local float lsum[256];
    int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = lid; i < N; i += 256) s += buf[i];
    lsum[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) buf[0] = lsum[0] / (float)N;
}

__kernel void vec_add(__global float* dst, __global const float* src, int len) {
    int i = get_global_id(0);
    if (i < len) dst[i] += src[i];
}

__kernel void vec_copy(__global float* dst, __global const float* src, int len) {
    int i = get_global_id(0);
    if (i < len) dst[i] = src[i];
}

__kernel void rmsnorm_fwd(__global const float* X, __global const float* W, __global float* Z, __global float* rstd, int N, int D) {
    __local float lsum[128];
    int n = get_group_id(0);
    int lid = get_local_id(0);
    if (n >= N) return;
    __global const float* xn = X + (long)n * D;
    __global float* zn = Z + (long)n * D;
    float s = 0.0f;
    for (int i = lid; i < D; i += 128) s = fma(xn[i], xn[i], s);
#ifdef ARCHIPIELAGO_NV
    float ts;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(s)); s += ts;
    if ((lid & 31) == 0) lsum[lid >> 5] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = (lsum[0] + lsum[1]) + (lsum[2] + lsum[3]);
    float inv = rsqrt(tot / (float)D + 1e-6f);
#else
    lsum[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(lsum[0] / (float)D + 1e-6f);
#endif
    if (lid == 0) rstd[n] = inv;
    for (int i = lid; i < D; i += 128) zn[i] = xn[i] * inv * W[i];
}

__kernel void rmsnorm_bwd_dx(
    __global const float* dZ,
    __global const float* X,
    __global const float* W,
    __global const float* rstd,
    __global float* dX,
    int N, int D, int add_dx
) {
    __local float lsum[128];
    int n = get_group_id(0);
    int lid = get_local_id(0);
    if (n >= N) return;
    __global const float* dzn = dZ + (long)n * D;
    __global const float* xn = X + (long)n * D;
    __global float* dxn = dX + (long)n * D;
    float inv = rstd[n];
    float dot = 0.0f;
    for (int i = lid; i < D; i += 128) dot = fma(dzn[i] * W[i], xn[i], dot);
#ifdef ARCHIPIELAGO_NV
    float td;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(td) : "f"(dot)); dot += td;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(td) : "f"(dot)); dot += td;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(td) : "f"(dot)); dot += td;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(td) : "f"(dot)); dot += td;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(td) : "f"(dot)); dot += td;
    if ((lid & 31) == 0) lsum[lid >> 5] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = (lsum[0] + lsum[1]) + (lsum[2] + lsum[3]);
    float coeff = tot * inv * inv / (float)D;
#else
    lsum[lid] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float coeff = lsum[0] * inv * inv / (float)D;
#endif
    for (int i = lid; i < D; i += 128) {
        float g = inv * (dzn[i] * W[i] - xn[i] * coeff);
        if (add_dx) dxn[i] += g; else dxn[i] = g;
    }
}

// 100% coalesced 2D rmsnorm_bwd_dw: local [32, 8] (x = d, y = token slice), lock-free atomic reduction into dW[d].
__kernel void rmsnorm_bwd_dw(
    __global const float* dZ,
    __global const float* X,
    __global const float* rstd,
    __global float* dW,
    int N, int D
) {
    __local float lsum[8][32];
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int d = get_group_id(0) * 32 + lx;
    int ny = get_num_groups(1) * 8;
    int n0 = get_group_id(1) * 8 + ly;
    float acc = 0.0f;
    if (d < D) {
        for (int n = n0; n < N; n += ny) {
            acc = fma(dZ[(long)n * D + d], X[(long)n * D + d] * rstd[n], acc);
        }
    }
    lsum[ly][lx] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ly == 0 && d < D) {
        float tot = ((lsum[0][lx] + lsum[1][lx]) + (lsum[2][lx] + lsum[3][lx]))
                  + ((lsum[4][lx] + lsum[5][lx]) + (lsum[6][lx] + lsum[7][lx]));
#ifdef ARCHIPIELAGO_NV
        __global float* dst = dW + d;
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(tot));
#else
        __global volatile uint* p = (__global volatile uint*)(dW + d);
        uint old = *p, expected;
        do {
            expected = old;
            uint next = as_uint(as_float(expected) + tot);
            old = atomic_cmpxchg(p, expected, next);
        } while (old != expected);
#endif
    }
}

__kernel void rope_inplace(
    __global float* X,
    __global const float* cos_tab,
    __global const float* sin_tab,
    int B, int T, int H, int HD, float sign
) {
    int half_d = HD >> 1;
    int total = B * T * H * half_d;
    int gid = get_global_id(0);
    if (gid >= total) return;
    int j = gid % half_d;
    int tmp = gid / half_d;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;
    long base = ((long)(b * T + t) * H + h) * HD;
    float c = cos_tab[t * half_d + j];
    float s = sin_tab[t * half_d + j] * sign;
    float x0 = X[base + j];
    float x1 = X[base + half_d + j];
    X[base + j] = x0 * c - x1 * s;
    X[base + half_d + j] = x0 * s + x1 * c;
}

#ifndef ATTN_HD_MAX
#define ATTN_HD_MAX 128
#endif

// FlashAttention-2 16x16 tiled coalesced GQA causal forward
__kernel void causal_attn_fwd(
    __global const float* Q,
    __global const float* K,
    __global const float* V,
    __global float* O,
    __global float* lse,
    int B, int T, int H, int H_kv, int HD
) {
    __local float lq[16][ATTN_HD_MAX];
    __local float lkv[16][ATTN_HD_MAX];
    __local float lo[16][ATTN_HD_MAX];
    __local float sp[16][16];
    __local float row_m[16];
    __local float row_l[16];
    __local float row_alpha[16];

    int bh = get_group_id(0);
    int t_blk = get_group_id(1);
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int t0 = t_blk * 16;
    if (bh >= B * H || t0 >= T) return;

    int b = bh / H;
    int h = bh - b * H;
    int kvh = h / (H / H_kv);
    int D = H * HD;
    int D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);

    if (lx == 0) {
        row_m[ly] = -1e30f;
        row_l[ly] = 0.0f;
    }
    int total_el = 16 * HD;
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD;
        int j = idx - r * HD;
        int t = t0 + r;
        lq[r][j] = (t < T) ? Q[(long)(b * T + t) * D + h * HD + j] * scale : 0.0f;
        lo[r][j] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int t_max = (t0 + 16 < T) ? (t0 + 16) : T;
    for (int s0 = 0; s0 < t_max; s0 += 16) {
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD;
            int j = idx - r * HD;
            int s = s0 + r;
            lkv[r][j] = (s < T) ? K[(long)(b * T + s) * D_kv + kvh * HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int t = t0 + ly;
        int s = s0 + lx;
        float dot = -1e30f;
        if (t < T && s <= t && s < T) {
            dot = 0.0f;
            for (int j = 0; j < HD; j++) dot = fma(lq[ly][j], lkv[lx][j], dot);
        }
        sp[ly][lx] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lx == 0) {
            float mt = -1e30f;
            for (int c = 0; c < 16; c++) {
                float v = sp[ly][c];
                if (v > mt) mt = v;
            }
            float m_old = row_m[ly];
            float m_new = (mt > m_old) ? mt : m_old;
            float alpha = (m_old > -1e20f) ? exp(m_old - m_new) : 0.0f;
            row_m[ly] = m_new;
            row_alpha[ly] = alpha;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float p = (t < T && s <= t && s < T) ? exp(sp[ly][lx] - row_m[ly]) : 0.0f;
        sp[ly][lx] = p;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lx == 0) {
            float lt = 0.0f;
            for (int c = 0; c < 16; c++) lt += sp[ly][c];
            row_l[ly] = row_l[ly] * row_alpha[ly] + lt;
        }
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD;
            int j = idx - r * HD;
            int sr = s0 + r;
            lkv[r][j] = (sr < T) ? V[(long)(b * T + sr) * D_kv + kvh * HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD;
            int j = idx - r * HD;
            float acc = lo[r][j] * row_alpha[r];
            #pragma unroll
            for (int c = 0; c < 16; c++) acc = fma(sp[r][c], lkv[c][j], acc);
            lo[r][j] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lx == 0 && (t0 + ly) < T) {
        lse[(long)bh * T + t0 + ly] = row_m[ly] + log(row_l[ly] + 1e-9f);
    }
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD;
        int j = idx - r * HD;
        int t = t0 + r;
        if (t < T) {
            O[(long)(b * T + t) * D + h * HD + j] = lo[r][j] / (row_l[r] + 1e-9f);
        }
    }
}

// FlashAttention-2 16x16 tiled coalesced GQA backward dQ (no redundant K reload!)
__kernel void causal_attn_bwd_dq(
    __global const float* dO,
    __global const float* Q,
    __global const float* K,
    __global const float* V,
    __global const float* O,
    __global const float* lse,
    __global float* dQ,
    __global float* D_buf,
    int B, int T, int H, int H_kv, int HD
) {
    __local float lq[16][ATTN_HD_MAX];
    __local float ldo[16][ATTN_HD_MAX];
    __local float ldq[16][ATTN_HD_MAX];
    __local float lk[16][ATTN_HD_MAX];
    __local float lv[16][ATTN_HD_MAX];
    __local float sp[16][16];
    __local float row_di[16];
    __local float row_lse[16];

    int bh = get_group_id(0);
    int t_blk = get_group_id(1);
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int t0 = t_blk * 16;
    if (bh >= B * H || t0 >= T) return;

    int b = bh / H;
    int h = bh - b * H;
    int kvh = h / (H / H_kv);
    int D = H * HD;
    int D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    int total_el = 16 * HD;

    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD;
        int j = idx - r * HD;
        int t = t0 + r;
        if (t < T) {
            long off = (long)(b * T + t) * D + h * HD + j;
            lq[r][j] = Q[off] * scale;
            ldo[r][j] = dO[off];
            lk[r][j] = O[off];
        } else {
            lq[r][j] = 0.0f;
            ldo[r][j] = 0.0f;
            lk[r][j] = 0.0f;
        }
        ldq[r][j] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lx == 0) {
        int t = t0 + ly;
        float dv = 0.0f;
        if (t < T) {
            for (int j = 0; j < HD; j++) dv = fma(ldo[ly][j], lk[ly][j], dv);
            D_buf[(long)bh * T + t] = dv;
            row_lse[ly] = lse[(long)bh * T + t];
        } else {
            row_lse[ly] = 0.0f;
        }
        row_di[ly] = dv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int t_max = (t0 + 16 < T) ? (t0 + 16) : T;
    for (int s0 = 0; s0 < t_max; s0 += 16) {
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD;
            int j = idx - r * HD;
            int s = s0 + r;
            if (s < T) {
                long off = (long)(b * T + s) * D_kv + kvh * HD + j;
                lk[r][j] = K[off];
                lv[r][j] = V[off];
            } else {
                lk[r][j] = 0.0f;
                lv[r][j] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int t = t0 + ly;
        int s = s0 + lx;
        float ds_v = 0.0f;
        if (t < T && s <= t && s < T) {
            float qk = 0.0f, dp = 0.0f;
            for (int j = 0; j < HD; j++) {
                qk = fma(lq[ly][j], lk[lx][j], qk);
                dp = fma(ldo[ly][j], lv[lx][j], dp);
            }
            float p = exp(qk - row_lse[ly]);
            ds_v = p * (dp - row_di[ly]) * scale;
        }
        sp[ly][lx] = ds_v;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD;
            int j = idx - r * HD;
            float acc = ldq[r][j];
            #pragma unroll
            for (int c = 0; c < 16; c++) acc = fma(sp[r][c], lk[c][j], acc);
            ldq[r][j] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD;
        int j = idx - r * HD;
        int t = t0 + r;
        if (t < T) dQ[(long)(b * T + t) * D + h * HD + j] = ldq[r][j];
    }
}

// FlashAttention-2 16x16 tiled coalesced GQA backward dK & dV (no redundant Q reload, zero atomics!)
__kernel void causal_attn_bwd_dkv(
    __global const float* dO,
    __global const float* Q,
    __global const float* K,
    __global const float* V,
    __global const float* lse,
    __global const float* D_buf,
    __global float* dK,
    __global float* dV,
    int B, int T, int H, int H_kv, int HD
) {
    __local float lk[16][ATTN_HD_MAX];
    __local float lv[16][ATTN_HD_MAX];
    __local float ldk[16][ATTN_HD_MAX];
    __local float ldv[16][ATTN_HD_MAX];
    __local float lq[16][ATTN_HD_MAX];
    __local float ldo[16][ATTN_HD_MAX];
    __local float sp[16][16];
    __local float ds[16][16];

    int bkv = get_group_id(0);
    int s_blk = get_group_id(1);
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int s0 = s_blk * 16;
    if (bkv >= B * H_kv || s0 >= T) return;

    int b = bkv / H_kv;
    int kvh = bkv - b * H_kv;
    int group = H / H_kv;
    int D = H * HD;
    int D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    int total_el = 16 * HD;

    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD;
        int j = idx - r * HD;
        int s = s0 + r;
        if (s < T) {
            long off = (long)(b * T + s) * D_kv + kvh * HD + j;
            lk[r][j] = K[off] * scale;
            lv[r][j] = V[off];
        } else {
            lk[r][j] = 0.0f;
            lv[r][j] = 0.0f;
        }
        ldk[r][j] = 0.0f;
        ldv[r][j] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int g = 0; g < group; g++) {
        int h = kvh * group + g;
        int bh = b * H + h;
        for (int t0 = s0; t0 < T; t0 += 16) {
            for (int idx = tid; idx < total_el; idx += 256) {
                int r = idx / HD;
                int j = idx - r * HD;
                int t = t0 + r;
                if (t < T) {
                    long off = (long)(b * T + t) * D + h * HD + j;
                    lq[r][j] = Q[off];
                    ldo[r][j] = dO[off];
                } else {
                    lq[r][j] = 0.0f;
                    ldo[r][j] = 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            int s = s0 + ly;
            int t = t0 + lx;
            float p = 0.0f, dsv = 0.0f;
            if (s < T && t < T && t >= s) {
                float qk = 0.0f, dp = 0.0f;
                for (int j = 0; j < HD; j++) {
                    qk = fma(lq[lx][j], lk[ly][j], qk);
                    dp = fma(ldo[lx][j], lv[ly][j], dp);
                }
                p = exp(qk - lse[(long)bh * T + t]);
                dsv = p * (dp - D_buf[(long)bh * T + t]) * scale;
            }
            sp[ly][lx] = p;
            ds[ly][lx] = dsv;
            barrier(CLK_LOCAL_MEM_FENCE);

            for (int idx = tid; idx < total_el; idx += 256) {
                int r = idx / HD;
                int j = idx - r * HD;
                float av = ldv[r][j], ak = ldk[r][j];
                #pragma unroll
                for (int c = 0; c < 16; c++) {
                    av = fma(sp[r][c], ldo[c][j], av);
                    ak = fma(ds[r][c], lq[c][j], ak);
                }
                ldv[r][j] = av;
                ldk[r][j] = ak;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD;
        int j = idx - r * HD;
        int s = s0 + r;
        if (s < T) {
            long off = (long)(b * T + s) * D_kv + kvh * HD + j;
            dK[off] = ldk[r][j];
            dV[off] = ldv[r][j];
        }
    }
}

__kernel void swiglu_fwd(__global const float* U, __global float* M, int N, int H) {
    int gid = get_global_id(0);
    if (gid >= N * H) return;
    int n = gid / H;
    int j = gid - n * H;
    long base = (long)n * (H << 1);
    float g = U[base + j];
    float u = U[base + H + j];
    float sig = 1.0f / (1.0f + exp(-g));
    M[gid] = (g * sig) * u;
}

__kernel void swiglu_bwd(__global const float* dM, __global const float* U, __global float* dU, int N, int H) {
    int gid = get_global_id(0);
    if (gid >= N * H) return;
    int n = gid / H;
    int j = gid - n * H;
    long base = (long)n * (H << 1);
    float g = U[base + j];
    float u = U[base + H + j];
    float dm = dM[gid];
    float sig = 1.0f / (1.0f + exp(-g));
    float silu_g = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    dU[base + j] = dm * u * dsilu;
    dU[base + H + j] = dm * silu_g;
}

__kernel void cross_entropy_fwd_bwd(
    __global const float* logits,
    __global const int* targets,
    __global float* dlogits,
    __global float* losses,
    int N, int V, float inv_n
) {
    __local float lred[128];
    int t = get_group_id(0);
    int lid = get_local_id(0);
    if (t >= N) return;
    __global const float* lt = logits + (long)t * V;
    __global float* dl = dlogits + (long)t * V;

    float lmax = -1e30f;
    if (V <= 2048) {
        float lv[16];
        int cnt = 0;
        for (int i = lid; i < V; i += 128) {
            float v = lt[i];
            lv[cnt++] = v;
            if (v > lmax) lmax = v;
        }
#ifdef ARCHIPIELAGO_NV
        float tm;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(lmax)); lmax = fmax(lmax, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(lmax)); lmax = fmax(lmax, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(lmax)); lmax = fmax(lmax, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(lmax)); lmax = fmax(lmax, tm);
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tm) : "f"(lmax)); lmax = fmax(lmax, tm);
        if ((lid & 31) == 0) lred[lid >> 5] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float max_v = fmax(fmax(lred[0], lred[1]), fmax(lred[2], lred[3]));
#else
        lred[lid] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 64; off > 0; off >>= 1) {
            if (lid < off && lred[lid + off] > lred[lid]) lred[lid] = lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float max_v = lred[0];
#endif
        float lsum = 0.0f;
        for (int j = 0; j < cnt; j++) {
            float e = exp(lv[j] - max_v);
            lv[j] = e;
            lsum += e;
        }
#ifdef ARCHIPIELAGO_NV
        float ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(lsum)); lsum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(lsum)); lsum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(lsum)); lsum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(lsum)); lsum += ts;
        asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(ts) : "f"(lsum)); lsum += ts;
        if ((lid & 31) == 0) lred[4 + (lid >> 5)] = lsum;
        barrier(CLK_LOCAL_MEM_FENCE);
        float sum_e = (lred[4] + lred[5]) + (lred[6] + lred[7]) + 1e-9f;
#else
        lred[lid] = lsum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 64; off > 0; off >>= 1) {
            if (lid < off) lred[lid] += lred[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float sum_e = lred[0] + 1e-9f;
#endif
        float inv_s = 1.0f / sum_e;
        int tgt = targets[t];
        int j = 0;
        for (int i = lid; i < V; i += 128) {
            float p = lv[j++] * inv_s;
            dl[i] = (p - (i == tgt ? 1.0f : 0.0f)) * inv_n;
        }
        if (lid == 0) {
            float log_p = (lt[tgt] - max_v) - log(sum_e);
            losses[t] = -log_p;
        }
        return;
    }

    for (int i = lid; i < V; i += 128) {
        float v = lt[i];
        if (v > lmax) lmax = v;
    }
    lred[lid] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off && lred[lid + off] > lred[lid]) lred[lid] = lred[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_v = lred[0];

    float lsum = 0.0f;
    for (int i = lid; i < V; i += 128) {
        float e = exp(lt[i] - max_v);
        dl[i] = e;
        lsum += e;
    }
    lred[lid] = lsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lred[lid] += lred[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sum_e = lred[0] + 1e-9f;
    float inv_s = 1.0f / sum_e;
    int tgt = targets[t];
    for (int i = lid; i < V; i += 128) {
        float p = dl[i] * inv_s;
        dl[i] = (p - (i == tgt ? 1.0f : 0.0f)) * inv_n;
    }
    if (lid == 0) {
        float log_p = (lt[tgt] - max_v) - log(sum_e);
        losses[t] = -log_p;
    }
}

__kernel void adamw_step(
    __global float* w,
    __global float* g,
    __global float* m,
    __global float* v,
    int len,
    float lr, float beta1, float beta2, float eps, float wd,
    float bc1, float bc2
) {
    int i = get_global_id(0);
    if (i >= len) return;
    float gi = g[i];
    if (gi > 5.0f) gi = 5.0f;
    if (gi < -5.0f) gi = -5.0f;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mh = mi * bc1;
    float vh = vi * bc2;
    w[i] = w[i] * (1.0f - lr * wd) - lr * mh / (sqrt(vh) + eps);
    g[i] = 0.0f;
}
"#;

struct ParamBuf {
    w: ClMem,
    g: ClMem,
    m: ClMem,
    v: ClMem,
    len: usize,
    wd: f32,
}

struct GpuTrainLayer {
    m_norm: ParamBuf,
    wq: ParamBuf,
    wk: ParamBuf,
    wv: ParamBuf,
    wo: ParamBuf,
    f_norm: ParamBuf,
    w_up: ParamBuf,
    w_dn: ParamBuf,
    // Saved activations for backward
    x_in: ClMem,
    z1: ClMem,
    rstd1: ClMem,
    q: ClMem,
    k: ClMem,
    v: ClMem,
    attn_o: ClMem,
    lse: ClMem,
    x_mid: ClMem,
    z2: ClMem,
    rstd2: ClMem,
    u_ffn: ClMem,
    m_ffn: ClMem,
}

/// 100% VRAM-Resident OpenCL 1.2 Batched Full-Parameter Trainer (Zero Python, Zero CUDA).
pub struct GpuResidentTrainer<'a> {
    pub cart: &'a DwcCartridge,
    pub device_name: String,
    pub batch_size: usize,
    pub seq_len: usize,
    rt: ClRuntime,
    tc_on: bool,
    k_nt: ClKernel,
    k_nn: ClKernel,
    k_tn: ClKernel,
    k_nt_tc: ClKernel,
    k_nn_tc: ClKernel,
    k_tn_tc: ClKernel,
    k_splitk_reduce: ClKernel,
    splitk_p: ClMem,
    k_emb_fwd: ClKernel,
    k_emb_bwd: ClKernel,
    k_reduce_mean: ClKernel,
    k_copy: ClKernel,
    k_rms_fwd: ClKernel,
    k_rms_bwd_dx: ClKernel,
    k_rms_bwd_dw: ClKernel,
    k_rope: ClKernel,
    k_attn_fwd: ClKernel,
    k_attn_bwd_dq: ClKernel,
    k_attn_bwd_dkv: ClKernel,
    k_attn_fwd_tc: ClKernel,
    k_attn_bwd_dq_tc: ClKernel,
    k_attn_bwd_dkv_tc: ClKernel,
    k_swiglu_fwd: ClKernel,
    k_swiglu_bwd: ClKernel,
    k_ce: ClKernel,
    k_adamw: ClKernel,
    emb: ParamBuf,
    head: ParamBuf,
    norm_w: ParamBuf,
    layers: Vec<GpuTrainLayer>,
    cos_tab: ClMem,
    sin_tab: ClMem,
    toks_in: ClMem,
    toks_tgt: ClMem,
    x_cur: ClMem,
    zf: ClMem,
    rstd_f: ClMem,
    logits: ClMem,
    dlogits: ClMem,
    losses: ClMem,
    dx: ClMem,
    dx2: ClMem,
    dq: ClMem,
    dk: ClMem,
    dv: ClMem,
    d_buf: ClMem,
    du: ClMem,
    dm: ClMem,
    step_num: usize,
}

fn dequant_tensor_f32(cart: &DwcCartridge, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let q_bytes = cart.tensor_u8(&format!("{name}.q"))?;
    let s_f32 = cart.tensor_f32(&format!("{name}.s"))?;
    let mut out = vec![0.0f32; rows * cols];
    if cart.header.quant_mode == 1 && name != "emb" {
        let nb = cols / 32;
        for r in 0..rows {
            for b in 0..nb {
                let sc = s_f32[r * nb + b];
                let qoff = r * (nb * 16) + b * 16;
                let ooff = r * cols + b * 32;
                for j in 0..16 {
                    let byte = q_bytes[qoff + j];
                    out[ooff + j] = ((byte & 0x0F) as i32 - 8) as f32 * sc;
                    out[ooff + 16 + j] = ((byte >> 4) as i32 - 8) as f32 * sc;
                }
            }
        }
    } else {
        for r in 0..rows {
            let sc = s_f32[r];
            for c in 0..cols {
                out[r * cols + c] = (q_bytes[r * cols + c] as i8) as f32 * sc;
            }
        }
    }
    Ok(out)
}

impl<'a> GpuResidentTrainer<'a> {
    pub fn supports(cart: &DwcCartridge) -> bool {
        let cfg = &cart.header.config;
        cfg.num_experts == 0
            && !cfg.layer_types.is_empty()
            && cfg.layer_types.iter().all(|&t| t == 3)
            && cfg.attn_heads == cfg.delta_heads
    }

    fn make_param(rt: &mut ClRuntime, data: &[f32], wd: f32) -> Result<ParamBuf, String> {
        let len = data.len();
        Ok(ParamBuf {
            w: rt.upload_rw_f32(data)?,
            g: rt.zeros(len * 4)?,
            m: rt.zeros(len * 4)?,
            v: rt.zeros(len * 4)?,
            len,
            wd,
        })
    }

    pub fn new(cart: &'a DwcCartridge, device_index: usize, batch_size: usize, seq_len: usize) -> Result<Self, String> {
        if !Self::supports(cart) {
            return Err("GpuResidentTrainer currently supports dense MHA/GQA (H==KV) cartridges".into());
        }
        let cfg = &cart.header.config;
        let hd_chk = cfg.d_model / cfg.attn_heads;
        let opts = if hd_chk <= 64 {
            "-cl-fast-relaxed-math -D ATTN_HD_MAX=64"
        } else {
            "-cl-fast-relaxed-math -D ATTN_HD_MAX=128"
        };
        let mut rt = ClRuntime::new(device_index, TRAIN_CL_SRC, opts)?;
        let device_name = rt.info.name.clone();
        let tc_on = rt.info.vendor.contains("NVIDIA") && std::env::var_os("ARCHIPIELAGO_NO_TC").is_none();

        let k_nt = rt.kernel("sgemm_nt_tiled")?;
        let k_nn = rt.kernel("sgemm_nn_tiled")?;
        let k_tn = rt.kernel("sgemm_tn_tiled")?;
        let k_nt_tc = rt.kernel("gemm_nt_tc")?;
        let k_nn_tc = rt.kernel("gemm_nn_tc")?;
        let k_tn_tc = rt.kernel("gemm_tn_tc")?;
        let k_splitk_reduce = rt.kernel("splitk_reduce")?;
        let k_emb_fwd = rt.kernel("emb_fwd")?;
        let k_emb_bwd = rt.kernel("emb_bwd")?;
        let k_reduce_mean = rt.kernel("reduce_mean")?;
        let k_copy = rt.kernel("vec_copy")?;
        let k_rms_fwd = rt.kernel("rmsnorm_fwd")?;
        let k_rms_bwd_dx = rt.kernel("rmsnorm_bwd_dx")?;
        let k_rms_bwd_dw = rt.kernel("rmsnorm_bwd_dw")?;
        let k_rope = rt.kernel("rope_inplace")?;
        let k_attn_fwd = rt.kernel("causal_attn_fwd")?;
        let k_attn_bwd_dq = rt.kernel("causal_attn_bwd_dq")?;
        let k_attn_bwd_dkv = rt.kernel("causal_attn_bwd_dkv")?;
        let k_attn_fwd_tc = rt.kernel("causal_attn_fwd_tc")?;
        let k_attn_bwd_dq_tc = rt.kernel("causal_attn_bwd_dq_tc")?;
        let k_attn_bwd_dkv_tc = rt.kernel("causal_attn_bwd_dkv_tc")?;
        let k_swiglu_fwd = rt.kernel("swiglu_fwd")?;
        let k_swiglu_bwd = rt.kernel("swiglu_bwd")?;
        let k_ce = rt.kernel("cross_entropy_fwd_bwd")?;
        let k_adamw = rt.kernel("adamw_step")?;

        let cfg = &cart.header.config;
        let v_sz = cfg.vocab_size;
        let d = cfg.d_model;
        let h_sh = cfg.h_shared;
        let n_h = cfg.attn_heads;
        let hd = d / n_h;
        let n_tok = batch_size * seq_len;

        let emb_f32 = dequant_tensor_f32(cart, "emb", v_sz, d)?;
        let head_f32 = dequant_tensor_f32(cart, "head", v_sz, d)?;
        let emb = Self::make_param(&mut rt, &emb_f32, 0.01)?;
        let head = Self::make_param(&mut rt, &head_f32, 0.01)?;
        let norm_w = Self::make_param(&mut rt, cart.tensor_f32("norm.w")?, 0.0)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(GpuTrainLayer {
                m_norm: Self::make_param(&mut rt, cart.tensor_f32(&format!("L{i}.m_norm"))?, 0.0)?,
                wq: Self::make_param(&mut rt, &dequant_tensor_f32(cart, &format!("L{i}.q"), d, d)?, 0.01)?,
                wk: Self::make_param(&mut rt, &dequant_tensor_f32(cart, &format!("L{i}.k"), d, d)?, 0.01)?,
                wv: Self::make_param(&mut rt, &dequant_tensor_f32(cart, &format!("L{i}.v"), d, d)?, 0.01)?,
                wo: Self::make_param(&mut rt, &dequant_tensor_f32(cart, &format!("L{i}.out"), d, d)?, 0.01)?,
                f_norm: Self::make_param(&mut rt, cart.tensor_f32(&format!("L{i}.f_norm"))?, 0.0)?,
                w_up: Self::make_param(&mut rt, &dequant_tensor_f32(cart, &format!("L{i}.sh_up"), 2 * h_sh, d)?, 0.01)?,
                w_dn: Self::make_param(&mut rt, &dequant_tensor_f32(cart, &format!("L{i}.sh_dn"), d, h_sh)?, 0.01)?,
                x_in: rt.zeros(n_tok * d * 4)?,
                z1: rt.zeros(n_tok * d * 4)?,
                rstd1: rt.zeros(n_tok * 4)?,
                q: rt.zeros(n_tok * d * 4)?,
                k: rt.zeros(n_tok * d * 4)?,
                v: rt.zeros(n_tok * d * 4)?,
                attn_o: rt.zeros(n_tok * d * 4)?,
                lse: rt.zeros(batch_size * n_h * seq_len * 4)?,
                x_mid: rt.zeros(n_tok * d * 4)?,
                z2: rt.zeros(n_tok * d * 4)?,
                rstd2: rt.zeros(n_tok * 4)?,
                u_ffn: rt.zeros(n_tok * 2 * h_sh * 4)?,
                m_ffn: rt.zeros(n_tok * h_sh * 4)?,
            });
        }

        let half = hd / 2;
        let theta = if cfg.pos_mode == 2 { 1_000_000.0f32 } else { 10_000.0f32 };
        let mut cos_v = vec![0.0f32; seq_len * half];
        let mut sin_v = vec![0.0f32; seq_len * half];
        for p in 0..seq_len {
            for j in 0..half {
                let freq = 1.0f32 / theta.powf((j as f32) / (half as f32));
                let ang = (p as f32) * freq;
                cos_v[p * half + j] = ang.cos();
                sin_v[p * half + j] = ang.sin();
            }
        }
        let cos_tab = rt.upload_f32(&cos_v)?;
        let sin_tab = rt.upload_f32(&sin_v)?;

        let toks_in = rt.zeros(n_tok * 4)?;
        let toks_tgt = rt.zeros(n_tok * 4)?;
        let x_cur = rt.zeros(n_tok * d * 4)?;
        let zf = rt.zeros(n_tok * d * 4)?;
        let rstd_f = rt.zeros(n_tok * 4)?;
        let logits = rt.zeros(n_tok * v_sz * 4)?;
        let dlogits = rt.zeros(n_tok * v_sz * 4)?;
        let losses = rt.zeros(n_tok * 4)?;
        let dx = rt.zeros(n_tok * d * 4)?;
        let dx2 = rt.zeros(n_tok * d * 4)?;
        let dq = rt.zeros(n_tok * d * 4)?;
        let dk = rt.zeros(n_tok * d * 4)?;
        let dv = rt.zeros(n_tok * d * 4)?;
        let d_buf = rt.zeros(batch_size * n_h * seq_len * 4)?;
        let du = rt.zeros(n_tok * 2 * h_sh * 4)?;
        let dm = rt.zeros(n_tok * h_sh * 4)?;
        let max_dw = (2 * h_sh).max(v_sz).max(d) * d;
        let max_slices = ((rt.info.compute_units as usize).max(16) * 2).min(40);
        let splitk_p = rt.zeros(max_slices * max_dw * 4)?;

        unsafe { (rt.api.finish)(rt.queue); }
        Ok(Self {
            cart, device_name, batch_size, seq_len, rt, tc_on,
            k_nt, k_nn, k_tn, k_nt_tc, k_nn_tc, k_tn_tc, k_splitk_reduce, splitk_p,
            k_emb_fwd, k_emb_bwd, k_reduce_mean, k_copy,
            k_rms_fwd, k_rms_bwd_dx, k_rms_bwd_dw, k_rope, k_attn_fwd, k_attn_bwd_dq, k_attn_bwd_dkv,
            k_attn_fwd_tc, k_attn_bwd_dq_tc, k_attn_bwd_dkv_tc,
            k_swiglu_fwd, k_swiglu_bwd, k_ce, k_adamw,
            emb, head, norm_w, layers, cos_tab, sin_tab,
            toks_in, toks_tgt, x_cur, zf, rstd_f, logits, dlogits, losses,
            dx, dx2, dq, dk, dv, d_buf, du, dm, step_num: 0,
        })
    }

    #[inline(always)]
    unsafe fn arg_mem(&self, k: ClKernel, idx: u32, m: ClMem) {
        let _ = (self.rt.api.set_kernel_arg)(k, idx, std::mem::size_of::<ClMem>(), &m as *const _ as *const c_void);
    }
    #[inline(always)]
    unsafe fn arg_i32(&self, k: ClKernel, idx: u32, v: c_int) {
        let _ = (self.rt.api.set_kernel_arg)(k, idx, 4, &v as *const _ as *const c_void);
    }
    #[inline(always)]
    unsafe fn arg_f32(&self, k: ClKernel, idx: u32, v: f32) {
        let _ = (self.rt.api.set_kernel_arg)(k, idx, 4, &v as *const _ as *const c_void);
    }
    #[inline(always)]
    unsafe fn run_1d(&self, k: ClKernel, global: usize, local: Option<usize>) {
        let lp = match local { Some(ref l) => l as *const usize, None => std::ptr::null() };
        let _ = (self.rt.api.enqueue_ndrange_kernel)(self.rt.queue, k, 1, std::ptr::null(), &global, lp, 0, std::ptr::null(), std::ptr::null_mut());
    }
    #[inline(always)]
    unsafe fn run_2d(&self, k: ClKernel, global: [usize; 2], local: [usize; 2]) {
        let _ = (self.rt.api.enqueue_ndrange_kernel)(self.rt.queue, k, 2, std::ptr::null(), global.as_ptr(), local.as_ptr(), 0, std::ptr::null(), std::ptr::null_mut());
    }
    #[inline(always)]
    unsafe fn run_3d(&self, k: ClKernel, global: [usize; 3], local: [usize; 3]) {
        let _ = (self.rt.api.enqueue_ndrange_kernel)(self.rt.queue, k, 3, std::ptr::null(), global.as_ptr(), local.as_ptr(), 0, std::ptr::null(), std::ptr::null_mut());
    }
    #[inline(always)]
    unsafe fn gemm(&self, kern: ClKernel, a: ClMem, b: ClMem, c: ClMem, m: usize, n: usize, k: usize, add_c: bool) {
        if self.tc_on {
            let tc_k = if kern == self.k_nt {
                self.k_nt_tc
            } else if kern == self.k_nn {
                self.k_nn_tc
            } else {
                self.k_tn_tc
            };
            let tm = (m + 127) / 128;
            let tn = (n + 127) / 128;
            let tiles = tm * tn;
            let cu = (self.rt.info.compute_units as usize).max(16);
            let target_blocks = (cu * 2).min(40);
            let slices = if kern == self.k_tn && tiles < target_blocks && k >= 512 {
                (target_blocks / tiles.max(1)).min(target_blocks).min(k / 256).max(1)
            } else {
                1
            };
            let kc = ((k + slices - 1) / slices + 15) & !15;
            let (vec_a, vec_b) = if kern == self.k_nt {
                ((k % 8 == 0) as c_int, (k % 8 == 0) as c_int)
            } else if kern == self.k_nn {
                ((k % 8 == 0) as c_int, (n % 4 == 0) as c_int)
            } else {
                ((m % 4 == 0) as c_int, (n % 4 == 0) as c_int)
            };
            let atomic_splitk = slices > 1 && add_c;
            self.arg_mem(tc_k, 0, a);
            self.arg_mem(tc_k, 1, b);
            self.arg_mem(tc_k, 2, c);
            self.arg_i32(tc_k, 3, m as c_int);
            self.arg_i32(tc_k, 4, n as c_int);
            self.arg_i32(tc_k, 5, k as c_int);
            self.arg_i32(tc_k, 6, if atomic_splitk { 2 } else if add_c { 1 } else { 0 });
            self.arg_i32(tc_k, 7, vec_a);
            self.arg_i32(tc_k, 8, vec_b);
            self.arg_i32(tc_k, 9, kc as c_int);
            self.arg_mem(tc_k, 10, self.splitk_p);
            self.run_3d(tc_k, [tn * 16, tm * 16, slices], [16, 16, 1]);
            if slices > 1 && !atomic_splitk {
                let mn = m * n;
                self.arg_mem(self.k_splitk_reduce, 0, self.splitk_p);
                self.arg_mem(self.k_splitk_reduce, 1, c);
                self.arg_i32(self.k_splitk_reduce, 2, mn as c_int);
                self.arg_i32(self.k_splitk_reduce, 3, slices as c_int);
                self.arg_i32(self.k_splitk_reduce, 4, if add_c { 1 } else { 0 });
                self.run_1d(self.k_splitk_reduce, ((mn + 255) / 256) * 256, Some(256));
            }
            return;
        }
        self.arg_mem(kern, 0, a);
        self.arg_mem(kern, 1, b);
        self.arg_mem(kern, 2, c);
        self.arg_i32(kern, 3, m as c_int);
        self.arg_i32(kern, 4, n as c_int);
        self.arg_i32(kern, 5, k as c_int);
        self.arg_i32(kern, 6, if add_c { 1 } else { 0 });
        let tile = if kern == self.k_tn { 32 } else { 64 };
        self.run_2d(kern, [((n + tile - 1) / tile) * 16, ((m + tile - 1) / tile) * 16], [16, 16]);
    }
    #[inline(always)]
    unsafe fn adamw_buf(&self, p: &ParamBuf, lr: f32, bc1: f32, bc2: f32) {
        self.arg_mem(self.k_adamw, 0, p.w);
        self.arg_mem(self.k_adamw, 1, p.g);
        self.arg_mem(self.k_adamw, 2, p.m);
        self.arg_mem(self.k_adamw, 3, p.v);
        self.arg_i32(self.k_adamw, 4, p.len as c_int);
        self.arg_f32(self.k_adamw, 5, lr);
        self.arg_f32(self.k_adamw, 6, 0.9);
        self.arg_f32(self.k_adamw, 7, 0.999);
        self.arg_f32(self.k_adamw, 8, 1e-8);
        self.arg_f32(self.k_adamw, 9, p.wd);
        self.arg_f32(self.k_adamw, 10, bc1);
        self.arg_f32(self.k_adamw, 11, bc2);
        self.run_1d(self.k_adamw, ((p.len + 255) / 256) * 256, Some(256));
    }

    pub fn trainable_params(&self) -> usize {
        let mut total = self.emb.len + self.head.len + self.norm_w.len;
        for l in &self.layers {
            total += l.m_norm.len + l.wq.len + l.wk.len + l.wv.len + l.wo.len + l.f_norm.len + l.w_up.len + l.w_dn.len;
        }
        total
    }

    /// Runs 1 full batched Forward + Backward + AdamW step 100% in VRAM. Returns mean cross-entropy loss.
    pub fn train_step(&mut self, inputs: &[c_int], targets: &[c_int], lr: f32) -> f32 {
        let cfg = &self.cart.header.config;
        let b = self.batch_size;
        let t = self.seq_len;
        let n = b * t;
        let d = cfg.d_model;
        let h = cfg.attn_heads;
        let hd = d / h;
        let h_sh = cfg.h_shared;
        let v_sz = cfg.vocab_size;

        self.step_num += 1;
        let bc1 = 1.0f32 / (1.0f32 - 0.9f32.powi(self.step_num as i32));
        let bc2 = 1.0f32 / (1.0f32 - 0.999f32.powi(self.step_num as i32));
        let prof = self.step_num == 5 && std::env::var_os("ARCHIPIELAGO_TRAIN_PROFILE").is_some();
        let sync_ms = |t0: &mut std::time::Instant| -> f64 {
            if !prof { return 0.0; }
            unsafe { (self.rt.api.finish)(self.rt.queue); }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            *t0 = std::time::Instant::now();
            ms
        };
        let mut t_prof = std::time::Instant::now();
        let mut ms_fwd_gemm = 0.0;
        let mut ms_fwd_attn = 0.0;
        let mut ms_bwd_ffn = 0.0;
        let mut ms_bwd_attn = 0.0;
        let mut ms_bwd_qkv = 0.0;

        unsafe {
            (self.rt.api.enqueue_write_buffer)(self.rt.queue, self.toks_in, CL_FALSE, 0, n * 4, inputs.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());
            (self.rt.api.enqueue_write_buffer)(self.rt.queue, self.toks_tgt, CL_FALSE, 0, n * 4, targets.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());

            // 1. Embedding forward
            self.arg_mem(self.k_emb_fwd, 0, self.emb.w);
            self.arg_mem(self.k_emb_fwd, 1, self.toks_in);
            self.arg_mem(self.k_emb_fwd, 2, self.x_cur);
            self.arg_i32(self.k_emb_fwd, 3, n as c_int);
            self.arg_i32(self.k_emb_fwd, 4, d as c_int);
            self.run_1d(self.k_emb_fwd, n * d, None);

            // 2. Forward through all layers
            for lw in &self.layers {
                self.arg_mem(self.k_copy, 0, lw.x_in);
                self.arg_mem(self.k_copy, 1, self.x_cur);
                self.arg_i32(self.k_copy, 2, (n * d) as c_int);
                self.run_1d(self.k_copy, n * d, None);

                self.arg_mem(self.k_rms_fwd, 0, lw.x_in);
                self.arg_mem(self.k_rms_fwd, 1, lw.m_norm.w);
                self.arg_mem(self.k_rms_fwd, 2, lw.z1);
                self.arg_mem(self.k_rms_fwd, 3, lw.rstd1);
                self.arg_i32(self.k_rms_fwd, 4, n as c_int);
                self.arg_i32(self.k_rms_fwd, 5, d as c_int);
                self.run_1d(self.k_rms_fwd, n * 128, Some(128));

                self.gemm(self.k_nt, lw.z1, lw.wq.w, lw.q, n, d, d, false);
                self.gemm(self.k_nt, lw.z1, lw.wk.w, lw.k, n, d, d, false);
                self.gemm(self.k_nt, lw.z1, lw.wv.w, lw.v, n, d, d, false);

                let rope_n = b * t * h * (hd / 2);
                for buf in [lw.q, lw.k] {
                    self.arg_mem(self.k_rope, 0, buf);
                    self.arg_mem(self.k_rope, 1, self.cos_tab);
                    self.arg_mem(self.k_rope, 2, self.sin_tab);
                    self.arg_i32(self.k_rope, 3, b as c_int);
                    self.arg_i32(self.k_rope, 4, t as c_int);
                    self.arg_i32(self.k_rope, 5, h as c_int);
                    self.arg_i32(self.k_rope, 6, hd as c_int);
                    self.arg_f32(self.k_rope, 7, 1.0);
                    self.run_1d(self.k_rope, rope_n, None);
                }

                ms_fwd_gemm += sync_ms(&mut t_prof);
                if self.tc_on && hd <= 64 && hd % 16 == 0 {
                    self.arg_mem(self.k_attn_fwd_tc, 0, lw.q);
                    self.arg_mem(self.k_attn_fwd_tc, 1, lw.k);
                    self.arg_mem(self.k_attn_fwd_tc, 2, lw.v);
                    self.arg_mem(self.k_attn_fwd_tc, 3, lw.attn_o);
                    self.arg_mem(self.k_attn_fwd_tc, 4, lw.lse);
                    self.arg_i32(self.k_attn_fwd_tc, 5, b as c_int);
                    self.arg_i32(self.k_attn_fwd_tc, 6, t as c_int);
                    self.arg_i32(self.k_attn_fwd_tc, 7, h as c_int);
                    self.arg_i32(self.k_attn_fwd_tc, 8, h as c_int);
                    self.arg_i32(self.k_attn_fwd_tc, 9, hd as c_int);
                    self.run_2d(self.k_attn_fwd_tc, [b * h * 128, (t + 63) / 64], [128, 1]);
                } else {
                    self.arg_mem(self.k_attn_fwd, 0, lw.q);
                    self.arg_mem(self.k_attn_fwd, 1, lw.k);
                    self.arg_mem(self.k_attn_fwd, 2, lw.v);
                    self.arg_mem(self.k_attn_fwd, 3, lw.attn_o);
                    self.arg_mem(self.k_attn_fwd, 4, lw.lse);
                    self.arg_i32(self.k_attn_fwd, 5, b as c_int);
                    self.arg_i32(self.k_attn_fwd, 6, t as c_int);
                    self.arg_i32(self.k_attn_fwd, 7, h as c_int);
                    self.arg_i32(self.k_attn_fwd, 8, h as c_int);
                    self.arg_i32(self.k_attn_fwd, 9, hd as c_int);
                    self.run_2d(self.k_attn_fwd, [b * h * 16, ((t + 15) / 16) * 16], [16, 16]);
                }
                ms_fwd_attn += sync_ms(&mut t_prof);

                self.gemm(self.k_nt, lw.attn_o, lw.wo.w, self.x_cur, n, d, d, true);

                self.arg_mem(self.k_copy, 0, lw.x_mid);
                self.arg_mem(self.k_copy, 1, self.x_cur);
                self.arg_i32(self.k_copy, 2, (n * d) as c_int);
                self.run_1d(self.k_copy, n * d, None);

                self.arg_mem(self.k_rms_fwd, 0, lw.x_mid);
                self.arg_mem(self.k_rms_fwd, 1, lw.f_norm.w);
                self.arg_mem(self.k_rms_fwd, 2, lw.z2);
                self.arg_mem(self.k_rms_fwd, 3, lw.rstd2);
                self.arg_i32(self.k_rms_fwd, 4, n as c_int);
                self.arg_i32(self.k_rms_fwd, 5, d as c_int);
                self.run_1d(self.k_rms_fwd, n * 128, Some(128));

                self.gemm(self.k_nt, lw.z2, lw.w_up.w, lw.u_ffn, n, 2 * h_sh, d, false);
                self.arg_mem(self.k_swiglu_fwd, 0, lw.u_ffn);
                self.arg_mem(self.k_swiglu_fwd, 1, lw.m_ffn);
                self.arg_i32(self.k_swiglu_fwd, 2, n as c_int);
                self.arg_i32(self.k_swiglu_fwd, 3, h_sh as c_int);
                self.run_1d(self.k_swiglu_fwd, n * h_sh, None);

                self.gemm(self.k_nt, lw.m_ffn, lw.w_dn.w, self.x_cur, n, d, h_sh, true);
            }

            // 3. Final Norm + LM Head + Fused Cross-Entropy Forward/Backward
            self.arg_mem(self.k_rms_fwd, 0, self.x_cur);
            self.arg_mem(self.k_rms_fwd, 1, self.norm_w.w);
            self.arg_mem(self.k_rms_fwd, 2, self.zf);
            self.arg_mem(self.k_rms_fwd, 3, self.rstd_f);
            self.arg_i32(self.k_rms_fwd, 4, n as c_int);
            self.arg_i32(self.k_rms_fwd, 5, d as c_int);
            self.run_1d(self.k_rms_fwd, n * 128, Some(128));

            self.gemm(self.k_nt, self.zf, self.head.w, self.logits, n, v_sz, d, false);

            self.arg_mem(self.k_ce, 0, self.logits);
            self.arg_mem(self.k_ce, 1, self.toks_tgt);
            self.arg_mem(self.k_ce, 2, self.dlogits);
            self.arg_mem(self.k_ce, 3, self.losses);
            self.arg_i32(self.k_ce, 4, n as c_int);
            self.arg_i32(self.k_ce, 5, v_sz as c_int);
            self.arg_f32(self.k_ce, 6, 1.0f32 / (n as f32));
            self.run_1d(self.k_ce, n * 128, Some(128));

            let ms_fwd_rest = sync_ms(&mut t_prof);
            // 4. Backward: LM Head + Final Norm
            self.gemm(self.k_tn, self.dlogits, self.zf, self.head.g, v_sz, d, n, true);
            self.gemm(self.k_nn, self.dlogits, self.head.w, self.dx2, n, d, v_sz, false);

            self.arg_mem(self.k_rms_bwd_dw, 0, self.dx2);
            self.arg_mem(self.k_rms_bwd_dw, 1, self.x_cur);
            self.arg_mem(self.k_rms_bwd_dw, 2, self.rstd_f);
            self.arg_mem(self.k_rms_bwd_dw, 3, self.norm_w.g);
            self.arg_i32(self.k_rms_bwd_dw, 4, n as c_int);
            self.arg_i32(self.k_rms_bwd_dw, 5, d as c_int);
            self.run_2d(self.k_rms_bwd_dw, [((d + 31) / 32) * 32, 16 * 8], [32, 8]);

            self.arg_mem(self.k_rms_bwd_dx, 0, self.dx2);
            self.arg_mem(self.k_rms_bwd_dx, 1, self.x_cur);
            self.arg_mem(self.k_rms_bwd_dx, 2, self.norm_w.w);
            self.arg_mem(self.k_rms_bwd_dx, 3, self.rstd_f);
            self.arg_mem(self.k_rms_bwd_dx, 4, self.dx);
            self.arg_i32(self.k_rms_bwd_dx, 5, n as c_int);
            self.arg_i32(self.k_rms_bwd_dx, 6, d as c_int);
            self.arg_i32(self.k_rms_bwd_dx, 7, 0);
            self.run_1d(self.k_rms_bwd_dx, n * 128, Some(128));

            let ms_bwd_head = sync_ms(&mut t_prof);
            // 5. Backward through all layers in reverse
            for lw in self.layers.iter().rev() {
                self.gemm(self.k_tn, self.dx, lw.m_ffn, lw.w_dn.g, d, h_sh, n, true);
                self.gemm(self.k_nn, self.dx, lw.w_dn.w, self.dm, n, h_sh, d, false);

                self.arg_mem(self.k_swiglu_bwd, 0, self.dm);
                self.arg_mem(self.k_swiglu_bwd, 1, lw.u_ffn);
                self.arg_mem(self.k_swiglu_bwd, 2, self.du);
                self.arg_i32(self.k_swiglu_bwd, 3, n as c_int);
                self.arg_i32(self.k_swiglu_bwd, 4, h_sh as c_int);
                self.run_1d(self.k_swiglu_bwd, n * h_sh, None);

                self.gemm(self.k_tn, self.du, lw.z2, lw.w_up.g, 2 * h_sh, d, n, true);
                self.gemm(self.k_nn, self.du, lw.w_up.w, self.dx2, n, d, 2 * h_sh, false);

                self.arg_mem(self.k_rms_bwd_dw, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dw, 1, lw.x_mid);
                self.arg_mem(self.k_rms_bwd_dw, 2, lw.rstd2);
                self.arg_mem(self.k_rms_bwd_dw, 3, lw.f_norm.g);
                self.arg_i32(self.k_rms_bwd_dw, 4, n as c_int);
                self.arg_i32(self.k_rms_bwd_dw, 5, d as c_int);
                self.run_2d(self.k_rms_bwd_dw, [((d + 31) / 32) * 32, 16 * 8], [32, 8]);

                self.arg_mem(self.k_rms_bwd_dx, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dx, 1, lw.x_mid);
                self.arg_mem(self.k_rms_bwd_dx, 2, lw.f_norm.w);
                self.arg_mem(self.k_rms_bwd_dx, 3, lw.rstd2);
                self.arg_mem(self.k_rms_bwd_dx, 4, self.dx);
                self.arg_i32(self.k_rms_bwd_dx, 5, n as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 6, d as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 7, 1); // residual add!
                self.run_1d(self.k_rms_bwd_dx, n * 128, Some(128));

                // Attention backward
                self.gemm(self.k_tn, self.dx, lw.attn_o, lw.wo.g, d, d, n, true);
                self.gemm(self.k_nn, self.dx, lw.wo.w, self.dx2, n, d, d, false);
                ms_bwd_ffn += sync_ms(&mut t_prof);

                if self.tc_on && hd <= 64 && hd % 16 == 0 {
                    self.arg_mem(self.k_attn_bwd_dq_tc, 0, self.dx2);
                    self.arg_mem(self.k_attn_bwd_dq_tc, 1, lw.q);
                    self.arg_mem(self.k_attn_bwd_dq_tc, 2, lw.k);
                    self.arg_mem(self.k_attn_bwd_dq_tc, 3, lw.v);
                    self.arg_mem(self.k_attn_bwd_dq_tc, 4, lw.attn_o);
                    self.arg_mem(self.k_attn_bwd_dq_tc, 5, lw.lse);
                    self.arg_mem(self.k_attn_bwd_dq_tc, 6, self.dq);
                    self.arg_mem(self.k_attn_bwd_dq_tc, 7, self.d_buf);
                    self.arg_i32(self.k_attn_bwd_dq_tc, 8, b as c_int);
                    self.arg_i32(self.k_attn_bwd_dq_tc, 9, t as c_int);
                    self.arg_i32(self.k_attn_bwd_dq_tc, 10, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dq_tc, 11, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dq_tc, 12, hd as c_int);
                    self.run_2d(self.k_attn_bwd_dq_tc, [b * h * 128, (t + 63) / 64], [128, 1]);

                    self.arg_mem(self.k_attn_bwd_dkv_tc, 0, self.dx2);
                    self.arg_mem(self.k_attn_bwd_dkv_tc, 1, lw.q);
                    self.arg_mem(self.k_attn_bwd_dkv_tc, 2, lw.k);
                    self.arg_mem(self.k_attn_bwd_dkv_tc, 3, lw.v);
                    self.arg_mem(self.k_attn_bwd_dkv_tc, 4, lw.lse);
                    self.arg_mem(self.k_attn_bwd_dkv_tc, 5, self.d_buf);
                    self.arg_mem(self.k_attn_bwd_dkv_tc, 6, self.dk);
                    self.arg_mem(self.k_attn_bwd_dkv_tc, 7, self.dv);
                    self.arg_i32(self.k_attn_bwd_dkv_tc, 8, b as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv_tc, 9, t as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv_tc, 10, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv_tc, 11, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv_tc, 12, hd as c_int);
                    self.run_2d(self.k_attn_bwd_dkv_tc, [b * h * 128, (t + 63) / 64], [128, 1]);
                } else {
                    self.arg_mem(self.k_attn_bwd_dq, 0, self.dx2);
                    self.arg_mem(self.k_attn_bwd_dq, 1, lw.q);
                    self.arg_mem(self.k_attn_bwd_dq, 2, lw.k);
                    self.arg_mem(self.k_attn_bwd_dq, 3, lw.v);
                    self.arg_mem(self.k_attn_bwd_dq, 4, lw.attn_o);
                    self.arg_mem(self.k_attn_bwd_dq, 5, lw.lse);
                    self.arg_mem(self.k_attn_bwd_dq, 6, self.dq);
                    self.arg_mem(self.k_attn_bwd_dq, 7, self.d_buf);
                    self.arg_i32(self.k_attn_bwd_dq, 8, b as c_int);
                    self.arg_i32(self.k_attn_bwd_dq, 9, t as c_int);
                    self.arg_i32(self.k_attn_bwd_dq, 10, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dq, 11, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dq, 12, hd as c_int);
                    self.run_2d(self.k_attn_bwd_dq, [b * h * 16, ((t + 15) / 16) * 16], [16, 16]);

                    self.arg_mem(self.k_attn_bwd_dkv, 0, self.dx2);
                    self.arg_mem(self.k_attn_bwd_dkv, 1, lw.q);
                    self.arg_mem(self.k_attn_bwd_dkv, 2, lw.k);
                    self.arg_mem(self.k_attn_bwd_dkv, 3, lw.v);
                    self.arg_mem(self.k_attn_bwd_dkv, 4, lw.lse);
                    self.arg_mem(self.k_attn_bwd_dkv, 5, self.d_buf);
                    self.arg_mem(self.k_attn_bwd_dkv, 6, self.dk);
                    self.arg_mem(self.k_attn_bwd_dkv, 7, self.dv);
                    self.arg_i32(self.k_attn_bwd_dkv, 8, b as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv, 9, t as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv, 10, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv, 11, h as c_int);
                    self.arg_i32(self.k_attn_bwd_dkv, 12, hd as c_int);
                    self.run_2d(self.k_attn_bwd_dkv, [b * h * 16, ((t + 15) / 16) * 16], [16, 16]);
                }
                ms_bwd_attn += sync_ms(&mut t_prof);

                let rope_n = b * t * h * (hd / 2);
                for buf in [self.dq, self.dk] {
                    self.arg_mem(self.k_rope, 0, buf);
                    self.arg_mem(self.k_rope, 1, self.cos_tab);
                    self.arg_mem(self.k_rope, 2, self.sin_tab);
                    self.arg_i32(self.k_rope, 3, b as c_int);
                    self.arg_i32(self.k_rope, 4, t as c_int);
                    self.arg_i32(self.k_rope, 5, h as c_int);
                    self.arg_i32(self.k_rope, 6, hd as c_int);
                    self.arg_f32(self.k_rope, 7, -1.0);
                    self.run_1d(self.k_rope, rope_n, None);
                }

                self.gemm(self.k_tn, self.dq, lw.z1, lw.wq.g, d, d, n, true);
                self.gemm(self.k_tn, self.dk, lw.z1, lw.wk.g, d, d, n, true);
                self.gemm(self.k_tn, self.dv, lw.z1, lw.wv.g, d, d, n, true);

                self.gemm(self.k_nn, self.dq, lw.wq.w, self.dx2, n, d, d, false);
                self.gemm(self.k_nn, self.dk, lw.wk.w, self.dx2, n, d, d, true);
                self.gemm(self.k_nn, self.dv, lw.wv.w, self.dx2, n, d, d, true);

                self.arg_mem(self.k_rms_bwd_dw, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dw, 1, lw.x_in);
                self.arg_mem(self.k_rms_bwd_dw, 2, lw.rstd1);
                self.arg_mem(self.k_rms_bwd_dw, 3, lw.m_norm.g);
                self.arg_i32(self.k_rms_bwd_dw, 4, n as c_int);
                self.arg_i32(self.k_rms_bwd_dw, 5, d as c_int);
                self.run_2d(self.k_rms_bwd_dw, [((d + 31) / 32) * 32, 16 * 8], [32, 8]);

                self.arg_mem(self.k_rms_bwd_dx, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dx, 1, lw.x_in);
                self.arg_mem(self.k_rms_bwd_dx, 2, lw.m_norm.w);
                self.arg_mem(self.k_rms_bwd_dx, 3, lw.rstd1);
                self.arg_mem(self.k_rms_bwd_dx, 4, self.dx);
                self.arg_i32(self.k_rms_bwd_dx, 5, n as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 6, d as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 7, 1); // residual add!
                self.run_1d(self.k_rms_bwd_dx, n * 128, Some(128));
                ms_bwd_qkv += sync_ms(&mut t_prof);
            }

            // 6. Embedding backward (100% coalesced + lock-free L2 atomic red.global.add.f32 on NVIDIA)
            self.arg_mem(self.k_emb_bwd, 0, self.dx);
            self.arg_mem(self.k_emb_bwd, 1, self.toks_in);
            self.arg_mem(self.k_emb_bwd, 2, self.emb.g);
            self.arg_i32(self.k_emb_bwd, 3, n as c_int);
            self.arg_i32(self.k_emb_bwd, 4, d as c_int);
            self.run_1d(self.k_emb_bwd, n * d, None);

            // 7. AdamW update in VRAM
            self.adamw_buf(&self.emb, lr, bc1, bc2);
            self.adamw_buf(&self.head, lr, bc1, bc2);
            self.adamw_buf(&self.norm_w, lr, bc1, bc2);
            for lw in &self.layers {
                self.adamw_buf(&lw.m_norm, lr, bc1, bc2);
                self.adamw_buf(&lw.wq, lr, bc1, bc2);
                self.adamw_buf(&lw.wk, lr, bc1, bc2);
                self.adamw_buf(&lw.wv, lr, bc1, bc2);
                self.adamw_buf(&lw.wo, lr, bc1, bc2);
                self.adamw_buf(&lw.f_norm, lr, bc1, bc2);
                self.adamw_buf(&lw.w_up, lr, bc1, bc2);
                self.adamw_buf(&lw.w_dn, lr, bc1, bc2);
            }

            let ms_emb_adam = sync_ms(&mut t_prof);
            if prof {
                eprintln!(
                    "[TRAIN-PROFILE step=5] fwd_gemm={:.2}ms | fwd_attn={:.2}ms | fwd_head_ce={:.2}ms | bwd_head={:.2}ms | bwd_ffn={:.2}ms | bwd_attn={:.2}ms | bwd_qkv={:.2}ms | emb+adamw={:.2}ms",
                    ms_fwd_gemm, ms_fwd_attn, ms_fwd_rest, ms_bwd_head, ms_bwd_ffn, ms_bwd_attn, ms_bwd_qkv, ms_emb_adam
                );
            }
            self.arg_mem(self.k_reduce_mean, 0, self.losses);
            self.arg_i32(self.k_reduce_mean, 1, n as c_int);
            self.run_1d(self.k_reduce_mean, 256, Some(256));
            let mut mean_loss = 0.0f32;
            (self.rt.api.enqueue_read_buffer)(self.rt.queue, self.losses, CL_TRUE, 0, 4, &mut mean_loss as *mut f32 as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut());
            mean_loss
        }
    }

    fn read_param(&self, p: &ParamBuf) -> Vec<f32> {
        let mut out = vec![0.0f32; p.len];
        unsafe {
            (self.rt.api.enqueue_read_buffer)(self.rt.queue, p.w, CL_TRUE, 0, p.len * 4, out.as_mut_ptr() as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut());
        }
        out
    }

    pub fn save_dwc(&self, out_path: &Path) -> Result<(), String> {
        let cfg = &self.cart.header.config;
        let v_sz = cfg.vocab_size;
        let d = cfg.d_model;
        let h_sh = cfg.h_shared;
        let mut blobs: Vec<u8> = Vec::new();
        let mut meta: Vec<(String, u64, u64)> = Vec::new();

        fn add_blob(blobs: &mut Vec<u8>, meta: &mut Vec<(String, u64, u64)>, name: String, data: &[u8]) {
            let pad = (64 - (blobs.len() % 64)) % 64;
            blobs.resize(blobs.len() + pad, 0);
            let off = blobs.len() as u64;
            blobs.extend_from_slice(data);
            meta.push((name, off, data.len() as u64));
        }
        fn add_f32(blobs: &mut Vec<u8>, meta: &mut Vec<(String, u64, u64)>, name: String, arr: &[f32]) {
            let bytes = unsafe { std::slice::from_raw_parts(arr.as_ptr() as *const u8, arr.len() * 4) };
            add_blob(blobs, meta, name, bytes);
        }
        fn add_i8(blobs: &mut Vec<u8>, meta: &mut Vec<(String, u64, u64)>, name: String, arr: &[f32], rows: usize, cols: usize) {
            let (q, sb) = archipielago_format::quantize_matrix(arr, rows, cols, 0);
            add_blob(blobs, meta, format!("{name}.q"), &q);
            add_blob(blobs, meta, format!("{name}.s"), &sb);
        }

        add_i8(&mut blobs, &mut meta, "emb".into(), &self.read_param(&self.emb), v_sz, d);
        add_f32(&mut blobs, &mut meta, "norm.w".into(), &self.read_param(&self.norm_w));
        add_i8(&mut blobs, &mut meta, "head".into(), &self.read_param(&self.head), v_sz, d);
        for (i, lw) in self.layers.iter().enumerate() {
            add_f32(&mut blobs, &mut meta, format!("L{i}.m_norm"), &self.read_param(&lw.m_norm));
            add_i8(&mut blobs, &mut meta, format!("L{i}.q"), &self.read_param(&lw.wq), d, d);
            add_i8(&mut blobs, &mut meta, format!("L{i}.k"), &self.read_param(&lw.wk), d, d);
            add_i8(&mut blobs, &mut meta, format!("L{i}.v"), &self.read_param(&lw.wv), d, d);
            add_i8(&mut blobs, &mut meta, format!("L{i}.out"), &self.read_param(&lw.wo), d, d);
            add_f32(&mut blobs, &mut meta, format!("L{i}.f_norm"), &self.read_param(&lw.f_norm));
            add_i8(&mut blobs, &mut meta, format!("L{i}.sh_up"), &self.read_param(&lw.w_up), 2 * h_sh, d);
            add_i8(&mut blobs, &mut meta, format!("L{i}.sh_dn"), &self.read_param(&lw.w_dn), d, h_sh);
        }

        let tok_bytes = self.cart.tokenizer_bytes()?;
        let pad = (64 - (blobs.len() % 64)) % 64;
        blobs.resize(blobs.len() + pad, 0);
        let tok_off = blobs.len() as u64;
        blobs.extend_from_slice(tok_bytes);
        let tok_len = tok_bytes.len() as u64;

        let abi = self.cart.header.abi.as_bytes();
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"DWC1");
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // INT8
        hdr.extend_from_slice(&(self.step_num as u64).to_le_bytes());
        hdr.extend_from_slice(&(abi.len() as u16).to_le_bytes());
        hdr.extend_from_slice(abi);
        for &v in &[
            cfg.vocab_size as u32, cfg.d_model as u32, cfg.n_layers as u32,
            cfg.attn_heads as u32, cfg.delta_heads as u32, cfg.delta_head_dim as u32,
            cfg.num_experts as u32, cfg.top_k as u32, cfg.h_shared as u32,
            cfg.h_expert as u32, cfg.pos_mode as u32, cfg.rglru_m as u32, cfg.rglru_r as u32,
        ] {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        hdr.extend_from_slice(&cfg.layer_types);
        for &w in &cfg.local_windows {
            hdr.extend_from_slice(&(w as u32).to_le_bytes());
        }
        hdr.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        for (n, o, l) in &meta {
            let nb = n.as_bytes();
            hdr.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            hdr.extend_from_slice(nb);
            hdr.extend_from_slice(&o.to_le_bytes());
            hdr.extend_from_slice(&l.to_le_bytes());
        }
        hdr.extend_from_slice(&tok_off.to_le_bytes());
        hdr.extend_from_slice(&tok_len.to_le_bytes());
        let hpad = (64 - (hdr.len() % 64)) % 64;
        hdr.resize(hdr.len() + hpad, 0);

        let mut file_bytes = hdr;
        file_bytes.extend_from_slice(&blobs);
        std::fs::write(out_path, file_bytes).map_err(|e| format!("write failed: {e}"))
    }
}
