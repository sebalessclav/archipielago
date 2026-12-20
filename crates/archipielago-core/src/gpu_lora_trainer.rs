use archipielago_format::DwcCartridge;
use archipielago_hal::cl::{ClKernel, ClMem, ClRuntime};
use std::ffi::c_void;
use std::os::raw::c_int;
use std::path::Path;

const CL_TRUE: u32 = 1;
const CL_FALSE: u32 = 0;

const QLORA_CL_SRC: &str = r#"
// Frozen Q4_0 forward GEMM: Y[M, N] (+)= X[M, K] @ W_q4[N, K]^T + bias[N]
__kernel void gemm_q4_nt(
    __global const float* X,
    __global const uchar* Wq,
    __global const float* Ws,
    __global const float* bias,
    int has_bias,
    int add_c,
    __global float* Y,
    int M, int N, int K
) {
    __local float lw[32][33];
    __local float lx[32][33];
    int lx_id = get_local_id(0);
    int ly_id = get_local_id(1);
    int tid = (ly_id << 4) | lx_id;
    int m_base = get_group_id(0) * 32;
    int n_base = get_group_id(1) * 32;
    int nb = K >> 5;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    int w_row = tid >> 3;
    int w_pair = tid & 7;
    int gn = n_base + w_row;
    int x_row = tid >> 3;
    int x_col4 = (tid & 7) << 2;
    int gm = m_base + x_row;

    for (int kb = 0; kb < nb; kb++) {
        if (gn < N) {
            float sc = Ws[(long)gn * nb + kb];
            long qoff = (long)gn * (nb << 4) + (kb << 4) + (w_pair << 1);
            uchar b0 = Wq[qoff];
            uchar b1 = Wq[qoff + 1];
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
        if (gm < M) {
            long xoff = (long)gm * K + (kb << 5) + x_col4;
            lx[x_row][x_col4] = X[xoff];
            lx[x_row][x_col4 + 1] = X[xoff + 1];
            lx[x_row][x_col4 + 2] = X[xoff + 2];
            lx[x_row][x_col4 + 3] = X[xoff + 3];
        } else {
            lx[x_row][x_col4] = 0.0f;
            lx[x_row][x_col4 + 1] = 0.0f;
            lx[x_row][x_col4 + 2] = 0.0f;
            lx[x_row][x_col4 + 3] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int r0 = ly_id << 1;
        int t0 = lx_id << 1;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            float w0 = lw[r0][j], w1 = lw[r0 + 1][j];
            float x0 = lx[t0][j], x1 = lx[t0 + 1][j];
            c00 = fma(w0, x0, c00);
            c01 = fma(w0, x1, c01);
            c10 = fma(w1, x0, c10);
            c11 = fma(w1, x1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int gn0 = n_base + (ly_id << 1), gn1 = gn0 + 1;
    int gm0 = m_base + (lx_id << 1), gm1 = gm0 + 1;
    float b0 = (has_bias && gn0 < N) ? bias[gn0] : 0.0f;
    float b1 = (has_bias && gn1 < N) ? bias[gn1] : 0.0f;
    if (gn0 < N && gm0 < M) { long i = (long)gm0 * N + gn0; if (add_c) Y[i] += c00 + b0; else Y[i] = c00 + b0; }
    if (gn0 < N && gm1 < M) { long i = (long)gm1 * N + gn0; if (add_c) Y[i] += c01 + b0; else Y[i] = c01 + b0; }
    if (gn1 < N && gm0 < M) { long i = (long)gm0 * N + gn1; if (add_c) Y[i] += c10 + b1; else Y[i] = c10 + b1; }
    if (gn1 < N && gm1 < M) { long i = (long)gm1 * N + gn1; if (add_c) Y[i] += c11 + b1; else Y[i] = c11 + b1; }
}

// Frozen Q4_0 backward GEMM: dX[M, N] (+)= dY[M, K] @ W_q4[K, N]
// Notice: each 32-col tile along N is EXACTLY 1 Q4_0 block (nb_idx = get_group_id(0))!
__kernel void gemm_q4_nn(
    __global const float* dY,
    __global const uchar* Wq,
    __global const float* Ws,
    int add_c,
    __global float* dX,
    int M, int N, int K
) {
    __local float la[32][33];
    __local float lb[32][33];
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int nb_idx = get_group_id(0);
    int n0 = nb_idx * 32;
    int m0 = get_group_id(1) * 32;
    int nb_total = N >> 5;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    int r_ld = tid >> 3;
    int col4 = (tid & 7) << 2;
    int w_pair = tid & 7;
    int gm = m0 + r_ld;

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int u = 0; u < 4; u++) {
            int kc = k0 + col4 + u;
            la[r_ld][col4 + u] = (gm < M && kc < K) ? dY[(long)gm * K + kc] : 0.0f;
        }
        int gk = k0 + r_ld;
        if (gk < K && nb_idx < nb_total) {
            float sc = Ws[(long)gk * nb_total + nb_idx];
            long qoff = (long)gk * (nb_total << 4) + (nb_idx << 4) + (w_pair << 1);
            uchar b0 = Wq[qoff];
            uchar b1 = Wq[qoff + 1];
            lb[r_ld][w_pair * 2] = ((float)(int)(b0 & 0x0F) - 8.0f) * sc;
            lb[r_ld][w_pair * 2 + 1] = ((float)(int)(b1 & 0x0F) - 8.0f) * sc;
            lb[r_ld][16 + w_pair * 2] = ((float)(int)(b0 >> 4) - 8.0f) * sc;
            lb[r_ld][16 + w_pair * 2 + 1] = ((float)(int)(b1 >> 4) - 8.0f) * sc;
        } else {
            lb[r_ld][w_pair * 2] = 0.0f;
            lb[r_ld][w_pair * 2 + 1] = 0.0f;
            lb[r_ld][16 + w_pair * 2] = 0.0f;
            lb[r_ld][16 + w_pair * 2 + 1] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int mr = ly << 1;
        int nr = lx << 1;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            float a0 = la[mr][j], a1 = la[mr + 1][j];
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
    if (om0 < M && on0 < N) { long i = (long)om0 * N + on0; if (add_c) dX[i] += c00; else dX[i] = c00; }
    if (om0 < M && on1 < N) { long i = (long)om0 * N + on1; if (add_c) dX[i] += c01; else dX[i] = c01; }
    if (om1 < M && on0 < N) { long i = (long)om1 * N + on0; if (add_c) dX[i] += c10; else dX[i] = c10; }
    if (om1 < M && on1 < N) { long i = (long)om1 * N + on1; if (add_c) dX[i] += c11; else dX[i] = c11; }
}

// Frozen INT8 forward GEMM: Y[M, N] (+)= X[M, K] @ W_i8[N, K]^T + bias[N]
__kernel void gemm_i8_nt(
    __global const float* X,
    __global const char* Wq,
    __global const float* Ws,
    __global const float* bias,
    int has_bias,
    int add_c,
    __global float* Y,
    int M, int N, int K
) {
    __local float lw[32][33];
    __local float lx[32][33];
    int lx_id = get_local_id(0);
    int ly_id = get_local_id(1);
    int tid = (ly_id << 4) | lx_id;
    int m_base = get_group_id(0) * 32;
    int n_base = get_group_id(1) * 32;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    int row = tid >> 3;
    int col4 = (tid & 7) << 2;
    int gn = n_base + row;
    int gm = m_base + row;
    float sc = (gn < N) ? Ws[gn] : 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int u = 0; u < 4; u++) {
            int kc = k0 + col4 + u;
            lw[row][col4 + u] = (gn < N && kc < K) ? ((float)Wq[(long)gn * K + kc] * sc) : 0.0f;
            lx[row][col4 + u] = (gm < M && kc < K) ? X[(long)gm * K + kc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int r0 = ly_id << 1;
        int t0 = lx_id << 1;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            float w0 = lw[r0][j], w1 = lw[r0 + 1][j];
            float x0 = lx[t0][j], x1 = lx[t0 + 1][j];
            c00 = fma(w0, x0, c00);
            c01 = fma(w0, x1, c01);
            c10 = fma(w1, x0, c10);
            c11 = fma(w1, x1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int gn0 = n_base + (ly_id << 1), gn1 = gn0 + 1;
    int gm0 = m_base + (lx_id << 1), gm1 = gm0 + 1;
    float b0 = (has_bias && gn0 < N) ? bias[gn0] : 0.0f;
    float b1 = (has_bias && gn1 < N) ? bias[gn1] : 0.0f;
    if (gn0 < N && gm0 < M) { long i = (long)gm0 * N + gn0; if (add_c) Y[i] += c00 + b0; else Y[i] = c00 + b0; }
    if (gn0 < N && gm1 < M) { long i = (long)gm1 * N + gn0; if (add_c) Y[i] += c01 + b0; else Y[i] = c01 + b0; }
    if (gn1 < N && gm0 < M) { long i = (long)gm0 * N + gn1; if (add_c) Y[i] += c10 + b1; else Y[i] = c10 + b1; }
    if (gn1 < N && gm1 < M) { long i = (long)gm1 * N + gn1; if (add_c) Y[i] += c11 + b1; else Y[i] = c11 + b1; }
}

// Frozen INT8 backward GEMM: dX[M, N] (+)= dY[M, K] @ W_i8[K, N]
__kernel void gemm_i8_nn(
    __global const float* dY,
    __global const char* Wq,
    __global const float* Ws,
    int add_c,
    __global float* dX,
    int M, int N, int K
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
    int gm = m0 + r_ld;

    for (int k0 = 0; k0 < K; k0 += 32) {
        int gk = k0 + r_ld;
        float sc = (gk < K) ? Ws[gk] : 0.0f;
        for (int u = 0; u < 4; u++) {
            int kc = k0 + col4 + u;
            la[r_ld][col4 + u] = (gm < M && kc < K) ? dY[(long)gm * K + kc] : 0.0f;
            int gn = n0 + col4 + u;
            lb[r_ld][col4 + u] = (gk < K && gn < N) ? ((float)Wq[(long)gk * N + gn] * sc) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int mr = ly << 1;
        int nr = lx << 1;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            float a0 = la[mr][j], a1 = la[mr + 1][j];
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
    if (om0 < M && on0 < N) { long i = (long)om0 * N + on0; if (add_c) dX[i] += c00; else dX[i] = c00; }
    if (om0 < M && on1 < N) { long i = (long)om0 * N + on1; if (add_c) dX[i] += c01; else dX[i] = c01; }
    if (om1 < M && on0 < N) { long i = (long)om1 * N + on0; if (add_c) dX[i] += c10; else dX[i] = c10; }
    if (om1 < M && on1 < N) { long i = (long)om1 * N + on1; if (add_c) dX[i] += c11; else dX[i] = c11; }
}

// Scaled FP32 GEMMs for LoRA adapters (small rank r, 32x32 tiled)
__kernel void sgemm_nt_scaled(
    __global const float* A, __global const float* B, __global float* C,
    int M, int N, int K, float alpha, int add_c
) {
    __local float la[32][33];
    __local float lb[32][33];
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 32, m0 = get_group_id(1) * 32;
    float c00=0, c01=0, c10=0, c11=0;
    int r_ld = tid >> 3, col4 = (tid & 7) << 2;
    int gm = m0 + r_ld, gn = n0 + r_ld;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int u = 0; u < 4; u++) {
            int kc = k0 + col4 + u;
            la[r_ld][col4 + u] = (gm < M && kc < K) ? A[(long)gm * K + kc] : 0.0f;
            lb[r_ld][col4 + u] = (gn < N && kc < K) ? B[(long)gn * K + kc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int mr = ly << 1, nr = lx << 1;
        for (int j = 0; j < 32; j++) {
            float a0 = la[mr][j], a1 = la[mr + 1][j];
            float b0 = lb[nr][j], b1 = lb[nr + 1][j];
            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int om0 = m0 + (ly << 1), om1 = om0 + 1, on0 = n0 + (lx << 1), on1 = on0 + 1;
    if (om0 < M && on0 < N) { long i = (long)om0 * N + on0; if (add_c) C[i] += c00 * alpha; else C[i] = c00 * alpha; }
    if (om0 < M && on1 < N) { long i = (long)om0 * N + on1; if (add_c) C[i] += c01 * alpha; else C[i] = c01 * alpha; }
    if (om1 < M && on0 < N) { long i = (long)om1 * N + on0; if (add_c) C[i] += c10 * alpha; else C[i] = c10 * alpha; }
    if (om1 < M && on1 < N) { long i = (long)om1 * N + on1; if (add_c) C[i] += c11 * alpha; else C[i] = c11 * alpha; }
}

__kernel void sgemm_nn_scaled(
    __global const float* A, __global const float* B, __global float* C,
    int M, int N, int K, float alpha, int add_c
) {
    __local float la[32][33];
    __local float lb[32][33];
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 32, m0 = get_group_id(1) * 32;
    float c00=0, c01=0, c10=0, c11=0;
    int r_ld = tid >> 3, col4 = (tid & 7) << 2;
    int gm = m0 + r_ld;
    for (int k0 = 0; k0 < K; k0 += 32) {
        int bk = k0 + r_ld;
        for (int u = 0; u < 4; u++) {
            int kc = k0 + col4 + u;
            la[r_ld][col4 + u] = (gm < M && kc < K) ? A[(long)gm * K + kc] : 0.0f;
            int bn = n0 + col4 + u;
            lb[r_ld][col4 + u] = (bk < K && bn < N) ? B[(long)bk * N + bn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int mr = ly << 1, nr = lx << 1;
        for (int j = 0; j < 32; j++) {
            float a0 = la[mr][j], a1 = la[mr + 1][j];
            float b0 = lb[j][nr], b1 = lb[j][nr + 1];
            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int om0 = m0 + (ly << 1), om1 = om0 + 1, on0 = n0 + (lx << 1), on1 = on0 + 1;
    if (om0 < M && on0 < N) { long i = (long)om0 * N + on0; if (add_c) C[i] += c00 * alpha; else C[i] = c00 * alpha; }
    if (om0 < M && on1 < N) { long i = (long)om0 * N + on1; if (add_c) C[i] += c01 * alpha; else C[i] = c01 * alpha; }
    if (om1 < M && on0 < N) { long i = (long)om1 * N + on0; if (add_c) C[i] += c10 * alpha; else C[i] = c10 * alpha; }
    if (om1 < M && on1 < N) { long i = (long)om1 * N + on1; if (add_c) C[i] += c11 * alpha; else C[i] = c11 * alpha; }
}

__kernel void sgemm_tn_scaled(
    __global const float* A, __global const float* B, __global float* C,
    int M, int N, int K, float alpha, int add_c
) {
    __local float la[32][33];
    __local float lb[32][33];
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 32, m0 = get_group_id(1) * 32;
    float c00=0, c01=0, c10=0, c11=0;
    int r_ld = tid >> 3, col4 = (tid & 7) << 2;
    for (int k0 = 0; k0 < K; k0 += 32) {
        int bk = k0 + r_ld;
        for (int u = 0; u < 4; u++) {
            int am = m0 + col4 + u;
            int bn = n0 + col4 + u;
            la[r_ld][col4 + u] = (bk < K && am < M) ? A[(long)bk * M + am] : 0.0f;
            lb[r_ld][col4 + u] = (bk < K && bn < N) ? B[(long)bk * N + bn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int mr = ly << 1, nr = lx << 1;
        for (int j = 0; j < 32; j++) {
            float a0 = la[j][mr], a1 = la[j][mr + 1];
            float b0 = lb[j][nr], b1 = lb[j][nr + 1];
            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int om0 = m0 + (ly << 1), om1 = om0 + 1, on0 = n0 + (lx << 1), on1 = on0 + 1;
    if (om0 < M && on0 < N) { long i = (long)om0 * N + on0; if (add_c) C[i] += c00 * alpha; else C[i] = c00 * alpha; }
    if (om0 < M && on1 < N) { long i = (long)om0 * N + on1; if (add_c) C[i] += c01 * alpha; else C[i] = c01 * alpha; }
    if (om1 < M && on0 < N) { long i = (long)om1 * N + on0; if (add_c) C[i] += c10 * alpha; else C[i] = c10 * alpha; }
    if (om1 < M && on1 < N) { long i = (long)om1 * N + on1; if (add_c) C[i] += c11 * alpha; else C[i] = c11 * alpha; }
}

__kernel void emb_q4_fwd(__global const uchar* Eq, __global const float* Es, __global const int* toks, __global float* X, int N, int D) {
    int gid = get_global_id(0);
    if (gid >= N * D) return;
    int n = gid / D;
    int d = gid - n * D;
    int tok = toks[n];
    int nb = D >> 5;
    int b = d >> 5;
    int rem = d & 31;
    float sc = Es[(long)tok * nb + b];
    uchar byte = Eq[(long)tok * (nb << 4) + (b << 4) + (rem & 15)];
    int qv = (rem < 16) ? ((int)(byte & 0x0F) - 8) : ((int)(byte >> 4) - 8);
    X[gid] = (float)qv * sc;
}

__kernel void emb_i8_fwd(__global const char* Eq, __global const float* Es, __global const int* toks, __global float* X, int N, int D) {
    int gid = get_global_id(0);
    if (gid >= N * D) return;
    int n = gid / D;
    int d = gid - n * D;
    int tok = toks[n];
    X[gid] = (float)Eq[(long)tok * D + d] * Es[tok];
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
    lsum[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(lsum[0] / (float)D + 1e-6f);
    if (lid == 0) rstd[n] = inv;
    for (int i = lid; i < D; i += 128) zn[i] = xn[i] * inv * W[i];
}

__kernel void rmsnorm_bwd_dx(
    __global const float* dZ, __global const float* X, __global const float* W, __global const float* rstd,
    __global float* dX, int N, int D, int add_dx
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
    lsum[lid] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float coeff = lsum[0] * inv * inv / (float)D;
    for (int i = lid; i < D; i += 128) {
        float g = inv * (dzn[i] * W[i] - xn[i] * coeff);
        if (add_dx) dxn[i] += g; else dxn[i] = g;
    }
}

__kernel void rmsnorm_bwd_dw(
    __global const float* dZ, __global const float* X, __global const float* rstd,
    __global float* dW, int N, int D
) {
    __local float lsum[64];
    int d = get_group_id(0);
    int lid = get_local_id(0);
    if (d >= D) return;
    float acc = 0.0f;
    for (int n = lid; n < N; n += 64) acc = fma(dZ[(long)n * D + d], X[(long)n * D + d] * rstd[n], acc);
    lsum[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) dW[d] += lsum[0];
}

__kernel void rope_inplace(
    __global float* X, __global const float* cos_tab, __global const float* sin_tab,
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

// FlashAttention-2 16x16 tiled coalesced GQA causal forward
__kernel void causal_attn_fwd(
    __global const float* Q, __global const float* K, __global const float* V,
    __global float* O, __global float* lse,
    int B, int T, int H, int H_kv, int HD
) {
    __local float lq[16][128];
    __local float lkv[16][128];
    __local float lo[16][128];
    __local float sp[16][16];
    __local float row_m[16];
    __local float row_l[16];
    __local float row_alpha[16];
    int bh = get_group_id(0);
    int t_blk = get_group_id(1);
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int t0 = t_blk * 16;
    if (bh >= B * H || t0 >= T) return;
    int b = bh / H, h = bh - b * H;
    int kvh = h / (H / H_kv);
    int D = H * HD, D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    if (lx == 0) { row_m[ly] = -1e30f; row_l[ly] = 0.0f; }
    int total_el = 16 * HD;
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD, j = idx - r * HD, t = t0 + r;
        lq[r][j] = (t < T) ? Q[(long)(b * T + t) * D + h * HD + j] * scale : 0.0f;
        lo[r][j] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int t_max = (t0 + 16 < T) ? (t0 + 16) : T;
    for (int s0 = 0; s0 < t_max; s0 += 16) {
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD, j = idx - r * HD, s = s0 + r;
            lkv[r][j] = (s < T) ? K[(long)(b * T + s) * D_kv + kvh * HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int t = t0 + ly, s = s0 + lx;
        float dot = -1e30f;
        if (t < T && s <= t && s < T) {
            dot = 0.0f;
            for (int j = 0; j < HD; j++) dot = fma(lq[ly][j], lkv[lx][j], dot);
        }
        sp[ly][lx] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lx == 0) {
            float mt = -1e30f;
            for (int c = 0; c < 16; c++) if (sp[ly][c] > mt) mt = sp[ly][c];
            float m_old = row_m[ly];
            float m_new = (mt > m_old) ? mt : m_old;
            row_m[ly] = m_new;
            row_alpha[ly] = (m_old > -1e20f) ? exp(m_old - m_new) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        sp[ly][lx] = (t < T && s <= t && s < T) ? exp(sp[ly][lx] - row_m[ly]) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lx == 0) {
            float lt = 0.0f;
            for (int c = 0; c < 16; c++) lt += sp[ly][c];
            row_l[ly] = row_l[ly] * row_alpha[ly] + lt;
        }
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD, j = idx - r * HD, sr = s0 + r;
            lkv[r][j] = (sr < T) ? V[(long)(b * T + sr) * D_kv + kvh * HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD, j = idx - r * HD;
            float acc = lo[r][j] * row_alpha[r];
            #pragma unroll
            for (int c = 0; c < 16; c++) acc = fma(sp[r][c], lkv[c][j], acc);
            lo[r][j] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lx == 0 && (t0 + ly) < T) lse[(long)bh * T + t0 + ly] = row_m[ly] + log(row_l[ly] + 1e-9f);
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD, j = idx - r * HD, t = t0 + r;
        if (t < T) O[(long)(b * T + t) * D + h * HD + j] = lo[r][j] / (row_l[r] + 1e-9f);
    }
}

__kernel void causal_attn_bwd_dq(
    __global const float* dO, __global const float* Q, __global const float* K, __global const float* V,
    __global const float* O, __global const float* lse, __global float* dQ, __global float* D_buf,
    int B, int T, int H, int H_kv, int HD
) {
    __local float lq[16][128];
    __local float ldo[16][128];
    __local float ldq[16][128];
    __local float lkv[16][128];
    __local float sp[16][16];
    __local float row_di[16];
    __local float row_lse[16];
    int bh = get_group_id(0), t_blk = get_group_id(1);
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx, t0 = t_blk * 16;
    if (bh >= B * H || t0 >= T) return;
    int b = bh / H, h = bh - b * H, kvh = h / (H / H_kv);
    int D = H * HD, D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    int total_el = 16 * HD;
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD, j = idx - r * HD, t = t0 + r;
        if (t < T) {
            long off = (long)(b * T + t) * D + h * HD + j;
            lq[r][j] = Q[off] * scale; ldo[r][j] = dO[off]; lkv[r][j] = O[off];
        } else { lq[r][j] = 0; ldo[r][j] = 0; lkv[r][j] = 0; }
        ldq[r][j] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lx == 0) {
        int t = t0 + ly; float dv = 0.0f;
        if (t < T) {
            for (int j = 0; j < HD; j++) dv = fma(ldo[ly][j], lkv[ly][j], dv);
            D_buf[(long)bh * T + t] = dv; row_lse[ly] = lse[(long)bh * T + t];
        } else row_lse[ly] = 0.0f;
        row_di[ly] = dv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int t_max = (t0 + 16 < T) ? (t0 + 16) : T;
    for (int s0 = 0; s0 < t_max; s0 += 16) {
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD, j = idx - r * HD, s = s0 + r;
            lkv[r][j] = (s < T) ? K[(long)(b * T + s) * D_kv + kvh * HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int t = t0 + ly, s = s0 + lx; float p = 0.0f;
        if (t < T && s <= t && s < T) {
            float qk = 0.0f;
            for (int j = 0; j < HD; j++) qk = fma(lq[ly][j], lkv[lx][j], qk);
            p = exp(qk - row_lse[ly]);
        }
        sp[ly][lx] = p;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD, j = idx - r * HD, sr = s0 + r;
            lkv[r][j] = (sr < T) ? V[(long)(b * T + sr) * D_kv + kvh * HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t < T && s <= t && s < T) {
            float dp = 0.0f;
            for (int j = 0; j < HD; j++) dp = fma(ldo[ly][j], lkv[lx][j], dp);
            sp[ly][lx] = sp[ly][lx] * (dp - row_di[ly]) * scale;
        } else sp[ly][lx] = 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD, j = idx - r * HD, sr = s0 + r;
            lkv[r][j] = (sr < T) ? K[(long)(b * T + sr) * D_kv + kvh * HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int idx = tid; idx < total_el; idx += 256) {
            int r = idx / HD, j = idx - r * HD; float acc = ldq[r][j];
            #pragma unroll
            for (int c = 0; c < 16; c++) acc = fma(sp[r][c], lkv[c][j], acc);
            ldq[r][j] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD, j = idx - r * HD, t = t0 + r;
        if (t < T) dQ[(long)(b * T + t) * D + h * HD + j] = ldq[r][j];
    }
}

__kernel void causal_attn_bwd_dkv(
    __global const float* dO, __global const float* Q, __global const float* K, __global const float* V,
    __global const float* lse, __global const float* D_buf, __global float* dK, __global float* dV,
    int B, int T, int H, int H_kv, int HD
) {
    __local float lk[16][128];
    __local float lv[16][128];
    __local float ldk[16][128];
    __local float ldv[16][128];
    __local float ltmp[16][128];
    __local float sp[16][16];
    __local float ds[16][16];
    int bkv = get_group_id(0), s_blk = get_group_id(1);
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx, s0 = s_blk * 16;
    if (bkv >= B * H_kv || s0 >= T) return;
    int b = bkv / H_kv, kvh = bkv - b * H_kv, group = H / H_kv;
    int D = H * HD, D_kv = H_kv * HD;
    float scale = rsqrt((float)HD);
    int total_el = 16 * HD;
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD, j = idx - r * HD, s = s0 + r;
        if (s < T) {
            long off = (long)(b * T + s) * D_kv + kvh * HD + j;
            lk[r][j] = K[off] * scale; lv[r][j] = V[off];
        } else { lk[r][j] = 0; lv[r][j] = 0; }
        ldk[r][j] = 0.0f; ldv[r][j] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int g = 0; g < group; g++) {
        int h = kvh * group + g, bh = b * H + h;
        for (int t0 = s0; t0 < T; t0 += 16) {
            for (int idx = tid; idx < total_el; idx += 256) {
                int r = idx / HD, j = idx - r * HD, t = t0 + r;
                ltmp[r][j] = (t < T) ? Q[(long)(b * T + t) * D + h * HD + j] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            int s = s0 + ly, t = t0 + lx; float p = 0.0f;
            if (s < T && t < T && t >= s) {
                float qk = 0.0f;
                for (int j = 0; j < HD; j++) qk = fma(ltmp[lx][j], lk[ly][j], qk);
                p = exp(qk - lse[(long)bh * T + t]);
            }
            sp[ly][lx] = p;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int idx = tid; idx < total_el; idx += 256) {
                int r = idx / HD, j = idx - r * HD, tr = t0 + r;
                ltmp[r][j] = (tr < T) ? dO[(long)(b * T + tr) * D + h * HD + j] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (s < T && t < T && t >= s) {
                float dp = 0.0f;
                for (int j = 0; j < HD; j++) dp = fma(ltmp[lx][j], lv[ly][j], dp);
                ds[ly][lx] = sp[ly][lx] * (dp - D_buf[(long)bh * T + t]) * scale;
            } else ds[ly][lx] = 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int idx = tid; idx < total_el; idx += 256) {
                int r = idx / HD, j = idx - r * HD; float av = ldv[r][j];
                #pragma unroll
                for (int c = 0; c < 16; c++) av = fma(sp[r][c], ltmp[c][j], av);
                ldv[r][j] = av;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int idx = tid; idx < total_el; idx += 256) {
                int r = idx / HD, j = idx - r * HD, tr = t0 + r;
                ltmp[r][j] = (tr < T) ? Q[(long)(b * T + tr) * D + h * HD + j] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int idx = tid; idx < total_el; idx += 256) {
                int r = idx / HD, j = idx - r * HD; float ak = ldk[r][j];
                #pragma unroll
                for (int c = 0; c < 16; c++) ak = fma(ds[r][c], ltmp[c][j], ak);
                ldk[r][j] = ak;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (int idx = tid; idx < total_el; idx += 256) {
        int r = idx / HD, j = idx - r * HD, s = s0 + r;
        if (s < T) {
            long off = (long)(b * T + s) * D_kv + kvh * HD + j;
            dK[off] = ldk[r][j]; dV[off] = ldv[r][j];
        }
    }
}

__kernel void swiglu_fwd(__global const float* U, __global float* M, int N, int H) {
    int gid = get_global_id(0);
    if (gid >= N * H) return;
    int n = gid / H, j = gid - n * H;
    long base = (long)n * (H << 1);
    float g = U[base + j], u = U[base + H + j];
    M[gid] = (g / (1.0f + exp(-g))) * u;
}

__kernel void swiglu_bwd(__global const float* dM, __global const float* U, __global float* dU, int N, int H) {
    int gid = get_global_id(0);
    if (gid >= N * H) return;
    int n = gid / H, j = gid - n * H;
    long base = (long)n * (H << 1);
    float g = U[base + j], u = U[base + H + j], dm = dM[gid];
    float sig = 1.0f / (1.0f + exp(-g));
    float silu_g = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    dU[base + j] = dm * u * dsilu;
    dU[base + H + j] = dm * silu_g;
}

// IN-PLACE Cross-Entropy Forward + Backward (halves VRAM for large V=151,936!)
__kernel void cross_entropy_inplace(
    __global float* logits, __global const int* targets, __global float* losses,
    int N, int V, float inv_n
) {
    __local float lred[128];
    int t = get_group_id(0);
    int lid = get_local_id(0);
    if (t >= N) return;
    __global float* lt = logits + (long)t * V;
    float lmax = -1e30f;
    for (int i = lid; i < V; i += 128) if (lt[i] > lmax) lmax = lt[i];
    lred[lid] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off && lred[lid + off] > lred[lid]) lred[lid] = lred[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_v = lred[0];
    int tgt = targets[t];
    float tgt_logit = lt[tgt];
    barrier(CLK_LOCAL_MEM_FENCE);

    float lsum = 0.0f;
    for (int i = lid; i < V; i += 128) {
        float e = exp(lt[i] - max_v);
        lt[i] = e;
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
    for (int i = lid; i < V; i += 128) {
        float p = lt[i] * inv_s;
        lt[i] = (p - (i == tgt ? 1.0f : 0.0f)) * inv_n;
    }
    if (lid == 0) losses[t] = -((tgt_logit - max_v) - log(sum_e));
}

__kernel void adamw_step(
    __global float* w, __global float* g, __global float* m, __global float* v,
    int len, float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2
) {
    int i = get_global_id(0);
    if (i >= len) return;
    float gi = clamp(g[i], -1.0f, 1.0f);
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * bc1;
    float v_hat = vi * bc2;
    w[i] -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * w[i]);
    g[i] = 0.0f;
}
"#;

struct FrozenW {
    q: ClMem,
    s: ClMem,
    b: Option<ClMem>,
}

struct ParamBuf {
    w: ClMem,
    g: ClMem,
    m: ClMem,
    v: ClMem,
    len: usize,
    wd: f32,
}

struct LoraPair {
    a: ParamBuf, // [r, in_dim]
    b: ParamBuf, // [out_dim, r]
    out_dim: usize,
    in_dim: usize,
}

struct GpuLoraLayer {
    m_norm: ParamBuf,
    wq: FrozenW,
    wk: FrozenW,
    wv: FrozenW,
    wo: FrozenW,
    lora_q: LoraPair,
    lora_k: LoraPair,
    lora_v: LoraPair,
    lora_o: LoraPair,
    f_norm: ParamBuf,
    w_up: FrozenW,
    w_dn: FrozenW,
    lora_up: LoraPair,
    lora_dn: LoraPair,
    // Saved activations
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

pub struct GpuLoraTrainer<'a> {
    cart: &'a DwcCartridge,
    rt: ClRuntime,
    pub device_name: String,
    pub batch_size: usize,
    pub seq_len: usize,
    pub rank: usize,
    pub alpha_scale: f32,
    is_q4: bool,

    k_base_nt: ClKernel,
    k_base_nn: ClKernel,
    k_emb_fwd: ClKernel,
    k_nt: ClKernel,
    k_nn: ClKernel,
    k_tn: ClKernel,
    k_copy: ClKernel,
    k_rms_fwd: ClKernel,
    k_rms_bwd_dx: ClKernel,
    k_rms_bwd_dw: ClKernel,
    k_rope: ClKernel,
    k_attn_fwd: ClKernel,
    k_attn_bwd_dq: ClKernel,
    k_attn_bwd_dkv: ClKernel,
    k_swiglu_fwd: ClKernel,
    k_swiglu_bwd: ClKernel,
    k_ce: ClKernel,
    k_adamw: ClKernel,

    dummy_bias: ClMem,
    emb: FrozenW,
    head: FrozenW,
    norm_w: ParamBuf,
    layers: Vec<GpuLoraLayer>,

    cos_tab: ClMem,
    sin_tab: ClMem,
    toks_in: ClMem,
    toks_tgt: ClMem,
    x_cur: ClMem,
    zf: ClMem,
    rstd_f: ClMem,
    logits: ClMem,
    losses: ClMem,
    dx: ClMem,
    dx2: ClMem,
    dq: ClMem,
    dk: ClMem,
    dv: ClMem,
    d_buf: ClMem,
    du: ClMem,
    dm: ClMem,
    lora_h: ClMem,
    d_lora_h: ClMem,

    step_num: usize,
}

impl<'a> GpuLoraTrainer<'a> {
    pub fn supports(cart: &DwcCartridge) -> bool {
        let cfg = &cart.header.config;
        cfg.num_experts == 0
            && !cfg.layer_types.is_empty()
            && cfg.layer_types.iter().all(|&t| t == 3)
            && cfg.attn_heads > 0
            && cfg.delta_heads > 0
            && cfg.attn_heads % cfg.delta_heads == 0
            && (cfg.d_model / cfg.attn_heads) <= 128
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

    fn make_lora(rt: &mut ClRuntime, out_dim: usize, in_dim: usize, rank: usize, seed: &mut u64) -> Result<LoraPair, String> {
        let std_a = (1.0f32 / (in_dim as f32)).sqrt() * 0.5;
        let mut a_init = vec![0.0f32; rank * in_dim];
        for v in &mut a_init {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            *v = u * std_a;
        }
        let b_init = vec![0.0f32; out_dim * rank];
        Ok(LoraPair {
            a: Self::make_param(rt, &a_init, 0.01)?,
            b: Self::make_param(rt, &b_init, 0.01)?,
            out_dim,
            in_dim,
        })
    }

    fn upload_frozen(rt: &mut ClRuntime, cart: &DwcCartridge, name: &str) -> Result<FrozenW, String> {
        let q = rt.upload(cart.tensor_u8(&format!("{name}.q"))?)?;
        let s = rt.upload_f32(cart.tensor_f32(&format!("{name}.s"))?)?;
        let b = match cart.tensor_f32(&format!("{name}.b")) {
            Ok(bs) => Some(rt.upload_f32(bs)?),
            Err(_) => None,
        };
        Ok(FrozenW { q, s, b })
    }

    pub fn new(cart: &'a DwcCartridge, device_index: usize, batch_size: usize, seq_len: usize, rank: usize) -> Result<Self, String> {
        if !Self::supports(cart) {
            return Err("GpuLoraTrainer supports dense MHA/GQA (layer_type=3, head_dim<=128) cartridges".into());
        }
        let mut rt = ClRuntime::new(device_index, QLORA_CL_SRC, "-cl-fast-relaxed-math")?;
        let device_name = rt.info.name.clone();

        let is_q4 = cart.header.quant_mode == 1;
        let k_base_nt = rt.kernel(if is_q4 { "gemm_q4_nt" } else { "gemm_i8_nt" })?;
        let k_base_nn = rt.kernel(if is_q4 { "gemm_q4_nn" } else { "gemm_i8_nn" })?;
        // In DWC1, `emb` is always stored as row-wise INT8 regardless of quant_mode.
        let k_emb_fwd = rt.kernel("emb_i8_fwd")?;
        let k_nt = rt.kernel("sgemm_nt_scaled")?;
        let k_nn = rt.kernel("sgemm_nn_scaled")?;
        let k_tn = rt.kernel("sgemm_tn_scaled")?;
        let k_copy = rt.kernel("vec_copy")?;
        let k_rms_fwd = rt.kernel("rmsnorm_fwd")?;
        let k_rms_bwd_dx = rt.kernel("rmsnorm_bwd_dx")?;
        let k_rms_bwd_dw = rt.kernel("rmsnorm_bwd_dw")?;
        let k_rope = rt.kernel("rope_inplace")?;
        let k_attn_fwd = rt.kernel("causal_attn_fwd")?;
        let k_attn_bwd_dq = rt.kernel("causal_attn_bwd_dq")?;
        let k_attn_bwd_dkv = rt.kernel("causal_attn_bwd_dkv")?;
        let k_swiglu_fwd = rt.kernel("swiglu_fwd")?;
        let k_swiglu_bwd = rt.kernel("swiglu_bwd")?;
        let k_ce = rt.kernel("cross_entropy_inplace")?;
        let k_adamw = rt.kernel("adamw_step")?;

        let cfg = &cart.header.config;
        let v_sz = cfg.vocab_size;
        let d = cfg.d_model;
        let h_sh = cfg.h_shared;
        let n_h = cfg.attn_heads;
        let n_kv = cfg.delta_heads;
        let hd = d / n_h;
        let d_kv = n_kv * hd;
        let n_tok = batch_size * seq_len;
        let dummy_bias = rt.zeros(4)?;

        let emb = Self::upload_frozen(&mut rt, cart, "emb")?;
        let head = if cart.tensor_u8("head.q").is_ok() {
            Self::upload_frozen(&mut rt, cart, "head")?
        } else {
            FrozenW { q: emb.q, s: emb.s, b: None }
        };
        let norm_w = Self::make_param(&mut rt, cart.tensor_f32("norm.w")?, 0.0)?;

        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(GpuLoraLayer {
                m_norm: Self::make_param(&mut rt, cart.tensor_f32(&format!("L{i}.m_norm"))?, 0.0)?,
                wq: Self::upload_frozen(&mut rt, cart, &format!("L{i}.q"))?,
                wk: Self::upload_frozen(&mut rt, cart, &format!("L{i}.k"))?,
                wv: Self::upload_frozen(&mut rt, cart, &format!("L{i}.v"))?,
                wo: Self::upload_frozen(&mut rt, cart, &format!("L{i}.out"))?,
                lora_q: Self::make_lora(&mut rt, d, d, rank, &mut seed)?,
                lora_k: Self::make_lora(&mut rt, d_kv, d, rank, &mut seed)?,
                lora_v: Self::make_lora(&mut rt, d_kv, d, rank, &mut seed)?,
                lora_o: Self::make_lora(&mut rt, d, d, rank, &mut seed)?,
                f_norm: Self::make_param(&mut rt, cart.tensor_f32(&format!("L{i}.f_norm"))?, 0.0)?,
                w_up: Self::upload_frozen(&mut rt, cart, &format!("L{i}.sh_up"))?,
                w_dn: Self::upload_frozen(&mut rt, cart, &format!("L{i}.sh_dn"))?,
                lora_up: Self::make_lora(&mut rt, 2 * h_sh, d, rank, &mut seed)?,
                lora_dn: Self::make_lora(&mut rt, d, h_sh, rank, &mut seed)?,
                x_in: rt.zeros(n_tok * d * 4)?,
                z1: rt.zeros(n_tok * d * 4)?,
                rstd1: rt.zeros(n_tok * 4)?,
                q: rt.zeros(n_tok * d * 4)?,
                k: rt.zeros(n_tok * d_kv * 4)?,
                v: rt.zeros(n_tok * d_kv * 4)?,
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
        let losses = rt.zeros(n_tok * 4)?;
        let dx = rt.zeros(n_tok * d * 4)?;
        let dx2 = rt.zeros(n_tok * d * 4)?;
        let dq = rt.zeros(n_tok * d * 4)?;
        let dk = rt.zeros(n_tok * d_kv * 4)?;
        let dv = rt.zeros(n_tok * d_kv * 4)?;
        let d_buf = rt.zeros(batch_size * n_h * seq_len * 4)?;
        let du = rt.zeros(n_tok * 2 * h_sh * 4)?;
        let dm = rt.zeros(n_tok * h_sh * 4)?;
        let lora_h = rt.zeros(n_tok * rank * 4)?;
        let d_lora_h = rt.zeros(n_tok * rank * 4)?;

        Ok(Self {
            cart, rt, device_name, batch_size, seq_len, rank,
            alpha_scale: 2.0,
            is_q4,
            k_base_nt, k_base_nn, k_emb_fwd, k_nt, k_nn, k_tn, k_copy,
            k_rms_fwd, k_rms_bwd_dx, k_rms_bwd_dw, k_rope,
            k_attn_fwd, k_attn_bwd_dq, k_attn_bwd_dkv, k_swiglu_fwd, k_swiglu_bwd, k_ce, k_adamw,
            dummy_bias, emb, head, norm_w, layers,
            cos_tab, sin_tab, toks_in, toks_tgt, x_cur, zf, rstd_f, logits, losses,
            dx, dx2, dq, dk, dv, d_buf, du, dm, lora_h, d_lora_h, step_num: 0,
        })
    }

    pub fn trainable_params(&self) -> usize {
        let mut total = self.norm_w.len;
        for l in &self.layers {
            total += l.m_norm.len + l.f_norm.len
                + l.lora_q.a.len + l.lora_q.b.len
                + l.lora_k.a.len + l.lora_k.b.len
                + l.lora_v.a.len + l.lora_v.b.len
                + l.lora_o.a.len + l.lora_o.b.len
                + l.lora_up.a.len + l.lora_up.b.len
                + l.lora_dn.a.len + l.lora_dn.b.len;
        }
        total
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
    unsafe fn base_nt(&self, x: ClMem, w: &FrozenW, y: ClMem, m: usize, n: usize, k: usize, add_c: bool) {
        self.arg_mem(self.k_base_nt, 0, x);
        self.arg_mem(self.k_base_nt, 1, w.q);
        self.arg_mem(self.k_base_nt, 2, w.s);
        self.arg_mem(self.k_base_nt, 3, w.b.unwrap_or(self.dummy_bias));
        self.arg_i32(self.k_base_nt, 4, if w.b.is_some() { 1 } else { 0 });
        self.arg_i32(self.k_base_nt, 5, if add_c { 1 } else { 0 });
        self.arg_mem(self.k_base_nt, 6, y);
        self.arg_i32(self.k_base_nt, 7, m as c_int);
        self.arg_i32(self.k_base_nt, 8, n as c_int);
        self.arg_i32(self.k_base_nt, 9, k as c_int);
        self.run_2d(self.k_base_nt, [((m + 31) / 32) * 16, ((n + 31) / 32) * 16], [16, 16]);
    }

    #[inline(always)]
    unsafe fn base_nn(&self, dy: ClMem, w: &FrozenW, dx: ClMem, m: usize, n: usize, k: usize, add_c: bool) {
        self.arg_mem(self.k_base_nn, 0, dy);
        self.arg_mem(self.k_base_nn, 1, w.q);
        self.arg_mem(self.k_base_nn, 2, w.s);
        self.arg_i32(self.k_base_nn, 3, if add_c { 1 } else { 0 });
        self.arg_mem(self.k_base_nn, 4, dx);
        self.arg_i32(self.k_base_nn, 5, m as c_int);
        self.arg_i32(self.k_base_nn, 6, n as c_int);
        self.arg_i32(self.k_base_nn, 7, k as c_int);
        self.run_2d(self.k_base_nn, [((n + 31) / 32) * 16, ((m + 31) / 32) * 16], [16, 16]);
    }

    #[inline(always)]
    unsafe fn sgemm(&self, kern: ClKernel, a: ClMem, b: ClMem, c: ClMem, m: usize, n: usize, k: usize, alpha: f32, add_c: bool) {
        self.arg_mem(kern, 0, a);
        self.arg_mem(kern, 1, b);
        self.arg_mem(kern, 2, c);
        self.arg_i32(kern, 3, m as c_int);
        self.arg_i32(kern, 4, n as c_int);
        self.arg_i32(kern, 5, k as c_int);
        self.arg_f32(kern, 6, alpha);
        self.arg_i32(kern, 7, if add_c { 1 } else { 0 });
        self.run_2d(kern, [((n + 31) / 32) * 16, ((m + 31) / 32) * 16], [16, 16]);
    }

    #[inline(always)]
    unsafe fn linear_fwd(&self, x: ClMem, w: &FrozenW, lora: &LoraPair, y: ClMem, n_tok: usize, add_c: bool) {
        self.base_nt(x, w, y, n_tok, lora.out_dim, lora.in_dim, add_c);
        self.sgemm(self.k_nt, x, lora.a.w, self.lora_h, n_tok, self.rank, lora.in_dim, 1.0, false);
        self.sgemm(self.k_nt, self.lora_h, lora.b.w, y, n_tok, lora.out_dim, self.rank, self.alpha_scale, true);
    }

    #[inline(always)]
    unsafe fn linear_bwd(&self, dy: ClMem, x: ClMem, w: &FrozenW, lora: &LoraPair, dx: ClMem, n_tok: usize, add_dx: bool) {
        // 1. Frozen base dX (+)= dY @ W_base
        self.base_nn(dy, w, dx, n_tok, lora.in_dim, lora.out_dim, add_dx);
        // 2. LoRA grads & dX += scale * (dY @ B) @ A
        self.sgemm(self.k_nt, x, lora.a.w, self.lora_h, n_tok, self.rank, lora.in_dim, 1.0, false);
        self.sgemm(self.k_tn, dy, self.lora_h, lora.b.g, lora.out_dim, self.rank, n_tok, self.alpha_scale, true);
        self.sgemm(self.k_nn, dy, lora.b.w, self.d_lora_h, n_tok, self.rank, lora.out_dim, self.alpha_scale, false);
        self.sgemm(self.k_tn, self.d_lora_h, x, lora.a.g, self.rank, lora.in_dim, n_tok, 1.0, true);
        self.sgemm(self.k_nn, self.d_lora_h, lora.a.w, dx, n_tok, lora.in_dim, self.rank, 1.0, true);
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

    pub fn train_step(&mut self, inputs: &[c_int], targets: &[c_int], lr: f32) -> f32 {
        let cfg = &self.cart.header.config;
        let b = self.batch_size;
        let t = self.seq_len;
        let n = b * t;
        let d = cfg.d_model;
        let h = cfg.attn_heads;
        let h_kv = cfg.delta_heads;
        let hd = d / h;
        let h_sh = cfg.h_shared;
        let v_sz = cfg.vocab_size;

        self.step_num += 1;
        let bc1 = 1.0f32 / (1.0f32 - 0.9f32.powi(self.step_num as i32));
        let bc2 = 1.0f32 / (1.0f32 - 0.999f32.powi(self.step_num as i32));

        unsafe {
            (self.rt.api.enqueue_write_buffer)(self.rt.queue, self.toks_in, CL_FALSE, 0, n * 4, inputs.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());
            (self.rt.api.enqueue_write_buffer)(self.rt.queue, self.toks_tgt, CL_FALSE, 0, n * 4, targets.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());

            // 1. Frozen Embedding forward
            self.arg_mem(self.k_emb_fwd, 0, self.emb.q);
            self.arg_mem(self.k_emb_fwd, 1, self.emb.s);
            self.arg_mem(self.k_emb_fwd, 2, self.toks_in);
            self.arg_mem(self.k_emb_fwd, 3, self.x_cur);
            self.arg_i32(self.k_emb_fwd, 4, n as c_int);
            self.arg_i32(self.k_emb_fwd, 5, d as c_int);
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

                self.linear_fwd(lw.z1, &lw.wq, &lw.lora_q, lw.q, n, false);
                self.linear_fwd(lw.z1, &lw.wk, &lw.lora_k, lw.k, n, false);
                self.linear_fwd(lw.z1, &lw.wv, &lw.lora_v, lw.v, n, false);

                for (buf, nh) in [(lw.q, h), (lw.k, h_kv)] {
                    self.arg_mem(self.k_rope, 0, buf);
                    self.arg_mem(self.k_rope, 1, self.cos_tab);
                    self.arg_mem(self.k_rope, 2, self.sin_tab);
                    self.arg_i32(self.k_rope, 3, b as c_int);
                    self.arg_i32(self.k_rope, 4, t as c_int);
                    self.arg_i32(self.k_rope, 5, nh as c_int);
                    self.arg_i32(self.k_rope, 6, hd as c_int);
                    self.arg_f32(self.k_rope, 7, 1.0);
                    self.run_1d(self.k_rope, b * t * nh * (hd / 2), None);
                }

                self.arg_mem(self.k_attn_fwd, 0, lw.q);
                self.arg_mem(self.k_attn_fwd, 1, lw.k);
                self.arg_mem(self.k_attn_fwd, 2, lw.v);
                self.arg_mem(self.k_attn_fwd, 3, lw.attn_o);
                self.arg_mem(self.k_attn_fwd, 4, lw.lse);
                self.arg_i32(self.k_attn_fwd, 5, b as c_int);
                self.arg_i32(self.k_attn_fwd, 6, t as c_int);
                self.arg_i32(self.k_attn_fwd, 7, h as c_int);
                self.arg_i32(self.k_attn_fwd, 8, h_kv as c_int);
                self.arg_i32(self.k_attn_fwd, 9, hd as c_int);
                self.run_2d(self.k_attn_fwd, [b * h * 16, ((t + 15) / 16) * 16], [16, 16]);

                self.linear_fwd(lw.attn_o, &lw.wo, &lw.lora_o, self.x_cur, n, true);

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

                self.linear_fwd(lw.z2, &lw.w_up, &lw.lora_up, lw.u_ffn, n, false);

                self.arg_mem(self.k_swiglu_fwd, 0, lw.u_ffn);
                self.arg_mem(self.k_swiglu_fwd, 1, lw.m_ffn);
                self.arg_i32(self.k_swiglu_fwd, 2, n as c_int);
                self.arg_i32(self.k_swiglu_fwd, 3, h_sh as c_int);
                self.run_1d(self.k_swiglu_fwd, n * h_sh, None);

                self.linear_fwd(lw.m_ffn, &lw.w_dn, &lw.lora_dn, self.x_cur, n, true);
            }

            // 3. Final RMSNorm + Frozen LM Head + In-Place Cross-Entropy
            self.arg_mem(self.k_rms_fwd, 0, self.x_cur);
            self.arg_mem(self.k_rms_fwd, 1, self.norm_w.w);
            self.arg_mem(self.k_rms_fwd, 2, self.zf);
            self.arg_mem(self.k_rms_fwd, 3, self.rstd_f);
            self.arg_i32(self.k_rms_fwd, 4, n as c_int);
            self.arg_i32(self.k_rms_fwd, 5, d as c_int);
            self.run_1d(self.k_rms_fwd, n * 128, Some(128));

            self.base_nt(self.zf, &self.head, self.logits, n, v_sz, d, false);

            self.arg_mem(self.k_ce, 0, self.logits);
            self.arg_mem(self.k_ce, 1, self.toks_tgt);
            self.arg_mem(self.k_ce, 2, self.losses);
            self.arg_i32(self.k_ce, 3, n as c_int);
            self.arg_i32(self.k_ce, 4, v_sz as c_int);
            self.arg_f32(self.k_ce, 5, 1.0f32 / (n as f32));
            self.run_1d(self.k_ce, n * 128, Some(128));

            // 4. Backward: Frozen LM Head + Final Norm
            self.base_nn(self.logits, &self.head, self.dx2, n, d, v_sz, false);

            self.arg_mem(self.k_rms_bwd_dw, 0, self.dx2);
            self.arg_mem(self.k_rms_bwd_dw, 1, self.x_cur);
            self.arg_mem(self.k_rms_bwd_dw, 2, self.rstd_f);
            self.arg_mem(self.k_rms_bwd_dw, 3, self.norm_w.g);
            self.arg_i32(self.k_rms_bwd_dw, 4, n as c_int);
            self.arg_i32(self.k_rms_bwd_dw, 5, d as c_int);
            self.run_1d(self.k_rms_bwd_dw, d * 64, Some(64));

            self.arg_mem(self.k_rms_bwd_dx, 0, self.dx2);
            self.arg_mem(self.k_rms_bwd_dx, 1, self.x_cur);
            self.arg_mem(self.k_rms_bwd_dx, 2, self.norm_w.w);
            self.arg_mem(self.k_rms_bwd_dx, 3, self.rstd_f);
            self.arg_mem(self.k_rms_bwd_dx, 4, self.dx);
            self.arg_i32(self.k_rms_bwd_dx, 5, n as c_int);
            self.arg_i32(self.k_rms_bwd_dx, 6, d as c_int);
            self.arg_i32(self.k_rms_bwd_dx, 7, 0);
            self.run_1d(self.k_rms_bwd_dx, n * 128, Some(128));

            // 5. Backward through all layers in reverse
            for lw in self.layers.iter().rev() {
                self.linear_bwd(self.dx, lw.m_ffn, &lw.w_dn, &lw.lora_dn, self.dm, n, false);

                self.arg_mem(self.k_swiglu_bwd, 0, self.dm);
                self.arg_mem(self.k_swiglu_bwd, 1, lw.u_ffn);
                self.arg_mem(self.k_swiglu_bwd, 2, self.du);
                self.arg_i32(self.k_swiglu_bwd, 3, n as c_int);
                self.arg_i32(self.k_swiglu_bwd, 4, h_sh as c_int);
                self.run_1d(self.k_swiglu_bwd, n * h_sh, None);

                self.linear_bwd(self.du, lw.z2, &lw.w_up, &lw.lora_up, self.dx2, n, false);

                self.arg_mem(self.k_rms_bwd_dw, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dw, 1, lw.x_mid);
                self.arg_mem(self.k_rms_bwd_dw, 2, lw.rstd2);
                self.arg_mem(self.k_rms_bwd_dw, 3, lw.f_norm.g);
                self.arg_i32(self.k_rms_bwd_dw, 4, n as c_int);
                self.arg_i32(self.k_rms_bwd_dw, 5, d as c_int);
                self.run_1d(self.k_rms_bwd_dw, d * 64, Some(64));

                self.arg_mem(self.k_rms_bwd_dx, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dx, 1, lw.x_mid);
                self.arg_mem(self.k_rms_bwd_dx, 2, lw.f_norm.w);
                self.arg_mem(self.k_rms_bwd_dx, 3, lw.rstd2);
                self.arg_mem(self.k_rms_bwd_dx, 4, self.dx);
                self.arg_i32(self.k_rms_bwd_dx, 5, n as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 6, d as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 7, 1);
                self.run_1d(self.k_rms_bwd_dx, n * 128, Some(128));

                // Attention backward
                self.linear_bwd(self.dx, lw.attn_o, &lw.wo, &lw.lora_o, self.dx2, n, false);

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
                self.arg_i32(self.k_attn_bwd_dq, 11, h_kv as c_int);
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
                self.arg_i32(self.k_attn_bwd_dkv, 11, h_kv as c_int);
                self.arg_i32(self.k_attn_bwd_dkv, 12, hd as c_int);
                self.run_2d(self.k_attn_bwd_dkv, [b * h_kv * 16, ((t + 15) / 16) * 16], [16, 16]);

                for (buf, nh) in [(self.dq, h), (self.dk, h_kv)] {
                    self.arg_mem(self.k_rope, 0, buf);
                    self.arg_mem(self.k_rope, 1, self.cos_tab);
                    self.arg_mem(self.k_rope, 2, self.sin_tab);
                    self.arg_i32(self.k_rope, 3, b as c_int);
                    self.arg_i32(self.k_rope, 4, t as c_int);
                    self.arg_i32(self.k_rope, 5, nh as c_int);
                    self.arg_i32(self.k_rope, 6, hd as c_int);
                    self.arg_f32(self.k_rope, 7, -1.0);
                    self.run_1d(self.k_rope, b * t * nh * (hd / 2), None);
                }

                self.linear_bwd(self.dq, lw.z1, &lw.wq, &lw.lora_q, self.dx2, n, false);
                self.linear_bwd(self.dk, lw.z1, &lw.wk, &lw.lora_k, self.dx2, n, true);
                self.linear_bwd(self.dv, lw.z1, &lw.wv, &lw.lora_v, self.dx2, n, true);

                self.arg_mem(self.k_rms_bwd_dw, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dw, 1, lw.x_in);
                self.arg_mem(self.k_rms_bwd_dw, 2, lw.rstd1);
                self.arg_mem(self.k_rms_bwd_dw, 3, lw.m_norm.g);
                self.arg_i32(self.k_rms_bwd_dw, 4, n as c_int);
                self.arg_i32(self.k_rms_bwd_dw, 5, d as c_int);
                self.run_1d(self.k_rms_bwd_dw, d * 64, Some(64));

                self.arg_mem(self.k_rms_bwd_dx, 0, self.dx2);
                self.arg_mem(self.k_rms_bwd_dx, 1, lw.x_in);
                self.arg_mem(self.k_rms_bwd_dx, 2, lw.m_norm.w);
                self.arg_mem(self.k_rms_bwd_dx, 3, lw.rstd1);
                self.arg_mem(self.k_rms_bwd_dx, 4, self.dx);
                self.arg_i32(self.k_rms_bwd_dx, 5, n as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 6, d as c_int);
                self.arg_i32(self.k_rms_bwd_dx, 7, 1);
                self.run_1d(self.k_rms_bwd_dx, n * 128, Some(128));
            }

            // 6. AdamW update on LoRA adapters + norms in VRAM
            self.adamw_buf(&self.norm_w, lr, bc1, bc2);
            for lw in &self.layers {
                self.adamw_buf(&lw.m_norm, lr, bc1, bc2);
                self.adamw_buf(&lw.f_norm, lr, bc1, bc2);
                for pair in [&lw.lora_q, &lw.lora_k, &lw.lora_v, &lw.lora_o, &lw.lora_up, &lw.lora_dn] {
                    self.adamw_buf(&pair.a, lr, bc1, bc2);
                    self.adamw_buf(&pair.b, lr, bc1, bc2);
                }
            }

            let mut host_losses = vec![0.0f32; n];
            (self.rt.api.enqueue_read_buffer)(self.rt.queue, self.losses, CL_TRUE, 0, n * 4, host_losses.as_mut_ptr() as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut());
            host_losses.iter().sum::<f32>() / (n as f32)
        }
    }

    fn read_param(&self, p: &ParamBuf) -> Vec<f32> {
        let mut out = vec![0.0f32; p.len];
        unsafe {
            (self.rt.api.enqueue_read_buffer)(self.rt.queue, p.w, CL_TRUE, 0, p.len * 4, out.as_mut_ptr() as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut());
        }
        out
    }

    /// Merges trained LoRA adapters into the base quantized weights and streams a standalone DWC1 cartridge.
    pub fn save_merged_dwc(&self, out_path: &Path) -> Result<(), String> {
        use std::io::Write;
        let cfg = &self.cart.header.config;
        let is_q4 = self.is_q4;
        let scale = self.alpha_scale;
        let rank = self.rank;

        // Build lookup map of LoRA overrides (name -> (&LoraPair)) and norm overrides
        let mut lora_map: std::collections::HashMap<String, &LoraPair> = std::collections::HashMap::new();
        let mut norm_map: std::collections::HashMap<String, &ParamBuf> = std::collections::HashMap::new();
        norm_map.insert("norm.w".into(), &self.norm_w);
        for (i, lw) in self.layers.iter().enumerate() {
            norm_map.insert(format!("L{i}.m_norm"), &lw.m_norm);
            norm_map.insert(format!("L{i}.f_norm"), &lw.f_norm);
            lora_map.insert(format!("L{i}.q"), &lw.lora_q);
            lora_map.insert(format!("L{i}.k"), &lw.lora_k);
            lora_map.insert(format!("L{i}.v"), &lw.lora_v);
            lora_map.insert(format!("L{i}.out"), &lw.lora_o);
            lora_map.insert(format!("L{i}.sh_up"), &lw.lora_up);
            lora_map.insert(format!("L{i}.sh_dn"), &lw.lora_dn);
        }

        let tmp_blobs_path = out_path.with_extension("dwc.blobs.tmp");
        let mut blob_file = std::io::BufWriter::new(
            std::fs::File::create(&tmp_blobs_path).map_err(|e| format!("create tmp blobs failed: {e}"))?
        );
        let mut blob_len: u64 = 0;
        let mut meta: Vec<(String, u64, u64)> = Vec::new();

        let write_blob = |f: &mut std::io::BufWriter<std::fs::File>, cur_len: &mut u64, meta: &mut Vec<(String, u64, u64)>, name: String, data: &[u8]| -> Result<(), String> {
            let pad = ((64 - (*cur_len % 64)) % 64) as usize;
            if pad > 0 {
                let zeros = [0u8; 64];
                f.write_all(&zeros[..pad]).map_err(|e| format!("write pad failed: {e}"))?;
                *cur_len += pad as u64;
            }
            let off = *cur_len;
            f.write_all(data).map_err(|e| format!("write blob failed: {e}"))?;
            *cur_len += data.len() as u64;
            meta.push((name, off, data.len() as u64));
            Ok(())
        };

        // Pre-merge LoRA matrices on demand (streaming one tensor at a time -> tiny RAM!)
        let mut done_bases: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (name, _info) in &self.cart.header.tensors {
            if let Some(p) = norm_map.get(name) {
                let arr = self.read_param(p);
                let bytes = unsafe { std::slice::from_raw_parts(arr.as_ptr() as *const u8, arr.len() * 4) };
                write_blob(&mut blob_file, &mut blob_len, &mut meta, name.clone(), bytes)?;
                continue;
            }
            if let Some(base) = name.strip_suffix(".q").or_else(|| name.strip_suffix(".s")) {
                if let Some(lora) = lora_map.get(base) {
                    if !done_bases.insert(base.to_string()) {
                        continue; // already emitted both .q and .s for this base
                    }
                    let a = self.read_param(&lora.a);
                    let b = self.read_param(&lora.b);
                    let rows = lora.out_dim;
                    let cols = lora.in_dim;
                    let orig_q = self.cart.tensor_u8(&format!("{base}.q"))?;
                    let orig_s = self.cart.tensor_f32(&format!("{base}.s"))?;

                    if is_q4 {
                        let nb = cols / 32;
                        let mut new_q = vec![0u8; rows * (nb * 16)];
                        let mut new_s = vec![0.0f32; rows * nb];
                        let mut row_f = vec![0.0f32; cols];
                        for r in 0..rows {
                            for blk in 0..nb {
                                let sc = orig_s[r * nb + blk];
                                let qoff = r * (nb * 16) + blk * 16;
                                let ooff = blk * 32;
                                for j in 0..16 {
                                    let byte = orig_q[qoff + j];
                                    row_f[ooff + j] = ((byte & 0x0F) as i32 - 8) as f32 * sc;
                                    row_f[ooff + 16 + j] = ((byte >> 4) as i32 - 8) as f32 * sc;
                                }
                            }
                            let b_row = &b[r * rank..(r + 1) * rank];
                            for k in 0..rank {
                                let bk = b_row[k] * scale;
                                let a_row = &a[k * cols..(k + 1) * cols];
                                for c in 0..cols {
                                    row_f[c] += bk * a_row[c];
                                }
                            }
                            for blk in 0..nb {
                                let slice = &row_f[blk * 32..(blk + 1) * 32];
                                let amax = slice.iter().fold(1e-8f32, |acc, &v| acc.max(v.abs()));
                                let sc = amax / 7.0;
                                new_s[r * nb + blk] = sc;
                                let inv = 1.0 / sc;
                                let qoff = r * (nb * 16) + blk * 16;
                                for j in 0..16 {
                                    let q0 = ((slice[j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                                    let q1 = ((slice[16 + j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                                    new_q[qoff + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                                }
                            }
                        }
                        write_blob(&mut blob_file, &mut blob_len, &mut meta, format!("{base}.q"), &new_q)?;
                        let sb = unsafe { std::slice::from_raw_parts(new_s.as_ptr() as *const u8, new_s.len() * 4) };
                        write_blob(&mut blob_file, &mut blob_len, &mut meta, format!("{base}.s"), sb)?;
                    } else {
                        let mut new_q = vec![0u8; rows * cols];
                        let mut new_s = vec![0.0f32; rows];
                        let mut row_f = vec![0.0f32; cols];
                        for r in 0..rows {
                            let sc = orig_s[r];
                            for c in 0..cols {
                                row_f[c] = (orig_q[r * cols + c] as i8) as f32 * sc;
                            }
                            let b_row = &b[r * rank..(r + 1) * rank];
                            for k in 0..rank {
                                let bk = b_row[k] * scale;
                                let a_row = &a[k * cols..(k + 1) * cols];
                                for c in 0..cols {
                                    row_f[c] += bk * a_row[c];
                                }
                            }
                            let amax = row_f.iter().fold(1e-8f32, |acc, &v| acc.max(v.abs()));
                            let nsc = amax / 127.0;
                            new_s[r] = nsc;
                            let inv = 1.0 / nsc;
                            for c in 0..cols {
                                new_q[r * cols + c] = (row_f[c] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                            }
                        }
                        write_blob(&mut blob_file, &mut blob_len, &mut meta, format!("{base}.q"), &new_q)?;
                        let sb = unsafe { std::slice::from_raw_parts(new_s.as_ptr() as *const u8, new_s.len() * 4) };
                        write_blob(&mut blob_file, &mut blob_len, &mut meta, format!("{base}.s"), sb)?;
                    }
                    continue;
                }
            }
            // Passthrough untouched tensor (emb, head, biases, etc.)
            let raw = self.cart.tensor_u8(name)?;
            write_blob(&mut blob_file, &mut blob_len, &mut meta, name.clone(), raw)?;
        }

        // Append embedded tokenizer
        let tok_bytes = self.cart.tokenizer_bytes()?;
        let pad = ((64 - (blob_len % 64)) % 64) as usize;
        if pad > 0 {
            blob_file.write_all(&[0u8; 64][..pad]).map_err(|e| format!("write tok pad failed: {e}"))?;
            blob_len += pad as u64;
        }
        let tok_off = blob_len;
        blob_file.write_all(tok_bytes).map_err(|e| format!("write tok failed: {e}"))?;
        let tok_len = tok_bytes.len() as u64;
        blob_file.flush().map_err(|e| format!("flush tmp failed: {e}"))?;
        drop(blob_file);

        // Write header + stream tmp blobs into final .dwc
        let abi = self.cart.header.abi.as_bytes();
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"DWC1");
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&(self.cart.header.quant_mode).to_le_bytes());
        hdr.extend_from_slice(&(self.cart.header.step + self.step_num as u64).to_le_bytes());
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

        let mut out_f = std::io::BufWriter::new(
            std::fs::File::create(out_path).map_err(|e| format!("create out dwc failed: {e}"))?
        );
        out_f.write_all(&hdr).map_err(|e| format!("write hdr failed: {e}"))?;
        let mut src_f = std::fs::File::open(&tmp_blobs_path).map_err(|e| format!("open tmp blobs failed: {e}"))?;
        std::io::copy(&mut src_f, &mut out_f).map_err(|e| format!("copy blobs failed: {e}"))?;
        out_f.flush().map_err(|e| format!("flush out failed: {e}"))?;
        drop(src_f);
        let _ = std::fs::remove_file(&tmp_blobs_path);
        Ok(())
    }
}
