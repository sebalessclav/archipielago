// Full-parameter training kernels for hybrid cartridges (RG-LRU, Gated DeltaNet, sliding-window
// attention, shared SwiGLU + top-2 MoE). Activations are [N, C] row-major with token n = b*T + t.
// Every forward kernel mirrors the CPU engine's math; every backward kernel is its exact gradient.

inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu_f(float x) { return x * sigm(x); }
inline float silu_d(float x) { float s = sigm(x); return s * (1.0f + x * (1.0f - s)); }
inline float softplus_f(float x) { return x > 20.0f ? x : log1p(exp(x)); }

// ==================== GEMM (element offsets select sub-matrices) ====================
// C[M,N] (+)= A[M,K] @ B[N,K]^T   (forward Y = X @ W^T)
__kernel void gemm_nt(__global const float* A, __global const float* B, __global float* C,
                      int M, int N, int K, int add_c, int a_off, int b_off, int c_off) {
    A += a_off; B += b_off; C += c_off;
    __local float la[16][65];
    __local float lb[16][65];
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 64;
    float c[4][4] = {{0}};
    int r_ld = tid >> 2, c_ld = (tid & 3) << 2;
    int gm = m0 + r_ld, gn = n0 + r_ld;
    int mr = ly << 2, nr = lx << 2;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int u = 0; u < 4; u++) {
            int kc = k0 + c_ld + u;
            la[c_ld + u][r_ld] = (gm < M && kc < K) ? A[(long)gm * K + kc] : 0.0f;
            lb[c_ld + u][r_ld] = (gn < N && kc < K) ? B[(long)gn * K + kc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; j++) {
            float a[4] = {la[j][mr], la[j][mr + 1], la[j][mr + 2], la[j][mr + 3]};
            float b[4] = {lb[j][nr], lb[j][nr + 1], lb[j][nr + 2], lb[j][nr + 3]};
            for (int i = 0; i < 4; i++)
                for (int q = 0; q < 4; q++) c[i][q] = fma(a[i], b[q], c[i][q]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        int om = m0 + mr + i;
        if (om >= M) continue;
        for (int q = 0; q < 4; q++) {
            int on = n0 + nr + q;
            if (on < N) { long idx = (long)om * N + on; C[idx] = add_c ? C[idx] + c[i][q] : c[i][q]; }
        }
    }
}

// C[M,N] (+)= A[M,K] @ B[K,N]   (backward dX = dY @ W)
__kernel void gemm_nn(__global const float* A, __global const float* B, __global float* C,
                      int M, int N, int K, int add_c, int a_off, int b_off, int c_off) {
    A += a_off; B += b_off; C += c_off;
    __local float la[16][65];
    __local float lb[16][65];
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 64;
    float c[4][4] = {{0}};
    int ra = tid >> 2, ca = (tid & 3) << 2;
    int rb = tid >> 4, cb = (tid & 15) << 2;
    int gm = m0 + ra;
    int mr = ly << 2, nr = lx << 2;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int bk = k0 + rb;
        for (int u = 0; u < 4; u++) {
            int kc = k0 + ca + u;
            la[ca + u][ra] = (gm < M && kc < K) ? A[(long)gm * K + kc] : 0.0f;
            int bn = n0 + cb + u;
            lb[rb][cb + u] = (bk < K && bn < N) ? B[(long)bk * N + bn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; j++) {
            float a[4] = {la[j][mr], la[j][mr + 1], la[j][mr + 2], la[j][mr + 3]};
            float b[4] = {lb[j][nr], lb[j][nr + 1], lb[j][nr + 2], lb[j][nr + 3]};
            for (int i = 0; i < 4; i++)
                for (int q = 0; q < 4; q++) c[i][q] = fma(a[i], b[q], c[i][q]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        int om = m0 + mr + i;
        if (om >= M) continue;
        for (int q = 0; q < 4; q++) {
            int on = n0 + nr + q;
            if (on < N) { long idx = (long)om * N + on; C[idx] = add_c ? C[idx] + c[i][q] : c[i][q]; }
        }
    }
}

// C[M,N] (+)= A[K,M]^T @ B[K,N]   (weight gradient dW = dY^T @ X), 64x64 tiles, 4x4 per thread
__kernel void gemm_tn(__global const float* A, __global const float* B, __global float* C,
                      int M, int N, int K, int add_c, int a_off, int b_off, int c_off) {
    A += a_off; B += b_off; C += c_off;
    __local float la[16][65];
    __local float lb[16][65];
    int lx = get_local_id(0), ly = get_local_id(1);
    int tid = (ly << 4) | lx;
    int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 64;
    float c[4][4] = {{0}};
    int rk = tid >> 4, cm = (tid & 15) << 2;
    int mr = ly << 2, nr = lx << 2;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int kk = k0 + rk;
        for (int u = 0; u < 4; u++) {
            int am = m0 + cm + u, bn = n0 + cm + u;
            la[rk][cm + u] = (kk < K && am < M) ? A[(long)kk * M + am] : 0.0f;
            lb[rk][cm + u] = (kk < K && bn < N) ? B[(long)kk * N + bn] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; j++) {
            float a[4] = {la[j][mr], la[j][mr + 1], la[j][mr + 2], la[j][mr + 3]};
            float b[4] = {lb[j][nr], lb[j][nr + 1], lb[j][nr + 2], lb[j][nr + 3]};
            for (int i = 0; i < 4; i++)
                for (int q = 0; q < 4; q++) c[i][q] = fma(a[i], b[q], c[i][q]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        int om = m0 + mr + i;
        if (om >= M) continue;
        for (int q = 0; q < 4; q++) {
            int on = n0 + nr + q;
            if (on < N) { long idx = (long)om * N + on; C[idx] = add_c ? C[idx] + c[i][q] : c[i][q]; }
        }
    }
}

// ==================== split-K GEMM for few output tiles and a long K ====================
// Group z handles K slice [z*kc, min(K, (z+1)*kc)) of op(A) @ op(B) and writes its partial product
// to P + z*M*N; splitk_reduce then adds the slices into C. TRANS_A selects A[K,M] (dW = dY^T X)
// over A[M,K] (dX = dY W).
#define SPLITK_BODY(TRANS_A) \
    A += a_off; B += b_off; \
    __local float la[16][65]; \
    __local float lb[16][65]; \
    int lx = get_local_id(0), ly = get_local_id(1); \
    int tid = (ly << 4) | lx; \
    int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 64; \
    int kbeg = get_group_id(2) * kc, kend = min(K, kbeg + kc); \
    float c[4][4] = {{0}}; \
    int rk = tid >> 4, cm = (tid & 15) << 2; \
    int ra = tid >> 2, ca = (tid & 3) << 2; \
    int mr = ly << 2, nr = lx << 2; \
    for (int k0 = kbeg; k0 < kend; k0 += 16) { \
        int kk = k0 + rk; \
        for (int u = 0; u < 4; u++) { \
            int bn = n0 + cm + u; \
            lb[rk][cm + u] = (kk < kend && bn < N) ? B[(long)kk * N + bn] : 0.0f; \
            if (TRANS_A) { int am = m0 + cm + u; la[rk][cm + u] = (kk < kend && am < M) ? A[(long)kk * M + am] : 0.0f; } \
            else { int gm = m0 + ra, kq = k0 + ca + u; la[ca + u][ra] = (gm < M && kq < kend) ? A[(long)gm * K + kq] : 0.0f; } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        for (int j = 0; j < 16; j++) { \
            float a[4] = {la[j][mr], la[j][mr + 1], la[j][mr + 2], la[j][mr + 3]}; \
            float b[4] = {lb[j][nr], lb[j][nr + 1], lb[j][nr + 2], lb[j][nr + 3]}; \
            for (int i = 0; i < 4; i++) for (int q = 0; q < 4; q++) c[i][q] = fma(a[i], b[q], c[i][q]); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    P += (long)get_group_id(2) * M * N; \
    for (int i = 0; i < 4; i++) { \
        int om = m0 + mr + i; \
        if (om >= M) continue; \
        for (int q = 0; q < 4; q++) { int on = n0 + nr + q; if (on < N) P[(long)om * N + on] = c[i][q]; } \
    }

__kernel void gemm_tn_splitk(__global const float* A, __global const float* B, __global float* P,
                             int M, int N, int K, int kc, int a_off, int b_off) {
    SPLITK_BODY(1)
}
__kernel void gemm_nn_splitk(__global const float* A, __global const float* B, __global float* P,
                             int M, int N, int K, int kc, int a_off, int b_off) {
    SPLITK_BODY(0)
}

// C[i] (+)= sum over the S slices of P
__kernel void splitk_reduce(__global const float* P, __global float* C, int MN, int S, int add_c, int c_off) {
    int i = get_global_id(0);
    if (i >= MN) return;
    float s = add_c ? C[c_off + i] : 0.0f;
    for (int z = 0; z < S; z++) s += P[(long)z * MN + i];
    C[c_off + i] = s;
}

// ==================== large-tile GEMM: 128x128 tiles, 256 lanes, 8x8 per lane ====================
// Same contracts as gemm_nt / gemm_nn / gemm_tn, plus vec_a / vec_b: set by the host when that
// operand's offset and leading dimension are multiples of 4, so in-range loads can be float4.
// Split-K: group z multiplies the K slice [z*kc, z*kc + kc); with several slices each writes its
// partial product to P + z*M*N (splitk_reduce adds them into C), with one slice it writes C.
// K advances 16 at a time through two local buffers: the next slice is fetched into registers
// while the current one is multiplied, leaving one barrier per slice. Each lane owns rows
// {4ty..4ty+3, 64+4ty..} and columns {4tx..4tx+3, 64+4tx..} (conflict-free local reads).
//   As[k][m] = op(A)[m0+m][k0+k],  Bs[k][n] = op(B)[k0+k][n0+n]
// Fetch from a [rows, LD] operand (K contiguous): lane -> row tid&127, k slice (tid>>7)*8 .. +8.
#define FETCH_ROWS_K(SRC, LD, R0, RMAX, VEC, REG) { \
    int rr = R0 + (tid & 127), kq = k0 + ((tid >> 7) << 3); \
    __global const float* p = SRC + (long)rr * LD + kq; \
    if (VEC && rr < RMAX && kq + 8 <= KL) { \
        float4 x = *(__global const float4*)p, y = *(__global const float4*)(p + 4); \
        REG[0] = x.x; REG[1] = x.y; REG[2] = x.z; REG[3] = x.w; REG[4] = y.x; REG[5] = y.y; REG[6] = y.z; REG[7] = y.w; \
    } else { \
        for (int u = 0; u < 8; u++) REG[u] = (rr < RMAX && kq + u < KL) ? p[u] : 0.0f; \
    } }
#define STORE_ROWS_K(DST, REG) { \
    int rr = tid & 127, kc = (tid >> 7) << 3; \
    for (int u = 0; u < 8; u++) DST[kc + u][rr] = REG[u]; }
// Fetch from a [K, LD] operand (columns contiguous): lane -> k rows (tid>>5) and (tid>>5)+8, columns (tid&31)*4 .. +4.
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
#define STORE_K_COLS(DST, REG) { \
    int cc = (tid & 31) << 2; \
    for (int h2 = 0; h2 < 2; h2++) \
        vstore4((float4)(REG[4 * h2], REG[4 * h2 + 1], REG[4 * h2 + 2], REG[4 * h2 + 3]), 0, &DST[(tid >> 5) + (h2 << 3)][cc]); }

#define BIG_GEMM_BODY(FETCH_A, STORE_A, FETCH_B, STORE_B, A_KSTRIDE, B_KSTRIDE) \
    int kz = get_group_id(2), kbeg = kz * kc, KL = min(kc, K - kbeg); \
    A += a_off + (long)kbeg * (A_KSTRIDE); B += b_off + (long)kbeg * (B_KSTRIDE); \
    __global float* O = get_num_groups(2) > 1 ? P + (long)kz * M * N : C + c_off; \
    if (get_num_groups(2) > 1) add_c = 0; \
    __local float As[2][16][132]; \
    __local float Bs[2][16][132]; \
    int tx = get_local_id(0), ty = get_local_id(1); \
    int tid = (ty << 4) | tx; \
    int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128; \
    float acc[8][8]; \
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) acc[i][j] = 0.0f; \
    float ra[8], rb[8]; \
    int k0 = 0; \
    FETCH_A; FETCH_B; \
    STORE_A(As[0], ra); STORE_B(Bs[0], rb); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int cur = 0; \
    for (k0 = 16; ; k0 += 16) { \
        int more = k0 < KL; \
        if (more) { FETCH_A; FETCH_B; } \
        for (int k = 0; k < 16; k++) { \
            float4 a0 = vload4(0, &As[cur][k][ty << 2]), a1 = vload4(0, &As[cur][k][64 + (ty << 2)]); \
            float4 b0 = vload4(0, &Bs[cur][k][tx << 2]), b1 = vload4(0, &Bs[cur][k][64 + (tx << 2)]); \
            float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}; \
            float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w}; \
            for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) acc[i][j] = fma(a[i], b[j], acc[i][j]); \
        } \
        if (!more) break; \
        cur ^= 1; \
        STORE_A(As[cur], ra); STORE_B(Bs[cur], rb); \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    for (int i = 0; i < 8; i++) { \
        int om = m0 + (i < 4 ? (ty << 2) + i : 64 + (ty << 2) + i - 4); \
        if (om >= M) continue; \
        for (int j = 0; j < 8; j++) { \
            int on = n0 + (j < 4 ? (tx << 2) + j : 64 + (tx << 2) + j - 4); \
            if (on < N) { long idx = (long)om * N + on; O[idx] = add_c ? O[idx] + acc[i][j] : acc[i][j]; } \
        } \
    }

__kernel void gemm_nt_big(__global const float* A, __global const float* B, __global float* C,
                          int M, int N, int K, int add_c, int a_off, int b_off, int c_off, int vec_a, int vec_b, int kc, __global float* P) {
    BIG_GEMM_BODY(FETCH_ROWS_K(A, K, m0, M, vec_a, ra), STORE_ROWS_K, FETCH_ROWS_K(B, K, n0, N, vec_b, rb), STORE_ROWS_K, 1, 1)
}
__kernel void gemm_nn_big(__global const float* A, __global const float* B, __global float* C,
                          int M, int N, int K, int add_c, int a_off, int b_off, int c_off, int vec_a, int vec_b, int kc, __global float* P) {
    BIG_GEMM_BODY(FETCH_ROWS_K(A, K, m0, M, vec_a, ra), STORE_ROWS_K, FETCH_K_COLS(B, N, n0, N, vec_b, rb), STORE_K_COLS, 1, N)
}
__kernel void gemm_tn_big(__global const float* A, __global const float* B, __global float* C,
                          int M, int N, int K, int add_c, int a_off, int b_off, int c_off, int vec_a, int vec_b, int kc, __global float* P) {
    BIG_GEMM_BODY(FETCH_K_COLS(A, M, m0, M, vec_a, ra), STORE_K_COLS, FETCH_K_COLS(B, N, n0, N, vec_b, rb), STORE_K_COLS, M, N)
}

// ==================== tensor-core GEMM (NVIDIA, BF16 operands, FP32 accumulation) ====================
// Same contracts, launch shape (16x16 lanes per 128x128 tile) and split-K as the *_big kernels. The
// operands are fetched as FP32 by the same macros, rounded to BF16 (nearest even) when staged in
// local memory, and multiplied by mma.sync m16n8k16; sums stay FP32. Local tiles are [row][k] with
// rows of 16 BF16 (8 words) padded to 12 words so fragment loads hit 32 different banks. 8 warps,
// each 64 rows x 32 columns of the tile (4x4 fragments). Compiled only for NVIDIA; elsewhere the
// kernels are empty and the host never launches them.
#define TC_LD 12
inline uint bf16_bits(float x) {
    uint u = as_uint(x);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
inline uint bf16_pack(float lo, float hi) { return bf16_bits(lo) | (bf16_bits(hi) << 16); }
// Register REG holds row (tid&127), k (tid>>7)*8 .. +8: one 4-word store.
#define TC_STORE_ROWS_K(DST, REG) { \
    int rr = tid & 127, kw = (tid >> 7) << 2; \
    vstore4((uint4)(bf16_pack(REG[0], REG[1]), bf16_pack(REG[2], REG[3]), bf16_pack(REG[4], REG[5]), bf16_pack(REG[6], REG[7])), 0, DST + rr * TC_LD + kw); }
// Register REG holds k rows (tid>>5) and +8, columns (tid&31)*4 .. +4: eight 16-bit stores.
#define TC_STORE_K_COLS(DST, REG) { \
    __local ushort* h = (__local ushort*)(DST); \
    int cc = (tid & 31) << 2, kr = tid >> 5; \
    for (int h2 = 0; h2 < 2; h2++) for (int u = 0; u < 4; u++) \
        h[(cc + u) * (2 * TC_LD) + kr + (h2 << 3)] = (ushort)bf16_bits(REG[4 * h2 + u]); }

#ifdef ARCHIPIELAGO_NV
#define MMA_BF16(C, A0, A1, A2, A3, B0, B1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1))
#define TC_GEMM_BODY(FETCH_A, STORE_A, FETCH_B, STORE_B, A_KSTRIDE, B_KSTRIDE) \
    int kz = get_group_id(2), kbeg = kz * kc, KL = min(kc, K - kbeg); \
    A += a_off + (long)kbeg * (A_KSTRIDE); B += b_off + (long)kbeg * (B_KSTRIDE); \
    __global float* O = get_num_groups(2) > 1 ? P + (long)kz * M * N : C + c_off; \
    if (get_num_groups(2) > 1) add_c = 0; \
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
            if (on < N) { long idx = (long)om * N + on; O[idx] = add_c ? O[idx] + acc[mi][ni][e] : acc[mi][ni][e]; } \
        } \
    }
#else
#define TC_GEMM_BODY(FETCH_A, STORE_A, FETCH_B, STORE_B, A_KSTRIDE, B_KSTRIDE)
#endif

__kernel void gemm_nt_tc(__global const float* A, __global const float* B, __global float* C,
                         int M, int N, int K, int add_c, int a_off, int b_off, int c_off, int vec_a, int vec_b, int kc, __global float* P) {
    TC_GEMM_BODY(FETCH_ROWS_K(A, K, m0, M, vec_a, ra), TC_STORE_ROWS_K, FETCH_ROWS_K(B, K, n0, N, vec_b, rb), TC_STORE_ROWS_K, 1, 1)
}
__kernel void gemm_nn_tc(__global const float* A, __global const float* B, __global float* C,
                         int M, int N, int K, int add_c, int a_off, int b_off, int c_off, int vec_a, int vec_b, int kc, __global float* P) {
    TC_GEMM_BODY(FETCH_ROWS_K(A, K, m0, M, vec_a, ra), TC_STORE_ROWS_K, FETCH_K_COLS(B, N, n0, N, vec_b, rb), TC_STORE_K_COLS, 1, N)
}
__kernel void gemm_tn_tc(__global const float* A, __global const float* B, __global float* C,
                         int M, int N, int K, int add_c, int a_off, int b_off, int c_off, int vec_a, int vec_b, int kc, __global float* P) {
    TC_GEMM_BODY(FETCH_K_COLS(A, M, m0, M, vec_a, ra), TC_STORE_K_COLS, FETCH_K_COLS(B, N, n0, N, vec_b, rb), TC_STORE_K_COLS, M, N)
}

// ==================== elementwise / small helpers ====================
__kernel void zero_buf(__global float* x, int len) {
    int i = get_global_id(0);
    if (i < len) x[i] = 0.0f;
}

// dst = a + b
__kernel void add2(__global float* dst, __global const float* a, __global const float* b, int len) {
    int i = get_global_id(0);
    if (i < len) dst[i] = a[i] + b[i];
}

__kernel void add_inplace(__global float* dst, __global const float* src, int len) {
    int i = get_global_id(0);
    if (i < len) dst[i] += src[i];
}

// Y[n, j] += b[j]
__kernel void bias_add(__global float* Y, __global const float* b, int N, int M) {
    int i = get_global_id(0);
    if (i < N * M) Y[i] += b[i % M];
}

// pre[n, j] += b[j]; out = silu(pre)
__kernel void bias_silu(__global float* pre, __global const float* b, __global float* out, int N, int M) {
    int i = get_global_id(0);
    if (i >= N * M) return;
    float v = pre[i] + b[i % M];
    pre[i] = v;
    out[i] = silu_f(v);
}

// dpre = dout * silu'(pre)
__kernel void silu_bwd(__global const float* dout, __global const float* pre, __global float* dpre, int len) {
    int i = get_global_id(0);
    if (i < len) dpre[i] = dout[i] * silu_d(pre[i]);
}

// db[j] += sum_n dY[n, j]   (one 64-lane group per column)
__kernel void col_sum(__global const float* dY, __global float* db, int N, int M) {
    __local float red[64];
    int j = get_group_id(0), lid = get_local_id(0);
    float s = 0.0f;
    for (int n = lid; n < N; n += 64) s += dY[(long)n * M + j];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) db[j] += red[0];
}

__kernel void emb_fwd(__global const float* E, __global const int* toks, __global float* X, int N, int D) {
    int i = get_global_id(0);
    if (i >= N * D) return;
    int n = i / D;
    X[i] = E[(long)toks[n] * D + (i - n * D)];
}

// dE[tok] += dX[n]; group d owns column d, lane tok%64 owns the row, so no two lanes collide.
__kernel void emb_bwd(__global const float* dX, __global const int* toks, __global float* dE, int N, int D) {
    int d = get_group_id(0), lid = get_local_id(0);
    for (int n = 0; n < N; n++) {
        int tok = toks[n];
        if ((tok & 63) == lid) dE[(long)tok * D + d] += dX[(long)n * D + d];
    }
}

// ==================== RMSNorm over rows of D (128 lanes per row) ====================
__kernel void rmsnorm_fwd(__global const float* X, __global const float* W, __global float* Z, __global float* rstd, int N, int D) {
    __local float red[128];
    int n = get_group_id(0), lid = get_local_id(0);
    __global const float* x = X + (long)n * D;
    float s = 0.0f;
    for (int i = lid; i < D; i += 128) s = fma(x[i], x[i], s);
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 64; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / sqrt(red[0] / (float)D + 1e-6f);
    if (lid == 0) rstd[n] = inv;
    for (int i = lid; i < D; i += 128) Z[(long)n * D + i] = x[i] * inv * W[i];
}

__kernel void rmsnorm_bwd_dx(__global const float* dZ, __global const float* X, __global const float* W,
                             __global const float* rstd, __global float* dX, int N, int D, int add_dx) {
    __local float red[128];
    int n = get_group_id(0), lid = get_local_id(0);
    __global const float* dz = dZ + (long)n * D;
    __global const float* x = X + (long)n * D;
    float inv = rstd[n];
    float s = 0.0f;
    for (int i = lid; i < D; i += 128) s = fma(dz[i] * W[i], x[i], s);
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 64; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float coeff = red[0] * inv * inv / (float)D;
    for (int i = lid; i < D; i += 128) {
        float g = inv * (dz[i] * W[i] - x[i] * coeff);
        long idx = (long)n * D + i;
        dX[idx] = add_dx ? dX[idx] + g : g;
    }
}

__kernel void rmsnorm_bwd_dw(__global const float* dZ, __global const float* X, __global const float* rstd, __global float* dW, int N, int D) {
    __local float red[64];
    int d = get_group_id(0), lid = get_local_id(0);
    float s = 0.0f;
    for (int n = lid; n < N; n += 64) s = fma(dZ[(long)n * D + d], X[(long)n * D + d] * rstd[n], s);
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) dW[d] += red[0];
}

// ==================== per-head RMSNorm (shared hd-wide weight), 64 lanes per (n, h) ====================
// in[n*ld + off + h*hd + j] -> out[n*H*hd + h*hd + j]
__kernel void headnorm_fwd(__global const float* in, int ld, int off, __global const float* W,
                           __global float* out, __global float* rstd, int H, int hd) {
    __local float red[64];
    int row = get_group_id(0), lid = get_local_id(0);
    int n = row / H, h = row - n * H;
    float x = lid < hd ? in[(long)n * ld + off + h * hd + lid] : 0.0f;
    red[lid] = x * x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / sqrt(red[0] / (float)hd + 1e-6f);
    if (lid == 0) rstd[row] = inv;
    if (lid < hd) out[(long)row * hd + lid] = x * inv * W[lid];
}

// din[n*ld + off + h*hd + j] = d(input) (overwrites)
__kernel void headnorm_bwd(__global const float* dout, __global const float* in, int ld, int off,
                           __global const float* W, __global const float* rstd, __global float* din, int H, int hd) {
    __local float red[64];
    int row = get_group_id(0), lid = get_local_id(0);
    int n = row / H, h = row - n * H;
    long ii = (long)n * ld + off + h * hd + lid;
    float x = lid < hd ? in[ii] : 0.0f;
    float dz = lid < hd ? dout[(long)row * hd + lid] * W[lid] : 0.0f;
    red[lid] = dz * x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rstd[row];
    if (lid < hd) din[ii] = inv * (dz - x * red[0] * inv * inv / (float)hd);
}

// dW[j] += sum over rows of dout[row, j] * in[row, j] * rstd[row]   (one group per j)
__kernel void headnorm_dw(__global const float* dout, __global const float* in, int ld, int off,
                          __global const float* rstd, __global float* dW, int rows, int H, int hd) {
    __local float red[64];
    int j = get_group_id(0), lid = get_local_id(0);
    float s = 0.0f;
    for (int row = lid; row < rows; row += 64) {
        int n = row / H, h = row - n * H;
        s = fma(dout[(long)row * hd + j], in[(long)n * ld + off + h * hd + j] * rstd[row], s);
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) dW[j] += red[0];
}

// ==================== SwiGLU: U = [gate | up] per row ====================
__kernel void swiglu_fwd(__global const float* U, __global float* M, int N, int H) {
    int i = get_global_id(0);
    if (i >= N * H) return;
    int n = i / H, j = i - n * H;
    long base = (long)n * (H << 1);
    M[i] = silu_f(U[base + j]) * U[base + H + j];
}

__kernel void swiglu_bwd(__global const float* dM, __global const float* U, __global float* dU, int N, int H) {
    int i = get_global_id(0);
    if (i >= N * H) return;
    int n = i / H, j = i - n * H;
    long base = (long)n * (H << 1);
    float g = U[base + j], u = U[base + H + j], dm = dM[i];
    dU[base + j] = dm * u * silu_d(g);
    dU[base + H + j] = dm * silu_f(g);
}

// ==================== width-4 causal depthwise conv + SiLU ====================
// x_t = in[(b*T+t)*ld + off + c] (zero before the sequence start); taps w[4c..4c+3] oldest first.
__kernel void conv4_fwd(__global const float* in, int ld, int off, __global const float* w, __global const float* bias,
                        __global float* pre, __global float* out, int T, int C, int NC) {
    int i = get_global_id(0);
    if (i >= NC) return;
    int n = i / C, c = i - n * C;
    int t = n % T;
    float v = bias[c];
    for (int k = 0; k < 4; k++) {
        int tt = t - 3 + k;
        if (tt >= 0) v = fma(in[(long)(n - 3 + k) * ld + off + c], w[4 * c + k], v);
    }
    pre[i] = v;
    out[i] = silu_f(v);
}

// One thread per channel: weight/bias grads and d(input) (written to din[n*ld_d + off_d + c]).
__kernel void conv4_bwd(__global const float* dout, __global const float* pre, __global const float* in, int ld, int off,
                        __global const float* w, __global float* dw, __global float* db,
                        __global float* din, int ld_d, int off_d, int B, int T, int C) {
    int c = get_global_id(0);
    if (c >= C) return;
    float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, gb = 0.0f;
    for (int b = 0; b < B; b++) {
        // dp(t) = dout*silu'(pre), carried in a 4-slot window going backwards in time
        float p1 = 0.0f, p2 = 0.0f, p3 = 0.0f; // dp(t+1), dp(t+2), dp(t+3)
        for (int t = T - 1; t >= 0; t--) {
            long n = (long)b * T + t;
            float p0 = dout[n * C + c] * silu_d(pre[n * C + c]);
            gb += p0;
            float x0 = in[n * ld + off + c];
            g3 = fma(p0, x0, g3);
            if (t >= 1) g2 = fma(p0, in[(n - 1) * ld + off + c], g2);
            if (t >= 2) g1 = fma(p0, in[(n - 2) * ld + off + c], g1);
            if (t >= 3) g0 = fma(p0, in[(n - 3) * ld + off + c], g0);
            din[n * ld_d + off_d + c] = p0 * w3 + p1 * w2 + p2 * w1 + p3 * w0;
            p3 = p2; p2 = p1; p1 = p0;
        }
    }
    dw[4 * c] += g0; dw[4 * c + 1] += g1; dw[4 * c + 2] += g2; dw[4 * c + 3] += g3;
    db[c] += gb;
}

// ==================== RG-LRU ====================
// h_t = a h_{t-1} + sqrt(1 - a^2) vc_t,  a = clamp(exp(-softplus(dt2) softplus(log_rate))),  y = h silu(gate)
__kernel void rglru_fwd(__global const float* dt2, __global const float* log_rate, __global const float* vc,
                        __global const float* vg, __global float* hs, __global float* y, int B, int T, int M) {
    int i = get_global_id(0);
    if (i >= B * M) return;
    int b = i / M, c = i - b * M;
    float rate = softplus_f(log_rate[c]);
    float h = 0.0f;
    for (int t = 0; t < T; t++) {
        long n = (long)b * T + t;
        float a = clamp(exp(-softplus_f(dt2[n * M + c]) * rate), 1e-4f, 0.99995f);
        float om = fmax(1.0f - a * a, 1e-6f);
        h = a * h + sqrt(om) * vc[n * M + c];
        hs[n * M + c] = h;
        y[n * M + c] = h * silu_f(vg[n * 2 * M + M + c]);
    }
}

// One thread per channel (sums its log_rate gradient over the whole batch). Writes ddt2, dvc and
// the gate half of dvg; accumulates dlog_rate.
__kernel void rglru_bwd(__global const float* dy, __global const float* dt2, __global const float* log_rate,
                        __global const float* vc, __global const float* vg, __global const float* hs,
                        __global float* ddt2, __global float* dvc, __global float* dvg, __global float* dlog_rate,
                        int B, int T, int M) {
    int c = get_global_id(0);
    if (c >= M) return;
    float lr = log_rate[c];
    float rate = softplus_f(lr);
    float drate = 0.0f;
    for (int b = 0; b < B; b++) {
        float dh = 0.0f;
        for (int t = T - 1; t >= 0; t--) {
            long n = (long)b * T + t;
            long j = n * M + c;
            float g = vg[n * 2 * M + M + c];
            float h = hs[j];
            float dyv = dy[j];
            dh = fma(dyv, silu_f(g), dh);
            dvg[n * 2 * M + M + c] = dyv * h * silu_d(g);
            float hp = t > 0 ? hs[j - M] : 0.0f;
            float x2 = dt2[j];
            float dt = softplus_f(x2);
            float e = exp(-dt * rate);
            float a = clamp(e, 1e-4f, 0.99995f);
            float om = 1.0f - a * a;
            float s = sqrt(fmax(om, 1e-6f));
            dvc[j] = dh * s;
            float da = dh * hp;
            if (om > 1e-6f) da -= dh * vc[j] * a / s;
            float g_arg = 0.0f;
            if (e > 1e-4f && e < 0.99995f) {
                float dz = da * a; // d/d(-dt*rate)
                drate -= dz * dt;
                g_arg = -dz * rate * (x2 > 20.0f ? 1.0f : sigm(x2));
            }
            ddt2[j] = g_arg;
            dh *= a;
        }
    }
    dlog_rate[c] += drate * sigm(lr);
}

// ==================== Gated DeltaNet ====================
// q = l2norm(silu(q_raw)), k = l2norm(kc), alpha = sigmoid(apre), beta = sigmoid(bpre). 64 lanes per (n, h).
__kernel void dn_prep_fwd(__global const float* qkv, __global const float* kc, __global const float* apre, __global const float* bpre,
                          __global float* qn, __global float* kn, __global float* at, __global float* bt,
                          __global float* invq, __global float* invk, int H, int hd, int I) {
    __local float rq[64];
    __local float rk[64];
    int row = get_group_id(0), lid = get_local_id(0);
    int n = row / H, h = row - n * H;
    float s = lid < hd ? silu_f(qkv[(long)n * 3 * I + h * hd + lid]) : 0.0f;
    float k = lid < hd ? kc[(long)n * I + h * hd + lid] : 0.0f;
    rq[lid] = s * s;
    rk[lid] = k * k;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) { rq[lid] += rq[lid + o]; rk[lid] += rk[lid + o]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float iq = 1.0f / fmax(sqrt(rq[0]), 1e-6f);
    float ik = 1.0f / fmax(sqrt(rk[0]), 1e-6f);
    if (lid < hd) {
        qn[(long)n * I + h * hd + lid] = s * iq;
        kn[(long)n * I + h * hd + lid] = k * ik;
    }
    if (lid == 0) {
        invq[row] = iq;
        invk[row] = ik;
        at[row] = sigm(apre[row]);
        bt[row] = sigm(bpre[row]);
    }
}

// Writes the q third of dqkv, dkc (gradient of the conv output) and the alpha/beta pre-activation grads.
__kernel void dn_prep_bwd(__global const float* qkv, __global const float* qn, __global const float* kn,
                          __global const float* invq, __global const float* invk,
                          __global const float* dqn, __global const float* dkn,
                          __global const float* at, __global const float* bt, __global const float* dat, __global const float* dbt,
                          __global float* dqkv, __global float* dkc, __global float* dapre, __global float* dbpre,
                          int H, int hd, int I) {
    __local float rq[64];
    __local float rk[64];
    int row = get_group_id(0), lid = get_local_id(0);
    int n = row / H, h = row - n * H;
    long o = (long)n * I + h * hd + lid;
    float q = lid < hd ? qn[o] : 0.0f, dq = lid < hd ? dqn[o] : 0.0f;
    float k = lid < hd ? kn[o] : 0.0f, dk = lid < hd ? dkn[o] : 0.0f;
    rq[lid] = q * dq;
    rk[lid] = k * dk;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) { rq[lid] += rq[lid + s]; rk[lid] += rk[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < hd) {
        long qi = (long)n * 3 * I + h * hd + lid;
        float ds = (dq - q * rq[0]) * invq[row];
        dqkv[qi] = ds * silu_d(qkv[qi]);
        dkc[o] = (dk - k * rk[0]) * invk[row];
    }
    if (lid == 0) {
        float a = at[row], b = bt[row];
        dapre[row] = dat[row] * a * (1.0f - a);
        dbpre[row] = dbt[row] * b * (1.0f - b);
    }
}

// Delta rule, one group of DN_HD lanes per (b, h), lane r owns state row r:
//   S' = a S;  e = beta (v - S' k);  S = S' + e k^T;  y = S q.
// Rows are independent given (q, k, a, beta), so the state lives in registers (DN_HD is a build
// constant). ckpt[(b*H + h)*nseg + seg] holds the state before token seg*C, stored transposed
// ([c][r]) so that the lanes' accesses coalesce.
#ifndef DN_HD
#define DN_HD 64
#endif
__kernel void dn_scan_fwd(__global const float* qn, __global const float* kn, __global const float* qkv,
                          __global const float* at, __global const float* bt, __global float* y, __global float* ckpt,
                          int T, int H, int I, int C) {
    __local float lq[DN_HD];
    __local float lk[DN_HD];
    int bh = get_group_id(0), r = get_local_id(0);
    int b = bh / H, h = bh - b * H;
    int nseg = (T + C - 1) / C;
    float S[DN_HD];
#pragma unroll
    for (int c = 0; c < DN_HD; c++) S[c] = 0.0f;
    for (int t = 0; t < T; t++) {
        long n = (long)b * T + t;
        if (t % C == 0) {
            __global float* ck = ckpt + ((long)bh * nseg + t / C) * DN_HD * DN_HD + r;
#pragma unroll
            for (int c = 0; c < DN_HD; c++) ck[c * DN_HD] = S[c];
        }
        lq[r] = qn[n * I + h * DN_HD + r];
        lk[r] = kn[n * I + h * DN_HD + r];
        barrier(CLK_LOCAL_MEM_FENCE);
        float a = at[n * H + h], be = bt[n * H + h];
        float u = 0.0f;
#pragma unroll
        for (int c = 0; c < DN_HD; c++) { S[c] *= a; u = fma(S[c], lk[c], u); }
        float e = be * (qkv[n * 3 * I + 2 * I + h * DN_HD + r] - u);
        float yo = 0.0f;
#pragma unroll
        for (int c = 0; c < DN_HD; c++) { S[c] = fma(e, lk[c], S[c]); yo = fma(S[c], lq[c], yo); }
        y[n * I + h * DN_HD + r] = yo;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Backward of dn_scan_fwd. Per segment, the states before each token are recomputed from the
// checkpoint into `scratch` ([(b*H+h)][C][c][r], transposed), then the segment is walked backwards
// with lane r carrying row r of dS in registers:
//   dS += dy_r q;  de_r = dS.k;  dv_r = beta de_r;  dbeta += de_r (v_r - u_r);  du_r = -beta de_r
//   g = dS + du_r k;  da += g.S_prev;  dk += e_r dS + du_r a S_prev;  dq += dy_r S_t;  dS = a g
// The sums over rows (dq, dk, da, dbeta) go through the local tile `red` ([r][c], 2 extra columns).
__kernel void dn_scan_bwd(__global const float* qn, __global const float* kn, __global const float* qkv,
                          __global const float* at, __global const float* bt, __global const float* dy,
                          __global const float* ckpt, __global float* scratch,
                          __global float* dqn, __global float* dkn, __global float* dqkv,
                          __global float* dat, __global float* dbt,
                          int T, int H, int I, int C) {
    __local float lq[DN_HD];
    __local float lk[DN_HD];
    __local float red[DN_HD][DN_HD + 3];
    int bh = get_group_id(0), r = get_local_id(0);
    int b = bh / H, h = bh - b * H;
    int nseg = (T + C - 1) / C;
    __global float* scr = scratch + (long)bh * C * DN_HD * DN_HD + r;
    float dS[DN_HD];
#pragma unroll
    for (int c = 0; c < DN_HD; c++) dS[c] = 0.0f;
    for (int seg = nseg - 1; seg >= 0; seg--) {
        int t0 = seg * C, t1 = min(T, t0 + C);
        {
            // Recompute: k is read straight from global (the same address in every lane: a broadcast).
            __global const float* ck = ckpt + ((long)bh * nseg + seg) * DN_HD * DN_HD + r;
            float S[DN_HD];
#pragma unroll
            for (int c = 0; c < DN_HD; c++) S[c] = ck[c * DN_HD];
            for (int t = t0; t < t1; t++) {
                long n = (long)b * T + t;
                __global const float* k = kn + n * I + h * DN_HD;
                __global float* dst = scr + (long)(t - t0) * DN_HD * DN_HD;
                float a = at[n * H + h], be = bt[n * H + h];
                float u = 0.0f;
#pragma unroll
                for (int c = 0; c < DN_HD; c++) { dst[c * DN_HD] = S[c]; S[c] *= a; u = fma(S[c], k[c], u); }
                float e = be * (qkv[n * 3 * I + 2 * I + h * DN_HD + r] - u);
#pragma unroll
                for (int c = 0; c < DN_HD; c++) S[c] = fma(e, k[c], S[c]);
            }
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        for (int t = t1 - 1; t >= t0; t--) {
            long n = (long)b * T + t;
            lq[r] = qn[n * I + h * DN_HD + r];
            lk[r] = kn[n * I + h * DN_HD + r];
            barrier(CLK_LOCAL_MEM_FENCE);
            float a = at[n * H + h], be = bt[n * H + h];
            __global const float* Sp = scr + (long)(t - t0) * DN_HD * DN_HD; // row r of S_{t-1}, stride DN_HD
            float v = qkv[n * 3 * I + 2 * I + h * DN_HD + r];
            float dyr = dy[n * I + h * DN_HD + r];
            float u = 0.0f;
#pragma unroll
            for (int c = 0; c < DN_HD; c++) u = fma(Sp[c * DN_HD], lk[c], u);
            u *= a;
            float e = be * (v - u);
#pragma unroll
            for (int c = 0; c < DN_HD; c++) {
                dS[c] = fma(dyr, lq[c], dS[c]);
                red[r][c] = dyr * fma(a, Sp[c * DN_HD], e * lk[c]); // dy_r * S_t[r][c]
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            {
                float s = 0.0f;
#pragma unroll
                for (int q = 0; q < DN_HD; q++) s += red[q][r];
                dqn[n * I + h * DN_HD + r] = s;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float de = 0.0f;
#pragma unroll
            for (int c = 0; c < DN_HD; c++) de = fma(dS[c], lk[c], de);
            float du = -be * de;
            dqkv[n * 3 * I + 2 * I + h * DN_HD + r] = be * de;
            float da = 0.0f;
#pragma unroll
            for (int c = 0; c < DN_HD; c++) {
                float sp = Sp[c * DN_HD];
                red[r][c] = fma(e, dS[c], du * a * sp);
                float g = fma(du, lk[c], dS[c]);
                da = fma(g, sp, da);
                dS[c] = a * g;
            }
            red[r][DN_HD] = da;
            red[r][DN_HD + 1] = de * (v - u);
            barrier(CLK_LOCAL_MEM_FENCE);
            {
                float s = 0.0f;
#pragma unroll
                for (int q = 0; q < DN_HD; q++) s += red[q][r];
                dkn[n * I + h * DN_HD + r] = s;
            }
            if (r < 2) {
                float s = 0.0f;
                for (int q = 0; q < DN_HD; q++) s += red[q][DN_HD + r];
                if (r == 0) dat[n * H + h] = s; else dbt[n * H + h] = s;
            }
            // The next token's first barrier orders these reads before `red` is rewritten.
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// o = rmsnorm(y_head) * w * silu(gate), 64 lanes per (n, h)
__kernel void gnorm_fwd(__global const float* y, __global const float* W, __global const float* gate,
                        __global float* o, __global float* rstd, int H, int hd) {
    __local float red[64];
    int row = get_group_id(0), lid = get_local_id(0);
    long i = (long)row * hd + lid;
    float x = lid < hd ? y[i] : 0.0f;
    red[lid] = x * x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / sqrt(red[0] / (float)hd + 1e-6f);
    if (lid == 0) rstd[row] = inv;
    if (lid < hd) o[i] = x * inv * W[lid] * silu_f(gate[i]);
}

// Writes dy (readout grad) and dgate.
__kernel void gnorm_bwd(__global const float* dout, __global const float* y, __global const float* W, __global const float* gate,
                        __global const float* rstd, __global float* dy, __global float* dgate, int H, int hd) {
    __local float red[64];
    int row = get_group_id(0), lid = get_local_id(0);
    long i = (long)row * hd + lid;
    float inv = rstd[row];
    float x = 0.0f, dz = 0.0f;
    if (lid < hd) {
        x = y[i];
        float g = gate[i];
        dgate[i] = dout[i] * x * inv * W[lid] * silu_d(g);
        dz = dout[i] * silu_f(g) * W[lid];
    }
    red[lid] = dz * x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < hd) dy[i] = inv * (dz - x * red[0] * inv * inv / (float)hd);
}

__kernel void gnorm_dw(__global const float* dout, __global const float* y, __global const float* gate,
                       __global const float* rstd, __global float* dW, int rows, int hd) {
    __local float red[64];
    int j = get_group_id(0), lid = get_local_id(0);
    float s = 0.0f;
    for (int row = lid; row < rows; row += 64) {
        long i = (long)row * hd + j;
        s = fma(dout[i] * silu_f(gate[i]), y[i] * rstd[row], s);
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) dW[j] += red[0];
}

// ==================== sliding-window attention (no positional encoding) ====================
// q/k: [N, H*hd] (normalized); v: qkv[n*3D + 2D + h*hd + j]; query t sees keys s in (t-W, t] of its
// own sequence. Blocked: a group of 256 lanes takes 16 rows (queries, or keys for dK/dV) of one
// (sequence, head) and streams the other side through local memory 32 rows at a time; lane l of
// row r owns head dimensions l, l+16, ... (LA_HD = head_dim, a multiple of 16, is a build constant).
#ifndef LA_HD
#define LA_HD 64
#endif
#define LA_J (LA_HD / 16)

// Online softmax over the key chunks; writes o and lse = max + log(sum).
// When is_rel != 0, applies relative RoPE rotation by dist = t - s between q_t and k_s.
__kernel void la_fwd(__global const float* qh, __global const float* kh, __global const float* qkv,
                     __global const float* cos_tab, __global const float* sin_tab, int is_rel,
                     __global float* o, __global float* lse, int T, int H, int W) {
    __local float lq[16][LA_HD + 1];
    __local float lk[32][LA_HD + 1];
    __local float lv[32][LA_HD + 1];
    __local float sc[16][33];
    int nqb = (T + 15) / 16;
    int g = get_group_id(0), qb = g % nqb, bh = g / nqb, b = bh / H, h = bh - b * H;
    int tid = get_local_id(0), qi = tid >> 4, l = tid & 15;
    int D = H * LA_HD, q0 = qb * 16, t = q0 + qi;
    int half_d = LA_HD >> 1;
    long base = (long)b * T;
    float scale = 1.0f / sqrt((float)LA_HD);
    for (int i = tid; i < 16 * LA_HD; i += 256) {
        int r = i / LA_HD, j = i - r * LA_HD;
        lq[r][j] = q0 + r < T ? qh[(base + q0 + r) * D + h * LA_HD + j] : 0.0f;
    }
    int s_lo = max(0, q0 - W + 1), s_hi = min(T - 1, q0 + 15);
    float m = -1e30f, lsum = 0.0f, acc[LA_J];
    for (int u = 0; u < LA_J; u++) acc[u] = 0.0f;
    for (int s0 = s_lo; s0 <= s_hi; s0 += 32) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = tid; i < 32 * LA_HD; i += 256) {
            int r = i / LA_HD, j = i - r * LA_HD;
            long s = base + s0 + r;
            int ok = s0 + r <= s_hi;
            lk[r][j] = ok ? kh[s * D + h * LA_HD + j] : 0.0f;
            lv[r][j] = ok ? qkv[s * 3 * D + 2 * D + h * LA_HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = l; kk < 32; kk += 16) {
            int s = s0 + kk;
            int valid = (t < T && s <= t && s > t - W);
            float d = 0.0f;
            if (valid) {
                if (is_rel) {
                    int dist = t - s;
                    __global const float* ct = cos_tab + dist * half_d;
                    __global const float* st = sin_tab + dist * half_d;
                    for (int j = 0; j < half_d; j++) {
                        float q0v = lq[qi][2 * j], q1v = lq[qi][2 * j + 1];
                        float c = ct[j], sn = st[j];
                        float qr0 = q0v * c - q1v * sn;
                        float qr1 = q0v * sn + q1v * c;
                        d = fma(qr0, lk[kk][2 * j], fma(qr1, lk[kk][2 * j + 1], d));
                    }
                } else {
                    for (int j = 0; j < LA_HD; j++) d = fma(lq[qi][j], lk[kk][j], d);
                }
            }
            sc[qi][kk] = valid ? d * scale : -1e30f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float cmax = m;
        for (int kk = 0; kk < 32; kk++) cmax = fmax(cmax, sc[qi][kk]);
        float corr = exp(m - cmax);
        lsum *= corr;
        for (int u = 0; u < LA_J; u++) acc[u] *= corr;
        for (int kk = 0; kk < 32; kk++) {
            float sv = sc[qi][kk];
            float p = sv > -1e29f ? exp(sv - cmax) : 0.0f;
            lsum += p;
            for (int u = 0; u < LA_J; u++) acc[u] = fma(p, lv[kk][l + 16 * u], acc[u]);
        }
        m = cmax;
    }
    if (t < T) {
        long n = base + t;
        for (int u = 0; u < LA_J; u++) o[n * D + h * LA_HD + l + 16 * u] = acc[u] / lsum;
        if (l == 0) lse[n * H + h] = m + log(lsum);
    }
}

// Dt[n, h] = dO . O
__kernel void la_bwd_pre(__global const float* dO, __global const float* O, __global float* Dt, int H, int hd) {
    __local float red[64];
    int row = get_group_id(0), lid = get_local_id(0);
    long i = (long)row * hd + lid;
    red[lid] = lid < hd ? dO[i] * O[i] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) Dt[row] = red[0];
}

// dq_t = scale * sum_s P_ts (dO_t . v_s - D_t) R(-dist) k_s, 16 queries per group.
__kernel void la_bwd_dq(__global const float* qh, __global const float* kh, __global const float* qkv,
                        __global const float* cos_tab, __global const float* sin_tab, int is_rel,
                        __global const float* dO, __global const float* lse, __global const float* Dt,
                        __global float* dq, int T, int H, int W) {
    __local float lq[16][LA_HD + 1];
    __local float ldo[16][LA_HD + 1];
    __local float lk[32][LA_HD + 1];
    __local float lv[32][LA_HD + 1];
    __local float lds[16][33];
    int nqb = (T + 15) / 16;
    int g = get_group_id(0), qb = g % nqb, bh = g / nqb, b = bh / H, h = bh - b * H;
    int tid = get_local_id(0), qi = tid >> 4, l = tid & 15;
    int D = H * LA_HD, q0 = qb * 16, t = q0 + qi;
    int half_d = LA_HD >> 1;
    long base = (long)b * T;
    float scale = 1.0f / sqrt((float)LA_HD);
    for (int i = tid; i < 16 * LA_HD; i += 256) {
        int r = i / LA_HD, j = i - r * LA_HD;
        long n = base + q0 + r;
        int ok = q0 + r < T;
        lq[r][j] = ok ? qh[n * D + h * LA_HD + j] : 0.0f;
        ldo[r][j] = ok ? dO[n * D + h * LA_HD + j] : 0.0f;
    }
    float rl = t < T ? lse[(base + t) * H + h] : 0.0f, rd = t < T ? Dt[(base + t) * H + h] : 0.0f;
    int s_lo = max(0, q0 - W + 1), s_hi = min(T - 1, q0 + 15);
    float acc[LA_J];
    for (int u = 0; u < LA_J; u++) acc[u] = 0.0f;
    for (int s0 = s_lo; s0 <= s_hi; s0 += 32) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = tid; i < 32 * LA_HD; i += 256) {
            int r = i / LA_HD, j = i - r * LA_HD;
            long s = base + s0 + r;
            int ok = s0 + r <= s_hi;
            lk[r][j] = ok ? kh[s * D + h * LA_HD + j] : 0.0f;
            lv[r][j] = ok ? qkv[s * 3 * D + 2 * D + h * LA_HD + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = l; kk < 32; kk += 16) {
            int s = s0 + kk;
            int valid = (t < T && s <= t && s > t - W);
            float d = 0.0f, dp = 0.0f;
            if (valid) {
                if (is_rel) {
                    int dist = t - s;
                    __global const float* ct = cos_tab + dist * half_d;
                    __global const float* st = sin_tab + dist * half_d;
                    for (int j = 0; j < half_d; j++) {
                        float q0v = lq[qi][2 * j], q1v = lq[qi][2 * j + 1];
                        float c = ct[j], sn = st[j];
                        float qr0 = q0v * c - q1v * sn;
                        float qr1 = q0v * sn + q1v * c;
                        d = fma(qr0, lk[kk][2 * j], fma(qr1, lk[kk][2 * j + 1], d));
                    }
                    for (int j = 0; j < LA_HD; j++) dp = fma(ldo[qi][j], lv[kk][j], dp);
                } else {
                    for (int j = 0; j < LA_HD; j++) { d = fma(lq[qi][j], lk[kk][j], d); dp = fma(ldo[qi][j], lv[kk][j], dp); }
                }
            }
            lds[qi][kk] = valid ? exp(d * scale - rl) * (dp - rd) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (is_rel && t < T) {
            for (int kk = 0; kk < 32; kk++) {
                float ds = lds[qi][kk];
                if (ds == 0.0f) continue;
                int dist = t - (s0 + kk);
                __global const float* ct = cos_tab + dist * half_d;
                __global const float* st = sin_tab + dist * half_d;
                for (int u = 0; u < LA_J; u++) {
                    int dim = l + 16 * u;
                    int p = dim >> 1;
                    float c = ct[p], sn = st[p];
                    float k0 = lk[kk][2 * p], k1 = lk[kk][2 * p + 1];
                    float rk = (dim & 1) ? (-k0 * sn + k1 * c) : (k0 * c + k1 * sn);
                    acc[u] = fma(ds, rk, acc[u]);
                }
            }
        } else {
            for (int kk = 0; kk < 32; kk++) {
                float ds = lds[qi][kk];
                for (int u = 0; u < LA_J; u++) acc[u] = fma(ds, lk[kk][l + 16 * u], acc[u]);
            }
        }
    }
    if (t < T)
        for (int u = 0; u < LA_J; u++) dq[(base + t) * D + h * LA_HD + l + 16 * u] = acc[u] * scale;
}

// 16 keys per group: dv_s = sum_t P_ts dO_t (into the v third of dqkv), dk_s = scale * sum_t dS_ts R(dist) q_t.
__kernel void la_bwd_dkv(__global const float* qh, __global const float* kh, __global const float* qkv,
                         __global const float* cos_tab, __global const float* sin_tab, int is_rel,
                         __global const float* dO, __global const float* lse, __global const float* Dt,
                         __global float* dk, __global float* dqkv, int T, int H, int W) {
    __local float lk[16][LA_HD + 1];
    __local float lv[16][LA_HD + 1];
    __local float lq[32][LA_HD + 1];
    __local float ldo[32][LA_HD + 1];
    __local float lp[16][33];
    __local float lds[16][33];
    __local float ll[32];
    __local float ld[32];
    int nkb = (T + 15) / 16;
    int g = get_group_id(0), kb = g % nkb, bh = g / nkb, b = bh / H, h = bh - b * H;
    int tid = get_local_id(0), ki = tid >> 4, l = tid & 15;
    int D = H * LA_HD, k0 = kb * 16, s = k0 + ki;
    int half_d = LA_HD >> 1;
    long base = (long)b * T;
    float scale = 1.0f / sqrt((float)LA_HD);
    for (int i = tid; i < 16 * LA_HD; i += 256) {
        int r = i / LA_HD, j = i - r * LA_HD;
        long n = base + k0 + r;
        int ok = k0 + r < T;
        lk[r][j] = ok ? kh[n * D + h * LA_HD + j] : 0.0f;
        lv[r][j] = ok ? qkv[n * 3 * D + 2 * D + h * LA_HD + j] : 0.0f;
    }
    int t_hi = min(T - 1, k0 + 15 + W - 1);
    float av[LA_J], ak[LA_J];
    for (int u = 0; u < LA_J; u++) { av[u] = 0.0f; ak[u] = 0.0f; }
    for (int t0 = k0; t0 <= t_hi; t0 += 32) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = tid; i < 32 * LA_HD; i += 256) {
            int r = i / LA_HD, j = i - r * LA_HD;
            long n = base + t0 + r;
            int ok = t0 + r <= t_hi;
            lq[r][j] = ok ? qh[n * D + h * LA_HD + j] : 0.0f;
            ldo[r][j] = ok ? dO[n * D + h * LA_HD + j] : 0.0f;
        }
        if (tid < 32) {
            int ok = t0 + tid <= t_hi;
            ll[tid] = ok ? lse[(base + t0 + tid) * H + h] : 0.0f;
            ld[tid] = ok ? Dt[(base + t0 + tid) * H + h] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int qq = l; qq < 32; qq += 16) {
            int t = t0 + qq;
            int ok = s < T && t <= t_hi && t >= s && t < s + W;
            float d = 0.0f, dp = 0.0f;
            if (ok) {
                if (is_rel) {
                    int dist = t - s;
                    __global const float* ct = cos_tab + dist * half_d;
                    __global const float* st = sin_tab + dist * half_d;
                    for (int j = 0; j < half_d; j++) {
                        float q0v = lq[qq][2 * j], q1v = lq[qq][2 * j + 1];
                        float c = ct[j], sn = st[j];
                        float qr0 = q0v * c - q1v * sn;
                        float qr1 = q0v * sn + q1v * c;
                        d = fma(qr0, lk[ki][2 * j], fma(qr1, lk[ki][2 * j + 1], d));
                    }
                    for (int j = 0; j < LA_HD; j++) dp = fma(ldo[qq][j], lv[ki][j], dp);
                } else {
                    for (int j = 0; j < LA_HD; j++) { d = fma(lq[qq][j], lk[ki][j], d); dp = fma(ldo[qq][j], lv[ki][j], dp); }
                }
            }
            float p = ok ? exp(d * scale - ll[qq]) : 0.0f;
            lp[ki][qq] = p;
            lds[ki][qq] = p * (dp - ld[qq]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (is_rel && s < T) {
            for (int qq = 0; qq < 32; qq++) {
                float p = lp[ki][qq], ds = lds[ki][qq];
                if (p == 0.0f && ds == 0.0f) continue;
                int dist = (t0 + qq) - s;
                __global const float* ct = cos_tab + dist * half_d;
                __global const float* st = sin_tab + dist * half_d;
                for (int u = 0; u < LA_J; u++) {
                    int dim = l + 16 * u;
                    int pr = dim >> 1;
                    float c = ct[pr], sn = st[pr];
                    float q0v = lq[qq][2 * pr], q1v = lq[qq][2 * pr + 1];
                    float rq = (dim & 1) ? (q0v * sn + q1v * c) : (q0v * c - q1v * sn);
                    av[u] = fma(p, ldo[qq][dim], av[u]);
                    ak[u] = fma(ds, rq, ak[u]);
                }
            }
        } else {
            for (int qq = 0; qq < 32; qq++) {
                float p = lp[ki][qq], ds = lds[ki][qq];
                for (int u = 0; u < LA_J; u++) {
                    av[u] = fma(p, ldo[qq][l + 16 * u], av[u]);
                    ak[u] = fma(ds, lq[qq][l + 16 * u], ak[u]);
                }
            }
        }
    }
    if (s < T) {
        long n = base + s;
        for (int u = 0; u < LA_J; u++) {
            dqkv[n * 3 * D + 2 * D + h * LA_HD + l + 16 * u] = av[u];
            dk[n * D + h * LA_HD + l + 16 * u] = ak[u] * scale;
        }
    }
}

// ==================== top-2 MoE ====================
__kernel void router_top2(__global const float* rlog, __global const float* bias, __global int* eidx, __global float* prob, int N, int E) {
    int n = get_global_id(0);
    if (n >= N) return;
    int e0 = 0, e1 = 1;
    float s0 = -1e30f, s1 = -1e30f;
    for (int e = 0; e < E; e++) {
        float v = rlog[(long)n * E + e] + bias[e];
        if (v > s0) { s1 = s0; e1 = e0; s0 = v; e0 = e; }
        else if (v > s1) { s1 = v; e1 = e; }
    }
    float mx = fmax(s0, s1);
    float p0 = exp(s0 - mx), p1 = exp(s1 - mx);
    float inv = 1.0f / (p0 + p1 + 1e-9f);
    eidx[2 * n] = e0; eidx[2 * n + 1] = e1;
    prob[2 * n] = p0 * inv; prob[2 * n + 1] = p1 * inv;
}

// Same probabilities as router_top2 for an already chosen expert pair (gradient checks).
__kernel void router_fixed(__global const float* rlog, __global const float* bias, __global const int* eidx, __global float* prob, int N, int E) {
    int n = get_global_id(0);
    if (n >= N) return;
    int e0 = eidx[2 * n], e1 = eidx[2 * n + 1];
    float s0 = rlog[(long)n * E + e0] + bias[e0], s1 = rlog[(long)n * E + e1] + bias[e1];
    float mx = fmax(s0, s1);
    float p0 = exp(s0 - mx), p1 = exp(s1 - mx);
    float inv = 1.0f / (p0 + p1 + 1e-9f);
    prob[2 * n] = p0 * inv; prob[2 * n + 1] = p1 * inv;
}

// dst[j] = src[perm[j]] (rows of D)
__kernel void row_gather(__global const float* src, __global const int* perm, __global float* dst, int R, int D) {
    int i = get_global_id(0);
    if (i >= R * D) return;
    int j = i / D;
    dst[i] = src[(long)perm[j] * D + (i - j * D)];
}

// x[t] += p0 Yg[pos0] + p1 Yg[pos1]
__kernel void moe_combine(__global float* x, __global const float* Yg, __global const int* pos, __global const float* prob, int N, int D) {
    int i = get_global_id(0);
    if (i >= N * D) return;
    int n = i / D, c = i - n * D;
    x[i] += prob[2 * n] * Yg[(long)pos[2 * n] * D + c] + prob[2 * n + 1] * Yg[(long)pos[2 * n + 1] * D + c];
}

// dYg[pos_s] = p_s dx[t];  gprob[t, s] = dx[t] . Yg[pos_s]   (64 lanes per token)
__kernel void moe_bwd_out(__global const float* dx, __global const float* Yg, __global const int* pos, __global const float* prob,
                          __global float* dYg, __global float* gprob, int D) {
    __local float r0[64];
    __local float r1[64];
    int n = get_group_id(0), lid = get_local_id(0);
    long j0 = pos[2 * n], j1 = pos[2 * n + 1];
    float p0 = prob[2 * n], p1 = prob[2 * n + 1];
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = lid; c < D; c += 64) {
        float g = dx[(long)n * D + c];
        dYg[j0 * D + c] = p0 * g;
        dYg[j1 * D + c] = p1 * g;
        a0 = fma(g, Yg[j0 * D + c], a0);
        a1 = fma(g, Yg[j1 * D + c], a1);
    }
    r0[lid] = a0; r1[lid] = a1;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) { r0[lid] += r0[lid + s]; r1[lid] += r1[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { gprob[2 * n] = r0[0]; gprob[2 * n + 1] = r1[0]; }
}

// d(router logits): p0 = sigmoid(s0 - s1) -> ds0 = p0 p1 (g0 - g1) = -ds1; other experts 0.
__kernel void router_bwd(__global const float* prob, __global const float* gprob, __global const int* eidx, __global float* drlog, int N, int E) {
    int n = get_global_id(0);
    if (n >= N) return;
    for (int e = 0; e < E; e++) drlog[(long)n * E + e] = 0.0f;
    float p0 = prob[2 * n], p1 = prob[2 * n + 1];
    float ds = p0 * p1 * (gprob[2 * n] - gprob[2 * n + 1]);
    drlog[(long)n * E + eidx[2 * n]] = ds;
    drlog[(long)n * E + eidx[2 * n + 1]] = -ds;
}

// dz[t] += dXg[pos0] + dXg[pos1]
__kernel void moe_gather_bwd(__global const float* dXg, __global const int* pos, __global float* dz, int N, int D) {
    int i = get_global_id(0);
    if (i >= N * D) return;
    int n = i / D, c = i - n * D;
    dz[i] += dXg[(long)pos[2 * n] * D + c] + dXg[(long)pos[2 * n + 1] * D + c];
}

// ==================== loss and optimizer ====================
// Softmax cross-entropy per row; overwrites logits with dlogits * inv_n. 256 lanes per row.
__kernel void cross_entropy(__global float* logits, __global const int* targets, __global float* losses, int V, float inv_n) {
    __local float red[256];
    int n = get_group_id(0), lid = get_local_id(0);
    __global float* l = logits + (long)n * V;
    float mx = -1e30f;
    for (int i = lid; i < V; i += 256) mx = fmax(mx, l[i]);
    red[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    mx = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    int tgt = targets[n];
    float lt = l[tgt];
    barrier(CLK_GLOBAL_MEM_FENCE); // every lane has read l[tgt] before any lane overwrites it
    float sum = 0.0f;
    for (int i = lid; i < V; i += 256) { float e = exp(l[i] - mx); l[i] = e; sum += e; }
    red[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float tot = red[0];
    float inv = 1.0f / tot;
    for (int i = lid; i < V; i += 256) l[i] = (l[i] * inv - (i == tgt ? 1.0f : 0.0f)) * inv_n;
    if (lid == 0) losses[n] = log(tot) - (lt - mx);
}

// partial[off + group] = sum of squares over a grid-stride slice (256 groups x 256 lanes)
__kernel void sumsq(__global const float* g, int len, __global float* partial, int off) {
    __local float red[256];
    int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = get_global_id(0); i < len; i += get_global_size(0)) s = fma(g[i], g[i], s);
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 128; o > 0; o >>= 1) {
        if (lid < o) red[lid] += red[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partial[off + get_group_id(0)] = red[0];
}

// AdamW with global-norm clipping (clip = min(1, max_norm / ||g||)); zeroes the gradient.
__kernel void adamw(__global float* w, __global float* g, __global float* m, __global float* v, int len,
                    float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, float clip) {
    int i = get_global_id(0);
    if (i >= len) return;
    float gi = g[i] * clip;
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    w[i] = w[i] * (1.0f - lr * wd) - lr * (mi * bc1) / (sqrt(vi * bc2) + eps);
    g[i] = 0.0f;
}
