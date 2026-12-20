__kernel void gemm_int8(
    __global const char* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    __global const float* x_batch,
    __global float* y_batch,
    int n_tok,
    int m,
    int k
) {
    int o = get_global_id(0);
    int t = get_global_id(1);
    if (o >= m || t >= n_tok) return;

    __global const char* row = q + o * k;
    __global const float* xt = x_batch + t * k;
    float acc = 0.0f;
    int i = 0;
    for (; i + 4 <= k; i += 4) {
        acc += ((float)row[i])     * xt[i];
        acc += ((float)row[i + 1]) * xt[i + 1];
        acc += ((float)row[i + 2]) * xt[i + 2];
        acc += ((float)row[i + 3]) * xt[i + 3];
    }
    for (; i < k; i++) {
        acc += ((float)row[i]) * xt[i];
    }
    float v = acc * s[o];
    if (has_bias) v += bias[o];
    y_batch[t * m + o] = v;
}
