/* ARCHIPIELAGO v0.4 Universal C-ABI Header (Flutter dart:ffi / Swift / Kotlin / C / C++ / Python) */
#ifndef ARCHIPIELAGO_H
#define ARCHIPIELAGO_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ArchHandle ArchHandle;

/* Streaming token callback: return non-zero to continue, 0 to cancel early. */
typedef int (*arch_token_cb)(const char* token_utf8, void* user_data);

/* Open a .dwc cartridge with zero-copy OS mmap (threads=4..6 recommended for 50M). Returns NULL on error. */
ArchHandle* arch_open(const char* dwc_path, int threads);

/* Returns active hardware backend name (e.g. "CPU x86_64 AVX2+FMA (2x4 GEMM + 4-row GEMV + SpinPool)"). */
const char* arch_backend_name(const ArchHandle* handle);

/* Returns 1 if cartridge is zero-copy OS memory-mapped, 0 if heap-backed. */
int arch_is_mmap(const ArchHandle* handle);

/* Complete code from prompt into out_buf (null-terminated). Returns byte length or <0 on error. */
int arch_complete(const ArchHandle* handle, const char* prompt, int max_tokens, char* out_buf, int out_cap);

/* Real-time token-by-token streaming completion with temperature & repetition penalty. Returns generated token count or <0. */
int arch_complete_stream(
    const ArchHandle* handle,
    const char* prompt,
    int max_tokens,
    float temperature,
    float rep_penalty,
    arch_token_cb cb,
    void* user_data
);

/* Fill-in-the-Middle (FIM) code completion between prefix and suffix. Returns byte length or <0 on error. */
int arch_fim(const ArchHandle* handle, const char* prefix, const char* suffix, int max_tokens, char* out_buf, int out_cap);

/* Free cartridge, unmap file, and zeroize internal state. */
void arch_close(ArchHandle* handle);

#ifdef __cplusplus
}
#endif
#endif /* ARCHIPIELAGO_H */
