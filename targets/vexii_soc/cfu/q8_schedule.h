// Private, signed Q8 VPU kernel. Address registers and scalar results are
// allocated by GCC. Only the vector bank IDs are instruction immediates.
#ifndef VPU_SCHEDULE
#define VPU_SCHEDULE 0
#endif
#if VPU_SCHEDULE < 0 || VPU_SCHEDULE > 2
#error "Invalid VPU_SCHEDULE"
#endif
#if VPU_SCHEDULE == 2
#define VPU_REQUIRED_REGS 4
#else
#define VPU_REQUIRED_REGS 2
#endif
__asm__(".globl __mico_cfu_vregs\n.equ __mico_cfu_vregs, " VPU_STR(VPU_REQUIRED_REGS));
__asm__(".globl __mico_cfu_schedule\n.equ __mico_cfu_schedule, " VPU_STR(VPU_SCHEDULE));

#define Q8_LOAD(bank, ptr) \
    __asm__ volatile(".insn r 0x0b,4,0,x0,%0,x" #bank :: "r"(ptr) : "memory")
#define Q8_DOT(bank) ({ \
    int32_t d_; \
    __asm__ volatile(".insn r 0x0b,1,0,%0,x0,x" #bank : "=r"(d_)); \
    d_; \
})

// Complete vectors only. Accumulate eight keys in scalar registers, reusing
// each query slice (v0). In schedule 2, issue the next LOAD before the prior
// VDOT. Do not prefetch beyond the last key, including the last partial tile.
static inline __attribute__((always_inline)) void q8_rows(int32_t *out, const int8_t *q,
        const int8_t *keys, size_t n, size_t dim, size_t stride) {
    const size_t B = VPU_STEP_BYTES;
    const int aligned = !(((uintptr_t)q | (uintptr_t)keys | (n > 1 ? stride : 0)) & 7u);
    const size_t end = aligned ? (dim / B) * B : 0;
    size_t i = 0;
    if (end > B && n >= 24) {
        for (; i + 8 <= n; i += 8) {
            int32_t acc[8] = {0};
            for (size_t k = 0; k < end; k += B) {
                const int8_t *base = keys + i * stride + k;
                Q8_LOAD(0, q + k);
                Q8_LOAD(1, base);
                #pragma GCC unroll 4
                for (int j = 0; j < 8; j += 2) {
#if VPU_SCHEDULE == 2
                    Q8_LOAD(2, base + (j+1)*stride);
                    acc[j] += Q8_DOT(1);
                    if (j < 6) Q8_LOAD(1, base + (j+2)*stride);
                    acc[j+1] += Q8_DOT(2);
#else
                    acc[j] += Q8_DOT(1);
                    Q8_LOAD(1, base + (j+1)*stride);
                    acc[j+1] += Q8_DOT(1);
                    if (j < 6) Q8_LOAD(1, base + (j+2)*stride);
#endif
                }
            }
            for (int j = 0; j < 8; ++j) out[i+j] = acc[j];
        }
    }
    // Small matrices, the residue and single-slice vectors: keep one slice
    // stationary across every remaining key. No padded input is assumed.
    if (i < n) {
        for (size_t k = 0; k < end; k += B) {
            Q8_LOAD(0, q + k);
            size_t j = i;
#if VPU_SCHEDULE == 2
            Q8_LOAD(1, keys + j*stride + k);
            for (; j + 1 < n; j += 2) {
                Q8_LOAD(2, keys + (j+1)*stride + k);
                int32_t a = Q8_DOT(1);
                if (j+2 < n) Q8_LOAD(1, keys + (j+2)*stride + k);
                int32_t b = Q8_DOT(2);
                out[j]   = (k ? out[j]   : 0) + a;
                out[j+1] = (k ? out[j+1] : 0) + b;
            }
            if (j < n) out[j] = (k ? out[j] : 0) + Q8_DOT(1);
#else
            for (; j < n; ++j) {
                Q8_LOAD(1, keys + j*stride + k);
                out[j] = (k ? out[j] : 0) + Q8_DOT(1);
            }
#endif
        }
    }
    if (!end || end != dim) {
        for (size_t j = 0; j < n; ++j) {
            int32_t sum = end ? out[j] : 0;
            for (size_t k = end; k < dim; ++k) sum += q[k] * keys[j*stride + k];
            out[j] = sum;
        }
    }
}
#undef Q8_DOT
#undef Q8_LOAD
