#include "mico_cq.h"
#include <string.h>

/*
 * Cactus Quants matmul kernels (see mico_cq.h for the encoding).
 *
 * Workspace arithmetic (why this is not the MiCo_Q8x2_MatMul pattern):
 *
 *   lut[MICO_CQ_LUT_GROUPS][256]  =  8 * 256 * 4 B          = 8192 B
 *   acc[MICO_CQ_OUT_BLOCK]        = 128 * 4 B               =  512 B
 *   xr[MICO_CQ_GROUP_SIZE]        = 128 * 4 B               =  512 B
 *   xq[MICO_CQ_GROUP_SIZE]        = 128 * 1 B               =  128 B
 *                                                   total  = 9344 B ~ 9.1 KiB
 *
 * gcc -O3 -fstack-usage reports 9744 B for MiCo_CQ_MatMul and 8432 B for
 * MiCo_CQ_CodebookSums (the difference is alignment/spill), still constant in
 * in, out and batch.
 *
 * MiCo_Q8x2_MatMul prebuilds one LUT per
 * 4-weight block, i.e. in_pad/4 = 192 KiB at in = 768, which does not fit the
 * SoC; here the reduction is tiled: a group of 128 weights is 32 packed bytes at
 * 2 bits and 64 at 4 bits, and each tile of MICO_CQ_LUT_GROUPS bytes is decoded,
 * consumed against every output row, then discarded.  Output rows are processed
 * in blocks of MICO_CQ_OUT_BLOCK so the per-output accumulator stays bounded;
 * the LUTs of a group are rebuilt for each output block (a constant factor that
 * only matters for out > 128).
 *
 * The dequantisation step (multiplying the group reduction by norm*xscale) is
 * fused into MiCo_CQ_MatMul: the factor is constant across a group, so it is
 * applied once per (output row, group) after all reduction tiles have been
 * summed.  MiCo_CQ_CodebookSums exposes the same reduction without that factor.
 */

#define CQ_LUT_ENTRIES 256u

/* Bitstream extractor: CQ packs index k of a row at bit offset k*bits of a
 * little-endian stream, so no 8-index block ever needs special handling.  The
 * generic decoder is what the scalar path and _Ref use for any width. */
static inline unsigned cq_index_at(const qbyte *row, size_t k, qtype bits) {
    const size_t bit = k * (size_t)bits;
    const size_t byte = bit >> 3;
    const unsigned shift = (unsigned)(bit & 7u);
    uint32_t word = (uint32_t)(uint8_t)row[byte];
    if (shift + (unsigned)bits > 8u) {
        word |= (uint32_t)(uint8_t)row[byte + 1] << 8;
    }
    return (word >> shift) & ((1u << bits) - 1u);
}

static inline size_t cq_ngroups(const MiCoCQWeight *w) {
    return w->in_pad / w->group;
}

static inline size_t cq_row_bytes(const MiCoCQWeight *w) {
    return w->in_pad * (size_t)w->bits / 8u;
}

/* Bytes of packed indices in one reduction group; also the number of LUTs a
 * full group needs. */
static inline size_t cq_bytes_per_group(const MiCoCQWeight *w) {
    return w->group * (size_t)w->bits / 8u;
}

static inline float cq_norm_at(const MiCoCQWeight *w, size_t o, size_t g) {
    if (w->norms_f32 != NULL) {
        return w->norms_f32[o * cq_ngroups(w) + g];
    }
    return MiCo_fp16_to_f32(w->norms[o * cq_ngroups(w) + g]);
}

static void cq_validate(const MiCoCQWeight *w, const char *who) {
    (void)who;
    MiCo_assert(w != NULL, "[CQ] NULL weight");
    MiCo_assert(w->indices != NULL, "[CQ] NULL packed indices");
    MiCo_assert(w->codebook != NULL, "[CQ] NULL codebook");
    MiCo_assert(w->norms != NULL || w->norms_f32 != NULL, "[CQ] NULL norms");
    MiCo_assert(w->group == MICO_CQ_GROUP_SIZE, "[CQ] group must be 128");
    MiCo_assert(w->bits >= 1 && w->bits <= 8, "[CQ] bits must be in 1..8");
    MiCo_assert(w->in <= w->in_pad, "[CQ] in must not exceed in_pad");
    if (w->in_pad != 0) {
        MiCo_assert(w->in_pad % w->group == 0, "[CQ] in_pad must be a multiple of group");
        MiCo_assert(w->in_pad % 8u == 0, "[CQ] in_pad must be a multiple of 8");
    }
}

/* LUT for one packed weight byte.  Lane j of the byte selects codebook entry
 * (byte >> j*bits) & (2^bits - 1), matching MiCoCQ.pack_lsb. */
static void cq_build_lut(float *lut, const int8_t *xq, const float *cb, qtype bits) {
    const unsigned lanes = 8u / (unsigned)bits;
    const unsigned mask = (1u << bits) - 1u;
    for (unsigned byte = 0; byte < CQ_LUT_ENTRIES; byte++) {
        float acc = 0.0f;
        for (unsigned j = 0; j < lanes; j++) {
            const unsigned idx = (byte >> (j * (unsigned)bits)) & mask;
            acc += (float)xq[j] * cb[idx];
        }
        lut[byte] = acc;
    }
}

/* Rotate one 128-lane activation group with the same butterfly the weights
 * were encoded with, then quantise it to int8 with a per-group absmax scale.
 * Lanes at or beyond `in` are logical padding and are fed in as zero, which is
 * what makes the padded weight columns cancel. */
static void cq_rotate_quant(int8_t *xq, float *xscale, float *xr,
                            const float *x_row, size_t base, size_t group,
                            size_t in) {
    for (size_t j = 0; j < group; j++) {
        const size_t k = base + j;
        xr[j] = (k < in) ? x_row[k] : 0.0f;
    }
    MiCo_fwht_f32(xr, xr, group);
    MiCo_quant_i8_group(xq, xscale, xr, group, group);
}

/* Scalar fallback: any bit width, no LUT, same rotation/quantisation. */
static void cq_matmul_scalar(float *y, const float *x, const MiCoCQWeight *w,
                             size_t batch) {
    const size_t ng = cq_ngroups(w);
    const size_t row_bytes = cq_row_bytes(w);
    float xr[MICO_CQ_GROUP_SIZE];
    int8_t xq[MICO_CQ_GROUP_SIZE];

    for (size_t b = 0; b < batch; b++) {
        const float *x_row = x + b * w->in;
        float *y_row = y + b * w->out;
        for (size_t o = 0; o < w->out; o++) {
            float acc = 0.0f;
            for (size_t g = 0; g < ng; g++) {
                float xs;
                cq_rotate_quant(xq, &xs, xr, x_row, g * w->group, w->group, w->in);
                if (xs == 0.0f) continue;
                const float nrm = cq_norm_at(w, o, g);
                if (nrm == 0.0f) continue;
                const qbyte *row = w->indices + o * row_bytes + g * cq_bytes_per_group(w);
                float gs = 0.0f;
                for (size_t k = 0; k < w->group; k++) {
                    const unsigned idx = cq_index_at(row, k, w->bits);
                    gs += w->codebook[idx] * (float)xq[k];
                }
                acc += gs * (nrm * xs);
            }
            y_row[o] = acc;
        }
    }
}

__attribute__((weak))
void MiCo_CQ_MatMul(float *y, const float *x, const MiCoCQWeight *w, size_t batch) {
    cq_validate(w, "MiCo_CQ_MatMul");
    MiCo_assert(y != NULL && x != NULL, "[CQ] NULL activation or output");

    if (w->bits != 2 && w->bits != 4) {
        cq_matmul_scalar(y, x, w, batch);
        return;
    }

    const size_t ng = cq_ngroups(w);
    const size_t row_bytes = cq_row_bytes(w);
    const size_t bpg = cq_bytes_per_group(w);
    const unsigned lanes = 8u / (unsigned)w->bits;

    float lut[MICO_CQ_LUT_GROUPS][CQ_LUT_ENTRIES];
    float acc[MICO_CQ_OUT_BLOCK];
    float xr[MICO_CQ_GROUP_SIZE];
    int8_t xq[MICO_CQ_GROUP_SIZE];

    for (size_t b = 0; b < batch; b++) {
        const float *x_row = x + b * w->in;
        float *y_row = y + b * w->out;
        for (size_t o = 0; o < w->out; o++) y_row[o] = 0.0f;

        for (size_t g = 0; g < ng; g++) {
            float xs;
            cq_rotate_quant(xq, &xs, xr, x_row, g * w->group, w->group, w->in);
            if (xs == 0.0f) continue;  /* zero activation group contributes zero */

            for (size_t ob = 0; ob < w->out; ob += MICO_CQ_OUT_BLOCK) {
                size_t nb = w->out - ob;
                if (nb > MICO_CQ_OUT_BLOCK) nb = MICO_CQ_OUT_BLOCK;
                for (size_t i = 0; i < nb; i++) acc[i] = 0.0f;

                for (size_t t0 = 0; t0 < bpg; t0 += MICO_CQ_LUT_GROUPS) {
                    size_t nt = bpg - t0;
                    if (nt > MICO_CQ_LUT_GROUPS) nt = MICO_CQ_LUT_GROUPS;
                    for (size_t t = 0; t < nt; t++) {
                        cq_build_lut(lut[t], xq + (t0 + t) * lanes, w->codebook, w->bits);
                    }
                    for (size_t i = 0; i < nb; i++) {
                        const qbyte *row = w->indices + (ob + i) * row_bytes + g * bpg;
                        float s = 0.0f;
                        for (size_t t = 0; t < nt; t++) {
                            s += lut[t][(uint8_t)row[t0 + t]];
                        }
                        acc[i] += s;
                    }
                }

                for (size_t i = 0; i < nb; i++) {
                    const float nrm = cq_norm_at(w, ob + i, g);
                    if (nrm == 0.0f) continue;  /* zero-norm group contributes zero */
                    y_row[ob + i] += acc[i] * (nrm * xs);
                }
            }
        }
    }
}

__attribute__((weak))
void MiCo_CQ_CodebookSums(float *s, const int8_t *xq, const MiCoCQWeight *w) {
    cq_validate(w, "MiCo_CQ_CodebookSums");
    MiCo_assert(s != NULL && xq != NULL, "[CQ] NULL sums or activation");

    const size_t ng = cq_ngroups(w);
    const size_t row_bytes = cq_row_bytes(w);
    const size_t bpg = cq_bytes_per_group(w);
    for (size_t o = 0; o < w->out; o++) {
        for (size_t g = 0; g < ng; g++) s[o * ng + g] = 0.0f;
    }

    if (w->bits != 2 && w->bits != 4) {
        for (size_t o = 0; o < w->out; o++) {
            const qbyte *row = w->indices + o * row_bytes;
            for (size_t g = 0; g < ng; g++) {
                float gs = 0.0f;
                for (size_t k = 0; k < w->group; k++) {
                    const unsigned idx = cq_index_at(row, g * w->group + k, w->bits);
                    gs += w->codebook[idx] * (float)xq[g * w->group + k];
                }
                s[o * ng + g] = gs;
            }
        }
        return;
    }

    const unsigned lanes = 8u / (unsigned)w->bits;
    float lut[MICO_CQ_LUT_GROUPS][CQ_LUT_ENTRIES];

    for (size_t g = 0; g < ng; g++) {
        for (size_t t0 = 0; t0 < bpg; t0 += MICO_CQ_LUT_GROUPS) {
            size_t nt = bpg - t0;
            if (nt > MICO_CQ_LUT_GROUPS) nt = MICO_CQ_LUT_GROUPS;
            for (size_t t = 0; t < nt; t++) {
                cq_build_lut(lut[t], xq + g * w->group + (t0 + t) * lanes,
                             w->codebook, w->bits);
            }
            for (size_t o = 0; o < w->out; o++) {
                const qbyte *row = w->indices + o * row_bytes + g * bpg;
                float acc = 0.0f;
                for (size_t t = 0; t < nt; t++) acc += lut[t][(uint8_t)row[t0 + t]];
                s[o * ng + g] += acc;
            }
        }
    }
}

__attribute__((weak))
void MiCo_CQ_Dequantize(float *W, const MiCoCQWeight *w) {
    cq_validate(w, "MiCo_CQ_Dequantize");
    MiCo_assert(W != NULL, "[CQ] NULL dequantise output");

    const size_t ng = cq_ngroups(w);
    const size_t row_bytes = cq_row_bytes(w);
    float rot[MICO_CQ_GROUP_SIZE];

    for (size_t o = 0; o < w->out; o++) {
        const qbyte *row = w->indices + o * row_bytes;
        for (size_t g = 0; g < ng; g++) {
            const float nrm = cq_norm_at(w, o, g);
            for (size_t k = 0; k < w->group; k++) {
                const unsigned idx = cq_index_at(row, g * w->group + k, w->bits);
                rot[k] = w->codebook[idx] * nrm;
            }
            /* rot @ H == H @ rot because H is symmetric; the round trip is the
             * same normalised butterfly the activation uses. */
            MiCo_fwht_f32(rot, rot, w->group);
            const size_t base = g * w->group;
            for (size_t j = 0; j < w->group; j++) {
                if (base + j < w->in) W[o * w->in + base + j] = rot[j];
            }
        }
    }
}

#ifdef REF
/* Reference kernel: no LUT, generic bitstream decoder, scalar reduction.  It
 * shares the rotation, quantisation and public entry points with the fast path
 * but never touches cq_build_lut, so agreement exercises the LUT decode. */
void MiCo_CQ_MatMul_Ref(float *y, const float *x, const MiCoCQWeight *w, size_t batch) {
    cq_validate(w, "MiCo_CQ_MatMul_Ref");
    MiCo_assert(y != NULL && x != NULL, "[CQ] NULL activation or output");
    cq_matmul_scalar(y, x, w, batch);
}

void MiCo_CQ_CodebookSums_Ref(float *s, const int8_t *xq, const MiCoCQWeight *w) {
    cq_validate(w, "MiCo_CQ_CodebookSums_Ref");
    MiCo_assert(s != NULL && xq != NULL, "[CQ] NULL sums or activation");
    const size_t ng = cq_ngroups(w);
    const size_t row_bytes = cq_row_bytes(w);
    for (size_t o = 0; o < w->out; o++) {
        const qbyte *row = w->indices + o * row_bytes;
        for (size_t g = 0; g < ng; g++) {
            float gs = 0.0f;
            for (size_t k = 0; k < w->group; k++) {
                const unsigned idx = cq_index_at(row, g * w->group + k, w->bits);
                gs += w->codebook[idx] * (float)xq[g * w->group + k];
            }
            s[o * ng + g] = gs;
        }
    }
}
#endif

/* -------------------------------------------------------------------------
 * Primitives
 * ---------------------------------------------------------------------- */

__attribute__((weak))
void MiCo_fwht_f32(float *y, const float *x, size_t n) {
    MiCo_assert(n >= 1, "[CQ] FWHT length must be >= 1");
    MiCo_assert((n & (n - 1u)) == 0, "[CQ] FWHT length must be a power of two");
    if (y != x) {
        for (size_t i = 0; i < n; i++) y[i] = x[i];
    }
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += (h << 1)) {
            for (size_t j = 0; j < h; j++) {
                const float a = y[i + j];
                const float b = y[i + j + h];
                y[i + j] = a + b;
                y[i + j + h] = a - b;
            }
        }
    }
    const float inv = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; i++) y[i] = y[i] * inv;
}

__attribute__((weak))
void MiCo_fwht_i32(int32_t *y, const int8_t *x, size_t n) {
    MiCo_assert(n >= 1, "[CQ] FWHT length must be >= 1");
    MiCo_assert((n & (n - 1u)) == 0, "[CQ] FWHT length must be a power of two");
    for (size_t i = 0; i < n; i++) y[i] = (int32_t)x[i];
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += (h << 1)) {
            for (size_t j = 0; j < h; j++) {
                const int32_t a = y[i + j];
                const int32_t b = y[i + j + h];
                y[i + j] = a + b;
                y[i + j + h] = a - b;
            }
        }
    }
}

__attribute__((weak))
void MiCo_fwht_i8(int8_t *y, const int8_t *x, size_t n) {
    MiCo_assert(n >= 1, "[CQ] FWHT length must be >= 1");
    MiCo_assert(n <= MICO_CQ_GROUP_SIZE, "[CQ] fwht_i8 length must be <= 128");
    MiCo_assert((n & (n - 1u)) == 0, "[CQ] FWHT length must be a power of two");
    int32_t tmp[MICO_CQ_GROUP_SIZE];
    MiCo_fwht_i32(tmp, x, n);
    const float inv = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; i++) {
        long v = lrintf((float)tmp[i] * inv);
        if (v > 127) v = 127;
        else if (v < -128) v = -128;
        y[i] = (int8_t)v;
    }
}

__attribute__((weak))
void MiCo_quant_i8_group(int8_t *q, float *scale, const float *x, size_t n, size_t group) {
    MiCo_assert(q != NULL && x != NULL, "[CQ] NULL quantisation buffer");
    MiCo_assert(group > 0, "[CQ] quantisation group must be > 0");
    size_t g = 0;
    for (size_t base = 0; base < n; base += group) {
        size_t len = n - base;
        if (len > group) len = group;
        float absmax = 0.0f;
        for (size_t j = 0; j < len; j++) {
            const float a = fabsf(x[base + j]);
            if (a > absmax) absmax = a;
        }
        if (absmax == 0.0f) {
            /* All-zero group: q stays 0 and scale is 0, so norm*xscale*sum(q*..)
             * is zero for any finite multiplier. */
            if (scale != NULL) scale[g] = 0.0f;
            for (size_t j = 0; j < len; j++) q[base + j] = 0;
        } else {
            const float s = absmax / 127.0f;
            if (scale != NULL) scale[g] = s;
            for (size_t j = 0; j < len; j++) {
                long v = lrintf(x[base + j] / s);
                if (v > 127) v = 127;
                else if (v < -127) v = -127;
                q[base + j] = (int8_t)v;
            }
        }
        g++;
    }
}

__attribute__((weak))
float MiCo_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t man = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            /* Subnormal half: normalise the mantissa into a float32 exponent. */
            uint32_t e = 127u - 15u + 1u;
            uint32_t m = man;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}
