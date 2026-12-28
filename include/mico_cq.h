#ifndef __MICO_CQ_H
#define __MICO_CQ_H

#include <stddef.h>
#include <stdint.h>

#include "nn.h"
#include "qtypes.h"

/*
 * Cactus Quants (CQ) weight encoding used by Needle 3, plus the kernels that
 * consume it.  The reference quantiser is MiCoCQ.py in MiCo-python. CQ is not
 * the uniform integer encoding used by the regular MiCo Q2/Q4 kernels.
 *
 * A CQ weight matrix of logical shape [out, in] is stored as
 *
 *   blob = packed_indices || fp16_norms
 *
 * with  group = 128  (the reduction axis is quantised in groups of 128):
 *
 *   in_pad           = ceil(in / group) * group
 *   packed_row_bytes = in_pad * bits / 8
 *   norms_per_row    = in_pad / group
 *
 * and the indices packed LSB-first inside each aligned block of eight indices:
 * index i of a block sits at bit offset i*bits of a little-endian word emitted
 * as `bits` bytes, lowest byte first.  in_pad is always a multiple of 8 (and in
 * practice of 128), so the whole row is one contiguous little-endian bitstream.
 *
 * Reconstructing W is
 *
 *   rot  = cb[idx] * norm                  (row of unit centroids, per group)
 *   W    = rot @ H,   H = FWHT/sqrt(128)   (H symmetric and orthogonal)
 *
 * so x @ W^T can be evaluated by rotating the activation group with the same
 * butterfly, quantising that rotation to int8 per group, and reducing
 *
 *   y[o] = sum_g norm[o,g] * xscale[g]
 *            * sum_{k in group g} codebook[idx[o,k]] * xq[k].
 *
 * The inner reduction is the field the LUT kernel replaces with a table lookup
 * over the packed index bytes.  Because the CQ codebook is float valued, the
 * lookup entries and their partial sums are float32 (a 2-bit CQ block is
 * {+/-0.133, +/-0.040}, not the integer {0,+1,-2,-1} of MiCo_Q8x2_MatMul); the
 * per-output accumulator is still one scalar that every reduction tile adds to.
 */

/* Weights per reduction group.  The ABI fixes this at 128. */
#ifndef MICO_CQ_GROUP_SIZE
#define MICO_CQ_GROUP_SIZE 128
#endif

/* Number of 256-entry look-up tables built at once.  Each table decodes one
 * packed weight byte (8/bits activations) into a partial sum.  With the default
 * of 8 the LUT workspace is 8 * 256 * 4 = 8 KiB exactly, independent of the
 * matrix shape; the shipped model needs in_pad/bits*8 = 768/4 = 192 tables for
 * a 2-bit reduction, so tiling is what keeps the kernel on the SoC. */
#ifndef MICO_CQ_LUT_GROUPS
#define MICO_CQ_LUT_GROUPS 8
#endif

/* Output rows reduced against one set of LUTs.  Bounds the per-output float32
 * accumulator to MICO_CQ_OUT_BLOCK values; when `out` exceeds it the LUTs of a
 * group are rebuilt for each output block. */
#ifndef MICO_CQ_OUT_BLOCK
#define MICO_CQ_OUT_BLOCK 128
#endif

/* -------------------------------------------------------------------------
 * Descriptor
 * ---------------------------------------------------------------------- */

typedef struct {
    /* Packed indices, [out, in_pad * bits / 8] bytes, LSB-first bitstream. */
    const qbyte *indices;
    /* fp16 norms, [out, in_pad / group], as raw half-precision bit patterns.
     * May be NULL when norms_f32 is supplied. */
    const uint16_t *norms;
    /* Optional float32 norms; takes precedence over `norms` when non-NULL. */
    const float *norms_f32;
    /* 2^bits centroids, already divided by sqrt(group) as the archive stores
     * them (MiCoCQ.codebook(bits, group)). */
    const float *codebook;
    size_t out;     /* logical rows */
    size_t in;      /* logical reduction length (unpadded) */
    size_t in_pad;  /* padded reduction length, multiple of group */
    size_t group;   /* CQ_GROUP_SIZE */
    qtype bits;     /* 2 or 4 on the fast path; 1..8 via the scalar fallback */
} MiCoCQWeight;

/* -------------------------------------------------------------------------
 * MatMul
 * ---------------------------------------------------------------------- */

/*
 * y[o] = sum_i x[i] * W[o,i] for each of `batch` independent rows.
 *
 *   y      [batch, out] float32 output, fully overwritten
 *   x      [batch, in]  float32 activation; only the first `in` lanes of each
 *                       row are read, the padding lanes are supplied as zero
 *   w      CQ weight descriptor
 *   batch  number of activation rows
 *
 * Uses the LUT kernel for bits 2 and 4 and a scalar fallback otherwise.  The
 * group scale norm*xscale is applied once per (output row, group) after the
 * whole group has been reduced, so the accumulation order is deterministic.
 */
void MiCo_CQ_MatMul(float *y, const float *x, const MiCoCQWeight *w, size_t batch);

/*
 * Raw codebook reductions for one already rotated and quantised activation row:
 *
 *   s[o * ngroups + g] = sum_{k in group g} codebook[idx[o,k]] * xq[k]
 *
 * s has out * (in_pad/group) float32 entries and is fully overwritten.  This is
 * the LUT kernel without the norm*xscale dequantisation; MiCo_CQ_MatMul fuses
 * that step.  xq has in_pad entries.
 */
void MiCo_CQ_CodebookSums(float *s, const int8_t *xq, const MiCoCQWeight *w);

/*
 * Reconstruct the [out, in] float32 matrix W.  Padded columns are not written.
 */
void MiCo_CQ_Dequantize(float *W, const MiCoCQWeight *w);

/* Scalar references, compiled only with -DREF (OPT=ref). */
#ifdef REF
void MiCo_CQ_MatMul_Ref(float *y, const float *x, const MiCoCQWeight *w, size_t batch);
void MiCo_CQ_CodebookSums_Ref(float *s, const int8_t *xq, const MiCoCQWeight *w);
#endif

/* -------------------------------------------------------------------------
 * Primitives
 * ---------------------------------------------------------------------- */

/*
 * Normalised fast Walsh-Hadamard transform of length `n` (power of two),
 * y[i] = sum_j H[i,j] * x[j] with H the Sylvester matrix scaled by
 * 1/sqrt(n).  `y` may alias `x`.  The length-1 transform is the identity.
 */
void MiCo_fwht_f32(float *y, const float *x, size_t n);

/*
 * Unnormalised exact transform in int32, y[i] = sum_j S[i,j] * x[j].
 * Provided so a caller that wants the raw butterfly (no 1/sqrt(n), no
 * rounding) can use a wide enough accumulator.
 */
void MiCo_fwht_i32(int32_t *y, const int8_t *x, size_t n);

/*
 * Normalised transform on int8 with int32 intermediates, rounded to nearest
 * and saturated to [-128, 127].  Requires n <= MICO_CQ_GROUP_SIZE; saturation
 * is a documented limitation of an int8 output, use MiCo_fwht_i32 for exactness.
 */
void MiCo_fwht_i8(int8_t *y, const int8_t *x, size_t n);

/*
 * Per-group symmetric absmax int8 quantisation:
 *
 *   scale[g] = absmax(x[g]) / 127
 *   q[i]     = clamp(round(x[i] / scale[g]), -127, 127)
 *
 * A group whose absmax is exactly zero writes scale 0 and q 0, so the group's
 * contribution is zero for any finite multiplier; MiCo_CQ_MatMul and _Ref agree
 * on that policy.  n need not be a multiple of group: the final group is
 * shorter.  `scale` may be NULL when the caller only wants q, otherwise it must
 * hold at least ceil(n/group) entries.
 */
void MiCo_quant_i8_group(int8_t *q, float *scale, const float *x, size_t n, size_t group);

/* IEEE-754 binary16 to binary32, correct for subnormals, inf and NaN. */
float MiCo_fp16_to_f32(uint16_t h);

#endif // __MICO_CQ_H
