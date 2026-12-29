#ifndef __MICO_QNN_H
#define __MICO_QNN_H

#include "mico_nn.h"
#include "qtypes.h"

/* Default (including OPT=bncfu): ordinary raw INT8 W[N,K].
 * Only TARGET=vexii_soc OPT=bncfu BNCFU_INT8_MATMUL=1 selects the packed
 * BNCFU override: x is raw INT8 [M,K]; w->shape remains logical [N,K],
 * but w->data MUST be Python-prepacked (bits=8, matching VLEN, aligned/padded).
 * BNCFU_WITH_Q2=1 selects bncfu-radix4-v1; 0 selects bncfu-ternary3-v1 for
 * Q1.58-only hardware. No runtime packing/allocation or raw-weight fallback.
 * BNCFU_Q8 controls activation quantization, not this MatMul selection.
 * Other targets and MiCo_Q8_MatMul_Ref continue to consume ordinary INT8 W.
 */
void MiCo_Q8_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
// Signed unpacked INT8, one query, rows of dim bytes at keys + row*stride_bytes.
// Write rows INT32 dots, without scales or bias. Output must not alias inputs.
// No padding or alignment required; nonempty keys must have stride_bytes >= dim.
void MiCo_Q8_MatVecStrided(int32_t *out, const int8_t *q, const int8_t *keys,
                          size_t rows, size_t dim, size_t stride_bytes);
void MiCo_Q4_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q2_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q1_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q8x4_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q8x2_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q8x1_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q4x2_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q4x1_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q2x1_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q4x8_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q2x8_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q2x4_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q1x8_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q1x4_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q1x2_MatMul(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

// Reference implementations for testing
#ifdef REF
void MiCo_Q8_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q4_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q2_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q1_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q8x4_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q8x2_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q8x1_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q4x2_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q4x1_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q2x1_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q4x8_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q2x8_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q2x4_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);

void MiCo_Q1x8_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q1x4_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
void MiCo_Q1x2_MatMul_Ref(int32_t *O, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w);
#endif

// Helper Macros
#define SIGN_EXTEND_TO_INT8(x, n) ((int8_t)((x) << (8-(n))) >> (8-(n)))
#define TWO_BIT_TO_INT8(x) ((x)==1 ? 1 : ((x)== 2 ? -2 : ((x)==3? -1 : 0)))
#define BIT_TO_INT8(x) ((x) ? -1 : 1)
#define AMUX_2BIT(w, a) ((w)==1? (a) : ((w)==2? -((a) << 1) : ((w)==3? -(a) : 0)))
#define AMUX_1BIT(w, a) ((w)? -(a) : (a))
#define EXTRACT_BIT(w, i) (((w) >> (i)) & 0x01)
#define EXTRACT_2BIT(w, i) (((w) >> (2 * (i))) & 0x03)
#define EXTRACT_4BIT(w, i) (((w) >> (4 * (i))) & 0x0F)

#endif // __MICO_QNN_H