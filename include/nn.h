#ifndef __NN_H
#define __NN_H

#include <stdint.h>
#include <math.h>
#include <malloc.h>
#ifdef RISCV_VEXII
#include "sim_stdlib.h"
#else
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#endif

#define FLOAT_MAX 1e10
#ifndef MICO_ALIGN
#define MICO_ALIGN 4
#endif

#ifdef USE_ALT_LAYOUT
// NHWC Layout: N, H, W, C
// Access: (n, c, h, w) -> n*H*W*C + h*W*C + w*C + c
#define OFFSET_4D(n, c, h, w, N, C, H, W) ((n) * (H) * (W) * (C) + (h) * (W) * (C) + (w) * (C) + (c))
#else
// NCHW Layout: N, C, H, W
// Access: (n, c, h, w) -> n*C*H*W + c*H*W + h*W + w
#define OFFSET_4D(n, c, h, w, N, C, H, W) ((n) * (C) * (H) * (W) + (c) * (H) * (W) + (h) * (W) + (w))
#endif

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)

#define INCLUDE_FILE(section, filename, symbol) __asm__ (\
    ".section "#section"\n"                   /* Change section */\
    ".balign "TOSTRING(MICO_ALIGN)"\n"        /* Word alignment using MICO_ALIGN */\
    ".global "#symbol"_start\n"               /* Export the object start address */\
    ".global "#symbol"_data\n"                /* Export the object address */\
    #symbol"_start:\n"                        /* Define the object start address label */\
    #symbol"_data:\n"                         /* Define the object label */\
    ".incbin \""filename"\"\n"                /* Import the file */\
    ".global "#symbol"_end\n"                 /* Export the object end address */\
    #symbol"_end:\n"                          /* Define the object end address label */\
    ".balign "TOSTRING(MICO_ALIGN)"\n"        /* Word alignment using MICO_ALIGN */\
    ".section \".text\"\n")  
    
typedef struct {
    float *data;
} Tensor0D_F32; // Scalar

typedef struct{
    size_t shape[1];
    float *data;
} Tensor1D_F32; // 1-D Tensor

typedef struct{
    size_t shape[2];
    float *data;
} Tensor2D_F32; // 2-D Tensor

typedef struct{
    size_t shape[3];
    float *data;
} Tensor3D_F32; // 3-D Tensor

typedef struct{
    size_t shape[4];
    float *data;
} Tensor4D_F32; // 3-D Tensor

// Connection Macro
#define MiCo_CONNECT(y, x) (y)->data = (x)->data;
// Linear/Dense Functions
void MiCo_linear_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x, 
    const Tensor2D_F32 *weight, const Tensor1D_F32 *bias);
void MiCo_linear3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x,
    const Tensor2D_F32 *weight, const Tensor1D_F32 *bias);

// Convolution Functions
void MiCo_conv2d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, 
    const Tensor4D_F32* weight, const Tensor1D_F32* bias, 
    const size_t stride, const size_t padding, const size_t dilation, const size_t groups);

void MiCo_im2col_conv2d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, 
    const Tensor4D_F32* weight, const Tensor1D_F32* bias, 
    const size_t stride, const size_t padding, const size_t dilation, const size_t groups);

// 1D Convolution Functions
void MiCo_conv1d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, 
    const Tensor3D_F32* weight, const Tensor1D_F32* bias, 
    const size_t stride, const size_t padding, const size_t dilation, const size_t groups);

// Adding Functions
void MiCo_add2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x1, const Tensor2D_F32 *x2);
void MiCo_add3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x1, const Tensor3D_F32 *x2);
void MiCo_add4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x1, const Tensor4D_F32 *x2);

// Multiply Functions
void MiCo_mul2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x1, const Tensor2D_F32 *x2);

// Pooling Functions
void MiCo_avgpool4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, 
    const size_t k_size, const size_t stride, const size_t padding);
void MiCo_maxpool4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, 
    const size_t k_size, const size_t stride, const size_t padding);
void MiCo_adaptive_avgpool4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, 
    const size_t s);

// 1D Pooling Functions
void MiCo_avgpool3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, 
    const size_t k_size, const size_t stride, const size_t padding);
void MiCo_maxpool3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, 
    const size_t k_size, const size_t stride, const size_t padding);
void MiCo_adaptive_avgpool3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, 
    const size_t s);

// ReLU Functions
void MiCo_relu2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x);
void MiCo_relu3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x);
void MiCo_relu4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x);

void MiCo_relu62d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x);
void MiCo_relu64d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x);

// Flatten Functions
void MiCo_flatten2d_f32(Tensor2D_F32 *y, const Tensor4D_F32 *x);

// Concat Functions
void MiCo_concat4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x1, const Tensor4D_F32 *x2);
void MiCo_concat3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x1, const Tensor3D_F32 *x2);
void MiCo_concat2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x1, const Tensor2D_F32 *x2);

// Arg Functions
void MiCo_argmax2d_f32(size_t *idx, const Tensor2D_F32 *x);

// BatchNorm Functions
void MiCo_batchnorm2d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, 
    const Tensor1D_F32 *weight, Tensor1D_F32 *bias, 
    Tensor1D_F32 *mean, const Tensor1D_F32 *var, 
    const float eps);

// Simple RMSNorm Functions
void MiCo_simple_rmsnorm2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x);
void MiCo_simple_rmsnorm3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x);
void MiCo_simple_rmsnorm4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x);
void MiCo_rmsnorm2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x, 
    const Tensor1D_F32 *weight, const float eps);
// Needle 3 zero-centred RMSNorm: y = (1 + scale) * x / sqrt(mean(x^2) + eps).
// A NULL `scale` means scale is zero.  Distinct from MiCo_rmsnorm2d_f32.
void MiCo_zcrmsnorm2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x,
    const Tensor1D_F32 *scale, const float eps);
void MiCo_layernorm2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x,
    const Tensor1D_F32 *weight, const Tensor1D_F32 *bias,
    const size_t normalized_dim, const float eps);
void MiCo_layernorm3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x,
    const Tensor1D_F32 *weight, const Tensor1D_F32 *bias,
    const size_t normalized_dim, const float eps);

// Channel Shuffle Functions (for ShuffleNet)
void MiCo_channel_shuffle(Tensor4D_F32 *y, const Tensor4D_F32 *x, 
    const size_t channels, const size_t groups);

// Layout Conversion Functions
void MiCo_NHWC2NCHW_flatten_f32(Tensor2D_F32 *y, const Tensor4D_F32 *x);
void MiCo_view3d4d_f32(Tensor4D_F32 *y, const Tensor3D_F32 *x);
void MiCo_flatten3d_f32(Tensor3D_F32 *y, const Tensor4D_F32 *x);
void MiCo_transpose3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, const size_t dim0, const size_t dim1);
void MiCo_transpose4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, const size_t dim0, const size_t dim1);
void MiCo_repeat3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x,
    const size_t rep0, const size_t rep1, const size_t rep2);
void MiCo_getitem3d_to2d_f32(Tensor2D_F32 *y, const Tensor3D_F32 *x, const size_t index1);
void MiCo_getitem3d_prefix_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x);

// Mean reduction (keepdim=False)
void MiCo_mean1d_f32(Tensor1D_F32 *y, const Tensor2D_F32 *x, const size_t dim);
void MiCo_mean2d_f32(Tensor2D_F32 *y, const Tensor3D_F32 *x, const size_t dim);
void MiCo_mean3d_f32(Tensor3D_F32 *y, const Tensor4D_F32 *x, const size_t dim);

// Mean reduction (keepdim=True)
void MiCo_meankp2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x, const size_t dim);
void MiCo_meankp3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, const size_t dim);
void MiCo_im2word(Tensor3D_F32 *y, const Tensor4D_F32 *x, const size_t patch);
void MiCo_kwt_patch_extract_f32(Tensor3D_F32 *y, const Tensor4D_F32 *x,
    const size_t patch_h, const size_t patch_w);
void MiCo_kwt_patch_embedding_f32(Tensor3D_F32 *y, const Tensor4D_F32 *x,
    const Tensor2D_F32 *weight, const Tensor1D_F32 *bias,
    const size_t patch_h, const size_t patch_w);

void __NCHW_to_NHWC_inplace(float* data, const size_t N, const size_t C, 
    const size_t H, const size_t W);
void __NHWC_to_NCHW_inplace(float* data, const size_t N, const size_t C, 
    const size_t H, const size_t W);

// Utility Functions
void MiCo_print_tensor2d_f32(const Tensor2D_F32 *x);
void MiCo_print_tensor3d_f32(const Tensor3D_F32 *x);
void MiCo_print_tensor4d_f32(const Tensor4D_F32 *x);

// Allocate Functions
void* MiCo_alloc(const size_t size, const int align);
void MiCo_free(void *ptr);

// MatMul Functions
void MiCo_MatMul_f32(float* y, const float* x, const float* w, 
    const size_t m, const size_t n, const size_t p);

// Test Functions
void MiCo_assert(const int condition, const char *message);

// Im2Col Functions
float im2col_get_pixel(float *im, int height, int width,
                        int row, int col, int channel, int pad);
void MiCo_im2col(float *data_im,
     int channels,  int height,  int width,
     int ksize,  int stride, int pad, float *data_col);
void im2col_T(float *data_im,
     int channels,  int height,  int width,
     int ksize,  int stride, int pad, float *data_col);

void im2col_block_T(const float* data_im, const int channels,
   const int height, const int width, const int kernel_size,
   const int stride, const int pad, float* data_col,
   const int row_offset, const int num_rows, const int out_width);
   
void im2col_block_T_aligned(const float* data_im, const int channels,
    const int height, const int width, const int kernel_size,
    const int stride, const int pad, float* data_col,
    const int row_offset, const int num_rows, const int out_width);

// Im2Col for NHWC input layout
void im2col_block_T_NHWC(const float* data_im, const int channels,
    const int height, const int width, const int kernel_size,
    const int stride, const int pad, float* data_col,
    const int row_offset, const int num_rows, const int out_width);

// Im2Col for NHWC input layout with grouped convolution support
void im2col_block_T_NHWC_grouped(const float* data_im, const int channels_per_group,
    const int total_channels, const int height, const int width,
    const int kernel_size, const int stride, const int pad, float* data_col,
    const int row_offset, const int num_rows, const int out_width);

// Multi-Head Attention Functions
typedef struct MHA_Config
{
    int n_heads;             // number of attention heads
    int head_size;           // size of each head
    int kv_dim;              // key-value dimension
    int kv_mul;              // kv multiplier for GQA
    int seq_len;             // sequence length
} MiCo_MHA_Config;

#ifndef MICO_LLAMA_KV_GROUP_SIZE
#define MICO_LLAMA_KV_GROUP_SIZE 32
#endif

#define MICO_LLAMA_KV_PACKED_GROUP_BYTES(head_size) \
    (((size_t)MICO_LLAMA_KV_GROUP_SIZE * (size_t)(head_size) + 3) / 4)

#if defined(KIVI_BNCFU_INT8_BDOT)
#ifndef VLEN
#define VLEN 256
#endif
#define MICO_LLAMA_KV_BNCFU_BYTES (VLEN / 8)
#define MICO_LLAMA_KV_BNCFU_Q8_ELEMS (VLEN / 8)
#define MICO_LLAMA_KV_BNCFU_Q2_FULL_ELEMS (MICO_LLAMA_KV_BNCFU_Q8_ELEMS * 4)
#define MICO_LLAMA_KV_BNCFU_HEAD_CHUNKS(head_size) \
    (((size_t)(head_size) + MICO_LLAMA_KV_BNCFU_Q2_FULL_ELEMS - 1) / MICO_LLAMA_KV_BNCFU_Q2_FULL_ELEMS)
#define MICO_LLAMA_KV_BNCFU_GROUP_CHUNKS \
    (((size_t)MICO_LLAMA_KV_GROUP_SIZE + MICO_LLAMA_KV_BNCFU_Q8_ELEMS - 1) / MICO_LLAMA_KV_BNCFU_Q8_ELEMS)
#define MICO_LLAMA_KV_BNCFU_K_GROUP_BYTES(head_size) \
    ((size_t)MICO_LLAMA_KV_GROUP_SIZE * MICO_LLAMA_KV_BNCFU_HEAD_CHUNKS(head_size) * MICO_LLAMA_KV_BNCFU_BYTES)
#define MICO_LLAMA_KV_BNCFU_V_GROUP_BYTES(head_size) \
    ((((size_t)(head_size) + 3) / 4) * 4 * MICO_LLAMA_KV_BNCFU_GROUP_CHUNKS * MICO_LLAMA_KV_BNCFU_BYTES)
#endif

void MiCo_multihead_attention_f32(
    Tensor2D_F32* output,           // [n_heads, head_size] - output buffer
    const Tensor2D_F32* query,     // [n_heads, head_size] - query vectors
    float* key_cache,        // key cache buffer
    float* value_cache,      // value cache buffer
    float* att_buffer,             // [n_heads, seq_len] - attention scores buffer
    const int pos,                 // current position
    const MiCo_MHA_Config* cfg     // MHA configuration
);

void MiCo_multihead_attention_f32_kv8(
    Tensor2D_F32* output,           // [n_heads, head_size] - output buffer
    const Tensor2D_F32* query,     // [n_heads, head_size] - query vectors
    int8_t* key_cache,        // key cache buffer
    int8_t* value_cache,      // value cache buffer
    float* key_scales,       // key scales buffer
    float* value_scales,     // value scales buffer
    float* att_buffer,             // [n_heads, seq_len] - attention scores buffer
    const int pos,                 // current position
    const MiCo_MHA_Config* cfg     // MHA configuration
);

void MiCo_llama_pack_kv_group_q2t(
    const float* key_cache,        // [MICO_LLAMA_KV_GROUP_SIZE, kv_dim] FP32 group key cache
    const float* value_cache,      // [MICO_LLAMA_KV_GROUP_SIZE, kv_dim] FP32 group value cache
    int8_t* key_cache_q2t,         // [n_groups, n_kv_heads, packed_group_bytes]
    int8_t* value_cache_q2t,       // [n_groups, n_kv_heads, packed_group_bytes]
    float* key_scales,             // [n_groups, n_kv_heads, head_size]
    float* value_scales,           // [n_groups, n_kv_heads, MICO_LLAMA_KV_GROUP_SIZE]
    const int group_id,
    const MiCo_MHA_Config* cfg
);

void MiCo_llama_kivi_attention_f32(
    Tensor2D_F32* output,           // [n_heads, head_size] - output buffer
    const Tensor2D_F32* query,      // [n_heads, head_size] - query vectors
    const float* key_cache,         // [MICO_LLAMA_KV_GROUP_SIZE, kv_dim] FP32 current-group key cache
    const float* value_cache,       // [MICO_LLAMA_KV_GROUP_SIZE, kv_dim] FP32 current-group value cache
    const int8_t* key_cache_q2t,    // historical packed q2t key cache
    const int8_t* value_cache_q2t,  // historical packed q2t value cache
    const float* key_scales,        // [n_groups, n_kv_heads, head_size]
    const float* value_scales,      // [n_groups, n_kv_heads, MICO_LLAMA_KV_GROUP_SIZE]
    float* att_buffer,              // [n_heads, seq_len] - attention scores buffer
    const int pos,
    const MiCo_MHA_Config* cfg
);

#if defined(KIVI_BNCFU_INT8_BDOT)
void MiCo_llama_pack_kv_group_q2t_bncfu(
    const float* key_cache,
    const float* value_cache,
    int8_t* key_cache_q2t,
    int8_t* value_cache_q2t,
    float* key_scales,
    float* value_scales,
    int8_t* key_cache_bdot,
    int8_t* value_cache_bdot,
    const int group_id,
    const MiCo_MHA_Config* cfg
);

void MiCo_llama_kivi_attention_f32_bncfu(
    Tensor2D_F32* output,
    const Tensor2D_F32* query,
    const float* key_cache,
    const float* value_cache,
    const int8_t* key_cache_q2t,
    const int8_t* value_cache_q2t,
    const float* key_scales,
    const float* value_scales,
    const int8_t* key_cache_bdot,
    const int8_t* value_cache_bdot,
    float* att_buffer,
    const int pos,
    const MiCo_MHA_Config* cfg
);
#endif

// Softmax Function
void softmax(float* x, int size);
void MiCo_softmax2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x, const int dim);
void MiCo_softmax3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, const int dim);
void MiCo_softmax4d_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, const int dim);

// Tensor Scalar Divide
void MiCo_div2d_scalar_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x, const float scalar);
void MiCo_div3d_scalar_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x, const float scalar);
void MiCo_div4d_scalar_f32(Tensor4D_F32 *y, const Tensor4D_F32 *x, const float scalar);

// GELU
void MiCo_gelu2d_f32(Tensor2D_F32 *y, const Tensor2D_F32 *x);
void MiCo_gelu3d_f32(Tensor3D_F32 *y, const Tensor3D_F32 *x);

// ViT Attention kernels
void MiCo_linear_attention_f32(
    Tensor4D_F32 *y,
    const Tensor4D_F32 *q,
    const Tensor4D_F32 *k,
    const Tensor4D_F32 *v,
    const float eps
);

void MiCo_kivi_linear_attention(
    Tensor4D_F32 *y,
    const Tensor4D_F32 *q,
    const Tensor4D_F32 *k,
    const Tensor4D_F32 *v,
    const float eps
);

void MiCo_ViT_attention_f32(
    Tensor4D_F32 *y,
    const Tensor4D_F32 *q,
    const Tensor4D_F32 *k,
    const Tensor4D_F32 *v,
    const float scale
);

void MiCo_einsum_bkn_bnd_bd_f32(
    Tensor2D_F32 *y,
    const Tensor3D_F32 *a,
    const Tensor3D_F32 *x
);

// KIVI Attention (1.58-bit ternary KV quantization)
void MiCo_ViT_kivi_attention_f32(
    Tensor4D_F32 *y,
    const Tensor4D_F32 *q,
    const Tensor4D_F32 *k,
    const Tensor4D_F32 *v,
    const float scale
);

#endif // __NN_H
