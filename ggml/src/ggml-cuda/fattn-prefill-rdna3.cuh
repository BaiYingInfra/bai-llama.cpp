#pragma once

#include "common.cuh"
#include "common-context.cuh"

// Flash attention for head size 128 with 16 query heads per KV head on RDNA3 WMMA (gfx1100/gfx1151), over q8_0
// K and V read directly. Prefill only (>=192 tokens). See fattn-prefill-rdna3.cu. GGML_CUDA_PP_ATTN_RDNA3=0 kills it.

bool ggml_cuda_flash_attn_ext_prefill_rdna3_applies(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_prefill_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
