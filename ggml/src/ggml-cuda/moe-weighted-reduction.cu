#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

#include <cstdlib>
#include <cstring>

static const bool baiinf_parity_reduction = []() {
    const char * value = std::getenv("BAIINF_PARITY_REDUCTION");
#if defined(__linux__) && defined(GGML_USE_HIP)
    const bool default_val = true;
#else
    const bool default_val = false;
#endif
    if (!value || value[0] == '\0') { return default_val; }
    if (std::strcmp(value, "0") == 0) { return false; }
    if (std::strcmp(value, "1") == 0) { return true; }
    GGML_LOG_WARN("BAIINF_PARITY_REDUCTION must be 0 or 1, got '%s'; using default %d\n", value, (int) default_val);
    return default_val;
}();

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T, bool minicpm5_rounding>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used,
                                              const bool    columns_first) {
    const int64_t token = columns_first ? blockIdx.y : blockIdx.x;
    const int64_t col   = (int64_t) (columns_first ? blockIdx.x : blockIdx.y) * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum;
    if constexpr (minicpm5_rounding) {
        // separate roundings keep the result bit-identical to the unfused mul + add chain
        float v0 = ggml_cuda_cast<float>(experts[first_row * n_embd + col]);
        if (expert_scale != nullptr) {
            v0 = __fmul_rn(v0, first_scale);
        }
        sum = __fmul_rn(v0, weights[first_row]);

        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            float         v     = ggml_cuda_cast<float>(experts[row * n_embd + col]);
            if (expert_scale != nullptr) {
                v = __fmul_rn(v, scale);
            }
            sum = __fadd_rn(sum, __fmul_rn(v, weights[row]));
        }
    } else {
        sum = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
        }
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          bool          columns_first,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const int64_t n_col_blocks = (n_embd + threads - 1) / threads;
    const dim3 blocks(columns_first ? n_col_blocks : n_tokens, columns_first ? n_tokens : n_col_blocks, 1);
    if (n_expert_used == 16) {
        moe_weighted_reduction<T, true>
            <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, columns_first);
    } else {
        moe_weighted_reduction<T, false>
            <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, columns_first);
    }
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    bool columns_first = false;
#if defined(GGML_USE_HIP)
#if defined(__linux__)
    constexpr int64_t max_tokens = 2048;
#else
    constexpr int64_t max_tokens = 1024;
#endif
    columns_first = baiinf_parity_reduction && experts->type == GGML_TYPE_F32 &&
        ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 &&
        experts->ne[0] == 2048 && (experts->ne[1] == 8 || experts->ne[1] == 16) && experts->ne[2] >= 33 &&
        experts->ne[2] <= max_tokens && experts->ne[3] == 1 &&
        weights->ne[0] == 1 && weights->ne[1] == experts->ne[1] && weights->ne[2] == experts->ne[2] && weights->ne[3] == 1 &&
        (!expert_scale || ggml_are_same_shape(expert_scale, weights)) &&
        dst->ne[0] == 2048 && dst->ne[1] == experts->ne[2] && dst->ne[2] == 1 && dst->ne[3] == 1;
#else
    GGML_UNUSED(baiinf_parity_reduction);
#endif

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, columns_first, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, columns_first, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
