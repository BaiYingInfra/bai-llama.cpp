#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "fattn-common.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#if defined(GGML_USE_HIP)

// Dual-Head Contiguous GQA16 WMMA Decode Kernel for RDNA3 / RDNA3.5 (gfx11xx, Wave32).
// Targets DKQ == 128, DV == 128, n_head == 32, n_head_kv == 2, F16 K/V in ggml's
// interleaved layout (nb[2] == 256 B head stride, nb[1] == 512 B token stride).
//
// Why this matters on Radeon 8060S (LPDDR5X-8000 UMA):
//   - Reading a single interleaved KV head skips 256 B every 512 B, halving DRAM
//     throughput (~119 GB/s vs ~233 GB/s contiguous).
//   - Reading K/V in 8-head Q groups (ncols2 == 8) reads every KV head twice across
//     separate workgroups, adding ~14% GL2C misses and phase-drift latency spikes.
//   - Processing BOTH KV heads (all 32 Q heads) inside one workgroup converts every
//     global K and V load into 100% contiguous 512 B/token coalesced uint4 streams,
//     reads every byte of K/V once, keeps VKQ accumulators in FP32 via native
//     16x16x16 WMMA, and handles NQ = 1..4 (single-token AR + speculative verify)
//     in a single pass over the KV cache.

template <int NQ, bool HAS_MASK>
__launch_bounds__((NQ <= 2 ? 128 : 256), (NQ <= 2 ? 2 : 1))
static __global__ void flash_attn_hip_gqa16_dual_head_wmma(
        const float * __restrict__ Q,
        const uint4 * __restrict__ K_u4,
        const uint4 * __restrict__ V_u4,
        const half  * __restrict__ mask,
        float       * __restrict__ dst_parts,
        float2      * __restrict__ dst_meta,
        const int   n_kv,
        const int   s01,     // Q stride along ne[1] (query token) in floats
        const int   s02,     // Q stride along ne[2] (query head)  in floats
        const int   s31,     // mask stride along ne[1] in halfs
        const float scale) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;
    using floatx8_t = __attribute__((ext_vector_type(8))) float;

    constexpr int TILE_K         = 32;
    constexpr int NWARPS         = (NQ <= 2) ? 4 : 8;
    constexpr int NTHREADS       = NWARPS * 32;
    constexpr int TOKS_PER_SWEEP = NTHREADS / 32;
    constexpr int N_LD           = TILE_K / TOKS_PER_SWEEP;

    const int warp   = threadIdx.y;
    const int lane   = threadIdx.x;
    const int tid    = warp * 32 + lane;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;

    const int split    = blockIdx.x;
    const int n_splits = gridDim.x;
    const int n_tiles  = n_kv / TILE_K;
    const int tile_beg = (int)((int64_t)split * n_tiles / n_splits);
    const int tile_end = (int)((int64_t)(split + 1) * n_tiles / n_splits);

    const int q_idx   = (NQ == 1) ? 0 : (warp >> 1);
    const int kv_h    = (NQ == 1) ? (warp >> 1) : (warp & 1);
    const int sub_tok = (NQ == 1) ? (warp & 1) : 0;
    const bool active_warp = (q_idx < NQ);

    if (tile_beg >= tile_end) {
        if (active_warp && sub_tok == 0 && half_w == 0) {
            const int h = kv_h * 16 + lane16;
            const int j_unrolled = (q_idx * 32 + h) * n_splits + split;
            dst_meta[j_unrolled] = make_float2(-FLT_MAX / 2.0f, 0.0f);
            float * dst_p = dst_parts + (size_t)j_unrolled * 128;
            for (int d = 0; d < 128; ++d) {
                dst_p[d] = 0.0f;
            }
        }
        return;
    }

    // 16 KiB XOR-swizzled KV staging + NQ*8 KiB FP16 Q staging (exact 32 KiB for NQ==2).
    // Mask is read directly into wave registers (1 lane per key), avoiding LDS overhead and NaN/Inf leaks.
    __shared__ uint4 s_kv[2][TILE_K][16];
    __shared__ uint4 s_q[NQ][32][16];

    // Cooperatively load & scale Q into LDS as FP16 (handles arbitrary s01, s02).
    for (int idx = tid; idx < NQ * 32 * 16; idx += NTHREADS) {
        const int col = idx & 15;
        const int h   = (idx >> 4) & 31;
        const int q   = idx >> 9;
        const float * qp = Q + (size_t)q * s01 + (size_t)h * s02 + col * 8;
        const float4 v0 = *reinterpret_cast<const float4 *>(qp + 0);
        const float4 v1 = *reinterpret_cast<const float4 *>(qp + 4);
        _Float16 buf[8] = {
            (_Float16)(v0.x * scale), (_Float16)(v0.y * scale),
            (_Float16)(v0.z * scale), (_Float16)(v0.w * scale),
            (_Float16)(v1.x * scale), (_Float16)(v1.y * scale),
            (_Float16)(v1.z * scale), (_Float16)(v1.w * scale),
        };
        s_q[q][h][col ^ (h & 7)] = *reinterpret_cast<const uint4 *>(buf);
    }
    __syncthreads();

    floatx8_t VKQ[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        VKQ[c] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float kq_max = -FLT_MAX / 2.0f;
    float kq_sum = 0.0f;

    const int ld_tok0 = tid >> 5;
    const int ld_u4   = tid & 31;
    const int ld_h    = ld_u4 >> 4;
    const int ld_col  = ld_u4 & 15;

    const int h_q   = kv_h * 16 + lane16;
    const int swz_q = h_q & 7;

    constexpr int NT_W = (NQ == 1) ? 1 : (TILE_K / 16);

    for (int tile = tile_beg; tile < tile_end; ++tile) {
        const int t0 = tile * TILE_K;

        // 1. Contiguous 512 B/token K load into LDS (both KV heads simultaneously).
#pragma unroll
        for (int r0 = 0; r0 < TILE_K; r0 += TOKS_PER_SWEEP) {
            const int row = r0 + ld_tok0;
            s_kv[ld_h][row][ld_col ^ (row & 7)] = K_u4[(size_t)(t0 + row) * 32 + ld_u4];
        }
        uint32_t vis_mask = 0xFFFFFFFFu;
        float    m_lane   = 0.0f;
        bool     has_bias = false;
        if constexpr (HAS_MASK) {
            if (active_warp) {
                const uint16_t mv = *reinterpret_cast<const uint16_t *>(mask + (size_t)q_idx * s31 + t0 + lane);
                const bool see = (mv != 0xFC00u); // -inf marks masked keys
                if (see) {
                    m_lane = __half2float(mask[(size_t)q_idx * s31 + t0 + lane]);
                }
                vis_mask = (uint32_t) ggml_cuda_ballot(see);
                has_bias = __any(m_lane != 0.0f);
            }
        }
        __syncthreads();

        // 2. KQ = K @ Q via native RDNA3 16x16x16 FP16->FP32 WMMA.
        floatx8_t KQ[NT_W];
        if (active_warp) {
#pragma unroll
            for (int it = 0; it < NT_W; ++it) {
                KQ[it] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                const int row_k = (NQ == 1 ? sub_tok * 16 : it * 16) + lane16;
                const int swz_k = row_k & 7;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    halfx16_t a_frag;
                    halfx16_t b_frag;
                    uint4 * ap = reinterpret_cast<uint4 *>(&a_frag);
                    uint4 * bp = reinterpret_cast<uint4 *>(&b_frag);
                    ap[0] = s_kv[kv_h][row_k][(c * 2 + 0) ^ swz_k];
                    ap[1] = s_kv[kv_h][row_k][(c * 2 + 1) ^ swz_k];
                    bp[0] = s_q[q_idx][h_q][(c * 2 + 0) ^ swz_q];
                    bp[1] = s_q[q_idx][h_q][(c * 2 + 1) ^ swz_q];
                    KQ[it] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, KQ[it]);
                }
            }
        }
        __syncthreads();

        // 3. Issue contiguous V global loads into registers BEFORE softmax to hide DRAM latency.
        uint4 v_reg[N_LD];
#pragma unroll
        for (int idx = 0; idx < N_LD; ++idx) {
            const int row = idx * TOKS_PER_SWEEP + ld_tok0;
            v_reg[idx] = V_u4[(size_t)(t0 + row) * 32 + ld_u4];
        }

        // 4. Online softmax in registers + single shfl_xor(16) across half-waves.
        halfx16_t P_frag[NT_W];
        if (active_warp) {
            float new_max = kq_max;
#pragma unroll
            for (int it = 0; it < NT_W; ++it) {
                const int base_t = (NQ == 1 ? sub_tok * 16 : it * 16);
                if constexpr (HAS_MASK) {
                    const uint32_t sub = (vis_mask >> base_t) & 0xFFFFu;
                    if (sub == 0xFFFFu && !has_bias) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            new_max = fmaxf(new_max, KQ[it][r]);
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int key_in_16 = 2 * r + half_w;
                            const float b = __shfl(m_lane, base_t + key_in_16, 32);
                            const float val = ((sub >> key_in_16) & 1u) ? (KQ[it][r] + b) : -INFINITY;
                            KQ[it][r] = val;
                            new_max = fmaxf(new_max, val);
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        new_max = fmaxf(new_max, KQ[it][r]);
                    }
                }
            }
            new_max = fmaxf(new_max, __shfl_xor(new_max, 16, 32));

            const float scale_old = expf(kq_max - new_max);
            kq_max = new_max;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    VKQ[c][r] *= scale_old;
                }
            }
            kq_sum *= scale_old;

            float local_sum = 0.0f;
#pragma unroll
            for (int it = 0; it < NT_W; ++it) {
                _Float16 my_p[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float e = expf(KQ[it][r] - new_max);
                    local_sum += e;
                    my_p[r] = (_Float16)e;
                }
                uint32_t my_u32[4];
                uint32_t ot_u32[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t lo = *reinterpret_cast<const uint16_t *>(&my_p[2 * j + 0]);
                    const uint16_t hi = *reinterpret_cast<const uint16_t *>(&my_p[2 * j + 1]);
                    my_u32[j] = ((uint32_t)hi << 16) | (uint32_t)lo;
                    ot_u32[j] = __shfl_xor(my_u32[j], 16, 32);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t ev = (half_w == 0) ? my_u32[j] : ot_u32[j];
                    const uint32_t od = (half_w == 0) ? ot_u32[j] : my_u32[j];
                    const uint16_t t0h = ev & 0xFFFFu;
                    const uint16_t t1h = od & 0xFFFFu;
                    const uint16_t t2h = ev >> 16;
                    const uint16_t t3h = od >> 16;
                    P_frag[it][4 * j + 0] = *reinterpret_cast<const _Float16 *>(&t0h);
                    P_frag[it][4 * j + 1] = *reinterpret_cast<const _Float16 *>(&t1h);
                    P_frag[it][4 * j + 2] = *reinterpret_cast<const _Float16 *>(&t2h);
                    P_frag[it][4 * j + 3] = *reinterpret_cast<const _Float16 *>(&t3h);
                }
            }
            local_sum += __shfl_xor(local_sum, 16, 32);
            kq_sum += local_sum;
        }

        // 5. Store prefetched V into LDS.
#pragma unroll
        for (int idx = 0; idx < N_LD; ++idx) {
            const int row = idx * TOKS_PER_SWEEP + ld_tok0;
            s_kv[ld_h][row][ld_col ^ (row & 7)] = v_reg[idx];
        }
        __syncthreads();

        // 6. VKQ += V^T @ P (FP32 accumulation via RDNA3 WMMA).
        if (active_warp) {
#pragma unroll
            for (int it = 0; it < NT_W; ++it) {
                const int base_t = (NQ == 1 ? sub_tok * 16 : it * 16);
                const uint32_t sub = HAS_MASK ? ((vis_mask >> base_t) & 0xFFFFu) : 0xFFFFu;
                if constexpr (HAS_MASK) {
                    if (sub == 0u) {
                        continue;
                    }
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col_u4 = c * 2 + (lane16 >> 3);
                    const int sub_h  = lane16 & 7;
                    halfx16_t v_frag;
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if constexpr (HAS_MASK) {
                            if (sub != 0xFFFFu && !((sub >> k) & 1u)) {
                                v_frag[k] = (_Float16) 0.0f;
                                continue;
                            }
                        }
                        const int row = base_t + k;
                        const _Float16 * vp = reinterpret_cast<const _Float16 *>(&s_kv[kv_h][row][col_u4 ^ (row & 7)]);
                        v_frag[k] = vp[sub_h];
                    }
                    VKQ[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v_frag, P_frag[it], VKQ[c]);
                }
            }
        }
        __syncthreads();
    }

    // 7. Write partial results (matching flash_attn_combine_results<128> layout).
    if constexpr (NQ == 1) {
        float * s_vkq = reinterpret_cast<float *>(s_kv); // 4096 floats = 2*16*128 exact!
        __shared__ float2 s_meta[2][16];
        if (sub_tok == 1) {
            if (half_w == 0) {
                s_meta[kv_h][lane16] = make_float2(kq_max, kq_sum);
            }
            float * dst_s = s_vkq + (kv_h * 16 + lane16) * 128;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    dst_s[c * 16 + 2 * r + half_w] = VKQ[c][r];
                }
            }
        }
        __syncthreads();

        if (sub_tok == 0) {
            const float2 m1   = s_meta[kv_h][lane16];
            const float m_new = fmaxf(kq_max, m1.x);
            const float sc0   = expf(kq_max - m_new);
            const float sc1   = expf(m1.x   - m_new);
            const float sum_new = sc0 * kq_sum + sc1 * m1.y;
            const int h = kv_h * 16 + lane16;
            const int j_unrolled = h * n_splits + split;
            if (n_splits == 1) {
                float * dst_p = dst_parts + (size_t)h * 128;
                const float * src_s = s_vkq + h * 128;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int d = c * 16 + 2 * r + half_w;
                        dst_p[d] = fattn_normalize(sc0 * VKQ[c][r] + sc1 * src_s[d], sum_new);
                    }
                }
            } else {
                if (half_w == 0) {
                    dst_meta[j_unrolled] = make_float2(m_new, sum_new);
                }
                const float * src_s = s_vkq + h * 128;
                float * dst_p = dst_parts + (size_t)j_unrolled * 128;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int d = c * 16 + 2 * r + half_w;
                        dst_p[d] = sc0 * VKQ[c][r] + sc1 * src_s[d];
                    }
                }
            }
        }
    } else if (active_warp) {
        const int h = kv_h * 16 + lane16;
        if (n_splits == 1) {
            float * dst_p = dst_parts + (size_t)(q_idx * 32 + h) * 128;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    dst_p[c * 16 + 2 * r + half_w] = fattn_normalize(VKQ[c][r], kq_sum);
                }
            }
        } else {
            const int j_unrolled = (q_idx * 32 + h) * n_splits + split;
            if (half_w == 0) {
                dst_meta[j_unrolled] = make_float2(kq_max, kq_sum);
            }
            float * dst_p = dst_parts + (size_t)j_unrolled * 128;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    dst_p[c * 16 + 2 * r + half_w] = VKQ[c][r];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K_u4, V_u4, mask, dst_parts, dst_meta, n_kv, s01, s02, s31, scale);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

static bool ggml_cuda_flash_attn_hip_gqa16_dual_head_supported(const int cc, const ggml_tensor * dst) {
    static const int mode = [] {
        const char * v = std::getenv("GGML_HIP_GQA16_DUAL");
        return v ? std::atoi(v) : 1;
    }();
    if (mode <= 0) {
        return false;
    }
    // Only RDNA3 / RDNA3.5 (gfx11xx, Wave32, AMD_WMMA_256B).
    if (!GGML_CUDA_CC_IS_RDNA3(cc) || !amd_wmma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (sinks || kv_rows || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128 || dst->ne[0] != 128) {
        return false;
    }
    if (Q->ne[2] != 32 || K->ne[2] != 2 || V->ne[2] != 2 || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (Q->ne[1] < 1 || Q->ne[1] > 4) {
        return false;
    }
    if (dst->ne[1] != 32 || dst->ne[2] != Q->ne[1] || !ggml_is_contiguous(dst)) {
        return false;
    }
    // Require enough KV tiles to beat baseline tile/mma kernels (or allow override via GGML_HIP_GQA16_DUAL=2 for testing).
    if (K->ne[1] < 32 || (K->ne[1] % 32) != 0) {
        return false;
    }
    const int64_t min_kv = (Q->ne[1] == 1) ? 4096 : 1024;
    if (mode == 1 && K->ne[1] < min_kv) {
        return false;
    }
    // Check exact interleaved 2-head contiguous layout for K and V.
    if (K->nb[0] != sizeof(half) || K->nb[2] != 256 || K->nb[1] != 512) {
        return false;
    }
    if (V->nb[0] != sizeof(half) || V->nb[2] != 256 || V->nb[1] != 512) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || (Q->nb[1] % 16) != 0 || (Q->nb[2] % 16) != 0) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) || (mask->nb[1] % sizeof(half)) != 0 ||
                 mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    return true;
}

static void ggml_cuda_flash_attn_hip_gqa16_dual_head(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int nq  = (int) Q->ne[1];
    const int n_kv = (int) K->ne[1];
    const int n_tiles = n_kv / 32;

    static const int env_splits = [] {
        const char * v = std::getenv("GGML_HIP_GQA16_SPLITS");
        return v ? std::atoi(v) : 0;
    }();
    // On RDNA3 / RDNA3.5 (gfx11xx), ROCm reports WGP count in multiProcessorCount (nsm = CUs / 2).
    // Launching 2 * nsm (= total CUs, e.g. 40 on Radeon 8060S) fills 1 full wave across all CUs.
    const int target_splits = env_splits > 0 ? env_splits : (nsm * 2);
    const int n_splits = std::max(1, std::min(target_splits, n_tiles));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    float * parts_ptr = (float *) dst->data;
    if (n_splits > 1) {
        dst_tmp.alloc((size_t)n_splits * ggml_nelements(dst));
        dst_tmp_meta.alloc((size_t)n_splits * ggml_nrows(dst));
        parts_ptr = dst_tmp.ptr;
    }

    const int s01 = (int)(Q->nb[1] / sizeof(float));
    const int s02 = (int)(Q->nb[2] / sizeof(float));
    const int s31 = mask ? (int)(mask->nb[1] / sizeof(half)) : 0;

    const dim3 grid(n_splits, 1, 1);
    const dim3 block(32, nq <= 2 ? 4 : 8, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);

    const auto launch_nq = [&](auto nq_tag) {
        constexpr int c_nq = decltype(nq_tag)::value;
        if (mask) {
            ggml_cuda_kernel_launch(flash_attn_hip_gqa16_dual_head_wmma<c_nq, true>, lp,
                (const float *) Q->data, (const uint4 *) K->data, (const uint4 *) V->data,
                (const half *) mask->data,
                parts_ptr, dst_tmp_meta.ptr, n_kv, s01, s02, s31, scale);
        } else {
            ggml_cuda_kernel_launch(flash_attn_hip_gqa16_dual_head_wmma<c_nq, false>, lp,
                (const float *) Q->data, (const uint4 *) K->data, (const uint4 *) V->data,
                nullptr,
                parts_ptr, dst_tmp_meta.ptr, n_kv, s01, s02, s31, scale);
        }
    };

    switch (nq) {
        case 1: launch_nq(std::integral_constant<int, 1>{}); break;
        case 2: launch_nq(std::integral_constant<int, 2>{}); break;
        case 3: launch_nq(std::integral_constant<int, 3>{}); break;
        case 4: launch_nq(std::integral_constant<int, 4>{}); break;
        default:
            GGML_ABORT("unexpected nq");
    }
    CUDA_CHECK(cudaGetLastError());

    if (n_splits > 1) {
        const dim3 block_combine(128, 1, 1);
        const dim3 grid_combine(nq, 32, 1);
        const size_t shmem_combine = (size_t)n_splits * sizeof(float2);
        const ggml_cuda_kernel_launch_params lp_combine(grid_combine, block_combine, shmem_combine, stream);
        launch_fattn_combine_results<128>(lp_combine, dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, n_splits);
        CUDA_CHECK(cudaGetLastError());
    }
}

#endif // defined(GGML_USE_HIP)
