// router_sm61.cu — Q8_1 quantisation -> 256-way router GEMV -> top-8 softmax,
// emitting the locked MoeDispatchPacket.
//
// Verified against transformers' Qwen4MoeTextSparseMoeBlock:
//   * there is NO norm in front of the router. The input it sees is the
//     hyper-connection `mixed_input`, which the GatedResidual already
//     normalised with hc_norm. An RMSNorm here (and the `eps` argument that
//     fed it) double-counts the norm, so both are gone.
//   * `norm_topk_prob = True` (configuration_qwen4_moe.py), so the top-8
//     softmax probabilities are divided by their sum.
//   * the router matmul is Q8_0 in the artifact, not Q4_0.
//
// The activation is quantised once and published to the packet in the ggml
// Q8_1 convention (s8 = d8 * sum(q8), d = amax/127, id = 127/amax) so the CPU
// host path and the GPU shared expert consume exactly the same codes.
//
// Weights reach the GPU in SoA form, permuted in memory at load time (no
// repack of the artifact):
//   [ qs: n_experts * D bytes ][ d: n_experts * (D/32) fp16 ]
// so every warp lane reads a contiguous int (or int4) of codes and dp4a runs
// without the byte-assembly the 34-byte AoS stride forced. The scorer runs
// 8 blocks x 4 rows/warp x 8 lanes/row = 256 experts, then a 1-block kernel
// does the top-8 over the 256 scores: the 1-block byte-assembled version cost
// 14.8 ms/token, the split costs ~0.5 ms.

#include "common_sm61.cuh"
#include "moe_packet.cuh"
#include "api.h"

static_assert(QWEN4_N_EXPERTS == 256, "router scorer grid assumes 256 experts");

// One 32-weight Q8_0 block from the SoA stream: the codes are contiguous and
// 4-byte aligned there, so dp4a consumes them directly.
__device__ __forceinline__ int q8_soa_dot32(const uint8_t *qs32, const int8_t *q8) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s = __dp4a(*reinterpret_cast<const int *>(qs32 + i * 4), q8_word(q8, i * 4), s);
    }
    return s;
}

extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_router_score(const float *__restrict__ x,
                   const uint8_t *__restrict__ w_router, // SoA: [qs][d]
                   float *__restrict__ logits,
                   MoeDispatchPacket *__restrict__ pkt) {
    const int D = QWEN4_D_MODEL;
    const int nb = D >> 5;
    const int t = threadIdx.x;

    __shared__ int8_t q8[QWEN4_D_MODEL];
    __shared__ float d8[QWEN4_D_MODEL / 32u];
    __shared__ float s8[QWEN4_D_MODEL / 32u];

    /* ---- Q8_1 quantisation (bit-compatible with the AVX2 host quantiser) ---- */
    for (int b = t; b < nb; b += blockDim.x) {
        const float *xb = x + (size_t)b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            d8[b] = 0.0f;
            s8[b] = 0.0f;
            for (int j = 0; j < 32; ++j) q8[(size_t)b * 32 + j] = 0;
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax; /* match avx2_moe, not 1/d */
        int isum = 0;
        for (int j = 0; j < 32; ++j) {
            int v = __float2int_rn(xb[j] * id);
            v = v > 127 ? 127 : (v < -128 ? -128 : v);
            q8[(size_t)b * 32 + j] = (int8_t)v;
            isum += v;
        }
        d8[b] = d;
        s8[b] = d * (float)isum; /* d8 * sum(q8), not the raw sum */
    }
    __syncthreads();

    /* ---- publish the packet (coalesced, one block: all blocks agree) ---- */
    if (blockIdx.x == 0) {
        for (int i = t; i < D; i += blockDim.x) pkt->x_q8[i] = q8[i];
        for (int b = t; b < nb; b += blockDim.x) {
            pkt->d8[b] = d8[b];
            pkt->s8[b] = s8[b];
        }
    }

    /* ---- 256 scores: 4 rows/warp x 8 lanes/row, 8 blocks x 32 rows ---- */
    const int warp = t >> 5, lane = t & 31;
    const int rl = lane & 7;      /* lane inside its row */
    const int rw = lane >> 3;     /* row inside the warp, 0..3 */
    const int row = blockIdx.x * 32 + warp * 4 + rw;
    const bool valid = row < QWEN4_N_EXPERTS;
    const int r = valid ? row : 0;

    const uint8_t *qs = w_router + (size_t)r * (size_t)D;
    const uint16_t *dp = reinterpret_cast<const uint16_t *>(
                             w_router + (size_t)QWEN4_N_EXPERTS * (size_t)D) +
                         (size_t)r * nb;

    float acc = 0.0f;
    for (int b = rl; b < nb; b += 8) {
        const int s = q8_soa_dot32(qs + (size_t)b * 32, q8 + ((size_t)b << 5));
        acc += (float)s * __half2float(__ushort_as_half(dp[b])) * d8[b];
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
    if (valid && rl == 0) logits[row] = acc;
}

// top-8 + softmax (norm_topk_prob = True). grid = 1, block = 256.
//
// Selection is a block-wide reduction per k (warp shuffle + 8 warps in smem)
// rather than the 8x256-iteration single-thread scan, which alone cost 113 us
// of a 134 us stage. Ties keep the lower expert id, matching the serial scan
// the CPU reference uses (all-zero logits on a synthetic artifact hit this).
__device__ __forceinline__ void warp_max_idx(float &v, int &i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, v, o);
        const int oi = __shfl_down_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_router_top8(const float *__restrict__ logits, MoeDispatchPacket *__restrict__ pkt) {
    __shared__ float lg[QWEN4_N_EXPERTS];
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int ids[8];
    const int t = threadIdx.x;

    lg[t] = logits[t];
    __syncthreads();

    float v = lg[t];
    int vi = t;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = v;
        int bi = vi;
        warp_max_idx(bv, bi);
        if ((t & 31) == 0) {
            sv[t >> 5] = bv;
            si[t >> 5] = bi;
        }
        __syncthreads();
        if (t == 0) {
            float best = sv[0];
            int besti = si[0];
            for (int w = 1; w < 8; ++w) {
                if (sv[w] > best || (sv[w] == best && si[w] < besti)) {
                    best = sv[w];
                    besti = si[w];
                }
            }
            ids[k] = besti;
            si[0] = besti;
        }
        __syncthreads();
        if (t == si[0]) v = -INFINITY; /* drop the winner from the next round */
    }

    if (t < 8) pkt->expert_id[t] = (uint16_t)ids[t];
    __syncthreads();

    if (t == 0) {
        const float mx = lg[pkt->expert_id[0]];
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += __expf(lg[pkt->expert_id[k]] - mx);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            pkt->weight[k] = __expf(lg[pkt->expert_id[k]] - mx) / sum;
    }
}
