// prefill_sm61.cu — batched (multi-token) kernels for the prefill path.
//
// Decode runs one token at a time; prefill feeds a whole prompt chunk. The
// matmuls reuse the exact same on-disk/layout as decode:
//   * GPU-resident Q4_0 (dense spine, shared experts) is SoA: [qs|d] per tensor
//     (common_sm61.cuh), read here with the same int4 / dp4a primitives.
//   * Routed experts are Q3_K (110 B / 256 weights) staged into VRAM; the block
//     dot reproduces ggml's `dequantize_row_q3_K` integer math against Q8_K
//     activations, exactly like the AVX2 `dot1_q3_k` (avx2_moe.c).
//
// All five kernels are standalone inputs to model.v's prefill_chunk() (Step 3);
// nothing here is called from the decode path.
//
//   qwen4_gemm_q4_0_soa     : y[t][o] = x_q8_1[t] . W[o]   (4 tokens/warp)
//   qwen4_quant_q8k_batch   : fp32[t][n] -> block_q8_K[t][n/256]
//   qwen4_gemm_q3k          : y = X_q8_K[gather] . W, dense or weighted scatter
//   qwen4_swiglu_quant_q8k  : silu(g)*u -> block_q8_K (fused SiLU then Q8_K)
//   qwen4_gdn_step_batch    : b-step Gated DeltaNet, state held in registers
//
// Q8_K reader: a block_q8_K is 292 B { float d; int8_t qs[256]; int16_t bsums[16]; }.
// The gemm path decodes the signed 3-bit weight and applies (u-4), so it needs
// neither bsums nor the -4 correction term the AVX2 path folds in.

#include "common_sm61.cuh"
#include "api.h"

#define PF_M_TILE 4        /* tokens per warp in the batched gemms */
#define PF_M_TILE_Q3K 8    /* tokens per warp for the Q3_K gemm (max tile) */
#define PF_Q8K_BYTES 292u  /* float d + 256 i8 + 16 i16 */

// ---- Q4_0 SoA dot with a caller-preloaded int4 (reused across M_TILE tokens) --
// Body identical to q4_dot32_soa() in common_sm61.cuh; splitting the load out
// lets one LDG.128 feed 4 tokens instead of 4 loads of the same address.
__device__ __forceinline__ int q4_dot32_soa_v(const int4 v, const int8_t *q8) {
    const uint32_t bb[4] = {(uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w};
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int w = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = i * 4 + k;
            const int j = idx & 15;
            const int byte = (int)((bb[j >> 2] >> ((j & 3) * 8)) & 0xFF);
            const int nib = (idx < 16) ? (byte & 0x0F) : (byte >> 4);
            w |= ((nib - 8) & 0xFF) << (8 * k);
        }
        s = __dp4a(w, q8_word(q8, i * 4), s);
    }
    return s;
}

// grid = (ceil(n_out / warps_per_block), ceil(n_tok / PF_M_TILE)), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_gemm_q4_0_soa(const uint8_t *__restrict__ w,
                    const int8_t *__restrict__ q8,
                    const float *__restrict__ d8,
                    int n_tok, int n_in, int n_out,
                    float *__restrict__ y) {
    const int nb = n_in >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const int t0 = blockIdx.y * PF_M_TILE;

    const size_t qs_row = (size_t)nb * 16;
    const uint8_t *qs_r = w + (size_t)r * qs_row;
    const uint16_t *dp_r =
        reinterpret_cast<const uint16_t *>(w + (size_t)n_out * qs_row) + (size_t)r * nb;

    float acc[PF_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = lane; b < nb; b += 32) {
        const int4 v = __ldg(reinterpret_cast<const int4 *>(qs_r + (size_t)b * 16));
        const float wd = q4_scale_soa(dp_r + b);
#pragma unroll
        for (int m = 0; m < PF_M_TILE; ++m) {
            const int t = t0 + m;
            if (t >= n_tok) continue;
            const int8_t *qb = q8 + (size_t)t * n_in + (b << 5);
            const float xd = d8[(size_t)t * nb + b];
            acc[m] += (float)q4_dot32_soa_v(v, qb) * wd * xd;
        }
    }
#pragma unroll
    for (int m = 0; m < PF_M_TILE; ++m) acc[m] = warp_sum(acc[m]);
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < PF_M_TILE; ++m) {
            const int t = t0 + m;
            if (t < n_tok) y[(size_t)t * n_out + r] = acc[m];
        }
    }
}

// Q8_K quantiser, one 256-weight super-block per (block, token).
// grid = (n_in / 256, n_tok), block = 256.  Matches avx2_moe_quantize_q8_k.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_quant_q8k_batch(const float *__restrict__ x, uint8_t *__restrict__ out,
                      int n_tok, int n_in) {
    const int nb = n_in >> 8;
    const int t = blockIdx.y;
    const int k = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const float *xb = x + (size_t)t * n_in + (size_t)k * 256;

    __shared__ int8_t sq[256];
    __shared__ float ared[8];

    const float v = xb[tid];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) ared[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(ared[0], ared[1]), fmaxf(ared[2], ared[3])),
                       fmaxf(fmaxf(ared[4], ared[5]), fmaxf(ared[6], ared[7])));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(v * id);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    sq[tid] = (int8_t)q;

    uint8_t *o = out + ((size_t)t * nb + k) * PF_Q8K_BYTES;
    if (tid == 0) *reinterpret_cast<float *>(o) = d;
    __syncthreads();
    o[4 + tid] = (uint8_t)sq[tid];
    if (tid < 16) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += (int)sq[tid * 16 + i];
        *reinterpret_cast<int16_t *>(o + 260 + tid * 2) = (int16_t)sum;
    }
}

// Q8_K from the dispatch packet's Q8_1 activation (Q8_1 -> fp32 -> Q8_K).
// This is exactly what the per-token decode path feeds the Q3_K experts, so the
// batched GPU MoE consumes the identical activation quantisation and only the
// accumulation order differs. grid = (n_in/256, n_tok), block = 256.
// Packet layout: int8_t x_q8[2048] at 0, float d8[64] at 2048 (moe_packet.cuh).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_quant_q8k_from_pkt(const uint8_t *__restrict__ pkts, uint8_t *__restrict__ out,
                         int n_tok, int n_in) {
    const int nb = n_in >> 8;
    const int t = blockIdx.y;
    const int k = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const uint8_t *pkt = pkts + (size_t)t * 2624u;
    const int8_t *xq = reinterpret_cast<const int8_t *>(pkt);
    const float *d8 = reinterpret_cast<const float *>(pkt + 2048);
    const int base = k * 256;

    __shared__ int8_t sq[256];
    __shared__ float ared[8];

    const float v = d8[(base + tid) >> 5] * (float)xq[base + tid];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) ared[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(ared[0], ared[1]), fmaxf(ared[2], ared[3])),
                       fmaxf(fmaxf(ared[4], ared[5]), fmaxf(ared[6], ared[7])));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(v * id);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    sq[tid] = (int8_t)q;

    uint8_t *o = out + ((size_t)t * nb + k) * PF_Q8K_BYTES;
    if (tid == 0) *reinterpret_cast<float *>(o) = d;
    __syncthreads();
    o[4 + tid] = (uint8_t)sq[tid];
    if (tid < 16) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += (int)sq[tid * 16 + i];
        *reinterpret_cast<int16_t *>(o + 260 + tid * 2) = (int16_t)sum;
    }
}

// fp16 weight scale of a Q3_K block (bytes 108..109).
__device__ __forceinline__ float q3k_d(const uint8_t *blk) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(blk + 108)));
}

// The four packed 6-bit-scale words of a block. `blk` is the 16-byte-aligned
// shared tile, so the three source words are 4-byte aligned (unlike the raw
// 110-byte stride in global memory).
__device__ __forceinline__ void q3k_scale_words(const uint8_t *blk, uint32_t &a0,
                                                uint32_t &a1, uint32_t &a2,
                                                uint32_t &a3) {
    const uint32_t w0 = *reinterpret_cast<const uint32_t *>(blk + 96);
    const uint32_t w1 = *reinterpret_cast<const uint32_t *>(blk + 100);
    const uint32_t tmp = *reinterpret_cast<const uint32_t *>(blk + 104);
    a0 = (w0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4);
    a1 = (w1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    a2 = ((w0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    a3 = ((w1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
}

__device__ __forceinline__ int q3k_scale_pick(uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, int s) {
    const uint32_t aw = (s < 4) ? a0 : ((s < 8) ? a1 : ((s < 12) ? a2 : a3));
    return (int)((aw >> ((s & 3) * 8)) & 0xFFu) - 32;
}

// grid = (ceil(n_out / 8), ceil(n_tok / PF_M_TILE_Q3K)), block = 256 (8 warps,
// one output row per warp).
//
// Each warp stages the 110-byte block_q3_K for its row into a 112-byte shared
// tile *once* per super-block and then reuses the unpacked weights across every
// token in the tile (up to 8). A lane owns 4 weights in sub-block s0 = lane>>2
// and the 4 aligned weights in s1 = s0 + 8; both halves share the same qs byte
// window (32B apart) and the same hmask bytes (bits c and c+4). Consecutive
// 4-weight groups land as one int32, so `dp4a` consumes them directly; the
// [0..7] nibble is turned into signed [-4..3] with three borrow-free ops.
//
// in_idx : gather row into xq8k (NULL == identity).
// scatter: 0 -> y[t*n_out + r] = acc;  1 -> y[out_idx[t]*n_out + r] += out_w[t]*acc.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_gemm_q3k(const uint8_t *__restrict__ w,      // [n_out][nb] block_q3_K (110 B)
               const uint8_t *__restrict__ xq8k,   // [rows][nb] block_q8_K (292 B)
               const int *__restrict__ in_idx,     // [n_tok] or NULL
               const int *__restrict__ out_idx,    // [n_tok] (scatter)
               const float *__restrict__ out_w,    // [n_tok] (scatter)
               int n_tok, int n_in, int n_out,
               float *__restrict__ y, int scatter) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const int nb = n_in >> 8;
    const int t0 = blockIdx.y * PF_M_TILE_Q3K;

    __shared__ __align__(16) uint8_t smem[8][8][112]; // [warp][super-block][112 B]
    uint8_t (*wsm)[112] = smem[warp];

    const uint8_t *wrow = w + (size_t)r * nb * 110;

    // This lane's 8 weights: 4 in sub-block s0, 4 in s1 = s0 + 8.
    const int s0 = lane >> 2;               // 0..7
    const int p = (lane & 3) << 2;          // 0,4,8,12 within the sub-block
    const int half = s0 & 1;                // qs/hmask byte window selector
    const int shift = ((s0 >> 1) & 3) * 2;  // qs 2-bit shift (same for s1)
    const int cbit = s0 >> 1;               // hmask bit for s0; s1 uses cbit+4
    const int qs_off = 32 + half * 16 + p;  // qs 4-byte chunk within the block
    const int hm_off = half * 16 + p;       // hmask 4-byte chunk
    const int xoff = (s0 >> 1) * 32 + half * 16 + p; // weight base for s0

    int tcount = n_tok - t0;
    if (tcount > PF_M_TILE_Q3K) tcount = PF_M_TILE_Q3K;

    float fsum[PF_M_TILE_Q3K];
#pragma unroll
    for (int t = 0; t < PF_M_TILE_Q3K; ++t) fsum[t] = 0.0f;

    // Stage every super-block of this row up front: 2*nb independent 2-byte
    // loads are issued before the single __syncwarp(), which is what lifts the
    // memory-level parallelism high enough to leave the latency-bound regime.
    for (int k = 0; k < nb; ++k) {
        const uint16_t *s16 = reinterpret_cast<const uint16_t *>(wrow + (size_t)k * 110);
        uint16_t *d16 = reinterpret_cast<uint16_t *>(wsm[k]);
        d16[lane] = s16[lane];
        if (lane < 23) d16[lane + 32] = s16[lane + 32];
    }
    __syncwarp();

    // Single-token fast path (the static-pinning decode case): no 8-way
    // predicated token loop, one scalar accumulator.
    if (tcount == 1) {
        const int tok = t0;
        const int row = in_idx ? in_idx[tok] : tok;
        float f = 0.0f;
        for (int k = 0; k < nb; ++k) {
            const uint8_t *blk = wsm[k];
            uint32_t sa0, sa1, sa2, sa3;
            q3k_scale_words(blk, sa0, sa1, sa2, sa3);
            const int sc0 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0);
            const int sc1 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0 + 8);
            const uint32_t q0 = *reinterpret_cast<const uint32_t *>(blk + qs_off);
            const uint32_t q1 = *reinterpret_cast<const uint32_t *>(blk + qs_off + 32);
            const uint32_t h = *reinterpret_cast<const uint32_t *>(blk + hm_off);
            const uint32_t u0 =
                ((q0 >> shift) & 0x03030303u) | (((h >> cbit) & 0x01010101u) << 2);
            const uint32_t u1 =
                ((q1 >> shift) & 0x03030303u) | (((h >> (cbit + 4)) & 0x01010101u) << 2);
            const int w0 = (int)(((u0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
            const int w1 = (int)(((u1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
            const uint8_t *xb = xq8k + ((size_t)row * nb + k) * PF_Q8K_BYTES;
            const float xd = *reinterpret_cast<const float *>(xb);
            const int8_t *xq = reinterpret_cast<const int8_t *>(xb + 4);
            const int a0 = *reinterpret_cast<const int *>(xq + xoff);
            const int a1 = *reinterpret_cast<const int *>(xq + xoff + 128);
            const int pk = sc0 * __dp4a(w0, a0, 0) + sc1 * __dp4a(w1, a1, 0);
            f += (float)pk * q3k_d(blk) * xd;
        }
        f = warp_sum(f);
        if (lane == 0) {
            if (scatter) y[(size_t)out_idx[tok] * n_out + r] += out_w[tok] * f;
            else y[(size_t)tok * n_out + r] = f;
        }
        return;
    }

    for (int k = 0; k < nb; ++k) {
        const uint8_t *blk = wsm[k];
        uint32_t sa0, sa1, sa2, sa3;
        q3k_scale_words(blk, sa0, sa1, sa2, sa3);
        const int sc0 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0);
        const int sc1 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0 + 8);
        const float wd = q3k_d(blk);

        const uint32_t q0 = *reinterpret_cast<const uint32_t *>(blk + qs_off);
        const uint32_t q1 = *reinterpret_cast<const uint32_t *>(blk + qs_off + 32);
        const uint32_t h = *reinterpret_cast<const uint32_t *>(blk + hm_off);

        const uint32_t u0 = ((q0 >> shift) & 0x03030303u) | (((h >> cbit) & 0x01010101u) << 2);
        const uint32_t u1 =
            ((q1 >> shift) & 0x03030303u) | (((h >> (cbit + 4)) & 0x01010101u) << 2);
        // u in [0..7] -> signed (u-4) in [-4..3], no cross-byte borrow.
        const int w0 = (int)(((u0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
        const int w1 = (int)(((u1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);

#pragma unroll
        for (int t = 0; t < PF_M_TILE_Q3K; ++t) {
            if (t < tcount) {
                const int tok = t0 + t;
                const int row = in_idx ? in_idx[tok] : tok;
                const uint8_t *xb = xq8k + ((size_t)row * nb + k) * PF_Q8K_BYTES;
                const float xd = *reinterpret_cast<const float *>(xb);
                const int8_t *xq = reinterpret_cast<const int8_t *>(xb + 4);
                const int a0 = *reinterpret_cast<const int *>(xq + xoff);
                const int a1 = *reinterpret_cast<const int *>(xq + xoff + 128);
                const int pk = sc0 * __dp4a(w0, a0, 0) + sc1 * __dp4a(w1, a1, 0);
                fsum[t] += (float)pk * wd * xd;
            }
        }
    }

    // One full-warp reduction per token (tcount is warp-uniform).
#pragma unroll
    for (int t = 0; t < PF_M_TILE_Q3K; ++t) {
        if (t < tcount) fsum[t] = warp_sum(fsum[t]);
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < PF_M_TILE_Q3K; ++t) {
            if (t < tcount) {
                const int tok = t0 + t;
                if (scatter) y[(size_t)out_idx[tok] * n_out + r] += out_w[tok] * fsum[t];
                else y[(size_t)tok * n_out + r] = fsum[t];
            }
        }
    }
}

// Batched Q8_1 (one thread per 32-block, one grid.y per token). Bit-identical
// per block to qwen4_quant_q8_1 / avx2_moe_quantize_q8_1 (amax/127, id=127/amax,
// round-half-even, clamp [-128,127]) so gemm_q4_0_soa matches the per-token gemv.
// grid = (ceil(nb/256), n_tok), block = 256.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_quant_q8_1_batch(const float *__restrict__ x, int8_t *__restrict__ q,
                       float *__restrict__ d, int n_tok, int n) {
    const int nb = n >> 5;
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;

    const float *xb = x + (size_t)t * n + (size_t)b * 32;
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xb[j]));
    float *dq = d + (size_t)t * nb + b;
    int8_t *qq = q + (size_t)t * n + (size_t)b * 32;
    if (amax == 0.0f) {
        *dq = 0.0f;
        for (int j = 0; j < 32; ++j) qq[j] = 0;
        return;
    }
    const float db = amax / 127.0f;
    const float id = 127.0f / amax;
    for (int j = 0; j < 32; ++j) {
        int v = __float2int_rn(xb[j] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        qq[j] = (int8_t)v;
    }
    *dq = db;
}

// Batched shared-expert gate: y[t][i] *= sigmoid(w . x_t). grid = n_tok blocks of
// 256. Weights are GPU Q4_0 SoA; q8/d8 are the batched Q8_1 from the gate/up
// pass (or a fresh qwen4_quant_q8_1_batch of x).
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_shared_expert_gate_batch(const uint8_t *__restrict__ w,
                               const int8_t *__restrict__ q8,
                               const float *__restrict__ d8,
                               float *__restrict__ y, int n_tok, int n) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int nb = n >> 5;
    const int tid = threadIdx.x;
    const uint8_t *qs = w;
    const uint16_t *dp = reinterpret_cast<const uint16_t *>(w + (size_t)nb * 16);
    const int8_t *qt = q8 + (size_t)t * n;
    const float *dt = d8 + (size_t)t * nb;

    float acc = 0.0f;
    for (int b = tid; b < nb; b += blockDim.x)
        acc += (float)q4_dot32_soa(qs + (size_t)b * 16, qt + ((size_t)b << 5)) *
               q4_scale_soa(dp + b) * dt[b];
    acc = warp_sum(acc);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = 1.0f / (1.0f + __expf(-s));
    }
    __syncthreads();
    const float g = red[0];
    float *yt = y + (size_t)t * n;
    for (int i = tid; i < n; i += blockDim.x) yt[i] *= g;
}

// Fused SiLU(gate)*up -> Q8_K. grid = (n_ff/256, n_tok), block = 256.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_swiglu_quant_q8k(const float *__restrict__ g, const float *__restrict__ u,
                       uint8_t *__restrict__ out, int n_tok, int n_ff) {
    const int nb = n_ff >> 8;
    const int t = blockIdx.y;
    const int k = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const size_t off = (size_t)t * n_ff + (size_t)k * 256;

    __shared__ int8_t sq[256];
    __shared__ float ared[8];

    const float gv = g[off + tid];
    const float v = (gv / (1.0f + __expf(-gv))) * u[off + tid];   /* silu * up */
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) ared[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(ared[0], ared[1]), fmaxf(ared[2], ared[3])),
                       fmaxf(fmaxf(ared[4], ared[5]), fmaxf(ared[6], ared[7])));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(v * id);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    sq[tid] = (int8_t)q;

    uint8_t *o = out + ((size_t)t * nb + k) * PF_Q8K_BYTES;
    if (tid == 0) *reinterpret_cast<float *>(o) = d;
    __syncthreads();
    o[4 + tid] = (uint8_t)sq[tid];
    if (tid < 16) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += (int)sq[tid * 16 + i];
        *reinterpret_cast<int16_t *>(o + 260 + tid * 2) = (int16_t)sum;
    }
}

// Batched Gated DeltaNet: one block per v-head, 8 warps, 16 v-rows/warp. Each
// lane holds k4 = k[4l..] and every one of its warp's 16 rows' state float4 for
// the whole `b`-step chunk, so S is read and written exactly once per chunk
// instead of once per token. Per token the gated RMSNorm needs all 128 v-rows,
// so o is staged in shared and finished after a single __syncthreads().
// grid = (QWEN4_GDN_HV), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_gdn_step_batch(float *__restrict__ S,        // [HV][hd][hd] FP32
                     const float *__restrict__ q,  // [b][HK][hd]
                     const float *__restrict__ k,
                     const float *__restrict__ v,  // [b][HV][hd]
                     const float *__restrict__ decay, // [b][HV]
                     const float *__restrict__ beta,
                     const float *__restrict__ z,  // [b][HV][hd]
                     const float *__restrict__ norm_w, // [hd]
                     float *__restrict__ y,        // [b][HV][hd]
                     int b, float eps) {
    const int HV = QWEN4_GDN_HV, HK = QWEN4_GDN_HK, hd = QWEN4_GDN_HEAD_DIM;
    const int hv = blockIdx.x;
    const int hk = hv >> 1;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    float *Sh = S + (size_t)hv * hd * hd;
    __shared__ float so[QWEN4_GDN_HEAD_DIM];
    __shared__ float red[QWEN4_GDN_HEAD_DIM / 32];

    float4 s4[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = warp + i * 8;
        s4[i] = __ldg(reinterpret_cast<const float4 *>(Sh + (size_t)r * hd) + lane);
    }

    for (int tt = 0; tt < b; ++tt) {
        const float *qh = q + ((size_t)tt * HK + hk) * hd;
        const float *kh = k + ((size_t)tt * HK + hk) * hd;
        const float4 k4 = __ldg(reinterpret_cast<const float4 *>(kh) + lane);
        const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qh) + lane);
        const float dec = decay[(size_t)tt * HV + hv];
        const float bet = beta[(size_t)tt * HV + hv];
        const float *vt = v + ((size_t)tt * HV + hv) * hd;

#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r = warp + i * 8;
            const float svr = __ldg(vt + r);
            s4[i].x *= dec; s4[i].y *= dec; s4[i].z *= dec; s4[i].w *= dec;
            float vhat = warp_sum_all(s4[i].x * k4.x + s4[i].y * k4.y +
                                      s4[i].z * k4.z + s4[i].w * k4.w);
            const float dv = bet * (svr - vhat);
            s4[i].x += dv * k4.x; s4[i].y += dv * k4.y;
            s4[i].z += dv * k4.z; s4[i].w += dv * k4.w;
            const float ov = warp_sum_all(s4[i].x * q4.x + s4[i].y * q4.y +
                                          s4[i].z * q4.z + s4[i].w * q4.w);
            if (lane == 0) so[r] = ov;
        }
        __syncthreads();

        /* gated RMSNorm over all 128 v-dims of this token */
        float ss = (t < hd) ? so[t] * so[t] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((t & 31) == 0) red[t >> 5] = ss;
        __syncthreads();
        if (t == 0) {
            float sm = 0.0f;
#pragma unroll
            for (int i = 0; i < (int)(QWEN4_GDN_HEAD_DIM / 32); ++i) sm += red[i];
            red[0] = rsqrtf(sm / (float)hd + eps);
        }
        __syncthreads();
        if (t < hd) {
            const size_t yo = ((size_t)tt * HV + hv) * hd + t;
            y[yo] = so[t] * red[0] * norm_w[t] * (1.0f / (1.0f + __expf(-z[yo])));
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = warp + i * 8;
        reinterpret_cast<float4 *>(Sh + (size_t)r * hd)[lane] = s4[i];
    }
}
