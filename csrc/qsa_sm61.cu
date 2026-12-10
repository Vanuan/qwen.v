// qsa_sm61.cu — Qwen Sparse Attention for the 10 full-attention layers.
//
// Verified against transformers' modeling_qwen4_moe.py, not inferred:
//   * q_proj is [H_Q][2][head_dim] (q and the sigmoid gate interleaved per head);
//     this kernel takes `q` and `gate` as separate buffers and leaves the split
//     to the repacker, so a wrong guess costs one line.
//   * indexer q/k split BY SIZE: q = 4*128, k = 1*128.
//   * the indexer cache is ONE 128-dim key per *group*: mean-pooled over
//     compress_ratio tokens, then RMSNorm, then RoPE at the group's first
//     position. Incomplete groups accumulate in a rolling sum.
//   * score = sum_h relu(q_h . k_g) / sqrt(128)   (relu per head, sum after)
//   * RoPE is HF rotate_half over the first `rot` dims (rot = 64 = 0.25 * 256
//     even for the 128-dim indexer heads): dim d pairs with d + rot/2, so the
//     `cos`/`sin` arrays hold rot/2 entries. Adjacent-pair rotation is wrong.
//   * The pooled indexer key is mean -> (1 + w) RMSNorm -> RoPE(at group start).
//   * group_budget = 2048 // 4 = 512, and select_compression_indices also appends
//     up to 3 *tail* tokens outside the budget. Those are the most recent causal
//     tokens and dropping them breaks coherence past 2048, not just parity.
//
// GQA is 8:1, so a block loads one KV tile once (2 KiB shared) and reuses it
// across 8 q-heads. grid=(2,8): x picks the q-head group (hence the kv head),
// y is the split-KV index; 16 blocks keep all 5 GP107 SMs fed.

#include "common_sm61.cuh"
#include "api.h"

#define QSA_HEAD_GROUPS 2
#define QSA_HEADS_PER_BLOCK (QWEN4_QSA_HQ / QSA_HEAD_GROUPS) /* 8 */
#define QSA_SPLITS 8
#define QSA_LANES 32
#define QSA_DIMS_PER_LANE (QWEN4_QSA_HEAD_DIM / QSA_LANES) /* 8 */
#define QSA_GROUP_BUDGET (QWEN4_INDEXER_BUDGET / QWEN4_INDEXER_RATIO) /* 512 */

static_assert(QWEN4_QSA_HQ == 16, "q-head count");
static_assert(QWEN4_QSA_HKV == 2, "kv-head count");
static_assert(QWEN4_QSA_HEAD_DIM == 256, "attention head_dim");
static_assert(QWEN4_QSA_HQ / QWEN4_QSA_HKV == QSA_HEADS_PER_BLOCK,
              "one block must cover exactly the q-heads of one kv-head");
static_assert(QWEN4_INDEXER_HEAD_DIM == 128, "indexer head_dim");
static_assert(QWEN4_INDEXER_HEADS == 4, "indexer q-heads");
static_assert(QWEN4_INDEXER_RATIO == 4, "group indexing assumes ratio 4");
static_assert(QWEN4_INDEXER_BUDGET % QWEN4_INDEXER_RATIO == 0, "budget must tile");

// ---------------------------------------------------------------- helpers

// One KV element. Q8_0 blocks are 34 B (fp16 d + 32 i8), Q4_0 blocks 18 B.
template <bool Q4>
__device__ __forceinline__ float kv_at(const uint8_t *base, int elem) {
    const int blk = elem >> 5;
    const int off = elem & 31;
    const uint8_t *b = base + (size_t)blk * (Q4 ? 18 : 34);
    const uint16_t h = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    const float d = __half2float(__ushort_as_half(h));
    if (!Q4) return d * (float)(int)(int8_t)b[2 + off];
    const int nib = off < 16 ? (b[2 + off] & 0x0F) : (b[2 + off - 16] >> 4);
    return d * (float)(nib - 8);
}

// ------------------------------------------------------------------ prep

// (1 + w) RMSNorm per head, then rotate_half over the first `rot` dims.
// grid.x = one block per head; block = 256. `w` is shared across heads and has
// head_dim entries. In-place (x == y) is safe: x is staged into shared first.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_head_norm_rope_f32(const float *__restrict__ x, const float *__restrict__ w,
                         const float *__restrict__ cos, const float *__restrict__ sin,
                         float *__restrict__ y,
                         int n_heads, int head_dim, int rot, float eps) {
    __shared__ float xn[QWEN4_QSA_HEAD_DIM];
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const float *xh = x + (size_t)h * head_dim;
    float *yh = y + (size_t)h * head_dim;

    float ss = 0.0f;
    for (int i = t; i < head_dim; i += blockDim.x) ss += xh[i] * xh[i];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();

    const float sc = red[0];
    for (int i = t; i < head_dim; i += blockDim.x) xn[i] = xh[i] * sc * (1.0f + w[i]);
    __syncthreads();

    const int half = rot >> 1;
    for (int i = t; i < head_dim; i += blockDim.x) {
        if (i < half) {
            const float a = xn[i], b = xn[i + half];
            yh[i] = a * cos[i] - b * sin[i];
        } else if (i < rot) {
            const int j = i - half;
            yh[i] = xn[i] * cos[j] + xn[j] * sin[j];
        } else {
            yh[i] = xn[i];
        }
    }
}

// ------------------------------------------------------------------ append

// One token's K and V. K is already normed and rotated by
// qwen4_head_norm_rope_f32; this kernel only stores. grid.x = KV head.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_append_kv(float *__restrict__ k_cache, float *__restrict__ v_cache,
                    const float *__restrict__ k_new, const float *__restrict__ v_new,
                    int pos) {
    const int hk = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= QWEN4_QSA_HEAD_DIM) return;

    const size_t off = ((size_t)pos * QWEN4_QSA_HKV + hk) * QWEN4_QSA_HEAD_DIM + d;
    const size_t src = (size_t)hk * QWEN4_QSA_HEAD_DIM + d;
    k_cache[off] = k_new[src];
    v_cache[off] = v_new[src];
}

// Accumulate the current token's indexer k into a per-layer rolling sum; when
// the group completes (pos % ratio == ratio-1) pool -> (1+w) RMSNorm -> RoPE ->
// store. `roll_sum` is [128] per layer and must persist across tokens.
// `cos`/`sin` are at the group's FIRST position and hold rot/2 entries.
// block must be exactly QWEN4_INDEXER_HEAD_DIM (128).
// Headers: 10 QSA layers x 128 x 4 B = 5 KiB of rolling sums.
extern "C" __global__ void __launch_bounds__(128, 2)
qwen4_qsa_indexer_append(float *__restrict__ idx_cache,   // [ngroups][128]
                         float *__restrict__ roll_sum,    // [128], persists
                         const float *__restrict__ k_tok, // [128], this token
                         const float *__restrict__ k_norm_w, // [128], (1+w)
                         const float *__restrict__ cos, const float *__restrict__ sin,
                         float eps, int pos, int rot) {
    const int d = threadIdx.x;
    __shared__ float mean[QWEN4_INDEXER_HEAD_DIM];
    __shared__ float red[32];

    const float acc = roll_sum[d] + k_tok[d];
    roll_sum[d] = acc;

    /* incomplete group: keep accumulating, nothing to write yet */
    if ((pos % QWEN4_INDEXER_RATIO) != QWEN4_INDEXER_RATIO - 1) return;

    mean[d] = acc / (float)QWEN4_INDEXER_RATIO;
    __syncthreads();

    /* (1 + w) RMSNorm, matching Qwen4MoeTextRMSNorm */
    float ss = mean[d] * mean[d];
    ss = warp_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float)QWEN4_INDEXER_HEAD_DIM + eps);
    }
    __syncthreads();
    mean[d] = mean[d] * red[0] * (1.0f + k_norm_w[d]);
    __syncthreads();

    /* rotate_half over the first `rot` dims: d pairs with d + rot/2 */
    const int group = pos / QWEN4_INDEXER_RATIO;
    float *dst = idx_cache + (size_t)group * QWEN4_INDEXER_HEAD_DIM;
    const int half = rot >> 1;
    if (d < half) {
        const float a = mean[d], b = mean[d + half];
        dst[d] = a * cos[d] - b * sin[d];
    } else if (d < rot) {
        const int j = d - half;
        dst[d] = mean[d] * cos[j] + mean[j] * sin[j];
    } else {
        dst[d] = mean[d];
    }
    roll_sum[d] = 0.0f; /* ready for the next group */
}

// ------------------------------------------------------------------ index

extern "C" __global__ void __launch_bounds__(256, 1)
qwen4_qsa_index(const float *__restrict__ q_idx,
                const float *__restrict__ idx_cache,
                int n_valid, int bypass,
                float *__restrict__ scores,
                uint16_t *__restrict__ active_groups,
                int *__restrict__ n_active) {
    const int ngroups = n_valid / QWEN4_INDEXER_RATIO;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    for (int g = warp; g < ngroups; g += nwarps) {
        const float *k = idx_cache + (size_t)g * QWEN4_INDEXER_HEAD_DIM;
        float tot = 0.0f;
        for (int h = 0; h < QWEN4_INDEXER_HEADS; ++h) {
            const float *qh = q_idx + (size_t)h * QWEN4_INDEXER_HEAD_DIM;
            float ps = 0.0f;
            for (int d = lane; d < QWEN4_INDEXER_HEAD_DIM; d += QSA_LANES)
                ps += qh[d] * k[d];
            ps = warp_sum(ps);
            tot += ps > 0.0f ? ps : 0.0f; /* relu per head, before the sum */
        }
        if (lane == 0) scores[g] = tot * rsqrtf((float)QWEN4_INDEXER_HEAD_DIM);
    }
    __syncthreads();

    if (bypass || ngroups <= QSA_GROUP_BUDGET) {
        for (int g = threadIdx.x; g < ngroups; g += blockDim.x)
            active_groups[g] = (uint16_t)g;
        if (threadIdx.x == 0) *n_active = ngroups;
        return;
    }

    __shared__ int hist[257];
    for (int i = threadIdx.x; i <= 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();

    for (int g = threadIdx.x; g < ngroups; g += blockDim.x) {
        const unsigned u = __float_as_uint(scores[g]);
        const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        atomicAdd(&hist[key >> 24], 1);
    }
    __syncthreads();

    __shared__ int cutoff_bin;
    if (threadIdx.x == 0) {
        int acc = 0;
        int bin = 255;
        for (; bin > 0; --bin) {
            if (acc + hist[bin] >= QSA_GROUP_BUDGET) break;
            acc += hist[bin];
        }
        cutoff_bin = bin;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int pass = 0; pass < 2 && n < QSA_GROUP_BUDGET; ++pass) {
            for (int g = 0; g < ngroups && n < QSA_GROUP_BUDGET; ++g) {
                const unsigned u = __float_as_uint(scores[g]);
                const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                const int bin = (int)(key >> 24);
                if (pass == 0 ? bin > cutoff_bin : bin == cutoff_bin)
                    active_groups[n++] = (uint16_t)g;
            }
        }
        *n_active = n;
    }
}

// ----------------------------------------------------------------- attend

// One token through the online-softmax loop. Kept as a forceinline device
// function so the group loop and the tail loop share it without duplicating
// barriers; both loops are uniform per block, so __syncthreads is safe.
template <bool Q4>
__device__ __forceinline__ void attend_one(
    const uint8_t *__restrict__ k_cache, const uint8_t *__restrict__ v_cache,
    int tok, int kv_head, const float *q_reg, float *o_reg, float &m, float &l,
    float *sk, float *sv) {
    const int lane = threadIdx.x & 31;
    const int base = (tok * QWEN4_QSA_HKV + kv_head) * QWEN4_QSA_HEAD_DIM;

    for (int d = threadIdx.x; d < QWEN4_QSA_HEAD_DIM; d += blockDim.x) {
        sk[d] = kv_at<Q4>(k_cache, base + d);
        sv[d] = kv_at<Q4>(v_cache, base + d);
    }
    __syncthreads();

    float ps = 0.0f;
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        ps += q_reg[i] * sk[lane + i * QSA_LANES];
    ps = warp_sum(ps) * rsqrtf((float)QWEN4_QSA_HEAD_DIM);
    // warp_sum leaves the full reduction only in lane 0; every lane needs the
    // same score so the online-softmax running stats (m, e, corr, l) stay
    // identical across the warp. Without this broadcast, o_reg diverges per lane
    // as soon as a split covers more than one token.
    ps = __shfl_sync(0xffffffffu, ps, 0);

    const float mn = fmaxf(m, ps);
    const float e = __expf(ps - mn);
    const float corr = __expf(m - mn);
    l = l * corr + e;
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        o_reg[i] = o_reg[i] * corr + e * sv[lane + i * QSA_LANES];
    m = mn;
    __syncthreads();
}

template <bool Q4>
__device__ __forceinline__ void attend_body(
    const float *__restrict__ q, const uint8_t *__restrict__ k_cache,
    const uint8_t *__restrict__ v_cache, const uint16_t *__restrict__ active_groups,
    int n_active, int tail_from, int n_tail,
    float *__restrict__ pO, float *__restrict__ pm, float *__restrict__ pl) {
    const int group = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h_local = warp;
    const int h_global = group * QSA_HEADS_PER_BLOCK + h_local;
    const int kv_head = group;

    __shared__ float sk[QWEN4_QSA_HEAD_DIM];
    __shared__ float sv[QWEN4_QSA_HEAD_DIM];

    float q_reg[QSA_DIMS_PER_LANE];
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        q_reg[i] = q[(size_t)h_global * QWEN4_QSA_HEAD_DIM + lane + i * QSA_LANES];

    float o_reg[QSA_DIMS_PER_LANE];
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i) o_reg[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    const int n_tokens = n_active * QWEN4_INDEXER_RATIO;
    const int per = (n_tokens + QSA_SPLITS - 1) / QSA_SPLITS;
    const int t0 = split * per;
    const int t1 = min(t0 + per, n_tokens);

    for (int i = t0; i < t1; ++i) {
        const int g = i >> 2;
        const int tok = (int)active_groups[g] * QWEN4_INDEXER_RATIO + (i & 3);
        attend_one<Q4>(k_cache, v_cache, tok, kv_head, q_reg, o_reg, m, l, sk, sv);
    }

    /* Up to ratio-1 incomplete trailing tokens, outside the group budget.
     * Split 0 owns them; they are the most recent causal tokens and must be
     * attended even when the group budget is full. */
    if (split == 0) {
        for (int j = 0; j < n_tail; ++j)
            attend_one<Q4>(k_cache, v_cache, tail_from + j, kv_head, q_reg, o_reg, m, l, sk, sv);
    }

    const int slot = (split * QSA_HEAD_GROUPS + group) * QSA_HEADS_PER_BLOCK + h_local;
    float *dst = pO + (size_t)slot * QWEN4_QSA_HEAD_DIM;
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        dst[lane + i * QSA_LANES] = o_reg[i];
    if (lane == 0) {
        pm[slot] = m;
        pl[slot] = l;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_attend_q8(const float *q, const uint8_t *k, const uint8_t *v,
                    const uint16_t *active, int n_active, int tail_from, int n_tail,
                    float *pO, float *pm, float *pl) {
    attend_body<false>(q, k, v, active, n_active, tail_from, n_tail, pO, pm, pl);
}

extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_attend_q4(const float *q, const uint8_t *k, const uint8_t *v,
                    const uint16_t *active, int n_active, int tail_from, int n_tail,
                    float *pO, float *pm, float *pl) {
    attend_body<true>(q, k, v, active, n_active, tail_from, n_tail, pO, pm, pl);
}

// ------------------------------------------------------------ reduce/gate

__device__ __forceinline__ int slot_of(int head, int split) {
    return (split * QSA_HEAD_GROUPS + head / QSA_HEADS_PER_BLOCK) * QSA_HEADS_PER_BLOCK
           + head % QSA_HEADS_PER_BLOCK;
}

// Merge the QSA_SPLITS partials by log-sum-exp, then y = sigmoid(gate) * O.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_reduce_gate(const float *__restrict__ pO, const float *__restrict__ pm,
                      const float *__restrict__ pl, const float *__restrict__ gate,
                      float *__restrict__ y) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;

    float M = -INFINITY;
#pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) M = fmaxf(M, pm[slot_of(head, s)]);

    float L = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) {
        const int slot = slot_of(head, s);
        const float w = __expf(pm[slot] - M);
        L += pl[slot] * w;
        acc += pO[(size_t)slot * QWEN4_QSA_HEAD_DIM + d] * w;
    }
    const float g = 1.0f / (1.0f + __expf(-gate[(size_t)head * QWEN4_QSA_HEAD_DIM + d]));
    y[(size_t)head * QWEN4_QSA_HEAD_DIM + d] = g * (acc / L);
}
