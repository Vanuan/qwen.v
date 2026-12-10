// gdn_sm61.cu — Gated DeltaNet for the 30 linear-attention layers.
//
// Verified against transformers' Qwen4MoeTextGatedDeltaNet +
// torch_recurrent_gated_delta_rule:
//   * in_proj_qkv -> depthwise conv (k=4, dilation 1) + silu, then split
//     q[2048] | k[2048] | v[4096]
//   * q/k are L2-normalised per 128-dim head (eps 1e-6); q is then divided by
//     sqrt(128). 16 QK heads serve 32 V heads via repeat_interleave(2), i.e.
//     v-head hv uses k-head hv/2.
//   * beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias))
//   * S[hv] is [128][128] FP32, stored transposed as [v-dim][k-dim]:
//       S *= decay
//       vhat[j] = S[j,:] . k
//       delta[j] = (v[j] - vhat[j]) * beta
//       S[j,:] += delta[j] * k
//       o[j] = S[j,:] . q
//   * output norm is RMSNormGated: w * rms(o) * sigmoid(z), weight init 1
//     (plain multiply, NOT the (1 + w) of Qwen4MoeTextRMSNorm).
//
// State is 32 heads x 30 layers x 64 KiB = 60 MiB.

#include "common_sm61.cuh"
#include "api.h"

static_assert(QWEN4_GDN_HEAD_DIM <= 128, "shared staging is sized for head_dim <= 128");
static_assert(QWEN4_GDN_HEAD_DIM == 128, "gdn_step gives each of 32 lanes four k-dims");
static_assert(QWEN4_GDN_CONV_K == 4, "rolling conv state assumes kernel 4");

// Full-warp sum: every lane ends with the total (butterfly xor, no smem).
__device__ __forceinline__ float warp_sum_all(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Depthwise causal conv over the GDN channels, kernel 4, dilation 1, then silu.
// Keeps the rolling history in a separate FP32 buffer (30 x 8192 x 3 x 4 B).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_conv_step(float *__restrict__ ring,       // [nch][k-1]
                const float *__restrict__ w,    // [nch][k]
                const float *__restrict__ x,    // [nch]
                float *__restrict__ y,          // [nch]
                int nch, int k) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) return;

    float *r = ring + (size_t)c * (k - 1);
    const float *wc = w + (size_t)c * k;
    float a = x[c] * wc[k - 1];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (j < k - 1) a += r[j] * wc[j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (j + 1 < k - 1) r[j] = r[j + 1];
    }
    r[k - 2] = x[c];
    y[c] = a / (1.0f + __expf(-a)); /* silu */
}

// L2-normalise q and k per head (eps 1e-6); q is additionally scaled by
// 1/sqrt(head_dim). In place. grid = n_heads, block = head_dim.
extern "C" __global__ void __launch_bounds__(128, 2)
qwen4_gdn_l2norm(float *__restrict__ q, float *__restrict__ k,
                 int n_heads, int head_dim, float eps) {
    __shared__ float red[8];
    const int g = blockIdx.x;
    const int t = threadIdx.x;
    float *qg = q + (size_t)g * head_dim;
    float *kg = k + (size_t)g * head_dim;

    float sq = warp_sum(qg[t] * qg[t]);
    float sk = warp_sum(kg[t] * kg[t]);
    if ((t & 31) == 0) {
        red[t >> 5] = sq;
        red[4 + (t >> 5)] = sk;
    }
    __syncthreads();
    if (t == 0) {
        float a = 0.0f, b = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) {
            a += red[i];
            b += red[4 + i];
        }
        red[0] = rsqrtf(a + eps) * rsqrtf((float)head_dim);
        red[1] = rsqrtf(b + eps);
    }
    __syncthreads();

    qg[t] = qg[t] * red[0];
    kg[t] = kg[t] * red[1];
}

// decay[h] = exp(-exp(A_log[h]) * softplus(a[h] + dt_bias[h]))
// beta[h]  = sigmoid(b[h])
extern "C" __global__ void __launch_bounds__(32, 1)
qwen4_gdn_gates(const float *__restrict__ a, const float *__restrict__ b,
                const float *__restrict__ a_log, const float *__restrict__ dt_bias,
                float *__restrict__ decay, float *__restrict__ beta, int n) {
    const int h = threadIdx.x;
    if (h >= n) return;
    const float x = a[h] + dt_bias[h];
    const float sp = x > 20.0f ? x : log1pf(__expf(x));
    const float g = -__expf(a_log[h]) * sp;
    decay[h] = __expf(g);
    beta[h] = 1.0f / (1.0f + __expf(-b[h]));
}

// One decode step for one v-head. grid = 32 (v-heads), block = 256 (8 warps),
// 4 blocks/SM.
//
// `S` is [hv][v-dim][k-dim] FP32 and lives only in VRAM (zero-initialised at
// RESET, never serialised), so its layout is ours to choose. V-rows are
// completely independent until the final RMSNorm over o[0..127], which makes
// the recurrence a pure per-row streaming problem:
//
//   lane l of a warp holds k4 = k[4l..4l+3] and q4 = q[4l..4l+3] in registers
//   (32 lanes x 4 = all 128 k-dims), so each row is 32 lanes x float4 = 512 B
//   = four exact cache lines, read and written with LDG.E.128 / STG.E.128.
//   warp w owns rows r = w, w+8, ... (16 rows), vhat/o are 5-step
//   __shfl_xor_sync reductions with no __syncthreads() in the loop.
//
// The old form walked each row serially inside one thread and re-read the
// whole 64 KiB head three times, at 326 us/step.
//
// `hk` is the K-head paired with this v-head. The `.q4e` checkpoint uses HF's
// grouped `repeat_interleave(2)` order (`hk = hv >> 1`); the GGUF conversion
// reorders V-heads to the tiled `(2, 16)` order of `_LinearAttentionVReorderBase`
// (`hk = hv & 15`). Everything else in the step is layout-independent.
__device__ __forceinline__ void qwen4_gdn_step_body(
        float *__restrict__ S, const float *__restrict__ q,
        const float *__restrict__ k, const float *__restrict__ v,
        const float *__restrict__ decay, const float *__restrict__ beta,
        const float *__restrict__ z, const float *__restrict__ norm_w,
        float *__restrict__ y, float eps, int hk) {
    const int hv = blockIdx.x;
    const int hd = QWEN4_GDN_HEAD_DIM;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    float *Sh = S + (size_t)hv * hd * hd;
    const float *qh = q + (size_t)hk * hd;
    const float *kh = k + (size_t)hk * hd;
    const float *vh = v + (size_t)hv * hd;
    const float *zh = z + (size_t)hv * hd;
    const float dec = decay[hv];
    const float bet = beta[hv];

    __shared__ float sv[QWEN4_GDN_HEAD_DIM];
    __shared__ float so[QWEN4_GDN_HEAD_DIM];
    __shared__ float red[QWEN4_GDN_HEAD_DIM / 32];

    if (t < hd) sv[t] = vh[t];

    const float4 k4 = __ldg(reinterpret_cast<const float4 *>(kh) + lane);
    const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qh) + lane);
    __syncthreads();

    for (int r = warp; r < hd; r += 8) {
        float4 *rowp = reinterpret_cast<float4 *>(Sh + (size_t)r * hd);
        float4 s4 = __ldg(rowp + lane);
        s4.x *= dec;
        s4.y *= dec;
        s4.z *= dec;
        s4.w *= dec;

        float vhat = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
        vhat = warp_sum_all(vhat); /* over all 128 k-dims */
        const float dv = bet * (sv[r] - vhat);
        s4.x += dv * k4.x;
        s4.y += dv * k4.y;
        s4.z += dv * k4.z;
        s4.w += dv * k4.w;
        rowp[lane] = s4;

        float ov = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
        ov = warp_sum_all(ov);
        if (lane == 0) so[r] = ov;
    }
    __syncthreads();

    /* gated norm: w * rms(o) * sigmoid(z) */
    float ss = (t < hd) ? so[t] * so[t] : 0.0f;
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float)hd + eps);
    }
    __syncthreads();
    if (t < hd) {
        y[(size_t)hv * hd + t] = so[t] * red[0] * norm_w[t] * (1.0f / (1.0f + __expf(-zh[t])));
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gdn_step(float *__restrict__ S, const float *__restrict__ q,
               const float *__restrict__ k, const float *__restrict__ v,
               const float *__restrict__ decay, const float *__restrict__ beta,
               const float *__restrict__ z, const float *__restrict__ norm_w,
               float *__restrict__ y, float eps) {
    qwen4_gdn_step_body(S, q, k, v, decay, beta, z, norm_w, y, eps, blockIdx.x >> 1);
}

// GGUF tiled V-order: v-head `hv` pairs with k-head `hv % 16`.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gdn_step_tiled(float *__restrict__ S, const float *__restrict__ q,
                     const float *__restrict__ k, const float *__restrict__ v,
                     const float *__restrict__ decay, const float *__restrict__ beta,
                     const float *__restrict__ z, const float *__restrict__ norm_w,
                     float *__restrict__ y, float eps) {
    qwen4_gdn_step_body(S, q, k, v, decay, beta, z, norm_w, y, eps,
                        blockIdx.x & (QWEN4_GDN_HK - 1));
}
