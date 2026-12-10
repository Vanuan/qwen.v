// aux_sm61.cu — the small kernels the forward pass needs around the big ones.
//
// The important one is qwen4_quant_q8_1: every Q4_0 GEMV consumes Q8_1
// activations, and before this file the only producer was router_top8. Without
// a standalone quantiser the engine could not run a GDN layer, a QSA projection
// or the LM head at all.
//
// It must be bit-identical to avx2_moe_quantize_q8_1 so the GPU and CPU paths
// agree: amax/127 scale, 127/amax reciprocal (not 1/(amax/127) — those differ in
// the last ulp), round-half-even, and s8 = d8 * sum(q8).

#include "common_sm61.cuh"
#include "api.h"

// One thread per 32-weight block.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_quant_q8_1(const float *__restrict__ x, int8_t *__restrict__ q,
                 float *__restrict__ d, float *__restrict__ s, int n) {
    const int nb = n >> 5;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;

    const float *xb = x + (size_t)b * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(xb[j]);
        if (a > amax) amax = a;
    }

    if (amax == 0.0f) {
        d[b] = 0.0f;
        s[b] = 0.0f;
        for (int j = 0; j < 32; ++j) q[(size_t)b * 32 + j] = 0;
        return;
    }

    const float db = amax / 127.0f;
    const float id = 127.0f / amax; /* match avx2_moe, not 1/db */
    int isum = 0;
    for (int j = 0; j < 32; ++j) {
        int v = __float2int_rn(xb[j] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        q[(size_t)b * 32 + j] = (int8_t)v;
        isum += v;
    }
    d[b] = db;
    s[b] = db * (float)isum; /* ggml Q8_1 convention */
}

// Single-block RMSNorm with the learned weight. Qwen4MoeTextRMSNorm is
// (1 + w) * rms(x), not w * rms(x): the weights initialise to zero and the
// additive form is what the checkpoint was trained with.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_rmsnorm_f32(const float *__restrict__ x, const float *__restrict__ w,
                  float *__restrict__ y, int n, float eps) {
    __shared__ float red[32];
    const int t = threadIdx.x;

    float ss = 0.0f;
    for (int i = t; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[i];
        red[0] = rsqrtf(s / (float)n + eps);
    }
    __syncthreads();

    const float sc = red[0];
    for (int i = t; i < n; i += blockDim.x) y[i] = x[i] * sc * (1.0f + w[i]);
}

// Grouped RMSNorm: one block per group, RMS inside `group`, (1 + w).
// hc_norm / norm_key / norm_query / norm_conv use group = hidden_size (2048)
// over an 8192-wide vector; q_norm / k_norm use group = head_dim.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_rmsnorm_grouped_f32(const float *__restrict__ x, const float *__restrict__ w,
                          float *__restrict__ y, int n_groups, int group, float eps) {
    __shared__ float red[32];
    const int g = blockIdx.x;
    const int t = threadIdx.x;
    const float *xg = x + (size_t)g * group;
    float *yg = y + (size_t)g * group;
    const float *wg = w + (size_t)g * group;

    float ss = 0.0f;
    for (int i = t; i < group; i += blockDim.x) ss += xg[i] * xg[i];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float)group + eps);
    }
    __syncthreads();

    const float sc = red[0];
    for (int i = t; i < group; i += blockDim.x) yg[i] = xg[i] * sc * (1.0f + wg[i]);
}

// y[i] *= sigmoid(w . x), with w Q4_0 and x given as Q8_1 (the packet's copy).
// Qwen4MoeTextSparseMoeBlock gates the shared expert this way before adding it.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_shared_expert_gate(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                         const float *__restrict__ d8, float *__restrict__ y, int n) {
    __shared__ float red[32];
    const int nb = n >> 5;
    const int t = threadIdx.x;
    const uint8_t *qs = w;
    const uint16_t *dp = reinterpret_cast<const uint16_t *>(w + (size_t)nb * 16);

    float acc = 0.0f;
    for (int b = t; b < nb; b += blockDim.x) {
        acc += (float)q4_dot32_soa(qs + (size_t)b * 16, q8 + ((size_t)b << 5)) * q4_scale_soa(dp + b) * d8[b];
    }
    acc = warp_sum(acc);
    if ((t & 31) == 0) red[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = 1.0f / (1.0f + __expf(-s));
    }
    __syncthreads();

    const float g = red[0];
    for (int i = t; i < n; i += blockDim.x) y[i] *= g;
}

// y[i] *= sigmoid(w . x), with w and x FP32. GGUF's ffn_gate_inp_shexp is F32
// (not the .q4e Q4_0 SoA form), so the shared-expert gate needs an FP32 dot.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_shared_expert_gate_f32(const float *__restrict__ w, const float *__restrict__ x,
                             float *__restrict__ y, int n) {
    __shared__ float red[32];
    const int t = threadIdx.x;
    float acc = 0.0f;
    for (int i = t; i < n; i += blockDim.x) acc += w[i] * x[i];
    acc = warp_sum(acc);
    if ((t & 31) == 0) red[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = 1.0f / (1.0f + __expf(-s));
    }
    __syncthreads();
    const float g = red[0];
    for (int i = t; i < n; i += blockDim.x) y[i] *= g;
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_add_residual(const float *__restrict__ a, const float *__restrict__ b,
                   float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_zero_f32(float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.0f;
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_swiglu_f32(const float *__restrict__ g, const float *__restrict__ u,
                 float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = silu(g[i]) * u[i];
}

// y[i] = silu(x[i] * scale). The GGUF HC down projection folds the reference
// `silu(down / hc_count)` into a generic post-op so it can reuse gguf_gemv.
// In-place (x == y) is safe.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_silu_scale(const float *__restrict__ x, float *__restrict__ y, int n,
                 float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = silu(x[i] * scale);
}

// y[i] = out_scale * sigmoid(x[i] * in_scale). Covers the GGUF HC up projection
// (sigmoid) and the fused injection logits (2 * sigmoid(logit / hc_count)).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_sigmoid_scale(const float *__restrict__ x, float *__restrict__ y, int n,
                    float in_scale, float out_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = out_scale / (1.0f + __expf(-x[i] * in_scale));
}

// Read-only streaming ceiling: xor-accumulate uint4 words; the conditional
// store is data-dependent so ptxas keeps every load, and it is never taken.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_stream_bw(const void *__restrict__ p, int n4, unsigned *__restrict__ sink) {
    const uint4 *v = reinterpret_cast<const uint4 *>(p);
    unsigned a = 0u;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const uint4 t = __ldg(v + i);
        a ^= t.x ^ t.y ^ t.z ^ t.w;
    }
    if (a == 0x12345678u) sink[0] = a;
}
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_argmax_f32(const float *__restrict__ x, int *__restrict__ out, int n) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int t = threadIdx.x;

    float mv = -INFINITY;
    int mi = 0;
    for (int i = t; i < n; i += blockDim.x) {
        const float v = x[i];
        if (v > mv) {
            mv = v;
            mi = i;
        }
    }

    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, mv, o);
        const int oi = __shfl_down_sync(0xffffffffu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
    if ((t & 31) == 0) {
        bv[t >> 5] = mv;
        bi[t >> 5] = mi;
    }
    __syncthreads();

    if (t == 0) {
        float best = bv[0];
        int bidx = bi[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w) {
            if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) {
                best = bv[w];
                bidx = bi[w];
            }
        }
        *out = bidx;
    }
}
