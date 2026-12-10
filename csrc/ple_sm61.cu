// ple_sm61.cu — Per-Layer Embedding (Engram) gate and short convolution.
//
// Verified against transformers' Qwen4MoeTextPLELayer:
//   key_normed[s]   = (1 + w) grouped RMSNorm(key_proj(emb))
//   query_normed[s] = (1 + w) grouped RMSNorm(h)          # h = 8192-wide state
//   gate[s]         = signed_sqrt(|key[s] . query[s]| / sqrt(hidden_size))
//   gated[s][j]     = sigmoid(gate[s]) * value[j]
//   out             = gated + silu(dilated_conv(norm_conv(gated)))
// and the decoder adds `out` to all hc_count streams.
//
// The conv is depthwise over hc_count*hidden_size channels, kernel 4,
// dilation = ngram_size = 3, so tap t depends on inputs t-9, t-6, t-3, t.
// The cache holds the last (k-1)*dilation = 9 inputs per channel.

#include "common_sm61.cuh"
#include "api.h"

// gated[s][j] = sigmoid(signed_sqrt(|key[s] . query[s]| / sqrt(d))) * value[j].
// grid.x = one block per stream; block = 256. `value` is shared by all streams.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_ple_gate(const float *__restrict__ key, const float *__restrict__ query,
               const float *__restrict__ value, float *__restrict__ gated,
               int d) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    const int t = threadIdx.x;
    const float *ks = key + (size_t)s * d;
    const float *qs = query + (size_t)s * d;

    float acc = 0.0f;
    for (int j = t; j < d; j += blockDim.x) acc += ks[j] * qs[j];
    acc = warp_sum(acc);
    if ((t & 31) == 0) red[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
        const float g = sum / sqrtf((float)d);
        const float a = fmaxf(fabsf(g), 1e-6f);
        const float gate = copysignf(sqrtf(a), g);
        red[0] = 1.0f / (1.0f + __expf(-gate));
    }
    __syncthreads();

    const float sg = red[0];
    float *gs = gated + (size_t)s * d;
    for (int j = t; j < d; j += blockDim.x) gs[j] = sg * value[j];
}

// Depthwise causal conv + silu. One thread per channel, so the 9-value state
// is race-free. y[c] = silu(w0*s[t-9] + w1*s[t-6] + w2*s[t-3] + w3*x[c]).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_ple_conv(const float *__restrict__ x, const float *__restrict__ w,
               float *__restrict__ state, float *__restrict__ y, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    float *st = state + (size_t)c * 9;
    const float *wc = w + (size_t)c * 4;
    const float xc = x[c];

    const float a = wc[0] * st[0] + wc[1] * st[3] + wc[2] * st[6] + wc[3] * xc;
    y[c] = a / (1.0f + __expf(-a));

    st[0] = st[1];
    st[1] = st[2];
    st[2] = st[3];
    st[3] = st[4];
    st[4] = st[5];
    st[5] = st[6];
    st[6] = st[7];
    st[7] = st[8];
    st[8] = xc;
}
