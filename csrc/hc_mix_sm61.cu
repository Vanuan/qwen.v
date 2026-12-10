// hc_mix_sm61.cu — HyperConnection low-rank mixer (343 M params in total,
// ~20% of dense decode traffic) and the four-stream residual update.
//
// Verified against transformers' Qwen4MoeTextGatedResidual. With
//   xn   = grouped RMSNorm(h, group = hidden_size)          # (1 + w)
//   mid  = silu(W_down @ xn / hc_count)                     # [hc_lowrank]
//   u    = sigmoid(W_up @ mid)                              # [hc_count*D]
//   m[j] = mean_s u[s, j] * xn[s, j]                        # [D]
//   inj  = 2 * sigmoid(W_inject @ xn / hc_count)            # [hc_count]
// the decoder layer runs the block on m, then
//   h[s, j] = h[s, j] + inj[s] * block_out[j]
//
// The three GEMV-shaped pieces stay separate launches: a fused single-block
// version cannot fill 5 SMs for the 8192-wide up-projection, and the 1 KiB
// bottleneck round trip is cheaper than that idle time.
//
// Norm is NOT applied here: callers run qwen4_rmsnorm_grouped_f32 first and
// feed xn to both the down projection and the injection.

#include "common_sm61.cuh"
#include "api.h"

static_assert(QWEN4_HC_STREAMS * QWEN4_D_MODEL == 8192,
              "hc input width must be HC_STREAMS * D_MODEL");
static_assert(QWEN4_HC_LOWRANK == 256, "hc_down assumes a 256-wide bottleneck");

// b[row] = silu((W_down[row, :] . xn) / hc_count), row in [0, 256).
//
// Rows are split 4-per-warp with 8 lanes each: a lane owns one 16-byte Q4_0
// SoA block per step, so a warp's 8 lanes read a contiguous 128-byte run of a
// row (one cache line) instead of 8 rows 4 KiB apart. The old 1-thread/row
// form touched one 32-byte sector per 16-byte load and ran 1 block on 1 SM.
__device__ __forceinline__ float q4_soa_row_part(const uint8_t *rowqs,
                                                const uint16_t *rowd,
                                                const int8_t *q8,
                                                const float *d8,
                                                int nb, int lane8) {
    float acc = 0.0f;
    for (int b = lane8; b < nb; b += 8) {
        const int s = q4_dot32_soa(rowqs + (size_t)b * 16, q8 + ((size_t)b << 5));
        acc += (float)s * q4_scale_soa(rowd + b) * __ldg(d8 + b);
    }
    return acc;
}

// Sum a value across the 8 lanes that own one row (width 8 keeps groups apart).
__device__ __forceinline__ float row_reduce8(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    return v;
}

extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_down(const uint8_t *__restrict__ w,
              const int8_t *__restrict__ q8,
              const float *__restrict__ d8,
              int n_in, int n_out,
              float *__restrict__ bn) {
    const int t = threadIdx.x;
    const int rl = (t & 31) & 7;   /* lane inside its row */
    const int rw = (t & 31) >> 3;  /* row inside the warp */
    const int row = blockIdx.x * 32 + (t >> 5) * 4 + rw;
    const int nb = n_in >> 5;
    const int r = row < n_out ? row : 0;

    const uint8_t *rowqs = w + (size_t)r * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w + (size_t)n_out * (size_t)nb * 16) +
                           (size_t)r * nb;

    const float acc = row_reduce8(q4_soa_row_part(rowqs, rowd, q8, d8, nb, rl));
    if (row < n_out && rl == 0) bn[row] = silu(acc / (float)QWEN4_HC_STREAMS);
}

// y[row] = sigmoid(W_up[row, :] . mid), row in [0, 8192).
// nb = 8 here, so each lane consumes exactly one block and the 3-step shuffle
// replaces what used to be 1 warp/row with 24 of 32 lanes idle.
extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_up(const uint8_t *__restrict__ w,
            const int8_t *__restrict__ q8,
            const float *__restrict__ d8,
            int n_in, int n_out,
            float *__restrict__ y) {
    const int t = threadIdx.x;
    const int rl = (t & 31) & 7;
    const int rw = (t & 31) >> 3;
    const int row = blockIdx.x * 32 + (t >> 5) * 4 + rw;
    const int nb = n_in >> 5;
    const int r = row < n_out ? row : 0;

    const uint8_t *rowqs = w + (size_t)r * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w + (size_t)n_out * (size_t)nb * 16) +
                           (size_t)r * nb;

    const float acc = row_reduce8(q4_soa_row_part(rowqs, rowd, q8, d8, nb, rl));
    if (row < n_out && rl == 0) y[row] = 1.0f / (1.0f + __expf(-acc));
}

// mixed[j] = mean over streams of u[s, j] * xn[s, j]
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_reduce(const float *__restrict__ u, const float *__restrict__ xn,
                float *__restrict__ mixed, int d, int streams) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) acc += u[(size_t)s * d + j] * xn[(size_t)s * d + j];
    mixed[j] = acc / (float)streams;
}

// inj[s] = 2 * sigmoid((W_inject[s, :] . xn) / hc_count). Q4_0 weights x Q8_1 xn.
// grid.x = hc_count (one block per stream), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_hc_inject(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                const float *__restrict__ d8, float *__restrict__ inj,
                int n, int streams) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    const int nb = n >> 5;
    const int t = threadIdx.x;
    const uint8_t *row = w + (size_t)s * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(w + (size_t)streams * (size_t)nb * 16)
                           + (size_t)s * nb;

    float acc = 0.0f;
    for (int b = t; b < nb; b += blockDim.x) {
        acc += (float)q4_dot32_soa(row + (size_t)b * 16, q8 + ((size_t)b << 5)) * q4_scale_soa(rowd + b) * d8[b];
    }
    acc = warp_sum(acc);
    if ((t & 31) == 0) red[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
        inj[s] = 2.0f / (1.0f + __expf(-sum / (float)streams));
    }
}

// h[s, j] += inj[s] * y[j]. grid covers hc_count * d.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_post(float *__restrict__ h, const float *__restrict__ inj,
              const float *__restrict__ y, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = d * QWEN4_HC_STREAMS;
    if (i >= total) return;
    const int s = i / d;
    h[i] += inj[s] * y[i - s * d];
}
