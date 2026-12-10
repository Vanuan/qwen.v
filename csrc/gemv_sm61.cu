// gemv_sm61.cu — Q4_0 x Q8_1 matrix-vector product (GPU SoA weights).
//
// GPU-resident Q4_0 tensors are stored split (see common_sm61.cuh):
//   [ qs: n_out*nb*16 ][ d: n_out*nb*2 ]   (same total bytes as the AoS stream)
//
// Measured on the GTX 1050 Ti Max-Q: the AoS 18-byte stride and a one-row/warp
// kernel reached only ~35 GB/s of the ~103 GB/s streaming ceiling. Coalescing
// the qs loads fixed alignment but not throughput — the kernel was memory-level
// parallelism bound (each warp issued ~2 loads then exited, and
// __launch_bounds__(256,2) capped occupancy). This version processes **4 output
// rows per warp** (4 independent accumulator chains, 4x the in-flight loads) and
// runs 4 blocks/SM.
//
// grid.x = ceil(n_out / (warps_per_block * 4)); block = 256 (8 warps -> 32 rows).
// Device-only: no host launch code here, so the cubin contains no
// cudaLaunchKernel stub and linking never pulls in libcudart.

#include "common_sm61.cuh"
#include "api.h"

#define GEMV_ROWS_PER_WARP 4

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_q4_0(const uint8_t *__restrict__ w,
                const int8_t *__restrict__ q8,
                const float *__restrict__ d8,
                int n_in, int n_out,
                float *__restrict__ y) {
    const int nb = n_in >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * GEMV_ROWS_PER_WARP;

    const size_t qs_row = (size_t)nb * 16;
    const uint8_t *qs0 = w + (size_t)r0 * qs_row;
    const uint16_t *dp0 = reinterpret_cast<const uint16_t *>(w + (size_t)n_out * qs_row)
                          + (size_t)r0 * nb;

    const bool v0 = r0 + 0 < n_out;
    const bool v1 = r0 + 1 < n_out;
    const bool v2 = r0 + 2 < n_out;
    const bool v3 = r0 + 3 < n_out;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const int8_t *qb = q8 + ((size_t)b << 5);
        const float xd = __ldg(d8 + b);
        if (v0) { const int s = q4_dot32_soa(qs0 + (size_t)b * 16, qb); a0 += (float)s * q4_scale_soa(dp0 + b) * xd; }
        if (v1) { const int s = q4_dot32_soa(qs0 + qs_row + (size_t)b * 16, qb); a1 += (float)s * q4_scale_soa(dp0 + nb + b) * xd; }
        if (v2) { const int s = q4_dot32_soa(qs0 + 2 * qs_row + (size_t)b * 16, qb); a2 += (float)s * q4_scale_soa(dp0 + 2 * nb + b) * xd; }
        if (v3) { const int s = q4_dot32_soa(qs0 + 3 * qs_row + (size_t)b * 16, qb); a3 += (float)s * q4_scale_soa(dp0 + 3 * nb + b) * xd; }
    }

    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}
