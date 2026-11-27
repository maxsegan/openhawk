// OpenCV 3x3 L2 chamfer distance transform (integer weights), one CUDA block per image.
//
// Same arithmetic as torch_distance.distance_transform_tensor, in one launch. Rows run in order,
// as in OpenCV's raster passes. Within a row, the left (right) dependency is a min-plus scan,
// computed exactly in int64 as a prefix (suffix) minimum of v[j] -/+ HV*j across the block.
#include <cuda_runtime.h>
#include <stdint.h>
#include <climits>

#define NT 1024

__device__ __forceinline__ long long warp_scan_min(long long v, int lane) {
    for (int o = 1; o < 32; o <<= 1) {
        long long n = __shfl_up_sync(0xffffffff, v, o);
        if (lane >= o && n < v) v = n;
    }
    return v;
}

// Inclusive prefix minimum over the block (one value per thread, in thread order).
__device__ long long block_scan_min(long long v, long long *warp_tot) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_scan_min(v, lane);
    if (lane == 31) warp_tot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        long long t = warp_tot[lane];
        t = warp_scan_min(t, lane);
        warp_tot[lane] = t;
    }
    __syncthreads();
    if (warp > 0) {
        long long p = warp_tot[warp - 1];
        if (p < v) v = p;
    }
    __syncthreads();
    return v;
}

extern "C" __global__ void __launch_bounds__(NT)
    chamfer_kernel(const uint8_t *src, int H, int W, long long HV, long long DIAG, long long DIST_MAX,
                   unsigned int *scratch, float *out, float scale) {
    extern __shared__ long long shm[];  // row buffer (W + 2) then 32 warp totals
    long long *row = shm;
    long long *warp_tot = shm + W + 2;
    const size_t img = (size_t)blockIdx.x * H * W;
    const uint8_t *s = src + img;
    unsigned int *fwd = scratch + img;
    float *dst = out + img;
    const int per = (W + NT - 1) / NT;
    const int j0 = threadIdx.x * per;
    for (int j = threadIdx.x; j < W + 2; j += NT) row[j] = DIST_MAX;
    __syncthreads();
    long long cur[8];
    // forward pass
    for (int i = 0; i < H; i++) {
        long long best = LLONG_MAX;
        for (int k = 0; k < per; k++) {
            int j = j0 + k;
            long long u = LLONG_MAX;
            if (j < W) {
                long long v = row[j] + DIAG;  // row[j+1] is column j (sentinels at 0 and W+1)
                long long t = row[j + 1] + HV;
                if (t < v) v = t;
                t = row[j + 2] + DIAG;
                if (t < v) v = t;
                if (!s[(size_t)i * W + j]) v = 0;
                u = v - HV * j;
            }
            if (u < best) best = u;  // running prefix within the thread's segment
            cur[k] = best;
        }
        long long incl = block_scan_min(best, warp_tot);
        long long carry = __shfl_up_sync(0xffffffff, incl, 1);
        // exclusive prefix for this thread = inclusive of the previous thread
        long long prev_tot = LLONG_MAX;
        {
            int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
            if (lane > 0) prev_tot = carry;
            else if (warp > 0) prev_tot = warp_tot[warp - 1];
        }
        __syncthreads();
        for (int k = 0; k < per; k++) {
            int j = j0 + k;
            if (j >= W) break;
            long long m = cur[k] < prev_tot ? cur[k] : prev_tot;
            long long value = m + HV * j;
            if (value > DIST_MAX) value = DIST_MAX;
            row[j + 1] = value;
            fwd[(size_t)i * W + j] = (unsigned int)value;
        }
        __syncthreads();
    }
    // backward pass
    for (int j = threadIdx.x; j < W + 2; j += NT) row[j] = DIST_MAX;
    __syncthreads();
    for (int i = H - 1; i >= 0; i--) {
        // suffix minimum of w[j] + HV*j: scan the mirrored index jr = W-1-j as a prefix
        long long best = LLONG_MAX;
        for (int k = 0; k < per; k++) {
            int jr = j0 + k;
            long long u = LLONG_MAX;
            if (jr < W) {
                int j = W - 1 - jr;
                long long w = fwd[(size_t)i * W + j];
                long long t = row[j + 2] + DIAG;
                if (t < w) w = t;
                t = row[j + 1] + HV;
                if (t < w) w = t;
                t = row[j] + DIAG;
                if (t < w) w = t;
                u = w + HV * j;
            }
            if (u < best) best = u;
            cur[k] = best;
        }
        long long incl = block_scan_min(best, warp_tot);
        long long carry = __shfl_up_sync(0xffffffff, incl, 1);
        long long prev_tot = LLONG_MAX;
        {
            int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
            if (lane > 0) prev_tot = carry;
            else if (warp > 0) prev_tot = warp_tot[warp - 1];
        }
        __syncthreads();
        for (int k = 0; k < per; k++) {
            int jr = j0 + k;
            if (jr >= W) break;
            int j = W - 1 - jr;
            long long m = cur[k] < prev_tot ? cur[k] : prev_tot;
            long long value = m - HV * j;
            row[j + 1] = value;
            dst[(size_t)i * W + j] = (float)value * scale;
        }
        __syncthreads();
    }
}

extern "C" int chamfer_batch(const uint8_t *src, int B, int H, int W, long long HV, long long DIAG,
                             long long DIST_MAX, unsigned int *scratch, float *out, float scale) {
    if ((W + NT - 1) / NT > 8) return 2;
    size_t shared = sizeof(long long) * (W + 2 + 32);
    chamfer_kernel<<<B, NT, shared>>>(src, H, W, HV, DIAG, DIST_MAX, scratch, out, scale);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
