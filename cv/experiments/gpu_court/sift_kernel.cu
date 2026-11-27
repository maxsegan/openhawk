// SIFT keypoint detection, orientation and descriptors on the GPU, after OpenCV 5 (sift.simd.hpp).
//
// The Gaussian/DoG pyramid comes from the caller (torch_sift._pyramid). One thread per candidate
// pixel runs OpenCV's extremum test, adjustLocalExtrema and calcOrientationHist. One thread per
// keypoint runs calcSIFTDescriptor. Each loop visits samples in OpenCV's order and accumulates
// sequentially, so the results are deterministic, with no float atomics. fastAtan2 is OpenCV's
// polynomial. Keypoints are appended with an integer atomic counter and canonically sorted by the
// caller.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <climits>

#define N_LAYERS 3
#define BORDER 5
#define MAX_STEPS 5
#define ORI_BINS 36
#define D 4
#define NB 8

struct Keypoint {
    float x, y, size, response, angle, xi;
    int octave, layer, r, c, peak;
};

__device__ __forceinline__ float fast_atan(float y, float x) {
    const float k = (float)(180.0 / 3.14159265358979323846);
    const float p1 = 0.9997878412794807f * k, p3 = -0.3258083974640975f * k;
    const float p5 = 0.1555786518463281f * k, p7 = -0.04432655554792128f * k;
    const float eps = (float)2.220446049250313e-16;
    float ax = fabsf(x), ay = fabsf(y), a, c, c2;
    if (ax >= ay) {
        c = __fdiv_rn(ay, __fadd_rn(ax, eps));
        c2 = __fmul_rn(c, c);
        a = __fmul_rn(__fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(p7, c2), p5), c2), p3), c2), p1), c);
    } else {
        c = __fdiv_rn(ax, __fadd_rn(ay, eps));
        c2 = __fmul_rn(c, c);
        a = __fsub_rn(90.f, __fmul_rn(__fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(p7, c2), p5), c2), p3), c2), p1), c));
    }
    if (x < 0) a = __fsub_rn(180.f, a);
    if (y < 0) a = __fsub_rn(360.f, a);
    return a;
}

// 3x3 solve with partial pivoting (OpenCV Matx::solve, DECOMP_LU)
__device__ bool solve3(float A[3][3], float b[3], float x[3]) {
    for (int i = 0; i < 3; i++) {
        int k = i;
        for (int j = i + 1; j < 3; j++)
            if (fabsf(A[j][i]) > fabsf(A[k][i])) k = j;
        if (fabsf(A[k][i]) < 1.1920928955078125e-07f) return false;
        if (k != i) {
            for (int j = i; j < 3; j++) { float t = A[i][j]; A[i][j] = A[k][j]; A[k][j] = t; }
            float t = b[i]; b[i] = b[k]; b[k] = t;
        }
        float d = -1.f / A[i][i];
        for (int j = i + 1; j < 3; j++) {
            float alpha = A[j][i] * d;
            for (int c = i + 1; c < 3; c++) A[j][c] += alpha * A[i][c];
            b[j] += alpha * b[i];
        }
    }
    for (int i = 2; i >= 0; i--) {
        float s = b[i];
        for (int k = i + 1; k < 3; k++) s -= A[i][k] * x[k];
        x[i] = s / A[i][i];
    }
    return true;
}

extern "C" __global__ void detect_kernel(const float *dog, const float *gauss, int H, int W, int octave,
                                         float threshold, float contrast, float edge, float sigma,
                                         Keypoint *out, int *count, int capacity) {
    const long long total = (long long)N_LAYERS * H * W;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    int layer = 1 + (int)(t / ((long long)H * W));
    int r = (int)((t / W) % H), c = (int)(t % W);
    if (r < BORDER || r >= H - BORDER || c < BORDER || c >= W - BORDER) return;
    const size_t plane = (size_t)H * W;
    const float *img = dog + layer * plane;
    float val = img[(size_t)r * W + c];
    if (!(fabsf(val) > threshold)) return;
    const float *prv = img - plane, *nxt = img + plane;
    bool ok = true;
    for (int dr = -1; dr <= 1 && ok; dr++)
        for (int dc = -1; dc <= 1 && ok; dc++) {
            size_t q = (size_t)(r + dr) * W + (c + dc);
            if (val > 0) {
                if ((dr || dc) && img[q] > val) ok = false;
                if (prv[q] > val || nxt[q] > val) ok = false;
            } else {
                if ((dr || dc) && img[q] < val) ok = false;
                if (prv[q] < val || nxt[q] < val) ok = false;
            }
        }
    if (!ok) return;
    // adjustLocalExtrema
    const float img_scale = 1.f / 255.f;
    const float deriv = img_scale * 0.5f, second = img_scale, cross = img_scale * 0.25f;
    float xi = 0, xr = 0, xc = 0;
    int i = 0;
    for (; i < MAX_STEPS; i++) {
        const float *m = dog + layer * plane, *p = m - plane, *n = m + plane;
#define AT(B, rr, cc) B[(size_t)(rr) * W + (cc)]
        float dD[3] = {(AT(m, r, c + 1) - AT(m, r, c - 1)) * deriv, (AT(m, r + 1, c) - AT(m, r - 1, c)) * deriv,
                       (AT(n, r, c) - AT(p, r, c)) * deriv};
        float v2 = AT(m, r, c) * 2;
        float dxx = (AT(m, r, c + 1) + AT(m, r, c - 1) - v2) * second;
        float dyy = (AT(m, r + 1, c) + AT(m, r - 1, c) - v2) * second;
        float dss = (AT(n, r, c) + AT(p, r, c) - v2) * second;
        float dxy = (AT(m, r + 1, c + 1) - AT(m, r + 1, c - 1) - AT(m, r - 1, c + 1) + AT(m, r - 1, c - 1)) * cross;
        float dxs = (AT(n, r, c + 1) - AT(n, r, c - 1) - AT(p, r, c + 1) + AT(p, r, c - 1)) * cross;
        float dys = (AT(n, r + 1, c) - AT(n, r - 1, c) - AT(p, r + 1, c) + AT(p, r - 1, c)) * cross;
        float A[3][3] = {{dxx, dxy, dxs}, {dxy, dyy, dys}, {dxs, dys, dss}};
        float X[3] = {0, 0, 0};
        if (!solve3(A, dD, X)) { X[0] = X[1] = X[2] = 0; }
        xi = -X[2]; xr = -X[1]; xc = -X[0];
        if (fabsf(xi) < 0.5f && fabsf(xr) < 0.5f && fabsf(xc) < 0.5f) break;
        if (fabsf(xi) > (float)(INT_MAX / 3) || fabsf(xr) > (float)(INT_MAX / 3) || fabsf(xc) > (float)(INT_MAX / 3)) return;
        c += __float2int_rn(xc);
        r += __float2int_rn(xr);
        layer += __float2int_rn(xi);
        if (layer < 1 || layer > N_LAYERS || c < BORDER || c >= W - BORDER || r < BORDER || r >= H - BORDER) return;
    }
    if (i >= MAX_STEPS) return;
    float contr;
    {
        const float *m = dog + layer * plane, *p = m - plane, *n = m + plane;
        float dD[3] = {(AT(m, r, c + 1) - AT(m, r, c - 1)) * deriv, (AT(m, r + 1, c) - AT(m, r - 1, c)) * deriv,
                       (AT(n, r, c) - AT(p, r, c)) * deriv};
        float tt = dD[0] * xc + dD[1] * xr + dD[2] * xi;
        contr = AT(m, r, c) * img_scale + tt * 0.5f;
        if (fabsf(contr) * N_LAYERS < contrast) return;
        float v2 = AT(m, r, c) * 2.f;
        float dxx = (AT(m, r, c + 1) + AT(m, r, c - 1) - v2) * second;
        float dyy = (AT(m, r + 1, c) + AT(m, r - 1, c) - v2) * second;
        float dxy = (AT(m, r + 1, c + 1) - AT(m, r + 1, c - 1) - AT(m, r - 1, c + 1) + AT(m, r - 1, c - 1)) * cross;
        float tr = dxx + dyy, det = dxx * dyy - dxy * dxy;
        if (det <= 0 || tr * tr * edge >= (edge + 1) * (edge + 1) * det) return;
    }
    const float scale = (float)(1 << octave);
    const float size = sigma * powf(2.f, (layer + xi) / N_LAYERS) * scale * 2;
    // calcOrientationHist on the Gaussian layer, OpenCV's loop order
    const float scl_octv = size * 0.5f / scale;
    const int radius = __float2int_rn(4.5f * scl_octv);
    const float sig = 1.5f * scl_octv;
    const float expf_scale = -1.f / (2.f * sig * sig);
    const float *g = gauss + (size_t)layer * plane;
    float temphist[ORI_BINS + 4];
    for (int k = 0; k < ORI_BINS + 4; k++) temphist[k] = 0.f;
    float *th = temphist + 2;
    for (int ii = -radius; ii <= radius; ii++) {
        int y = r + ii;
        if (y <= 0 || y >= H - 1) continue;
        for (int jj = -radius; jj <= radius; jj++) {
            int x = c + jj;
            if (x <= 0 || x >= W - 1) continue;
            float dx = g[(size_t)y * W + x + 1] - g[(size_t)y * W + x - 1];
            float dy = g[(size_t)(y - 1) * W + x] - g[(size_t)(y + 1) * W + x];
            float w = expf((ii * ii + jj * jj) * expf_scale);
            float ori = fast_atan(dy, dx);
            float mag = sqrtf(dx * dx + dy * dy);
            int bin = __float2int_rn((ORI_BINS / 360.f) * ori);
            if (bin >= ORI_BINS) bin -= ORI_BINS;
            if (bin < 0) bin += ORI_BINS;
            th[bin] += w * mag;
        }
    }
    th[-1] = th[ORI_BINS - 1];
    th[-2] = th[ORI_BINS - 2];
    th[ORI_BINS] = th[0];
    th[ORI_BINS + 1] = th[1];
    float hist[ORI_BINS];
    for (int k = 0; k < ORI_BINS; k++) {
        if (k < 32)  // OpenCV's SIMD lanes use fused multiply-adds for bins 0..31
            hist[k] = fmaf(th[k - 2] + th[k + 2], 1.f / 16.f, fmaf(th[k - 1] + th[k + 1], 4.f / 16.f, th[k] * (6.f / 16.f)));
        else
            hist[k] = (th[k - 2] + th[k + 2]) * (1.f / 16.f) + (th[k - 1] + th[k + 1]) * (4.f / 16.f) + th[k] * (6.f / 16.f);
    }
    float omax = hist[0];
    for (int k = 1; k < ORI_BINS; k++) omax = fmaxf(omax, hist[k]);
    const float mag_thr = omax * 0.8f;
    for (int j = 0; j < ORI_BINS; j++) {
        int l = j > 0 ? j - 1 : ORI_BINS - 1;
        int r2 = j < ORI_BINS - 1 ? j + 1 : 0;
        if (hist[j] > hist[l] && hist[j] > hist[r2] && hist[j] >= mag_thr) {
            float bin = j + 0.5f * (hist[l] - hist[r2]) / (hist[l] - 2 * hist[j] + hist[r2]);
            bin = bin < 0 ? ORI_BINS + bin : bin >= ORI_BINS ? bin - ORI_BINS : bin;
            float angle = 360.f - (360.f / ORI_BINS) * bin;
            if (fabsf(angle - 360.f) < 1.1920928955078125e-07f) angle = 0.f;
            int slot = atomicAdd(count, 1);
            if (slot < capacity) {
                Keypoint kp;
                kp.x = (c + xc) * scale;
                kp.y = (r + xr) * scale;
                kp.size = size;
                kp.response = fabsf(contr);
                kp.angle = angle;
                kp.xi = xi;
                kp.octave = octave;
                kp.layer = layer;
                kp.r = r;
                kp.c = c;
                kp.peak = j;
                out[slot] = kp;
            }
        }
    }
#undef AT
}

// calcSIFTDescriptor, one thread per keypoint; `gauss_ptrs[o]` points at octave o's (6, H, W) stack.
extern "C" __global__ void descriptor_kernel(const Keypoint *kps, int n, const float *const *gauss_ptrs,
                                             const int *heights, const int *widths, float *out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const Keypoint kp = kps[t];
    const int H = heights[kp.octave], W = widths[kp.octave];
    const float *img = gauss_ptrs[kp.octave] + (size_t)kp.layer * H * W;
    const float scale = 1.f / (float)(1 << kp.octave);
    const float ptx = kp.x * scale, pty = kp.y * scale;
    const float scl = kp.size * scale * 0.5f;
    float ori = 360.f - kp.angle;
    if (fabsf(ori - 360.f) < 1.1920928955078125e-07f) ori = 0.f;
    const int px = __float2int_rn(ptx), py = __float2int_rn(pty);
    float cos_t = cosf(ori * (float)(3.14159265358979323846 / 180));
    float sin_t = sinf(ori * (float)(3.14159265358979323846 / 180));
    const float bins_per_rad = NB / 360.f;
    const float exp_scale = -1.f / (D * D * 0.5f);
    const float hist_width = 3.f * scl;
    int radius = __float2int_rn(hist_width * 1.4142135623730951f * (D + 1) * 0.5f);
    int diag = (int)sqrt((double)W * W + (double)H * H);
    if (radius > diag) radius = diag;
    cos_t /= hist_width;
    sin_t /= hist_width;
    float hist[(D + 2) * (D + 2) * (NB + 2)];
    for (int k = 0; k < (D + 2) * (D + 2) * (NB + 2); k++) hist[k] = 0.f;
    for (int i = -radius; i <= radius; i++)
        for (int j = -radius; j <= radius; j++) {
            float c_rot = j * cos_t - i * sin_t;
            float r_rot = j * sin_t + i * cos_t;
            float rbin = r_rot + D / 2 - 0.5f;
            float cbin = c_rot + D / 2 - 0.5f;
            int r = py + i, c = px + j;
            if (rbin > -1 && rbin < D && cbin > -1 && cbin < D && r > 0 && r < H - 1 && c > 0 && c < W - 1) {
                float dx = img[(size_t)r * W + c + 1] - img[(size_t)r * W + c - 1];
                float dy = img[(size_t)(r - 1) * W + c] - img[(size_t)(r + 1) * W + c];
                float w = expf((c_rot * c_rot + r_rot * r_rot) * exp_scale);
                float o = fast_atan(dy, dx);
                float mag = sqrtf(dx * dx + dy * dy) * w;
                float obin = (o - ori) * bins_per_rad;
                int r0 = (int)floorf(rbin), c0 = (int)floorf(cbin), o0 = (int)floorf(obin);
                rbin -= r0;
                cbin -= c0;
                obin -= o0;
                if (o0 < 0) o0 += NB;
                if (o0 >= NB) o0 -= NB;
                float v_r1 = mag * rbin, v_r0 = mag - v_r1;
                float v_rc11 = v_r1 * cbin, v_rc10 = v_r1 - v_rc11;
                float v_rc01 = v_r0 * cbin, v_rc00 = v_r0 - v_rc01;
                float v_rco111 = v_rc11 * obin, v_rco110 = v_rc11 - v_rco111;
                float v_rco101 = v_rc10 * obin, v_rco100 = v_rc10 - v_rco101;
                float v_rco011 = v_rc01 * obin, v_rco010 = v_rc01 - v_rco011;
                float v_rco001 = v_rc00 * obin, v_rco000 = v_rc00 - v_rco001;
                int idx = ((r0 + 1) * (D + 2) + c0 + 1) * (NB + 2) + o0;
                hist[idx] += v_rco000;
                hist[idx + 1] += v_rco001;
                hist[idx + (NB + 2)] += v_rco010;
                hist[idx + (NB + 3)] += v_rco011;
                hist[idx + (D + 2) * (NB + 2)] += v_rco100;
                hist[idx + (D + 2) * (NB + 2) + 1] += v_rco101;
                hist[idx + (D + 3) * (NB + 2)] += v_rco110;
                hist[idx + (D + 3) * (NB + 2) + 1] += v_rco111;
            }
        }
    float raw[D * D * NB];
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            int idx = ((i + 1) * (D + 2) + (j + 1)) * (NB + 2);
            hist[idx] += hist[idx + NB];
            hist[idx + 1] += hist[idx + NB + 1];
            for (int k = 0; k < NB; k++) raw[(i * D + j) * NB + k] = hist[idx + k];
        }
    float nrm2 = 0;
    for (int k = 0; k < D * D * NB; k++) nrm2 += raw[k] * raw[k];
    const float thr = sqrtf(nrm2) * 0.2f;
    nrm2 = 0;
    for (int k = 0; k < D * D * NB; k++) {
        float v = fminf(raw[k], thr);
        raw[k] = v;
        nrm2 += v * v;
    }
    nrm2 = 512.f / fmaxf(sqrtf(nrm2), 1.1920928955078125e-07f);
    float *dst = out + (size_t)t * D * D * NB;
    for (int k = 0; k < D * D * NB; k++) {
        float v = rintf(raw[k] * nrm2);
        dst[k] = fminf(fmaxf(v, 0.f), 255.f);
    }
}

extern "C" int sift_detect(const float *dog, const float *gauss, int H, int W, int octave, float threshold,
                           float contrast, float edge, float sigma, void *out, int *count, int capacity) {
    long long total = (long long)N_LAYERS * H * W;
    int threads = 256;
    long long blocks = (total + threads - 1) / threads;
    detect_kernel<<<(unsigned)blocks, threads>>>(dog, gauss, H, W, octave, threshold, contrast, edge, sigma,
                                                 (Keypoint *)out, count, capacity);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int sift_descriptors(const void *kps, int n, const float *const *gauss_ptrs, const int *heights,
                                const int *widths, float *out) {
    if (n == 0) return 0;
    descriptor_kernel<<<(n + 63) / 64, 64>>>((const Keypoint *)kps, n, gauss_ptrs, heights, widths, out);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int keypoint_size() { return (int)sizeof(Keypoint); }
