#include "quant_gpu.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace oq_gpu {
namespace {

struct GpuState {
    bool init_done = false;
    bool ok = false;
    int dev = 0;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    // Reusable device buffers (grow-only, <256 MB typical)
    void* d_x = nullptr;   size_t cap_x = 0;
    void* d_w = nullptr;   size_t cap_w = 0;
    void* d_b = nullptr;   size_t cap_b = 0;
    void* d_col = nullptr; size_t cap_col = 0;
    void* d_y = nullptr;   size_t cap_y = 0;
    void* d_z = nullptr;   size_t cap_z = 0;
    void* d_p = nullptr;   size_t cap_p = 0;

    std::mutex mu;

    bool ensure(void*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return true;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        size_t alloc = std::max(need, size_t(1 << 20));
        if (cudaMalloc(&ptr, alloc) != cudaSuccess) return false;
        cap = alloc;
        return true;
    }

    bool init() {
        if (init_done) return ok;
        init_done = true;
        const char* env = std::getenv("OQ_GPU");
        if (env && std::atoi(env) < 0) return false;
        int cnt = 0;
        if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) return false;
        dev = env ? std::atoi(env) : 0;
        if (dev >= cnt) dev = 0;
        if (cudaSetDevice(dev) != cudaSuccess) return false;
        if (cudaStreamCreate(&stream) != cudaSuccess) return false;
        if (cublasCreate(&cublas) != cudaSuccess) return false;
        cublasSetStream(cublas, stream);
        ok = true;
        return true;
    }
};

static GpuState& st() {
    static GpuState s;
    return s;
}

// ---- FP64 kernels for fnet.cpp::weighted() ----

// im2col for a single group g over pixel chunk [p0, p0 + P):
// X is [N, H, W_in, C] float32.
// col is [P, kk * ci] double (row-major: row p, col (u*k+v)*ci + j).
__global__ void im2col_f32_to_f64_group(
    const float* __restrict__ X, double* __restrict__ col,
    int64_t H, int64_t W_in, int64_t C,
    int64_t ho, int64_t wo, int64_t k, int64_t ci, int64_t g_off,
    int64_t sh, int64_t sw, int64_t d, int64_t pt, int64_t pl,
    int64_t p0, int64_t P) {
    const int64_t Kdim = k * k * ci;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = P * Kdim;
    if (idx >= tot) return;
    const int64_t p = idx / Kdim;
    const int64_t kc = idx - p * Kdim;
    const int64_t j = kc % ci;
    const int64_t uv = kc / ci;
    const int64_t u = uv / k;
    const int64_t v = uv - u * k;

    const int64_t gp = p0 + p;
    const int64_t q = gp % wo;
    const int64_t tmp = gp / wo;
    const int64_t r = tmp % ho;
    const int64_t n = tmp / ho;

    const int64_t b = r * sh + u * d - pt;
    const int64_t c = q * sw + v * d - pl;
    double val = 0.0;
    if (b >= 0 && b < H && c >= 0 && c < W_in) {
        val = double(X[((n * H + b) * W_in + c) * C + g_off + j]);
    }
    col[idx] = val;
}

// Add bias and optionally cast to float32 Z_out for [P, O] double Y_chunk
__global__ void add_bias_f64(
    double* __restrict__ Y, float* __restrict__ Z, const double* __restrict__ b,
    int64_t P, int64_t O) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = P * O;
    if (idx >= tot) return;
    const int64_t o = idx % O;
    const double v = Y[idx] + b[o];
    Y[idx] = v;
    if (Z) Z[idx] = float(v);
}

// Direct FP64 depthwise conv2d: ci == 1 && co == 1 (G == O == C)
__global__ void dw_conv_f64(
    const float* __restrict__ X, const double* __restrict__ W, const double* __restrict__ b,
    double* __restrict__ Y, float* __restrict__ Z,
    int64_t H, int64_t W_in, int64_t O,
    int64_t ho, int64_t wo, int64_t k,
    int64_t sh, int64_t sw, int64_t d, int64_t pt, int64_t pl,
    int64_t p0, int64_t P) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = P * O;
    if (idx >= tot) return;
    const int64_t o = idx % O;
    const int64_t p = idx / O;
    const int64_t gp = p0 + p;
    const int64_t q = gp % wo;
    const int64_t tmp = gp / wo;
    const int64_t r = tmp % ho;
    const int64_t n = tmp / ho;

    double acc = 0.0;
    for (int64_t u = 0; u < k; u++) {
        const int64_t br = r * sh + u * d - pt;
        if (br < 0 || br >= H) continue;
        for (int64_t v = 0; v < k; v++) {
            const int64_t bc = q * sw + v * d - pl;
            if (bc < 0 || bc >= W_in) continue;
            const double xv = double(X[((n * H + br) * W_in + bc) * O + o]);
            const double wv = W[(u * k + v) * O + o];
            acc += xv * wv;
        }
    }
    acc += b[o];
    Y[idx] = acc;
    if (Z) Z[idx] = float(acc);
}

// ---- Exact integer kernels for engine.cpp::conv() ----

__device__ __forceinline__ int64_t d_wrap(int64_t x, int bits, bool sign) {
    if (bits >= 63) return x;
    const int64_t m = int64_t(1) << bits;
    const int64_t lo = sign ? -(m >> 1) : 0;
    return ((x - lo) & (m - 1)) + lo;
}

__device__ __forceinline__ int64_t d_fit(int64_t x, int bits, bool sign, bool wrap_f, bool sym) {
    if (wrap_f) x = d_wrap(x, bits, sign);
    const int64_t hi = sign ? (int64_t(1) << (bits - 1)) - 1 : (int64_t(1) << bits) - 1;
    const int64_t lo = sign ? -hi - (sym ? 0 : 1) : 0;
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ int64_t d_even(int64_t x, int s) {
    if (s <= 0) return x << (-s);
    const int64_t h = int64_t(1) << (s - 1);
    const int64_t q = (x + h) >> s;
    return q - ((q & 1) & int64_t((x & ((int64_t(1) << s) - 1)) == h));
}

// Direct exact int64 conv2d kernel (works for ALL s, 8-bit, 16-bit, grouped, depthwise, dilated)
// X: padded [C, H, W] int32, K: [co, ci, kh, kw] int32, Y: [co, ho, wo] int32
__global__ void conv_int_exact_kernel(
    const int32_t* __restrict__ X, const int32_t* __restrict__ K, int32_t* __restrict__ Y,
    int64_t H, int64_t W, int64_t co, int64_t ci, int64_t cg,
    int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw,
    int64_t ho, int64_t wo, int s,
    int q_bits, bool q_sign, bool q_wrap, bool q_sym) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t hw = ho * wo;
    const int64_t tot = co * hw;
    if (idx >= tot) return;
    const int64_t k = idx / hw;
    const int64_t rem = idx - k * hw;
    const int64_t r = rem / wo;
    const int64_t q = rem - r * wo;

    const int64_t g0 = (k / cg) * ci;
    const int32_t* kk = K + k * ci * kh * kw;
    int64_t acc = 0;
    const int64_t r0 = r * sh;
    const int64_t q0 = q * sw;
    if (s == 0) {
        int64_t f = 0;
        for (int64_t i = 0; i < ci; i++) {
            const int32_t* xi = X + (g0 + i) * H * W;
            for (int64_t u = 0; u < kh; u++) {
                const int32_t* row = xi + (r0 + u * dh) * W + q0;
                for (int64_t v = 0; v < kw; v++, f++) {
                    const int32_t m = kk[f];
                    if (m) acc += int64_t(row[v * dw]) * int64_t(m);
                }
            }
        }
    } else {
        int64_t f = 0;
        for (int64_t i = 0; i < ci; i++) {
            const int32_t* xi = X + (g0 + i) * H * W;
            for (int64_t u = 0; u < kh; u++) {
                const int32_t* row = xi + (r0 + u * dh) * W + q0;
                for (int64_t v = 0; v < kw; v++, f++) {
                    const int32_t m = kk[f];
                    if (m) acc += d_even(int64_t(row[v * dw]) * int64_t(m), s);
                }
            }
        }
    }
    Y[idx] = int32_t(d_fit(acc, q_bits, q_sign, q_wrap, q_sym));
}

// Fast chunked-SGEMM path for s==0 & small 8-bit products (xm * km * CH <= 2^23, exact in FP32!)
// im2col CHW int32 -> [Kdim, P] float32 (column-major for cuBLAS: Kdim rows x P cols, or row-major [P, Kdim])
// Here we store row-major col[k_idx, p] = X_val so in cuBLAS (column-major), col is (P x Kdim) with ld=P!
__global__ void im2col_i32_to_f32_chw(
    const int32_t* __restrict__ X, float* __restrict__ col,
    int64_t H, int64_t W, int64_t ci, int64_t g0,
    int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw,
    int64_t ho, int64_t wo, int64_t p0, int64_t P) {
    const int64_t Kdim = ci * kh * kw;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = Kdim * P;
    if (idx >= tot) return;
    const int64_t f = idx / P;
    const int64_t p = idx - f * P;
    const int64_t gp = p0 + p;
    const int64_t r = gp / wo;
    const int64_t q = gp - r * wo;

    const int64_t v = f % kw;
    const int64_t t1 = f / kw;
    const int64_t u = t1 % kh;
    const int64_t i = t1 / kh;
    col[idx] = float(X[((g0 + i) * H + r * sh + u * dh) * W + q * sw + v * dw]);
}

__global__ void i32_to_f32_buf(const int32_t* __restrict__ a, float* __restrict__ b, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) b[i] = float(a[i]);
}

// Accumulate partial float32 GEMM results [parts, cg, P] into int64 -> fit -> Y[g*cg + k, p0 + p]
__global__ void reduce_parts_fit(
    const float* __restrict__ parts_buf, int32_t* __restrict__ Y,
    int parts, int64_t cg, int64_t P, int64_t g_out_off, int64_t hw, int64_t p0,
    int q_bits, bool q_sign, bool q_wrap, bool q_sym) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = cg * P;
    if (idx >= tot) return;
    const int64_t k = idx / P;
    const int64_t p = idx - k * P;
    int64_t acc = 0;
    for (int pt = 0; pt < parts; pt++) {
        acc += llrint(double(parts_buf[int64_t(pt) * tot + idx]));
    }
    Y[(g_out_off + k) * hw + p0 + p] = int32_t(d_fit(acc, q_bits, q_sign, q_wrap, q_sym));
}

}  // namespace

bool available() {
    auto& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.init();
}

bool weighted_conv_f64(
    const float* X, int64_t N, int64_t H, int64_t W_in, int64_t C,
    const double* W, const double* b,
    int64_t O, int64_t k, int64_t ci, int64_t G,
    int64_t sh, int64_t sw, int64_t d, int64_t pt, int64_t pl,
    int64_t ho, int64_t wo,
    float* Z_out, double* Y_out) {
    const int64_t P_tot = N * ho * wo;
    const int64_t macs = P_tot * O * ci * k * k;
    if (macs < 500000) return false;

    auto& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.init()) return false;
    cudaSetDevice(s.dev);

    const size_t x_bytes = size_t(N * H * W_in * C) * sizeof(float);
    const size_t w_bytes = size_t(k * k * ci * O) * sizeof(double);
    const size_t b_bytes = size_t(O) * sizeof(double);
    if (!s.ensure(s.d_x, s.cap_x, x_bytes)) return false;
    if (!s.ensure(s.d_w, s.cap_w, w_bytes)) return false;
    if (!s.ensure(s.d_b, s.cap_b, b_bytes)) return false;

    cudaMemcpyAsync(s.d_x, X, x_bytes, cudaMemcpyHostToDevice, s.stream);
    cudaMemcpyAsync(s.d_w, W, w_bytes, cudaMemcpyHostToDevice, s.stream);
    cudaMemcpyAsync(s.d_b, b, b_bytes, cudaMemcpyHostToDevice, s.stream);

    const int64_t co = O / G;
    const int64_t Kdim = k * k * ci;
    // Pick chunk size so d_col + d_y stay <= ~128 MB VRAM
    const int64_t bytes_per_px = std::max<int64_t>(1, (Kdim + O) * 8);
    const int64_t P_chunk = std::max<int64_t>(1024, std::min<int64_t>(P_tot, (128LL << 20) / bytes_per_px));

    if (!s.ensure(s.d_y, s.cap_y, size_t(P_chunk * O) * sizeof(double))) return false;
    if (Z_out && !s.ensure(s.d_z, s.cap_z, size_t(P_chunk * O) * sizeof(float))) return false;

    if (ci == 1 && co == 1) {
        for (int64_t p0 = 0; p0 < P_tot; p0 += P_chunk) {
            const int64_t P = std::min(P_chunk, P_tot - p0);
            const int64_t tot = P * O;
            const int grid = int((tot + 255) / 256);
            dw_conv_f64<<<grid, 256, 0, s.stream>>>(
                (const float*)s.d_x, (const double*)s.d_w, (const double*)s.d_b,
                (double*)s.d_y, Z_out ? (float*)s.d_z : nullptr,
                H, W_in, O, ho, wo, k, sh, sw, d, pt, pl, p0, P);
            cudaMemcpyAsync(Y_out + p0 * O, s.d_y, size_t(P * O) * sizeof(double), cudaMemcpyDeviceToHost, s.stream);
            if (Z_out) cudaMemcpyAsync(Z_out + p0 * O, s.d_z, size_t(P * O) * sizeof(float), cudaMemcpyDeviceToHost, s.stream);
        }
        cudaStreamSynchronize(s.stream);
        return true;
    }

    if (!s.ensure(s.d_col, s.cap_col, size_t(P_chunk * Kdim) * sizeof(double))) return false;
    const double one = 1.0, zero = 0.0;
    for (int64_t p0 = 0; p0 < P_tot; p0 += P_chunk) {
        const int64_t P = std::min(P_chunk, P_tot - p0);
        for (int64_t g = 0; g < G; g++) {
            const int64_t tot_col = P * Kdim;
            im2col_f32_to_f64_group<<<int((tot_col + 255) / 256), 256, 0, s.stream>>>(
                (const float*)s.d_x, (double*)s.d_col,
                H, W_in, C, ho, wo, k, ci, g * ci, sh, sw, d, pt, pl, p0, P);
            // Row-major: Y_g[P, co] (ld=O) = col[P, Kdim] (ld=Kdim) * W_g[Kdim, co] (ld=O)
            // Column-major equivalent: Y_g^T[co, P] (ld=O) = W_g^T[co, Kdim] (ld=O) * col^T[Kdim, P] (ld=Kdim)
            cublasDgemm(
                s.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                int(co), int(P), int(Kdim),
                &one,
                (const double*)s.d_w + g * co, int(O),
                (const double*)s.d_col, int(Kdim),
                &zero,
                (double*)s.d_y + g * co, int(O));
        }
        const int64_t tot_y = P * O;
        add_bias_f64<<<int((tot_y + 255) / 256), 256, 0, s.stream>>>(
            (double*)s.d_y, Z_out ? (float*)s.d_z : nullptr, (const double*)s.d_b, P, O);
        cudaMemcpyAsync(Y_out + p0 * O, s.d_y, size_t(P * O) * sizeof(double), cudaMemcpyDeviceToHost, s.stream);
        if (Z_out) cudaMemcpyAsync(Z_out + p0 * O, s.d_z, size_t(P * O) * sizeof(float), cudaMemcpyDeviceToHost, s.stream);
    }
    cudaStreamSynchronize(s.stream);
    return true;
}

bool conv_int32(
    const int32_t* X, int64_t c, int64_t H, int64_t W,
    const int32_t* K, int64_t co, int64_t ci, int64_t cg,
    int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw,
    int64_t ho, int64_t wo, int s_shift, int64_t xm, int64_t km,
    int q_bits, bool q_sign, bool q_wrap, bool q_sym,
    int32_t* y) {
    const int64_t hw = ho * wo;
    const int64_t macs = co * hw * ci * kh * kw;
    if (macs < 500000) return false;

    auto& st_ = st();
    std::lock_guard<std::mutex> lk(st_.mu);
    if (!st_.init()) return false;
    cudaSetDevice(st_.dev);

    const size_t x_bytes = size_t(c * H * W) * sizeof(int32_t);
    const size_t k_bytes = size_t(co * ci * kh * kw) * sizeof(int32_t);
    const size_t y_bytes = size_t(co * hw) * sizeof(int32_t);
    if (!st_.ensure(st_.d_x, st_.cap_x, x_bytes)) return false;
    if (!st_.ensure(st_.d_w, st_.cap_w, k_bytes)) return false;
    if (!st_.ensure(st_.d_y, st_.cap_y, y_bytes)) return false;

    cudaMemcpyAsync(st_.d_x, X, x_bytes, cudaMemcpyHostToDevice, st_.stream);
    cudaMemcpyAsync(st_.d_w, K, k_bytes, cudaMemcpyHostToDevice, st_.stream);

    const int64_t G = co / cg;
    const int64_t Kdim = ci * kh * kw;

    // Fast path: s == 0, non-depthwise (ci > 1 && cg > 1), and xm * km <= 32768 so chunk CH=256 fits EXACTLY in FP32 (256 * 32768 = 2^23 <= 2^24)!
    if (s_shift == 0 && ci > 1 && cg > 1 && xm > 0 && km > 0 && xm * km <= 32768) {
        const int64_t CH = std::max<int64_t>(1, std::min<int64_t>(512, (1LL << 23) / (xm * km)));
        const int parts = int((Kdim + CH - 1) / CH);
        const int64_t P_chunk = std::max<int64_t>(1024, std::min<int64_t>(hw, (96LL << 20) / std::max<int64_t>(1, (Kdim + parts * cg) * 4)));

        if (st_.ensure(st_.d_b, st_.cap_b, size_t(co * Kdim) * sizeof(float)) &&
            st_.ensure(st_.d_col, st_.cap_col, size_t(Kdim * P_chunk) * sizeof(float)) &&
            st_.ensure(st_.d_p, st_.cap_p, size_t(parts * cg * P_chunk) * sizeof(float))) {
            i32_to_f32_buf<<<int((co * Kdim + 255) / 256), 256, 0, st_.stream>>>(
                (const int32_t*)st_.d_w, (float*)st_.d_b, co * Kdim);
            const float one = 1.0f, zero = 0.0f;
            for (int64_t g = 0; g < G; g++) {
                const float* Wg = (const float*)st_.d_b + g * cg * Kdim;  // row-major [cg, Kdim]
                for (int64_t p0 = 0; p0 < hw; p0 += P_chunk) {
                    const int64_t P = std::min(P_chunk, hw - p0);
                    const int64_t tot_col = Kdim * P;
                    im2col_i32_to_f32_chw<<<int((tot_col + 255) / 256), 256, 0, st_.stream>>>(
                        (const int32_t*)st_.d_x, (float*)st_.d_col,
                        H, W, ci, g * ci, kh, kw, sh, sw, dh, dw, ho, wo, p0, P);
                    // Row-major: Out[cg, P] = Wg[cg, Kdim] * col[Kdim, P]
                    // Col-major: Out^T[P, cg] (ld=P) = col^T[P, Kdim] (ld=P) * Wg^T[Kdim, cg] (ld=Kdim)
                    for (int pt = 0; pt < parts; pt++) {
                        const int64_t k0 = int64_t(pt) * CH;
                        const int kk = int(std::min(CH, Kdim - k0));
                        cublasSgemm(
                            st_.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            int(P), int(cg), kk,
                            &one,
                            (const float*)st_.d_col + k0 * P, int(P),
                            Wg + k0, int(Kdim),
                            &zero,
                            (float*)st_.d_p + int64_t(pt) * cg * P, int(P));
                    }
                    const int64_t tot_y = cg * P;
                    reduce_parts_fit<<<int((tot_y + 255) / 256), 256, 0, st_.stream>>>(
                        (const float*)st_.d_p, (int32_t*)st_.d_y,
                        parts, cg, P, g * cg, hw, p0,
                        q_bits, q_sign, q_wrap, q_sym);
                }
            }
            cudaMemcpyAsync(y, st_.d_y, y_bytes, cudaMemcpyDeviceToHost, st_.stream);
            cudaStreamSynchronize(st_.stream);
            return true;
        }
    }

    // General exact int64 kernel (handles s > 0, 16-bit, depthwise, everything!)
    const int64_t tot = co * hw;
    conv_int_exact_kernel<<<int((tot + 255) / 256), 256, 0, st_.stream>>>(
        (const int32_t*)st_.d_x, (const int32_t*)st_.d_w, (int32_t*)st_.d_y,
        H, W, co, ci, cg, kh, kw, sh, sw, dh, dw, ho, wo, s_shift,
        q_bits, q_sign, q_wrap, q_sym);
    cudaMemcpyAsync(y, st_.d_y, y_bytes, cudaMemcpyDeviceToHost, st_.stream);
    cudaStreamSynchronize(st_.stream);
    return true;
}

}  // namespace oq_gpu
