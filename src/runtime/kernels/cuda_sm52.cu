#include "cuda_sm52.hpp"
#include <cublas_v2.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#define CK(x) do { auto e_ = (x); if (int(e_)) { fprintf(stderr, "cokern_gpu: %s -> %d (line %d)\n", #x, int(e_), __LINE__); abort(); } } while (0)
namespace cokern {
static const int CH = 512;
void* locked(size_t b) { void* p; CK(cudaHostAlloc(&p, b, 0)); return p; } void unlock(void* p) { cudaFreeHost(p); }
template <class T> static T* dev(size_t n) { void* p; CK(cudaMalloc(&p, n * sizeof(T))); return (T*)p; }
__global__ void widen(const uint8_t* a, float* f, int z, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) f[i] = float(int(a[i]) - z); }
__global__ void addup(const float* p, int32_t* c, int parts, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { int s = 0; for (int q = 0; q < parts; q++) s += int(p[size_t(q) * n + i]); c[i] = s; } }
struct GpuMatmul::S { int d; size_t k, m, nmax; int parts; uint8_t* a; float *f, *w, *p; int32_t* c; cudaStream_t q; cublasHandle_t h;
    void calc(size_t n, int za) { widen<<<256, 256, 0, q>>>(a, f, za, int(n * k)); float one = 1, zero = 0;
        for (int i = 0; i < parts; i++) { int kk = int(std::min<size_t>(CH, k - size_t(i) * CH)); CK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, int(m), int(n), kk, &one, w + size_t(i) * CH * m, int(m), f + size_t(i) * CH, int(k), &zero, p + size_t(i) * n * m, int(m))); }
        addup<<<256, 256, 0, q>>>(p, c, parts, int(n * m)); } };
GpuMatmul::GpuMatmul(int d, const int8_t* b, size_t k, size_t m, size_t nmax) : s(new S) { CK(cudaSetDevice(d)); s->d = d; s->k = k; s->m = m; s->nmax = nmax; s->parts = int((k + CH - 1) / CH); s->a = dev<uint8_t>(nmax * k); s->f = dev<float>(nmax * k); s->w = dev<float>(k * m); s->p = dev<float>(s->parts * nmax * m); s->c = dev<int32_t>(nmax * m); CK(cudaStreamCreate(&s->q)); CK(cublasCreate(&s->h)); CK(cublasSetStream(s->h, s->q)); std::vector<float> w(k * m); for (size_t i = 0; i < k * m; i++) w[i] = b[i]; CK(cudaMemcpy(s->w, w.data(), k * m * 4, cudaMemcpyHostToDevice)); }
GpuMatmul::~GpuMatmul() { cudaSetDevice(s->d); cudaFree(s->a); cudaFree(s->f); cudaFree(s->w); cudaFree(s->p); cudaFree(s->c); cublasDestroy(s->h); cudaStreamDestroy(s->q); }
void GpuMatmul::run(const uint8_t* a, int za, int32_t* c, size_t n) { CK(cudaSetDevice(s->d)); CK(cudaMemcpyAsync(s->a, a, n * s->k, cudaMemcpyHostToDevice, s->q)); s->calc(n, za); CK(cudaMemcpyAsync(c, s->c, n * s->m * 4, cudaMemcpyDeviceToHost, s->q)); CK(cudaStreamSynchronize(s->q)); }
template <class F> static double clock_(cudaStream_t q, int t, F f) { f(); CK(cudaStreamSynchronize(q)); auto a = std::chrono::steady_clock::now(); for (int i = 0; i < t; i++) f(); CK(cudaStreamSynchronize(q)); return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / t; }
double GpuMatmul::calc_ms(size_t n, int t) { CK(cudaSetDevice(s->d)); return clock_(s->q, t, [&] { s->calc(n, 0); }); }
__device__ static inline float exp1(float v) { v = fmaxf(v, -87.f); float k = rintf(v * 1.44269504f), r = fmaf(-k, -2.12194440e-4f, fmaf(-k, 0.693359375f, v)), p = 1.f / 720; p = fmaf(p, r, 1.f / 120); p = fmaf(p, r, 1.f / 24); p = fmaf(p, r, 1.f / 6); p = fmaf(p, r, .5f); p = fmaf(p, r, 1.f); p = fmaf(p, r, 1.f); return p * __int_as_float((int(k) + 127) << 23); }
__global__ void soft(const float* x, float* y, int rows, int n) {   // 8 rows per block, 16 threads per row: the 16 lanes of sums of the CPU form
    __shared__ float t[128]; int l = threadIdx.x & 15, g = threadIdx.x >> 4, r = blockIdx.x * 8 + g; float* u = t + 16 * g; bool on = r < rows; x += size_t(r) * n; y += size_t(r) * n; float m = -INFINITY, s = 0;
    if (on) for (int i = l; i < n; i += 16) m = fmaxf(m, x[i]); u[l] = m; __syncthreads(); m = u[0]; for (int i = 1; i < 16; i++) m = fmaxf(m, u[i]); __syncthreads();
    if (on) for (int i = l; i < n; i += 16) { float v = exp1(x[i] - m); y[i] = v; s += v; } u[l] = s; __syncthreads();
    float a[8], b[4]; for (int i = 0; i < 8; i++) a[i] = u[i] + u[i + 8]; for (int i = 0; i < 4; i++) b[i] = a[i] + a[i + 4]; float q = 1.f / ((b[0] + b[2]) + (b[1] + b[3])); if (on) for (int i = l; i < n; i += 16) y[i] *= q; }
struct GpuSoftmax::S { int d; size_t n; float *x, *y; cudaStream_t q; void calc(size_t rows) { soft<<<unsigned((rows + 7) / 8), 128, 0, q>>>(x, y, int(rows), int(n)); } };
GpuSoftmax::GpuSoftmax(int d, size_t r, size_t n) : s(new S) { CK(cudaSetDevice(d)); s->d = d; s->n = n; s->x = dev<float>(r * n); s->y = dev<float>(r * n); CK(cudaStreamCreate(&s->q)); }
GpuSoftmax::~GpuSoftmax() { cudaSetDevice(s->d); cudaFree(s->x); cudaFree(s->y); cudaStreamDestroy(s->q); }
void GpuSoftmax::run(const float* x, float* y, size_t r) { CK(cudaSetDevice(s->d)); CK(cudaMemcpyAsync(s->x, x, r * s->n * 4, cudaMemcpyHostToDevice, s->q)); s->calc(r); CK(cudaMemcpyAsync(y, s->y, r * s->n * 4, cudaMemcpyDeviceToHost, s->q)); CK(cudaStreamSynchronize(s->q)); }
double GpuSoftmax::calc_ms(size_t r, int t) { CK(cudaSetDevice(s->d)); return clock_(s->q, t, [&] { s->calc(r); }); }
}
