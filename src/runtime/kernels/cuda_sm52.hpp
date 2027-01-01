// cokern_gpu.hpp: the same operators on a Maxwell card (sm_52), the same bits as cokern.hpp.
// Maxwell has no fast 8-bit product.  Whole numbers up to 2^24 are exact in 32-bit float and 255 * 128 * 512 < 2^24: the product runs as float matrix products over at most 512 inner values each, the parts are added in 32-bit integers.
#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>
namespace cokern {
struct GpuMatmul {                  // weights stay on the card
    GpuMatmul(int device, const int8_t* b, size_t k, size_t m, size_t nmax); ~GpuMatmul();
    void run(const uint8_t* a, int za, int32_t* c, size_t n);   // host memory in and out; fast when it is page-locked
    double calc_ms(size_t n, int times);                         // time on the card alone
    struct S; std::unique_ptr<S> s;
};
struct GpuSoftmax { GpuSoftmax(int device, size_t rowsmax, size_t n); ~GpuSoftmax(); void run(const float* x, float* y, size_t rows); double calc_ms(size_t rows, int times); struct S; std::unique_ptr<S> s; };
void* locked(size_t bytes); void unlock(void*);
}
