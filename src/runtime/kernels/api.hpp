// api.hpp: Backend-agnostic SIMD kernel interface for Hailo-8 host co-processing.
//
// Bit-exactness contract (all backends MUST produce identical bits):
//   1. quant():    round-half-to-even (IEEE 754 nearbyintf) after clamping x/scale to [-65536, 65536]
//   2. dequant():  float(int(x[i]) - zp) * scale
//   3. table8():   y[i] = t[x[i]]
//   4. softmax():  exp(v) = 2^k * P6(r) with 16-lane pairwise reduction (see scalar.cpp)
//   5. nhwc_nchw():exact byte transpose [hw, c] -> [c, hw]
//   6. matmul():   exact int32 accumulation sum_k (int(a) - za) * int(b) (zero 16-bit overflow)
//
// To add a new ISA (e.g., ARM SVE, RISC-V RVV, Apple AMX):
//   1. Add an enum entry to Isa below.
//   2. Create src/runtime/kernels/<arch>_<isa>.cpp returning a `const KernelTable*`.
//   3. Register it in src/runtime/kernels/dispatch.cpp.
//   See docs/ADDING_A_BACKEND.md for the 5-minute guide.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cokern {

enum Isa {
    PLAIN  = 0,  // Portable C++17 scalar reference (always available)
    AVX2   = 1,  // x86-64 AVX2 + FMA
    AVX512 = 2,  // x86-64 AVX-512 F/BW/VL/DQ
    NEON   = 3   // ARM64 / AArch64 NEON (vqtbl4q_u8, vrndnq_f32, vmlal_s16)
};

// Packed weight matrix: pairs of K-rows interleaved into 16-column panels for SIMD dot products.
struct Packed {
    size_t k = 0, m = 0;
    std::vector<int16_t> d;
    std::vector<int32_t> sum;
};

// Pluggable ISA function table — each backend implements these 6 functions.
struct KernelTable {
    const char* name;
    Isa isa;
    void (*dequant)(const uint8_t* x, float* y, size_t n, float scale, int zp);
    void (*quant)(const float* x, uint8_t* y, size_t n, float scale, int zp);
    void (*table8)(const uint8_t* x, uint8_t* y, size_t n, const uint8_t t[256]);
    void (*softmax_row)(const float* x, float* y, size_t n);
    void (*nhwc_nchw)(const uint8_t* x, uint8_t* y, size_t hw, size_t c);
    void (*matmul)(const uint8_t* a, int za, const Packed& b, int32_t* c, size_t n);
};

// Backend table accessors (implemented in scalar.cpp, x86_avx2.cpp, x86_avx512.cpp, arm_neon.cpp)
namespace detail {
const KernelTable* scalar_kernels();
const KernelTable* avx2_kernels();    // nullptr on non-x86
const KernelTable* avx512_kernels();  // nullptr on non-x86
const KernelTable* neon_kernels();    // nullptr on non-ARM

// Shared bit-exact softmax constants & helpers used by all backends
inline constexpr float EXP_C[7] = {
    1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f
};
inline constexpr float EXP_L2  = 1.44269504f;
inline constexpr float EXP_H1  = 0.693359375f;
inline constexpr float EXP_H2  = -2.12194440e-4f;
inline constexpr float EXP_LOW = -87.f;

inline float add16(const float s[16]) {
    float a[8], b[4];
    for (int i = 0; i < 8; i++) a[i] = s[i] + s[i + 8];
    for (int i = 0; i < 4; i++) b[i] = a[i] + a[i + 4];
    return (b[0] + b[2]) + (b[1] + b[3]);
}
float exp1_scalar(float v);
void nhwc_nchw_tile_scalar(const uint8_t* x, uint8_t* y, size_t hw, size_t c,
                           size_t i0, size_t i1, size_t j0, size_t j1);
}  // namespace detail

// Public API
Isa best();                     // fastest ISA supported by this CPU
bool supported(Isa isa);        // true if compiled in and supported at runtime
const char* isa_name(Isa isa);  // human-readable name
void use(Isa isa);              // force a specific ISA (for testing/benchmarking)
void automatic();               // restore fastest automatic dispatch
Isa now();

void dequant(const uint8_t* x, float* y, size_t n, float scale, int zp);
void quant(const float* x, uint8_t* y, size_t n, float scale, int zp);
void table8(const uint8_t* x, uint8_t* y, size_t n, const uint8_t t[256]);
void softmax(const float* x, float* y, size_t rows, size_t n);
void nhwc_nchw(const uint8_t* x, uint8_t* y, size_t hw, size_t c);
Packed pack(const int8_t* b, size_t k, size_t m);
void matmul(const uint8_t* a, int za, const Packed& b, int32_t* c, size_t n);

// Border chip <-> host single-pass fused layout + quant/dequant (implemented in border.cpp)
template <class T> void unpack(const T* x, float* y, size_t hw, size_t c, float scale, float zp);
template <class T> void pack(const float* x, T* y, size_t hw, size_t c, float scale, float zp);

}  // namespace cokern
