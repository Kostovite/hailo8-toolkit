#pragma once
#include <cstdint>

namespace oq_gpu {

// Returns true if CUDA GPU acceleration is enabled and available (respects OQ_GPU=-1 to disable).
bool available();

// Bit-exact FP64 Conv2d / DepthwiseConv2d matching fnet.cpp::weighted():
//   X: [N, H, W, C] float32 (HWC)
//   W: [k*k, ci, O] double (already grid-rounded)
//   b: [O] double
//   Z_out: optional [N, ho, wo, O] float32 (pre-activation, may be nullptr)
//   Y_out: [N, ho, wo, O] double (pre-activation; caller applies x.act if any)
// Returns true if executed on GPU, false to fall back to CPU.
bool weighted_conv_f64(
    const float* X, int64_t N, int64_t H, int64_t W_in, int64_t C,
    const double* W, const double* b,
    int64_t O, int64_t k, int64_t ci, int64_t G,
    int64_t sh, int64_t sw, int64_t d, int64_t pt, int64_t pl,
    int64_t ho, int64_t wo,
    float* Z_out, double* Y_out);

// Bit-exact integer Conv2d matching hve::engine.cpp::conv():
//   X: padded [C, H, W] int32 (CHW)
//   K: [co, ci, kh, kw] int32
//   y: [co, ho, wo] int32 (CHW)
// Returns true if executed on GPU, false to fall back to CPU.
bool conv_int32(
    const int32_t* X, int64_t c, int64_t H, int64_t W,
    const int32_t* K, int64_t co, int64_t ci, int64_t cg,
    int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw,
    int64_t ho, int64_t wo, int s, int64_t xm, int64_t km,
    int q_bits, bool q_sign, bool q_wrap, bool q_sym,
    int32_t* y);

}  // namespace oq_gpu
