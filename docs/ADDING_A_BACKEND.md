# Adding a New CPU SIMD or GPU Backend

`hailo8-toolkit` separates host co-processing kernels behind a clean function-table contract in [src/runtime/kernels/api.hpp](../src/runtime/kernels/api.hpp). Adding a new ISA — **ARM SVE / SVE2, RISC-V RVV, Apple AMX, LoongArch LASX, or a GPU backend (Vulkan / Metal / ROCm)** — takes one source file and three lines of wiring.

## 1. The Bit-Exactness Contract

Every backend MUST match [src/runtime/kernels/scalar.cpp](../src/runtime/kernels/scalar.cpp) **bit-for-bit** (`0` differences in `make test`):

| Kernel | Exact Specification |
|---|---|
| `dequant(x, y, n, scale, zp)` | `y[i] = float(int(x[i]) - zp) * scale` |
| `quant(x, y, n, scale, zp)` | Clamp `x[i] / scale` to `[-65536, 65536]`, round **half-to-even** (`nearbyintf`), add `zp`, saturate to `[0, 255]` |
| `table8(x, y, n, t[256])` | `y[i] = t[x[i]]` (256-byte LUT; e.g., 4× `vqtbl4q_u8` on ARM64 NEON) |
| `softmax_row(x, y, n)` | `exp(v) = 2^k * P6(r)` using `EXP_C[0..6]`, `EXP_L2`, `EXP_H1`, `EXP_H2`, `EXP_LOW` and **16-lane pairwise sum** `add16()` |
| `nhwc_nchw(x, y, hw, c)` | Exact byte transpose `[hw, c] -> [c, hw]` |
| `matmul(a, za, packed_b, c, n)` | Exact 32-bit accumulation `c[r][j] = sum_i (int(a[r,i]) - za) * int(b[i,j])` with zero 16-bit overflow |

## 2. Step-by-Step (5 Minutes)

1. **Add an enum entry** in [src/runtime/kernels/api.hpp](../src/runtime/kernels/api.hpp):
   ```cpp
   enum Isa { PLAIN = 0, AVX2 = 1, AVX512 = 2, NEON = 3, RVV = 4 };
   const KernelTable* rvv_kernels();
   ```
2. **Create `src/runtime/kernels/<arch>_<isa>.cpp`** (use [arm_neon.cpp](../src/runtime/kernels/arm_neon.cpp) as a template):
   - Guard architecture-specific code with `#if defined(...)` and return `nullptr` in the `#else` branch so the file always compiles on every platform.
   - Return a static `KernelTable` pointer from `<isa>_kernels()`.
3. **Register it in [src/runtime/kernels/dispatch.cpp](../src/runtime/kernels/dispatch.cpp)** (`supported()`, `best()`, `isa_name()`, `table_for()`) and add the `.cpp` file to `KERNEL_SRCS` in [Makefile](../Makefile).
4. **Verify bit-exactness**:
   ```bash
   make test
   ```
   `tests/test_kernels.cpp` automatically runs 4,800+ randomized edge cases comparing your new backend against `scalar.cpp` and fails on even a single bit difference.
