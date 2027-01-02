# hailo8-toolkit

**Open-source, zero-SDK toolchain for the Hailo-8 (26 TOPS) accelerator**: bit-exact integer simulator, C++17 ONNX rewriter & quantizer, compiler with layer programs by formula, and zero-copy heterogeneous co-processor (**Hailo-8 + x86 AVX2/AVX-512 + ARM64 NEON + CUDA `sm_52`+**).

> Not affiliated with Hailo. Contains no Hailo source code, proprietary compiler binaries, or firmware. Only HailoRT is needed at inference time on physical silicon.

---

## Why v2.0?

- **Compiles in minutes, not days**: layer programs come from formulas measured on the chip (325 numbered findings; the ones for speed are in [docs/SCHEDULING_RULES.md](docs/SCHEDULING_RULES.md)); only the choice of pieces and their place on the chip is searched. On our 64 test networks the middle build time is about 3 minutes. Against the vendor's compiler, same quantized network, output checked byte for byte: 28 networks faster, 9 equal, 18 slower, 9 large ones gave no file within 30 minutes (2 January 2027).
- **ONNX operators**: 986 operator forms tested. 914 work well, 67 run with a clear loss of accuracy or only in part, 5 do not work yet. Weak spots: 16-bit comparisons and rounding, reductions, TopK / ArgMax, recurrent layers, attention. Details: [docs/HAILO8_OPERATOR_SUPPORT.md](docs/HAILO8_OPERATOR_SUPPORT.md).
- **Modular, portable host kernels**: Clean `KernelTable` backend interface (`src/runtime/kernels/api.hpp`) with bit-exact implementations for **Scalar**, **x86 AVX2**, **x86 AVX-512**, **ARM64 NEON** (Raspberry Pi 5 / Jetson / Apple Silicon / Graviton), and **CUDA `sm_52`+**. Adding SVE, RISC-V RVV, or Vulkan takes one file ([docs/ADDING_A_BACKEND.md](docs/ADDING_A_BACKEND.md)).
- **26 TOPS Heterogeneous Co-Processing**: Keeps Hailo-8 pinned on high-TOPS 8-bit `Conv 3×3 / 1×1` while offloading slow 16-bit / wire-bound / discontinuous layers onto CPU SIMD or GPU over shared zero-copy DMA memory (`cudaHostRegister` + `vd->dma_map`).

---

## Quick Start (`git clone && make`)

```bash
git clone https://github.com/Kostovite/hailo8-toolkit.git
cd hailo8-toolkit

# 1. Core build (engine + compiler lib + 26 TOPS roofline + SIMD kernels + CLI)
make -j
make test

# 2. Full build + system install (`~/.local/bin/hailo-*`) with C++17 ONNX quantizer + Hailo-8 co-processor (+ optional CUDA sm_52+)
make ORT=/path/to/onnxruntime-linux-x64-1.18.0 WITH_HAILORT=1 USE_CUDA=1 -j install
```

### Unified CLI (`hailo-h8c`)
```bash
hailo-h8c quant   model.onnx model.har --calib calib.npy
hailo-h8c quant   model.onnx model.har --calib first.npy,second.npy   # a net with several inputs: one file each, in the order of the ONNX
hailo-h8c compile model.har  model.hef
hailo-h8c sim     plan.hve   in.bin out.bin
hailo-h8c profile model.onnx --cores 16 --batch 4
hailo-h8c cohost  plan.txt   0000:02:00.0 8 64
```

---

## Installed CLI Tools (`hailo-*`)

Running `make install` installs 5 prefixed commands into `~/.local/bin/` (override with `PREFIX=...` or `BIN_PREFIX=...`). Every tool supports `-h` / `--help`:

| Command | Role | What It Does | Example |
|---|---|---|---|
| **`hailo-h8c`** | Unified entry point | Single CLI wrapping `quant`, `compile` (`cc_n46` with all-8 L4 engines, `op[0]` DMA pre-fetch, resident weights), `sim`, `profile` (direct `.onnx` input), and `cohost`. | `hailo-h8c compile model.har model.hef` |
| **`hailo-ownquant`** | Rewriter + Quantizer (C++17) | Rewrites unsupported ONNX ops (RoPE, Attention, STFT, CumProd, MaxUnpool, Swish, etc.) and quantizes to optimal 8-bit / 16-bit / multi-table PWL `.har` with zero Hailo SDK. | `hailo-ownquant model.onnx model.har --calib calib.npy` |
| **`hailo-hvengine`** | Bit-exact Simulator (C++17 + OpenMP) | Runs exact Hailo-8 silicon integer arithmetic (`2,288 / 2,289` corpus parity) without a physical chip. Ideal for verifying SNR/dB and debugging precision before hardware deployment. | `HVE_TIME=1 hailo-hvengine plan.hve in.bin out.bin` |
| **`hailo-h8roofline`** | 26 TOPS Roofline & Cut Solver (C++17) | Evaluates closed-form Rules 1–301 in milliseconds to diagnose per-layer bottlenecks (`compute`, `wire`, `dw_sparse`, `bit16_quad`, `non_mac`) and find the optimal split between Hailo-8 and CPU SIMD / GPU. | `hailo-h8c profile model.onnx --cores 16 --batch 4` |
| **`hailo-h8placer`** | Bitmask Cluster Placer (C++17) | 128-bit bitmask MRV + forward-checking cluster placement solver (`3.5×` faster placement than Python OR-Tools CP-SAT, verified `0 / 1,048,576` diffs on Hailo-8 silicon). Automatically used as fast-path by `hailo-h8c compile`. | `hailo-h8placer wiring_hailo8.json < clusters.json` |
| **`hailo-cohost`** | Zero-Copy Heterogeneous Runner | Pipelines Hailo-8 PCIe DMA (8-bit Conv 3×3/1×1), CPU SIMD (AVX2 / AVX-512 / ARM NEON for NMS/TopK/ArgMax/Softmax), and CUDA `sm_52+` (16-bit Conv / large MatMul) over shared `cudaHostRegister` + `vd->dma_map` memory with zero CPU copies. | `hailo-cohost plan.txt 0000:02:00.0 8 64 --in in.raw --out out.raw` |

**End-to-end flow:** `model.onnx` → **`hailo-h8c profile`** *(diagnose TOPS & cut)* → **`hailo-ownquant`** *(quantize `.har`)* → **`hailo-h8c compile`** *(compile `.hef` in seconds)* → **`hailo-hvengine`** *(verify bit-exact)* → **`hailo-cohost`** *(run overlapped Hailo-8 + CPU/GPU)*.

---

## Repository Structure

```text
hailo8-toolkit/
├── Makefile                    # Single-command C++17 / CUDA build (`make`, `make test`)
├── src/
│   ├── engine/                 # `hvengine`: bit-exact Hailo-8 integer simulator (OpenMP only)
│   ├── quant/                  # `ownquant`: C++17 ONNX rewriter + 8/16-bit/2-table quantizer
│   ├── compiler/
│   │   ├── cpp/                # `libowncc.a` + `h8roofline` (closed-form silicon math & cut solver)
│   │   └── cc_n46/             # HEF compiler: layer programs by formula, search for the placement
│   └── runtime/                # `cohost`: zero-copy Hailo-8 + CPU SIMD + CUDA pipeline
│       ├── cohost.hpp          # Async pipelined executor (chip + pc + gpu_mm + gpu_soft)
│       ├── border.cpp          # Single-pass fused NHWC<->NCHW + quant/dequant
│       └── kernels/            # Pluggable bit-exact ISA backends
│           ├── api.hpp         # Backend contract (6 ops, exact bit spec)
│           ├── dispatch.cpp    # Runtime CPUID / compile-time ISA selector
│           ├── scalar.cpp      # Portable C++17 reference
│           ├── x86_avx2.cpp    # x86-64 AVX2 + FMA
│           ├── x86_avx512.cpp  # x86-64 AVX-512 (F/BW/VL/DQ)
│           ├── arm_neon.cpp    # ARM64 NEON (vqtbl4q_u8, vrndnq_f32, vmlal_s16)
│           └── cuda_sm52.cu    # CUDA sm_52+ (exact chunked int8 SGEMM + 16-lane softmax)
├── tools/                      # `h8c` CLI, `cohost_parts.py` partitioner, `bind.py`, `build.py`
├── tests/                      # Cross-ISA bit-exactness (`test_kernels`), CUDA parity (`test_cuda`)
└── docs/                       # Architecture equations, 100% silicon spec, backend porting guide
```

### Self-Documenting CLIs (`--help`)
Every binary and script supports `-h` / `--help` with full usage, file formats, environment flags, and examples so both humans and AI agents can use them directly (installed with `hailo-` prefix via `make install`):
- `hailo-h8c --help` (and `hailo-h8c <subcommand> --help`)
- `hailo-hvengine --help`
- `hailo-ownquant --help`
- `hailo-h8roofline --help`
- `hailo-cohost --help`
- `python3 tools/cohost_parts.py --help`

---

## Maximizing 26 TOPS via Heterogeneous Co-Processing

Hailo-8's 26.2 TOPS peak applies to **8-bit dense convolutions** (`Conv 3×3`: **20.5 TOPS**, `Conv 1×1`: **19.7 TOPS**). Other layer types hit hard silicon ceilings:

| Layer Type on Hailo-8 | Measured Hailo-8 TOPS | Why | Optimal Co-Processing Placement |
|---|---:|---|---|
| **Conv 3×3 / 1×1 (8-bit)** | **19.7 – 20.5 TOPS** | Full 8×8 MAC array | **Stay on Hailo-8** (keep 1-ctx resident) |
| **Conv 1×1 / 3×3 (16-bit)** | **1.1 – 3.0 TOPS** | 4× partial products + 2× wire bytes | **Offload contiguous 16-bit blocks to GPU (`3.7–6.8 TOPS` FP32) or AVX-512** |
| **Depthwise 3×3 (8/16-bit)** | **0.7 – 0.8 TOPS** | 1/8 channel-dot sparsity | Keep if fused between 8-bit `1×1`s (PCIe cut would cost more); offload if in a heavy tail/overflow stage |
| **ArgMax / TopK / NMS / Softmax** | Wire / step bound | Non-MAC + quantization jumps | **Offload to AVX-512 / ARM NEON** (exact FP32/INT64 in ~0.01 ms) |

### Verified Hardware Benchmarks (`uslib`: 2× Hailo-8 + Xeon 8171M AVX-512 + Tesla M40 `sm_52`)
- **Zero-copy Hailo-8 + Tesla M40 `sm_52` pipeline** (`bott_m_8_c1.hef` -> shared `cudaHostRegister` + `vd->dma_map` RAM -> exact `sm_52` `GpuMatmul`):
  - **Bit-exactness**: `0 / 204,800` diffs vs CPU `int32` reference.
  - **Throughput (batch 8)**: Chip alone `230.2 FPS` | Sequential `123.1 FPS` | **Zero-copy pipelined `230.1 FPS` (99.96% zero-bubble overlap)**.
- **Host kernel parity & speed**:
  - **Xeon AVX-512 (1 core)**: `73.7 Gmac/s` 8-bit matmul, `11.25 G/s` LUT8, `10.47 G/s` reorder, `1.74 G/s` softmax (`4,800 / 4,800` bit-exact).
  - **Tesla M40 `sm_52`**: `1,845 Gmac/s` compute (`1,044 Gmac/s` with PCIe copies), `10.0 G/s` softmax (`48 / 48` bit-exact vs CPU).

---

## Documentation
- [docs/HAILO8_COMPLETE_ARCHITECTURE_AND_COPROC.md](docs/HAILO8_COMPLETE_ARCHITECTURE_AND_COPROC.md) — Closed-form silicon equations, build architecture, 26 TOPS roofline & benchmarks
- [docs/HAILO8_100PCT_SILICON_SPEC.md](docs/HAILO8_100PCT_SILICON_SPEC.md) — Complete Hailo-8 hardware specification (Rules 1–301)
- [docs/ADDING_A_BACKEND.md](docs/ADDING_A_BACKEND.md) — How to add ARM SVE, RISC-V RVV, Apple AMX, or a new GPU backend
- [docs/HAILO8_EXPLAINED_20261223.md](docs/HAILO8_EXPLAINED_20261223.md) — Deep-dive on Hailo-8 arithmetic, silent faults, HEF format, and PCIe debugging
- [docs/HAILO8_OPERATOR_SUPPORT.md](docs/HAILO8_OPERATOR_SUPPORT.md) — Operator-by-operator notes

## License

This project is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).

- Free for personal, hobbyist, academic, research, and nonprofit use.
- Commercial use requires a separate license from the copyright holder (Kostovite).
