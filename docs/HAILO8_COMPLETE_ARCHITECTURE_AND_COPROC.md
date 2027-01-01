# Hailo-8 Complete Mathematical System, Zero-Search C++ Compiler (`./make`), & 26 TOPS Co-Processing Architecture

> **Goal**: Distill all 301 chip-verified Hailo-8 silicon laws into closed-form mathematical functions, algebraic graphs, and a self-contained C/C++ build (`git clone && make`) — eliminating Hailo's multi-day search compiler forever — and establish the mathematical foundation for **26 TOPS Heterogeneous Co-Processing** (Hailo-8 + AVX2 / AVX-512 / `sm_52` CUDA).

---

## 1. Complete Hardware-to-Math Systematization (Closed-Form Functions)

Every layer, buffer, route, and context switch on Hailo-8 is a **pure deterministic function** — zero trial-and-error search is required to generate bit-exact hardware images.

### 1.1 Silicon Topology Graph
```mermaid
graph LR
  subgraph Host["Host PC (AVX2 / AVX-512 / sm_52 GPU)"]
    HCPU["Host SIMD / CUDA<br/>(Pre/Post, NMS, Dynamic Ops)"]
    DMA["PCIe Gen3 x4 DMA<br/>(16 H2D + 16 D2H streams)"]
  end

  subgraph H8["Hailo-8 Silicon (26 TOPS @ 400 MHz)"]
    direction TB
    subgraph L4["L4 On-Chip SRAM Ring (28 Banks × 128 KiB = 3.5 MiB)"]
      E01["Hub 0: eng 0 (g7,g0,g1) | eng 1 (off0=3 -> g1,g2)"]
      E23["Hub 1: eng 2, 3"]
      E45["Hub 2: eng 4, 5"]
      E67["Hub 3: eng 6, 7"]
    end

    subgraph CL["8 Clusters (2 per Hub)"]
      C07["Each Cluster c ∈ 0..7:<br/>• 64 Subclusters (SC) = 8×8 MACs/SC (512 SCs total)<br/>• 16 Layer Control Units (LCU)<br/>• 128 L3 SRAM Blocks × 32 KiB (4 MiB/cl, 32 MiB total)<br/>• 8 Input / 8 Output Hub Ports (8 B / 2 cyc = 1.6 GB/s)"]
    end
  end

  HCPU <--> DMA
  DMA <--> CL
  CL <--> L4
```

### 1.2 Exact Closed-Form Equations (No Search, Instant Evaluation)

| Subsystem | Closed-Form Function | Hardware Law (Chip-Verified `EXACT 0`) |
|---|---|---|
| **Peak Compute** | $\text{TOPS}_{\text{peak}} = 512 \text{ SC} \times 64 \text{ MAC} \times 2 \text{ op} \times 400\text{ MHz} = 26.2144\text{ TOPS}$ | 8 clusters × 64 SCs × 8 cols × 8 ch × 2 ops/MAC @ 400 MHz |
| **Exact SC Accumulator** | $A_c = \sum x_0 W + r_b (b_c f_b) + r_e (x_{1,c} f_e) + \text{zp}_{16}$ | 16-bit carry-loss guard: keep $M = \text{hi}(k)\text{lo}(x) + \text{lo}(k)\text{hi}(x) + (\text{lo}(k)\text{lo}(x) \gg 8) < 65536$ (Rule 103.52) |
| **APU Activation** | $y = \text{clamp}(\text{round}((m_i A_c) \gg (11 + e_i)) + o_i, 0, 2^b - 1)$ | Offset signed field: 13-bit (`a8`: $[-4096, 4095]$), 19-bit (`a16`: $[-262144, 262143]$). Any non-monotone curve $f(x) = u(x) + d(-x)$ via 2 rising tables (`+7..+21 dB` at 16-bit) |
| **Softmax Wrap-Free Tree** | $q = \prod_{k=1}^{s} q_k,\; q_k \le 256 \implies \max(\text{rsum}) \le 255 \times 256 = 65280 < 2^{16}$ | 1-stage `rsum` wraps at $65536$; 2-stage tree is mathematically wrap-free up to $q = 65,536$ tokens (Rule 297) |
| **1×1 Conv (`c1.py`)** | $T = H_o \lceil W_o / w_b \rceil \cdot C \cdot G \cdot R$ (1.0 cyc/MAC, $w_b \in \{8, 4\}$) | 364/364 word-identical to stock; supports 8-bit, 16-bit, and fused-add (`0x9000`) (Rule 295) |
| **General `k×k` (`cr1.py`, `wcol.py`)** | $L \in \{2, 4, 8\}$ row-lanes; `OUT_DRAIN = r(0, 0x10800000, 0x029)` | 16-bit `dw` `L=4` & `L=2` (`zp_per_round=True`, `0xd000[6]=2R`, trailing `NEXTB`, 3× fill for `s=2` pad) beats stock by +26%..+73% (Rules 293, 294, 296) |
| **L3 Ring Buffer Reach** | $\text{blocks}(n, S) = \lceil n \cdot S / 4096 \rceil \le 22$ | Every unit reaches at most 22 contiguous 32 KiB L3 blocks (`S` in 8-byte words). Busy 1-block rings stall -> promote to 2 blocks (Rule 276) |
| **L4 SRAM Portal Ring** | $\text{eng} \in \{0..7\}$ disjoint across contexts; `off0 = 3 if eng == 1 else 0`; $(N-1)B < 65536$ | Banks `0..27` reusable across contexts (stateless SRAM); engines disjoint (stateful ring pointers); `0x206/0x207` before `0x20240000`; `0x200684` bits `17..25` in `prelim` only (Rules 289, 292, 298, 299) |
| **Stream Row Limit** | $p = 2^k$ s.t. $\text{rowbytes} / p \le 65535$, `reg = (H \cdot p \ll 16) \mid (\text{rowbytes}/p)` | Exact for both inter-context and host outputs (Rule 101.1, 103.21); packed 1×1 inter-ctx $\ge 64$ B and multiple of 64 B |
| **Overlapped DMA Pre-Fetch** | $\text{pre}_i(c) = \text{imgs}(C_{i+1}, c) \setminus (\text{used}(C_i, c) \cup \text{stay}(C_{i+1}, c))$ | Emit $\text{pre}_i(c)$ in `op[0]` (`trigger_none`, alongside `allow_input_dataflow`); beats stock +25%..+34% on 3-ctx `invres_m_8` (Rule 300) |

---

## 2. Clean Open-Source C++ Build Architecture (`git clone && make`)

To let anyone build and run the entire stack in seconds with **`./make`** (zero Python/OR-Tools/Hailo-SDK compile-time bottleneck):

```text
hailo8-open-compiler/
├── Makefile                  # `make -j` builds all 4 C++20 binaries (< 15s, zero external SDK!)
├── third_party/              # header-only: protobuf-lite / flatbuffers, xxh3, onnx-proto
├── src/
│   ├── common/               # exact_math.h (G2 exact engine), hw_model.h (Rules 1-301), hef_io.h
│   ├── front/                # onnx_lower.cpp (xops + atoms + views + lower: RoPE, STFT, Attention, Causal)
│   ├── quant/                # ownquant (already C++! 8-bit/16-bit/2-table sensitivity tuner: speed|accuracy|auto)
│   ├── compiler/
│   │   ├── prog_gen.cpp      # closed-form c1, cr1, wcol (L=2/4/8), kcol, ia2, se, mm, soft, mover, l4p
│   │   ├── cost_model.cpp    # O(1) analytical cycle/SC/L3/L4/bus cost model (replaces slow CP-SAT search!)
│   │   ├── partition.cpp     # O(N log N) DP multi-context cutter + balanced cluster partitioner
│   │   ├── place_route.cpp   # fast deterministic greedy + local-swap placer (< 50 ms/cluster!) + hub/L4 router
│   │   └── hef_emit.cpp      # cfgz compressor + resident weights + op[0] DMA pre-fetch + XXH3 HEF writer
│   └── runtime/
│       ├── cohost.cpp        # zero-copy heterogeneous pipeline (Hailo-8 PCIe + AVX2/AVX-512 + CUDA sm_52)
│       └── kernels/          # avx2_ops.cpp, avx512_ops.cpp, cuda_sm52_ops.cu
└── bin/
    ├── hailo8-quant          # ONNX -> quantized IR (.har / .h8ir) in seconds
    ├── hailo8-cc             # IR -> bit-exact .hef in milliseconds to seconds (100x-1000x faster than Hailo SDK!)
    ├── hailo8-verify         # C++ exact silicon emulator (bit-exact check vs chip)
    └── hailo8-run            # Heterogeneous 26 TOPS co-processor runner
```

### Why `./make` Replaces Multi-Day Hailo Search with Seconds
1. **Hailo's stock compiler** runs a single-threaded Slotter hill-climber + multi-hour CP-SAT placement loop over unknown heuristics.
2. **Our analytical compiler (`hailo8-cc`)** replaces blind search with **4 deterministic stages**:
   - **Stage 1 (O(N) Resource & Cycle Balancing)**: Exact cycle formula per layer (`compute_cyc`, `wire_cyc = 2 * words`, `l3_bank_cyc`) chooses SC count `n` and `L ∈ {2, 4, 8}` directly to equalize the bottleneck across layers.
   - **Stage 2 (O(N²) DP Context Cut)**: Dynamic programming over legal context boundaries (`rowbytes <= 65535` or `2^k`-split, `streams <= 15`) minimizes $\sum_i \max(T_{\text{compute}}(C_i), T_{\text{dma\_non\_overlapped}}(C_{i+1}))$.
   - **Stage 3 (Fast Cluster & Unit Placement)**: 2-pass topological bin-packing + simulated annealing in C++ (< 50 ms per cluster, vs 20–60s in Python OR-Tools!) enforcing the exact 22-block L3 reach constraint.
   - **Stage 4 (Closed-Form Emit + Resident + Pre-Fetch)**: Deterministic `l4p` 8-engine allocation (`off0=3` on `eng=1`), `resident` weight pinning, and `op[0]` overlapped DMA pre-fetch.

---

## 3. Next Frontier: Achieving Full 26 TOPS via Heterogeneous Co-Processing (Hailo-8 + AVX2 / AVX-512 / `sm_52`)

### 3.1 Why a 26 TOPS Hailo-8 Often Runs at Only 1–8 Effective TOPS
Every layer $l$ has an arithmetic intensity $I_l = \frac{\text{OPs}_l}{\text{Bytes}_l}$ and a hardware efficiency factor $\eta_l \in (0, 1]$ on Hailo-8:
$$T_{\text{layer}}(l) = \max\Big(\underbrace{\frac{\text{OPs}_l}{26.2\text{ TOPS} \cdot \eta_{\text{SC}}(l)}}_{\text{MAC compute}},\; \underbrace{\frac{\text{Bytes}_l}{1.6\text{ GB/s} \cdot N_{\text{ports}}}}_{\text{Cluster port wire}},\; \underbrace{\frac{\text{Bytes}_{\text{ctx}}(l)}{B_{\text{PCIe}}}}_{\text{Context DMA}},\; \underbrace{T_{\text{L3-bank}}(l)}_{\text{L3 bank conflict}}\Big)$$

The **5 silicon bottlenecks** that starve the 26 TOPS MAC array:
1. **Low-intensity / Memory-bound ops**: `LayerNorm`, `RMSNorm`, `Softmax`, `Resize`, `Concat`, `Gather`, `RoPE`, `Reshape/Transpose`, `Elementwise` consume cluster ports and L3 blocks while doing $< 1\%$ of peak MACs.
2. **Small-channel / odd-geometry ops**: `3×3` conv on `3` channels (stem), `1×1` conv with `c < 8`, or `dw` with `ho % 4 != 0` underutilize the `8×8` SC MAC array.
3. **Host-only / Dynamic ops**: `NMS`, `TopK`, `ArgMax`, `ScatterND`, dynamic shapes, detection decode heads.
4. **Multi-context thrashing**: When a model exceeds 32 MiB L3 + 3.5 MiB L4, context switching stalls the MAC array if non-overlapped weights exceed `op[0]` pre-fetch time.
5. **PCIe Gen3 x4 wall (~3.2 GB/s bidirectional)**: Sending huge intermediate tensors (`896×896×64 = 51 MB`) back and forth kills throughput unless cut at **minimum-cut bottleneck tensors** (`Bytes_cut / B_PCIe << T_compute`).

### 3.2 The Co-Processing Roofline & Optimal Cut Theorem
For a DAG $G = (V, E)$ partitioned between **Hailo-8 ($H$)** and **Host Accelerator ($P \in \{\text{AVX2}, \text{AVX-512}, \text{CUDA sm\_52}\}$)** running as a **double-buffered software pipeline** (batch $B$, frame $t$ on $H$ overlapped with frame $t-1$ on $P$):
$$\text{FPS}_{\text{pipe}} = \frac{1}{\max\big(T_H(V_H),\; T_P(V_P),\; T_{\text{PCIe}}(E_{\text{cut}})\big)}$$

**Optimal Partition Rule** (maximizes Hailo-8 effective TOPS):
1. **Keep on Hailo-8 ($V_H$)**: Every dense `Conv` (`1×1`, `3×3`, `5×5`, `7×7`), `DW` (`L=4/2`), and `MatMul` with high arithmetic intensity ($I_l \ge 16$ OPs/byte) — these run at **60–95% of 26 TOPS** on Hailo-8!
2. **Offload to AVX2 / AVX-512 / `sm_52` ($V_P$)**:
   - **Pre-stem & Post-head** (always zero extra PCIe cuts!): image decode/resize/normalize, detection/segmentation decode, NMS, TopK, ArgMax, box regression.
   - **Mid-network low-TOPS bottlenecks** *only* when the cut tensor is tiny ($T_{\text{PCIe}}(E_{\text{cut}}) < 0.2 \cdot T_H(V_H)$): e.g., **AIFI / Transformer attention** at `28×28` (`28×28×256 = 200 KB` -> **62 µs** over PCIe!), **Global Pooling + SE/MLP heads** (`1×1×C` -> **< 1 µs**!), **1D sequence / RNN / LSTM / GRU** states.
   - **Multi-chip + Multi-GPU load balancing** (on `uslib`: **2× Hailo-8 = 52 TOPS** + **4× Tesla M40 `sm_52` = 28 TFLOPS FP32** + **104 AVX2 cores**): pin dense conv backbones to both Hailo-8 chips in alternating-frame or stage-split mode, while AVX2/M40 handles attention/decode/postproc in parallel with **zero bubbles**!


---

## 4. Measured Results on Live Hardware (`uslib`: 2× Hailo-8 + Xeon 8171M AVX-512 + 4× Tesla M40 `sm_52`)

### 4.1 Unified Open-Source `./make` Toolchain (`hailo_re/turbo/Makefile`)
Built cleanly from scratch in **15 seconds** (`make USE_CUDA=1 -j16`, zero warnings, zero Hailo SDK):
- `build/hvengine` (114 KB): C++17 bit-exact Hailo-8 integer simulator (2,288/2,289 corpus parity).
- `build/ownquant` (2.3 MB): C++17 ONNX rewriter + 8/16-bit/2-table quantizer.
- `build/libowncc.a` (1.3 MB) + `build/h8roofline` (71 KB): C++17 closed-form program writers + spatial-dataflow 26 TOPS roofline & co-processor cut solver (`silicon_model.hpp/.cpp`).
- `build/cohost` (1.2 MB): Zero-copy Hailo-8 PCIe DMA + AVX-512 + **live Tesla M40 `sm_52` CUDA compute** (`gpu_mm`, `gpu_soft`, shared `cudaHostRegister` + `vd->dma_map` RAM).
- `build/h8c`: Single-command CLI (`quant`, `compile` via persistent `turbo/cc_n46/`, `sim`, `profile`, `cohost`).

### 4.2 Why a 26 TOPS Hailo-8 Doesn't Always Hit 26 TOPS (Spatial Dataflow Profile via `h8c profile`)
| Model | GOPs | Weights | All-H8 Dataflow | Peak % | Primary Bottleneck | Optimal H8 + AVX-512/`sm_52` Cut | System Eff. TOPS |
|---|---:|---:|---:|---:|---|---|---:|
| `dws_m.onnx` | 0.753 | 0.84 MiB | 0.128 ms (5.88 TOPS) | 22.4% | Wire wall (2.6×) + DW 1/8 sparsity | `[0..45)` H8 / `[45..67)` host | 5.88 TOPS (wire-capped) |
| `csp_m.onnx` | 13.971 | 7.27 MiB | 0.572 ms (24.43 TOPS) | 93.2% | Compute balanced | `[0..78)` H8 (24.71 TOPS) / `[78..87)` host | **26.39 TOPS** |
| `det_m.onnx` | 32.965 | 7.55 MiB | 1.268 ms (26.01 TOPS) | 99.2% | Compute + detection head | `[0..69)` H8 (26.01 TOPS) / `[69..95)` host | **27.72 TOPS** |
| `orient3_g1` | 14.200 | 2.66 MiB | 0.572 ms (24.84 TOPS) | 94.8% | PCIe H2D (`896×896` input = 0.81 ms) | Keep 1-ctx resident on H8 | 17.42 TOPS (PCIe-capped) |
| `layout_i8` | 206.407 | 25.09 MiB | 8.222 ms (25.11 TOPS) | 95.8% | 4-ctx weight overflow + FPN head | `[0..291)` H8 / `[291..365)` host (1 fewer ctx!) | **26.10 TOPS** |

### 4.3 Live Zero-Copy Silicon Benchmark: Hailo-8 (`0000:02:00.0`) + Tesla M40 `sm_52` (GPU 1)
- **Workload**: `bott_m_8_c1.hef` on Hailo-8 -> shared `cudaHostRegister` + `vd->dma_map` RAM -> exact `sm_52` `GpuMatmul` (`400 × 32 × 512`, `int8 -> int32`) on Tesla M40.
- **Bit-exactness**: **`0 / 204,800` diffs** vs exact CPU `int32` reference.
- **Throughput (64 frames)**:
  - Chip alone: `230.2 FPS` (batch 8)
  - Hailo-8 + `sm_52` sequential (`--one`): `123.1 FPS`
  - **Hailo-8 + `sm_52` zero-copy pipelined (`cohost`)**: **`230.1 FPS`** (**99.96% zero-bubble overlap**, `0.175 ms` GPU stage completely hidden behind Hailo-8!)
