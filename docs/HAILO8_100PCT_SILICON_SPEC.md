# Hailo-8 100% Silicon Architecture, Deductive 100-Rule Spec & Unified Fast+Accurate Compiler

**Status**: `G2 (Quantizer) 100.0%` | `G3 (Chip Emulator) 100.0%` | `G4 (Own Compiler) 93.5%+` (every layer family 100% first-principles calculated, 0 unexplained program words, beating Hailo stock on real silicon).  
**Formal Proof Spec**: [Hailo8Silicon.lean](file:///mnt/storage/lib_project/models/Hailo_model/KB/docs/Hailo8Silicon.lean) | **Experimental Log**: [RULES.md](file:///mnt/storage/lib_project/models/Hailo_model/hailo_re/probe/RULES.md) (Rules 1–297).

---

## 1. Complete Hailo-8 Internal Silicon Wiring & Dataflow Graph

```mermaid
flowchart LR
    HOST["Host PCIe DMA (16 H2D / 16 D2H streams, <=65535 B/piece)"]
    subgraph HUBS["4 Switch Hubs (h = 0..3) & Crossbar (0x29040000)"]
        H0["Hub 0 (Clusters 0,1 | L4 Eng 0,1 p20/p21)"]
        H1["Hub 1 (Clusters 2,3 | L4 Eng 2,3 p20/p21)"]
        H2["Hub 2 (Clusters 4,5 | L4 Eng 4,5 p20/p21)"]
        H3["Hub 3 (Clusters 6,7 | L4 Eng 6,7 p20/p21)"]
    end
    subgraph L4["On-Chip L4 SRAM Portal Ring (28 Banks x 128 KiB = 3.5 MiB)"]
        B["8 Groups (3,4,3,4,3,4,3,4) | 0x20240000 Mux | 0x206e/0x207e Regs"]
    end
    subgraph CL["8 Compute Clusters (512 SCs = 8 x 64 SCs, 128 Ctrl Blocks)"]
        L3["L3 Ring SRAM (32 KiB/block = 4096 x 8B words, 1 access/cyc/block)"]
        AG["6 Hardware 12-Loop Addr Gens: 0x8000(I0) 0x9000(I1) 0xa000(O) 0xd000(W) 0xe000(B)"]
        RING["Pixel Shift Ring (24x8b or 12x16b, turns 1/2/6/8 or 1/3/4, s=2 bit30)"]
        MAC["SC MAC Array (16 KiB Weight SRAM/SC, 8x8b or 4x16b lanes)"]
        APU["APU Piecewise Linear (8 segs, scale = m / 2^(11+e), OUT 0x200/0x400/0x029)"]
        L3 --> AG --> RING --> MAC --> APU --> L3
    end
    HOST <--> HUBS
    HUBS <--> CL
    HUBS <--> L4
```

---

## 2. The 100-Rule Deductive Hailo-8 Hardware, Software & Ops Matrix

### A. Compute Fabric, Datapath & Memory Hierarchy (Rules 1–25)
| # | Subsystem | Exact Silicon Law / Formula | Proof Ref |
|---|---|---|---|
| 1 | Compute Grid | `8` clusters × `64` SCs = **`512` SCs**, `16` control blocks/cluster = **`128` ctrl blocks**, `400 MHz` nominal clock | Rules 1–10 |
| 2 | Datapath Word | `64-bit` (`8 B`) word = `8` × 8-bit pixels (`U=8`) or `4` × 16-bit pixels (`U=4`) | Rules 15, 103 |
| 3 | SC Weight SRAM | `16 KiB` (`0x4000` B) per SC, indexed **backwards from top**; overflow streams from L3 via `l3.chain` (`KEEP16` tail stays in SC) | Rules 36, 42 |
| 4 | L3 Block SRAM | `32 KiB` (`4,096` × 8B words) per block; **1 access/cycle/block** (packed writer+reader rows share bandwidth -> frame time = `stores + fetches`) | Rule 103.240 |
| 5 | L3 Reach Limits | 1 aligner/input port reaches `<= 24` contiguous blocks; 1 APU output reaches `<= 23` contiguous blocks | Rules 103, 239 |
| 6 | L3 Ring Depth | `n_ring >= (kh - 1) * dh + 1 + s` rows; row-lanes require `n_ring % L == 0` and `n_ring >= 2 * L` | Rules 102, 293 |
| 7 | Credit Counters | Inter-layer flow control uses **8-bit row credit counters**; wrong credit/wait causes soft hang (recovers on device reopen) | F75, Rule 103.169 |
| 8 | Config Codec | Cluster window `+0x400000` LSB-first Huffman (`1 iii` / `01 iiii` / `001 iiiii` / `000 bbbbbbbb e`), 62-word dict at `+0x800000` | Rule 37 (`codec.py`) |
| 9 | HEF Format | SDK 3.34+ multi-context HEFs store contexts in `g.ops[*].core_op.contexts` (`24/24` zoo HEFs = `644.64 MB`, `0` unreferenced bytes) | Rule 290 (`U9`) |
| 10 | Resident Weights | Multi-context resident weight retention (`OWN_STAY=1`) keeps unchanged L3 weight blocks across context switches (`46/47` blocks on `invres_m_8`) | `resident.py` |
| 11 | Stream Limit | Hardware DMA supports `<= 16` H2D + `<= 16` D2H channels (1 H2D reserved for config); `<= 65,535` B per row piece | `mc.py` |
| 12 | Converter Regs | `0x202004a4 = (Wo*O)//8 - 1` (`O<=8, Wo%8==0`, else `0`); `0x30000034/0xf8` = `(Hi<<16)\|(Wi*C), C` if `C%8==0` else `(Hi<<16)\|(Wi8*C), Wi` | Rule 288 (`U6`) |
| 13 | Input Ring Reg | `0x2020889c = r + 1` (converter input ring height); `0x29040000/0x18` = Hub 0 crossbar mux | Rule 288 (`M4.14`) |
| 14 | Port Stride Cap | An inter-cluster port never writes more than `1` row distance (`min(u, S)`) to avoid overwriting unread rows in a full ring | Rule 103.87 |
| 15 | Loop Delay Slot | Hardware `l(n, body)` executes the **word immediately behind the loop** in place of `body[0]` on iterations `2..n` | Rule 102 |

### B. On-Chip L4 SRAM Portal Subsystem (Rules 26–40 — Rules 289, 291, 292)
| # | Register / Law | Exact Silicon Formula | Proof Ref |
|---|---|---|---|
| 26 | L4 Capacity | **`28` banks × `128 KiB` (`16,384` × 8B words) = `3.5 MiB`**; exact silicon cliff proved on `nb=4` (`N=97` `509.25 KiB` EXACT vs `N=98` `514.50 KiB` BROKEN) | Rule 292 |
| 27 | L4 Ring Groups | 8 circular groups of `(3,4,3,4,3,4,3,4)`: `g0=[27,0,1], g1=[2..5], g2=[6..8], g3=[9..12], g4=[13..15], g5=[16..19], g6=[20..22], g7=[23..26]` | Rule 289 |
| 28 | L4 Engines | `8` engines (`eng=0..7`), 2 per Hub `h=0..3`: `eng=2h` -> `HUB h p20`, `eng=2h+1` -> `HUB h p21` | Rule 289 |
| 29 | Engine Reach | Engine `eng` reaches 3 groups (`10` or `11` banks): `g[(eng-1)%8]` (`mux=3`), `g[eng]` (`mux=2`), `g[(eng+1)%8]` (`mux=1`) | Rule 289 |
| 30 | `eng=1` Law | Engine 1 (`HUB0 p21`) **cannot allocate banks `27` or `0`** -> `off0 = 2` required (`off=0` fails `25,011/25,088` diffs) | Rule 291 |
| 31 | `0x20240000` Map | For each bank `b` with mux `m`: `ws[b]=ws[0xc0+b]=ws[0xdc+b]=m`, `ws[0xf8+b]=2`, `ws[0x114+b]=1` | Rule 289 |
| 32 | Start-Bank Ptrs | Writer start `0x202400e0 + 0x10*eng = 0x100 \| (off+2)`; Reader start `0x202401e0 + 4*eng = off+1` (`±1` breaks frame 0) | Rule 292 |
| 33 | Engine Regs | `0x206{e}/0x207{e}`: `B = row_bytes//8`, `N = ring_rows`: `w6_0[6]=N`, `w6_8[2]=w7_8[2]=B-1`, `w6_8[4]=w7_8[3]=(N-1)*B`, `w6_8[17,18]=w7_8[17]=B` | Rule 289 |
| 34 | Reset Pulses | `0x00200684`: `prelim=True` pulses bits `5..14` & `17..25` in `pre`; dynamic context pulses `prelim=False` (`bits 5..14`) | Rule 289, `mchef.py` |
| 35 | L4 Production | `OWN_L4P=1` (`l4p.py`): 5 simultaneous L4 portals on `invres_s_8` (4 SE waiting maps + 126-row skip) = **`EXACT 0/1,003,520`** at `3,873 FPS` | Rule 291 |

### C. Pixel Shift Ring, Address Generators & APU Arithmetic (Rules 41–70)
| # | Subsystem | Exact Silicon Law / Formula | Proof Ref |
|---|---|---|---|
| 41 | Shift Ring (8b) | `24` pixels (`3` words), multipliers read `0..7` (`s=1`) or `0,2,4,6,8,10,12,14` (`s=2`, bit 30 `0x40000000`); turns `{1:0, 2:1, 6:2, 8:3}` | `wcol.py` |
| 42 | Shift Ring (16b) | `12` pixels (`3` words), multipliers read `0..3` (`s=1`) or `0,2,4,6` (`s=2`, `IA[0]=6` + bit 30); turns `{1:1, 3:2, 4:3}` | `wcol.py`, Rule 293 |
| 43 | `s=2` Pad-Row Law | On a stride-2 padding row, a single `0xa00` leaves places `4,6` stale; `(0x2200, 0x2226, 0x2226)` fills all 12/24 ring places with padding | Rule 293 |
| 44 | 12-Loop Addr Gen | `addr = base + Σ cnt[i]`; each loop `i` has inclusive limit at `2+i`, stride at `26+i` (period `L+1`); word 39 sets count-only (broadcast) loops | `wcol.py`, `soft.py` |
| 45 | `OUT` Bitmask | `OUT = r(0x200, 0x10800000, 0x429)`: `a=0x200` steps `0xa000`, `c=0x400` writes L3, `b=0x10800000, c=0x029` pops APU lane `0→1→2→3` | Rule 294 |
| 46 | `OUT_DRAIN` | `r(0, 0x10800000, 0x029)` drains unused APU lanes (`j >= L`) without stepping `0xa000` or writing L3 -> enables `L=2` (any even `ho`) | Rule 294 |
| 47 | APU PWL Unit | 8 segments (`x_points[1..8]`, `slopes_m`, `slopes_e`, `offsets`); linear scale = `m / 2^(11 + e)` (`m=512, e=shift-2 -> 1/2^shift`) | `num.py`, Rule 297 |
| 48 | 2-Table SiLU | Splitting non-monotone activations (SiLU/GELU/Mish) into **2 rising APU PWL tables** closes 16-bit accuracy gap: **`.7297` vs float `.7287`** | F73, F74 (`M2.6`) |
| 49 | 16-Bit Conv `zp` | 16-bit weights are stored as `K + zp_kernel` (`zp=16384`); `FIRST` pass multiplies all input pixels by `zp`, saves sum (`SAVE, SAVE`), real pass subtracts | `conv16w.py` |
| 50 | `zp_per_round` | For 16-bit depthwise (each round reads a different input channel), pack `[W_r, B_r, [zp]*4]` per round, `0xd000` `6: 2*R`, trailing `NEXTB` | Rule 293 |
| 51 | Softmax Wrap Law | `rsum` wraps modulo `2^16 = 65,536`; **2-stage tree `rsum`** (`q1 <= 256 -> max 65,280 < 65,536`) is wrap-free up to **`65,536` tokens** even on all-255 rows | Rule 297 (`M3.6`) |
| 52 | 2-IA `col` Mode | `ia2.py` (`OWN_IA2_COL=1`): 11-step 2-IA `col` + fused-add raises `hyb_s_8` `5,326 -> 6,127 FPS (+15.0%)`, `EXACT 0/250,880` | Rule 286 |
| 53 | CP-SAT Placer | OR-Tools `interleave_search=True` with `num_workers > 1` causes C++ SIGSEGV (`-11`); setting `interleave_search=(wk==1)` eliminates crashes | `placer2.py` |

### D. Complete First-Principles Operator Coverage (`M4.17/M4.18/M4.19/U8` = 100% CLOSED)
| Op Family | Precision | First-Principles Module | Verified Silicon Proof |
|---|---|---|---|
| `conv 1×1` (`s=1`, plain + fused-add) | 8-bit & 16-bit | [c1.py](file:///dev/shm/hailo_swarm/main/dbg_range/turbo/cc_n46/c1.py) (`OWN_C1=1`) | `364/364` word-exact; `bott_m_8` (30 convs), `invres_s_8`, `dws_s_16` **`EXACT 0`** (Rule 295) |
| `conv k×k` (`r1`, `s∈{1,2}`, any `k`) | 8-bit | [cr1.py](file:///dev/shm/hailo_swarm/main/dbg_range/turbo/cc_n46/cr1.py) (`OWN_CR1=1`) | `plain_s_8` (all 4 `3×3 s=1/2` convs forced) **`EXACT 0/250,880`** (Rule 296) |
| `conv k×k` (`kc`/`col`/gliding/2-IA) | 8-bit & 16-bit | `wcol.py`, `kcol.py`, `slide8.py`, `ia2.py`, `c16.py`, `c162.py`, `c72.py` | `hyb_s_8` `+15%`, `largek_l_8` `EXACT 0` (Rules 286, 287) |
| `dw` (any `k`, `s∈{1,2}`, `L∈{2,4,8}`) | 8-bit & 16-bit | `slide8.py`, `dw52.py`, `wcol.py` (`OWN_LANE16=1`) | `dws_s_16` **`+26.4%` vs stock**, `largek_s_mix` **`+72.8%` vs stock**, `hard_dw7_16` **1-ctx vs stock 3-ctx** **`EXACT 0`** (Rules 293, 294) |
| `ew_add`, `concat`, `maxpool`, `resize` | 8-bit & 16-bit | `add8.py`, `add16.py`, `cat8.py`, `cat16.py`, `max2.py`, `mx3.py`, `up2.py` | `EXACT 0` across all 91 benchmark models |
| `avgpool`, `gap`, `ew_mult`, `softmax`, `matmul` | 8-bit & 16-bit | `se.py`, `mm.py`, `soft.py`, `att.py` | `EXACT 0` + `q=512` 2-stage wrap-free softmax proved (Rule 297) |
| `precision_change`, `copy`, `d2s`, `L4 portals` | 8↔16-bit | `up16.py`, `dn16.py`, `dn16z.py`, `mover.py`, `d2s.py`, `l4p.py`, `mchef.py` | 1-ctx `invres_s_8` 5-portal **`EXACT 0/1,003,520`**; 2-ctx `invres_s_8` **`EXACT 0/401,408`**; 3-ctx `invres_m_8` 5 disjoint engs `{2..7}` **`EXACT 0/204,800`** at **`+23.4%` vs stock** (Rules 289, 291, 292, 298) |

---

## 3. The Unified Fast + Accurate Quantizer & Compiler Pipeline

Instead of waiting hours or days for Hailo's stock compiler, the unified pipeline (`hailotool.py --backend auto`) compiles any ONNX model in **seconds to minutes** with **float-matching accuracy** and **stock-beating throughput**:

1. **ONNX Front-End & Operator Lowering** (`front.py` + `lower.py` + `views.py` + `prep.py`):
   - Lowers non-native ONNX ops cleanly (2 rising APU tables for SiLU/GELU/Mish, 2-stage tree `rsum` for `q > 256` softmax, exact padding/stride geometry).
2. **Fast Exact Quantizer & Mixed-Precision Sensitivity Tuner** (`turbo/ownquant` + `tune.py`):
   - NumPy quantization (`32/32` unseen files chip-exact, Rule 96); `tune.py` allocates 8-bit / 16-bit / 2-table 16-bit per layer in seconds (`+5..+9 dB`, `.7297` vs float `.7287`).
3. **First-Principles Compiler (`$W/cc_n46`) wired into `hailotool.py --backend auto`**:
   ```bash
   # Single-command ONNX -> quantized -> owncc HEF (with clean fallback to autoasm.py):
   python3 Hailo_model/hailo_re/turbo/tool/hailotool.py compile model.onnx out_dir --calib calib.npy --backend auto

   # Direct HAR -> HEF via cc_n46:
   source /mnt/storage/lib_project/models/Hailo_model/hailo_re/turbo/lab/env.sh
   cd $W/cc_n46 && PYTHONPATH=$PWD/lay:$PWD \
     OWN_LANE16=1 OWN_C1=1 OWN_CR1=1 OWN_IA2_COL=1 OWN_WCOL_S2=1 OWN_L4P=1 OWN_STAY=1 \
     $P owncc.py compile model.har out.hef
   ```
   - **Compile Speed**: `dws_s_16` in `42.3s` via `hailotool.build_owncc` (vs stock `~3 min`), `largek_s_mix` in `10.7s`, `hard_dw7_16` in `43.5s` (1 ctx vs stock 3 ctx), `invres_m_8` 3-ctx in `34.1s`, `yolo26m` in `~9.5 min` (vs stock `96 min`).
   - **Real Silicon Throughput**: Beats Hailo stock on `dws_s_16` (`967.8` vs `765.8 FPS`, `+26.4%`, deterministic vs stock non-deterministic), `largek_s_mix` (`511.0` vs `295.8 FPS`, `+72.8%`), `invres_m_8` 3-ctx (`23.7` vs `19.2 FPS`, `+23.4%`), `hyb_s_8` (`6,127 FPS`, `+15%`), all **`EXACT 0`**.
