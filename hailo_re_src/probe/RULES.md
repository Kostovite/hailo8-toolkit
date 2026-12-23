# Hailo-8 / DFC 3.33 compiler rules, measured by probing

Black-box method: tiny parametric ONNX nets (`sweep.py`, 661-case grid in `runs/grid`, plus the 453 compiled op
probes of `zoo/ops`) -> compile -> read the compiler's own record in the HEF (`mapping` = integrated_hw_graph
proto: per-node resources, cycles, latency profile, rule formulas) -> firmware timings on the chip (`rtprof.py`).

## 1. Where the numbers come from

| HEF field | meaning |
|---|---|
| `resources_list[i].frame_total_cycles` | cycles per frame of node i at 400 MHz |
| `bottleneck_fps` | exactly 400e6 / max(frame_total_cycles) |
| `profiler_data` | per context, per layer start/end cycle = pipeline fill (latency) |
| `se_formula` | per node: AND of clauses `"<feature used> AND !(<supported bit>)"` = capability rules |

## 2. Chip

* NN core 400 MHz; 8 clusters; the CP-SAT splitter allows <= 16 nodes and <= 64 subclusters per cluster.
* Conv peak ~59-64 MAC per subcluster per cycle (8-bit) -> 8 x 64 x 64 x 2 x 400 MHz = 26.2 TOPS (the datasheet).
* About 350 subclusters are usable in one context (16-layer chain overflows at 43 per layer).
* Cluster input stream ~8 B/cycle (1x1 s2 conv is input-bound); a concat of spatial slices streams ~3-4 B/cycle and
  is often THE bottleneck node.
* No DRAM: inter-context tensors and DDR portals go to host RAM over PCIe.

## 3. Capability matrix (from se_formula, 596 HEFs, `db/rules_v1.json`, `capmatrix.py`)

1 = supported, 0 = never, 0/1 = depends on the node's configuration.

| node type | 8->16 | 16x4 SC | dilation | 16-bit bias | 8-bit bias | no_contexts |
|---|---|---|---|---|---|---|
| CONV, DW | 0/1 | 0/1 | 0/1 | 1 | 1 | 0/1 |
| MATMUL | 0/1 | 0 | 0 | 1 | 1 | **0** (and max 1 output) |
| ACTIVATION, NORMALIZATION | 0/1 | 0 | 0 | 1 | 1 | 1 |
| STANDALONE_EW_ADD / SUB | 0/1 | 0 | 0 | 1 | **0** | 1 |
| EW_MULT | 0 | 0 | 0 | 1 | 0/1 | 1 |
| AVGPOOL | 0 | 0/1 | 0/1 | 0/1 | 1 | 1 |
| MAXPOOL, CONCAT, splitters, SLICE, SHORTCUT, IO | 0 | 0 | 0 | 0 | 1 | 1 |
| RESIZE, REDUCE_MEAN | 0 | 0 | 0 | 0/1 | 1 | 1 |
| FEATURE_MULTIPLIER | 0 | 0 | 0 | 1 | **0** | 1 |

A16_W16 is allowed on every type; 16->8 transitions everywhere; 4-bit weights everywhere.

## 4. Cost (grid medians; MAC per subcluster per cycle)

| op | 8-bit | 16-bit |
|---|---|---|
| conv 1x1 | 48 | 7.4 |
| conv 3x3 | 50 | **2.8** |
| conv 5x5 / 7x7 | 55 / 56 | |
| conv 3x3 stride 2 | 29 | |
| depthwise 3x3 / 5x5 / 7x7 | 1.9 / 2.7 / 2.9 | 1.7 |

* 16-bit costs 7-18x the compute of 8-bit (not 4x); 16-bit add 2.5x, mul 7x, concat 2x, activation 2.5x slower.
* Activations are free (relu = silu = sigmoid = tanh = leaky; identical cycles).
* Channels < 32 waste the MAC array (8 ch: 37 MAC/SC/cycle); >= 256 output channels force an output-feature split
  x16 at ~40.

## 5. Decisions the compiler makes

* Spatial defuse of a conv = ceil(W / 8) width slices (W16->2 ... W80->10), capped ~11-16 by per-cluster limits.
* Depthwise is defused by INPUT_FEATURES (x15-17).
* Big output channels -> output-feature defuse x16 (`conv1_d0..d15`).
* Pipelined chains run at the slowest layer: 2-8 equal convs = same FPS as one.

## 6. Blind spots / failures (rewrite before compiling)

| case | symptom | rewrite |
|---|---|---|
| depthwise 5x5 | never defused: 1 subcluster, 405 FPS vs 15k for 3x3 | split, or 3x3 cascade |
| depthwise 7x7 at >= 80x80 | "microcode exceeded size" | force a defuse |
| C2f block n=1, 128 ch | 1175 FPS vs 7318 for n=2 | (open) |
| elementwise Max / Min | 7x / 3.6x slower than Add | max(a,b) = a + relu(b - a) |
| spatial ReduceSum | 7x slower than spatial ReduceMean | ReduceMean x H*W |
| nearest resize x4 | 8x slower than x2 | two x2 resizes (exact) |
| MaxPool 5x5 s1 | 2x slower than 3x3 | maxpool3 o maxpool3 (exact) |
| spatial ReduceMax | parser: features axis + keepdim only | global MaxPool |
| SpaceToDepth after conv | parser: UnsupportedShuffleLayer | |

## 7. Multi-context rules (the external partition pipeline, `turbo/`)

* R1 a producer and its slice family stay in one context.
* R2 a sub-network input is host IO (tf_rgb conversion needs features % 8 == 0) -> sub-compile with reshapes off.
* R3 a context-entry layer must not be SPATIALLY defused.
* R4 sub-compile SPATIAL_RESHAPE pieces of format conversions -> remove_node in the full script.
* R5 an entry layer CAN be FEATURE-defused (stock: dw4 INPUT_FEATURES x4); the sub-compile does not try it.
* R6 single-context compiles keep weights in L2 (`mixed_mem=enabled`); multi-context reloads them through the
  sequencer at every switch (1.7 ms per context vs 0.25) -> `mixed_mem=disabled`, except nodes that become
  infeasible.
* Objective: a context's batch-1 time is its pipeline FILL (latency), not its period; the single-context default
  stops at a throughput target -> `performance_param(optimize_for_batch=1)` (ctx2 of nano: 1010 -> 4034 FPS).
* A sub-compile's choice can be infeasible inside the full model ("Validator failed on node X: Agent infeasible")
  -> fall back to that context's next-best variant (`hcc.py`).
* A transpose_matmul format conversion of an operand fed across a cut must be declared on the REAL producer.

## 8. Parser / quantizer failures by kind (195 native op-probe failures, `db/ops.jsonl`)

All 200 ONNX ops are covered after rewrites (`zoo/ops/OPS_SUPPORT.md`, `ONNX_COVERAGE.md`); natively:

| kind | n | meaning / fix |
|---|---|---|
| `IndexError: list index out of range` | 74 | unknown op silently DROPPED by the parser; surfaces in the next layer's shape calc -> PWL (`pwl_inject.py`) or host |
| `ParsingWithRecommendationException` | 18 | ArgMin, Equal, DFT, Einsum... -> compat rewrites |
| `Not all layers support bit exact` | 6 | bilinear down/aligned-corners resize: no bit-exact emulation |
| `float() argument ... list` | 6 | Pow with non-scalar exponent constant -> rewrite to Mul chains |
| `UnsupportedModelError` | 5 | Mod, MatMul with const W / two tensors, Pow of tensors |
| LSTM/GRU unroll limits | 5 | > 16 steps (8 bidirectional) refused; GRU crashes the allocator |
| `Greater` with negative theta | 2 | greater = thresholded ReLU, theta >= 0 only -> Not(Less) |
| LayerNorm over all dims | 1 | beta over all dimensions unsupported |
| GELU tanh form | 1 | allocator `map::at` -> rewrite to erf GELU |

## 9. yolo26m attention contexts (open)

Partition res70_seed1 (4 ctx). Contexts holding the attention block (format_conversion -> conv_feature_splitter
-> matmul -> softmax pieces -> matmul) do not compile as stand-alone sub-networks:
* default / lat: `matmul1: Memory units capacity exceeded (available 128, required 165)` (per-cluster memory units)
* relaxed resources_param 1.0: same (a hard per-cluster limit, not a cap)
* defuse(matmul1, 2, DYNAMIC_WEIGHTS) as stock does for matmul3: `Defuse insufficient rows (needed 2, actual 1)`
* stock's per-node compilation_param for matmul only: next node (`reduce_max_softmax1`) overflows memory
* stock's settings for the whole attention block: the sub-network no longer fits ONE context ("Initial
  utilization overflow")
* the transposed matmul operand needs its explicit `matmulN_reshape = format_conversion(..., transpose_matmul)`
* R1 as implemented is too strict here: stock keeps conv_feature_splitter11_1 and _2/_3 in different contexts
Next: partitions whose attention context carries fewer other layers (cut right before format_conversion1 and after
matmul2), searched with part_search.py.

## 10. Hardware model (decoded from the HEF's own config actions, `hwlayout.py`, `hwjoin.py`, `hwtab.py`)

The preliminary/context `enable_sequencer` action carries per-cluster bitmaps of the units switched on, and
`enable_lcu` names each layer controller. Summed over clusters they equal the compiler's per-node resources
exactly (sum subclusters = SC bits, sum apus = APU bits = LCUs, sum input_aligners = IA bits), so they ARE the units.

| unit per cluster (8 clusters) | count | whole chip | usable at the stock 0.75 caps |
|---|---|---|---|
| subcluster (SC, MAC array ~50 MAC/cycle) | 64 | 512 | 384 (seen exactly) |
| L2 memory bank | 64 | 512 | 384 (seen exactly) |
| LCU (layer controller; 1 per placed layer piece) = APU | 16 / 20 APU | 128 | 96 (seen exactly) |
| input aligner | 32 | 256 | 192 |
| L4 memory cuts per model | | 28 | ("29 L4 memory cuts max (28)") |
| L3 memory block ("memory units"; enable_sequencer initial_l3 index 0..127) | 128 | 1024 | hard, cap-independent |

Max seen per context over 3,595 HEFs (all probe/zoo/portfolio compiles): SC 505/512, L2 469/512, LCU 127/128,
APU 144/160, IA 171/256 -> the 0.75 caps are a default, not hardware (level max raises them to 0.9-1.175).

Laws that follow (each observed rule is one of these):
* **One placed layer piece lives in ONE cluster**: <= 64 SC (48 at 0.75). Per-piece ceiling = 400 MHz x 48 x ~50 MAC.
  Anything faster MUST be defused into pieces on several clusters -> this is why the compiler defuses big
  layers, and why single convs at 40x40 report `cl 1`.
* **16 LCUs per cluster** -> at most 16 layer pieces per cluster (the CP-SAT "<= 16 nodes" limit); a x16 defuse
  costs one whole cluster's controllers; a context holds <= 96 pieces at stock caps.
* **Stream port = 8 B/cycle** (3.2 GB/s): host INPUT is exactly 8.00 B/cycle max, feature splitters 7.99; any
  tensor wider than that per frame-time must be split into several streams (defuse/splitters).
* Pool/dw units are slow: MaxPool and DW bottleneck nodes run at 0.2-0.4 B/cycle -> pooling/dw throughput needs
  INPUT_FEATURES defuse (stock does x15-17).
* Row width: w*c > 128 KiB per row does not compile (c64 w4096, c256 w512 fail; c64 w2048, c16 w4096 pass).
* Attention: cycles/frame ~= heads * N^2 / 7.5 (the softmax/elementwise over the score maps), independent of c.
  e0 attention (qkv fed straight from a network/context input) crashes (`_M_range_check`) or overflows the 128
  memory units at N >= 784; the SAME block with a compute layer in front (e2) compiles up to N = 1600 -> R10.
* Large kernels get no extra SCs (k3..k9: 43 SC) -> FPS ~ 1/k^2 (k3 12552, k9 1567, k15 615).

Blind spots from this sweep (compiler under-allocates; candidates for forced defuse / seeds):
| case | FPS | vs neighbour |
|---|---|---|
| residual over 4 convs (c64 80x80) | 396, 18 SC | n=8: 3717, 363 SC |
| conv stride >= 4 | 2098, 6 SC | stride 3: 12159 |
| conv c=72 at 40x40 | 6653, 28 SC | c=64: 12552, 43 SC |
| dw5 / dw7 at 20x20 | 1 SC | dw9: 52 SC |

## 11. R10 (multi-context)
A context must not start at a format_conversion (the attention reshape): the producer moves forward into that
context (`part_fix.py`), so the attention is e>=1. yolo26m ctx3 failed exactly this way (input_layer -> reshape ->
qkv -> matmul3: "Memory units 128 vs 165/302").

## 12. Blind spots are deterministic; level max fixes most
Same FPS with allocator seed 1, seed 2 and all resources_param at 1.0 -> a fixed level-1 heuristic, not luck.
`performance_param(compiler_optimization_level=max)` (compile <= 90 s on these nets):
| case | level 1 | level max |
|---|---|---|
| C2f block n=1 c128 80x80 | 294 | 2412 |
| dw7 20x20 | 1012 | 25203 |
| dw5 80x80 | 204 | 5402 |
| conv c72 / stride 4 / k9 | 6653 / 2098 / 1567 | unchanged |
skip n=4: explicit defuse decisions (conv x5 spatial) 396 -> 1335.
hcc variants accept a `_max` flag (e.g. lat_max, lat_fs_max).

## 13. R11 LCU-path layers across a cut (assemble.py)
A bilinear resize runs on the LCU/PPU path (`hailo_rgb_to_lcu` input conversion). When its output crosses a cut,
declare `X_output_reshape = format_conversion(X, consumer, ppu_to_hailo_rgb)` (stock does; a sub-compile never
emits it because its consumer is a host output). Also keep format_conversion lines whose endpoints are pre-defuse
layer names. With this, all 34 boundary op probes (`bnd.py`, cut before and after each op) are bit-exact.

## 14. Conv tiling: SC = 8 output channels x 8 columns (defuse algebra)
* Spatial defuse count is FIXED at ceil(W/8) (8-column slices): any other count -> "Unsupported defuse".
* SCs per spatial piece = output features / 8 (c64 -> 8 SC, o32 -> 4 SC, same cycles) -> max useful SCs of a conv =
  ceil(o/8) x ceil(W/8); k9 c64 W40 already uses all 40 tiles = hardware-bound (FPS ~ 1/k^2 beyond that).
* For o > 64 the level-1 heuristic packs 16 channels per SC (features_per_mac 2, padded to x16) and halves the
  tile count. Nested defuse fills it: `L_d0, L_d1, L_dc = defuse(L, 2)` then each `L_dX` SPATIAL x ceil(W/8):
  | conv 40x40 k3 | stock | nested 2 x 5 | feature x2 only | feature x4 only |
  |---|---|---|---|---|
  | c72 | 6653 | 13107 | 2668 | 3689 |
  | c128 | 3832 | 7598 | 1535 | 2136 |
  | c64 | 12552 | 14719 | 4026 | 4188 |
  Feature defuse alone REPLACES the spatial split (slower). Level max does not find the nesting.
* Stride >= 4 with padding: the compiler inserts EXTERNAL_PAD on 1 SC (0.35 B/cycle) = the bottleneck (2098 FPS,
  stride 3 absorbs the pad into the SUPER_CONV reshape: 12159).
* `turbo/relieve.py` turns a sub-compile's slowest convs into nested-defuse hints; `hcc.py --relieve` runs them as
  round-2 `<best>_nd` variants and keeps them only if they rank better.
* Measured on yolo26n (winner partition c56-127): level max = same per-context latency (175.0/408.4, 10x compile
  time); relief hints overflow the already-full contexts (sub-network no longer fits one context) or are slower
  (ctx2 2.02 -> 2.87 ms). Both pay only where a context has slack (isolated blocks, sparse contexts).

## 15. R12 the map::at crash = an unreplayable matmul split (found with pseudo-models, mapat.py)
Pseudo-models `attn_ctx_gen.py` (pre convs -> PSA -> post convs, 1 or 2 PSAs) in 3 cut layouts x 4 variants:
* map::at only at N = 784 tokens (28x28), never at N <= 400 (14x14, 20x20), for c = 128 and 256, 1 or 2 PSAs.
* It ALWAYS coincides with an attention sub-compile that INPUT_FEATURES-defused the softmax x V matmul
  (`matmulN_fs_0, matmulN_fs_1, ... = defuse(matmulN, 2, defuse_type=INPUT_FEATURES)`: a 2-operand split, one
  operand behind the `transpose_matmul` conversion). Not the DYNAMIC_WEIGHTS split of Q x K (it replays fine).
* Proof: that sub-compile's own auto.alls does not replay on its own sub-HAR (map::at) -> the compiler can make this
  solution but cannot read it back; every assembled script inherits the crash. Even stock crashes when merely given
  `context([...])` of such a model, because it then also picks that split.
* Fix (R12, part_fix -> c{i}.extra.alls): `compilation_param(<softmax x V matmul>, resources_allocation_strategy=
  manual_scs_selection, number_of_subclusters=8)` keeps it whole: 1123.8 vs 1135.7 FPS, and the result replays.
  4 SC -> 200 FPS, 16 SC -> no partition. Stock's own yolo26m script has matmul4 whole with 8 SC: same rule.
* Infrastructure bug found on the way: parallel compiles in ONE cwd clobber each other's errors.pb / rotating SDK
  logs -> spurious `DecodeError: Unexpected end-group tag`, empty "Compilation failed:", "unexpected crash",
  `rotating_file_sink` errors. compile_alls.py / compile_sub.py / sweep.py now chdir into a private dir.

## 16. (was open) yolo26m full compile map::at -> R12
Every 4/5-context assembly (our R10 partition AND stock's own context partition) crashes with `map::at` at
allocation start, while each context compiles alone (ctx3 attention 1135.7 FPS). Bisect so far: not the portals,
not compilation_param/place; `remove_node(format_conversion4)` and the ctx3 defuse decisions of conv88/conv93/
conv97/dw6/matmul4 change the error -> several interacting decisions (`turbo/undefuse.py` reverts one layer's
defuse consistently for this bisect). The ctx3 variant without matmul3 DYNAMIC_WEIGHTS (lat_fs_sr) passes this
stage and fails later in the Splitter.

## 17. First yolo26m from the own pipeline (2026-10-25) + R6 is not universal
* Partition m_part_r12 (R1 forward, R10, R12 pins), combo default+default_sr+default+default_sr, full script = the
  assembled one WITHOUT the R6 blanket `mixed_mem=disabled`: compiled in 253 s (+ 308 s parallel sub-compiles,
  vs stock ~96 min), BIT-EXACT vs cprof/base_default.hef, one chip: b1 24.58 (stock 26.28), b4 39.57 (stock 38.81).
* With R6 every combo failed "Splitter failed" in ctx0 (core log: "Failed recording best-effort buffers:
  l4_portal_from_matmul1_d0_to_matmul1_dc was not found in toposort recipe" on the pseudo-model; with all
  mixed_mem enabled instead: "Parallel activation required but not assigned at: matmul1"). -> hcc keeps R6 and
  falls back to the sub-compiles' own mixed_mem choice on those errors (marker file r6_off).
* Pseudo-model check of R12: ac_c256_h28 (never assembled before) compiles bit-exact with the attention in the last
  context (233.9 FPS b1); attention followed by a cut needs the R6 fallback.

## 18. Op coverage of the own pipeline (2026-10-25, bnd.py: 2 convs -> OP -> 2 convs, cut before AND after OP)
Layer types the parser produces from the 259 ONNX op probes: 31 (pre-quantization HN). In the quantized HAR the
pipeline actually reads, layer_normalization / softmax / feature_splitter are already decomposed (reduce_mean,
ew_sub, feature_multiplier, reduce_max/sum ...), at C=16 and C=64 alike, so they never reach hcc as such. Every
remaining type is boundary-tested through hcc, chip bit-exact vs stock except where noted (bnd5/bnd6 at the
survey's own C=16 24x24: LayerNorm_C, InstanceNorm2d, RMSNorm_C, GroupNorm(4), ViT_block, Softmax_C/W, Argmax_C,
AvgPool3s1 +nopadcount all EXACT both cuts). Earlier count: 28 (runs bnd2 34 cases, bnd3 sweep families, bnd4 torch-exported `probe/op_ctx_gen.py` `@DIR` cases):
conv dw gconv maxpool avgpool(+count_include_pad=0 const map) ew_add/mult/sub max/min concat split slice resize
(nearest, bilinear) reduce_sum/max/mean softmax(C and W) matmul d2s s2d(PixelUnshuffle) deconv external_pad
feature_shuffle C2f-block activation layer_normalization(LayerNorm/InstanceNorm/GroupNorm(4)) batch_norm
normalization(div, L2-norm) shortcut(Tile) feature_multiplier ViT block (LN+MHA+GELU MLP, feature_splitter).
Not reachable: dense (`No format for fc1 -> conv3`, stock fails), const_input-only, argmax/mean_C cut_after
(op folded into the conv: probe artefact, empty first context).
* R13 (part_fix): a context never ENDS at a feature_multiplier (x^2): core assert
  `FeatureMultiplierKernel::set_default_power_table: m_out_amdc.size() ==` -> move it forward to its consumers.
  op_pow2 cut_after: 0/6 -> BIT-EXACT.
* R14 (part_fix, shares R10's loop): a context never STARTS at a mean-subtract fan-out (a tensor feeding a
  reduce_mean AND an ew_sub = a norm block): Splitter failed in that context (T_GroupNorm C=16 cut_before 0/4);
  moving the producer conv forward -> BIT-EXACT. (At C=64 it happened to pass.)
* bnd.py cut locator counts dw too (1-channel convs after argmax become dw; the old locator cut at conv1).
* STOCK SILENT-WRONG on the chip: GroupNorm(1) (= whole-tensor mean/var: reduce_mean [20,20,1] -> [1,1,1] ->
  resize -> sub -> square -> conv_var_inv [.,1] -> inv_sqrt) at C=64 is ~98% of bytes wrong vs SDK_BIT_EXACT
  (corr 0.66) even single-context stock; and in 2 contexts (stock forced with resources_param 0.10, or ours) the
  frames MIX (repeated-frame input differs from varied input; 255 errors). The op survey's 36.4 dB was HSim at
  C=16 where it fuses into one layer_normalization. GroupNorm(4) matches the emulator. -> rewrite whole-tensor
  norms (GroupNorm(1)) as per-channel-group statistics or run them on the host; never trust HSim alone for
  global reductions.
* mixed_mem is NOT numerically neutral for global reductions: stock script with only mixed_mem flipped to
  disabled differs by <=4 LSB (deterministic). Placement (resource caps) also changes it by <=4.
* Chip vs SDK_BIT_EXACT is not byte-exact in general (op_unshuffle 1,222/204,800 bytes at <=2 LSB, frame 0 of
  GroupNorm(4) 479 bytes): exactness of the own pipeline is judged against the stock HEF, which ours match.

## 19. yolo26m on STOCK's own 5-context membership (2026-10-25, turbo/t/m_part_stock15) + attention recipes
* R1 is stricter than the hardware: stock keeps conv22 in ctx0 and its conv_feature_splitter3_* in ctx1.
* Attention contexts need stock's per-layer recipe (c{i}.extra.alls), otherwise "Memory units capacity exceeded
  (available 128, required 165)" for the Q x K matmul in the sub-compile and Splitter failed in the assembly:
  ctx1 (matmul1/2, 400 tokens): compilation_param(matmul1|matmul2, manual_scs_selection, number_of_subclusters=2,
  mixed_mem=disabled), conv_feature_splitter6_* 1 SC.  ctx3 (matmul3/4, 784 tokens): remove_node(
  format_conversion4/5/6) [keeps 28x28 rows; without it "Defuse insufficient rows in layer: matmul3 Needed 2
  Actual 1"], matmul3 = defuse(2, DYNAMIC_WEIGHTS) at 4 SC each, matmul4 8 SC, conv_feature_splitter11_* 2/2/3 SC.
* Result: 4/64 combos assemble (all with ctx3 = lat_fs, 558 FPS sub; the 1124-FPS default variants fail the full
  Splitter / "Validator failed on node: concat21"). BIT-EXACT, one chip b1 23.44 / b4 39.15 (stock 26.28 / 38.81,
  own m_part_r12 24.58 / 39.57). b4 beats stock, b1 does not.

## 20. Why stock wins batch 1 on yolo26m: the per-context SEQUENCER phase = mixed_mem (fw actions, 2026-10-25)
`hailortcli run2 --mode raw_async measure-fw-actions set-net X.hef --batch-size 1` (turbo/t/fwact/) gives every
firmware action with a 200 MHz timestamp. Each dynamic context ends: output_channel_transfer_done ->
module_config_done + trigger_sequencer (one per active cluster) -> sequencer_done_interrupt -> deactivate.
* Same partition (stock15), same per-context bottlenecks (ctx0 107.7 FPS conv22_d0 in BOTH; ours >= stock in every
  context), yet b1 stock 38.0 ms vs ours 42.1 ms: the sequencer phase is 0.28-0.98 ms per context in stock and a
  flat 1.75-1.85 ms in ours (5 contexts: ~5.4 ms) -> the whole b1 gap.
* Cause: stock's script has mixed_mem=disabled on 319 layers and `allowed` on 30, and the 30 are exactly the
  compiler HELPER nodes (sh_from_, ws_from_, l4_portal_from_, ddr_portal_from_, auto_reshape_from_, concat_w_from_).
  Ours (R6 fallback after the blanket R6 failed) had 296 enabled. Blanket R6 disabled the helpers too, which is
  what broke yolo26m ("l4_portal_... not found in toposort recipe").
* hcc R6 is now r6_stock(): disabled on model layers + their defuse pieces, allowed on helpers.
* conv22 itself is NOT the difference: our ctx0 sub-compile chose stock's exact defuse(conv22, 16) x 4 SC.
* Partition search (turbo/part_refine.py, scored by T(b) = sum lat + (b-1) sum 1/fps + K*2.6 ms, which reproduces
  measured b1/b4 within 1%/3%): no boundary move around ctx0/1 beats stock's membership.
* r6_stock applied AFTER the sub-compiles fails (ctx0: "Splitter failed"): mixed_mem must be decided BEFORE
  allocation. hcc variant flag `_md` appends `compilation_param(L, mixed_mem=disabled)` to each sub-compile for every
  layer of the context (defuse pieces, not removed nodes, not layers the recipe already pins: a 2nd
  compilation_param line on a pinned layer resets its SC pin -> "input buffers should be divisible by 2").
* RESULT (m_w_md): BIT-EXACT, b1 27.61 (stock 26.28, ours-before 23.44); sequencer 0.35-0.59 ms/context
  (<= stock). b4 fell to 37.35. CORRECTION of a first guess (ctx1 variant): pinning ctx1 default_sr_md, plain
  default_sr in ctx1, ctx2 lat_fs_sr_md all give 27.6/37.3; every stock15 (mixed_mem enabled) combo gives
  23.4/39.1. Disabling mixed_mem is a b1-vs-b4 TRADE independent of variants. The sequencer phase at the END of
  context k belongs to context k+1's config load: plain ctx1 makes ctx0's sequencer 1.80 ms (hyb build).
  `--pin I=VARIANT[,...]` fixes contexts for such experiments.
* Per-context sweep (plain = stock15 variants, b1/b4; all plain 23.4/39.1, all _md 27.6/37.3):
  _md only in c0 24.0/35.3 | only c1 23.6/38.4 | only c4 24.2/39.1 | only c2 or c3: Splitter fails |
  c1-c4 _md, c0 plain lat 26.6/37.5. NOT additive: the b4 cost needs _md in the middle contexts, the b1 gain
  needs it everywhere. Pareto front (all BIT-EXACT) vs stock 26.28/38.81:
    m_w_md2  full_lat_md_default_sr_md_default_md_lat_md_lat_fs_md   27.61 / 37.35  (b1 +5.1%, b4 -3.8%)
    m_w_sw4  full_default_default_sr_lat_fs_sr_default_lat_fs_md     24.24 / 39.14  (b1 -7.8%, b4 +0.8%)
  No single HEF beats stock at both yet; pick per deployment batch. Open lever: what mixed_mem buys at b4
  (likely batch buffering in L3/L4 vs DDR) - next probe is ddr/l4 portal placement on the _md build.

## 21. Fuzz verdict + the retry-tier rules R17-R22 (2026-10-25, 424 forced cuts over 120 random nets)
* 393/424 bit-exact first pass (32 "void" cuts were infra: VDevice leak; recheck_infra all EXACT). 0 compile-but-wrong
  after rerun (fz_1043 was pre-R16). The 31 failures, rerun with R13-R16 (+14 exact), then the new rules below:
  ALL 424 bit-exact except fz_1011 cut_3_8 (SE block, Splitter fails even after R21) = 423/424.
* Rules (consumer pulled back into the producer's context). Measured on the fuzz: applying them UP FRONT changes
  127 cuts that already compile and costs FPS (fz_1068 -18%, fz_1111 -14%), so they are RETRY tiers: hcc compiles
  the partition as given; only a failed context / full compile re-runs part_fix with PART_FIX_STRICT=1, then 2
  (turbo/hcc.py strict_retry; tested: fz_1090 fixed at tier 1, fz_1075 escalates to tier 2, both BIT-EXACT).
  tier 1  R17 format_conversion -> X crosses (attention exit; map::at, "can't spatial reshape"): fail 12 / ok 4
          R18 token-strip tensor [., 1, N, C] crosses (inside attention; "(1,400,800) to (50,8,800) without a
              successor format_conversion")
          R20 feature_splitter output crosses ("non-unique elements" ValidationError)          fail 2 / ok 2
  tier 2  R19 pieces of one decomposed layer_normalizationN / softmaxN split ("Shapes at dim #2 aren't equal")
              fail 2 / ok 39 (+ R10 yields to R19: the norm group's start comes back instead of pulling forward)
          R21 dense (SE squeeze) output crosses fail 1/ok 7; R22 conv_slice piece away from producer 1/7;
          R16b any resize starts a context (nearest 8x8 failed once, fz_1055) 2/18
* In-distribution judge (DIST=normal) of the 14 uniform-input sweep flags (DeformConv_zero, DynQuant_ConvInteger,
  QDQ/QLinearConv, Scatter*, Sum3, Mean2, Einsum, ReduceLogSum_C, R_Mod, InstanceNorm, Softmax_W): chip == emulator
  in ALL 14 (61-75 dB vs float for the conv-like ones; ReduceLogSum_C 13 dB / InstanceNorm 20 dB = quantization,
  same on emulator). The uniform-input flags were saturation, not silent-wrong. GroupNorm(1) remains the only
  chip-wrong op (gn1 rewrite fixes it).

## 22. SILENT-WRONG: a dynamic matmul's 2nd operand is read as SIGNED int8 on the chip (2026-10-25)
* The in-distribution judge's open gap (bnd2 matmul probe: chip 9-14 dB vs emulator 24-29 dB, chip batch ==
  chip 1-by-1) is NOT frame mixing and NOT format_conversion removal (params-only compile: same). Truncating at
  the matmul (runs/mm_fc/out/mm_att) keeps it: both operands (conv3/conv4) are bit-exact chip == emulator, the
  matmul output is not: 9.3% of elements, ALWAYS chip < emulator (-1..-128 LSB), growing with the value.
* The wrong KEY tokens are exactly those where the K operand (conv4, post-ReLU, quantized UNSIGNED 0..255,
  zp 0) has a value > 127 (border pixels of the 10x10 map have smaller activations -> exact). Predicting the
  chip as Q . wrap_int8(K) matches it to 0.17 LSB mean (closer than my linear model fits the emulator itself);
  clip-to-127 and Q-side hypotheses are 20x worse. The emulator (SDK_BIT_EXACT) models K as uint8: STOCK HEF
  silently wrong.
* Workaround: quantization_param(<K producer>, force_range_out=[0, 2*max]) -> K data <= 127 LSB: chip ==
  emulator, 29-36 dB vs float (was 10-14 chip / 25-32 emu). Guard: probe/dynmm_check.py Q.har lists every
  dynamic-weights operand outside int8 and prints the fix line.
* yolo26m (all 4 matmuls) and SmolLM2-135M: K/V operands are already signed (zp 0, symmetric) -> unaffected.
  Affected nets: attention whose K (Q.K^T) or V (P.V) comes straight from a ReLU/non-negative layer.

## 23. Emulator-vs-silicon audit, round 2 (2026-10-26)
* YOLO26m 8/916 pages (chip != emulator on every head) = EMULATOR bug, silicon right: reduce_sum_softmax1 (acc =
  -2*sum + 2, shift 1, inv_pos PWL from x = -32767) returns 0 in SDK_BIT_EXACT/HSim for row sums 32769/32770 (APU
  input -32768/-32769); the chip returns 2, as both do for sums 32765 and 32774+. Bisected with attention sub-HEFs
  fed exact intermediates (runs/det/att: matmul1 + exp exact, one reduce_sum element per bad page). Chip output
  deterministic across both chips and 3 days.
* ConvTranspose k2 s2 is SILENT-WRONG on silicon (-17 dB vs emulator +32 dB); k4s2/k3s2 exact. Exact rewrite: conv1x1
  C->4C + DepthToSpace(2, CRD): chip == emulator 35.7 dB.
* SDK_BIT_EXACT clamps raw UINT16 inputs at 32767; silicon uses 0..65535 (raw 33000: chip 30026 vs emu 29828).
  16-bit layers differ by 1-2 LSB on ~0.2% of outputs at any amplitude.
* dynmm_check.py fixed: qp = [zp, scale]; multi-output layers store scale 0 there (use layer_params/output_scales);
  a signed_output operand is clipped to int8 by the quantizer itself (yolo26m K: signed, safe).
* Full write-up: hailo8-exact-qat/docs/HAILO8_ISSUES.md and HAILO_BUG_REPORTS.md.

## 24. Emulator fixes from the chip scans (2026-10-26)
* APU edges: silicon extends the first/last PWL segment past the table ends; SDK_BIT_EXACT zeroes them. Chip map of
  451,584 softmax rows (runs/det/att/recip_chip.py, recip_fit.py): edge model 0 mismatches, SDK rule 6 (S=32769/70).
  hailoqat intops.apu + hq_ext/hq.cu now extend edges; HAILOQAT_SDK_EDGES=1 (python) / -DHQ_SDK_EDGES (cuda) = SDK.
* Softmax denominator: reduce_sum_softmax is a 16-bit WRAPPING accumulator (APU in = -S+1 mod 2^16). Row sums
  > 32770 wrap: 32771-65535 -> reciprocal 0-1 (should be 1-2), >= 65536 arbitrary. 2.6% of yolo26m C2PSA rows.
  Chip == emulator, so this is a quantizer accuracy loss, not a mismatch. Candidate fix: smaller exp output scale.
* Dynamic matmul (section 22) exact rule: producer marked signed (weights edge) but non-negative -> chip runs its
  APU clip2+output UNSIGNED 0..255, matmul reads int8. graph26.silicon_weights_operands + intops x1_bits:
  10,000/10,000 vs chip (runs/a1_exact); HAILOQAT_SDK_MATMUL=1 = SDK.
* graph26 input clamp is 0..2^bits-1 (UINT16 inputs use the full range on the chip).
* graph26 run(cont=True) substitutes the HSim reference for every mismatching layer: hypothesis tests downstream of
  a changed layer need cont=False.
* Shape sweep (6 shapes x 90 cases): no new chip-vs-emulator item beyond GroupNorm(1) (wrong at all 35 grid shapes)
  and the 1-3 LSB A5 family (ViT block, norms). Std over H,W at C256 12x12: allocator > 60 min (killed).

## 25. SILENT-WRONG: dilated conv piece 9-10 wide (2026-10-26)
* Any compiled piece of a dilation-3 conv (undivided layer or a W slice of a SPATIAL defuse) with output width 9 or
  10 is ~99% wrong on the chip and history-dependent (batch != 1-by-1). Pieces 3-8 and 16 wide are exact.
  W sweep 7-64 (runs/dil3/w): bad at 9, 10, 18 [8,10], 26 [16,10], 34 [16,8,10], 50 [16,16,8,10].
* Defuse count / buffer format changes do not move the 10-wide slice. FIX: zero-pad W to a multiple of 8, conv,
  crop (runs/dil3/pad: chip == emulator, 38.5 dB). Guard after every compile: probe/dil_check.py M.hef Q.har.
* yolo26m has no dilated convs (unaffected). Other dilations (2, 4+) not yet swept.

## 26. Attention, softmax, GN1 and k2s2 fixes for ALL models (2026-10-26)
* D18 SILENT-WRONG: stock INPUT_FEATURES-defuses the softmax x V matmul at ANY token count and the chip result is
  1-6 dB (single-head N=64/784, runs/smx). R12 now pins every softmax x V matmul (part_fix; was >= 400 tokens only).
* Softmax denominator: the 16-bit wrapping accumulator is sized from the CALIBRATION max (utilize_wraparound);
  off-calibration rows wrap (N784 t1.0 at half amplitude -15 dB). force_range_preact does NOT move it.
  turbo/smx_headroom.py (SMX_HEADROOM=full|<factor>, hooked in sweep.py) sizes it for N x max(exp): big wins
  off-calibration, up to -5 dB in distribution when the calibrated range is far below the worst case (8-segment
  reciprocal table spread wider) -> choose per model on VALIDATION data. Bug: widening the range's near end to 0
  fits the reciprocal to 1/0 (row sums are >= 1) -> extend only the far end.
* Zero point of K / V: turbo/attn_bias_rewrite.py (compat rule attn_bias): K bias dropped, V bias moved after P.V,
  per element by perturbation (handles fused MHA in_proj); exact in float; chip +8.5 dB (K offset), +2.3 (V).
* k2s2 ConvTranspose: the DECONV -> FEATURE_INTERLEAVE lowering is the defect (stock and ours 99-100% wrong);
  SUPER_DECONV on the same HAR is exact. R23 (part_fix) forces it; compat rule convt_k2s2 rewrites in ONNX.
* GN1: wrong with stock and ours, 1 or 2 contexts; centring half exact on chip; no layer_norm_decomposition knob
  fixes it (split_precision 49% -> 31%). Keep compat rule gn1 (exact, both compilers).
* Front end for any model: zoo/ops/onnx_hailo_compat.py --rules ...,gn1,convt_k2s2,dil_pad,attn_bias (compat4.py
  model passes, float-checked). graph26/intops emulate the silicon (APU edges, int8 weights operand).

## 27. Guard + production check (2026-10-26)
* turbo/hailo8_guard.py M.hef C.har: G1 dyn-matmul weights operand (unsigned > 127 OR signed-but-non-negative),
  G2 dilated 9-10 piece, G3 P.V INPUT_FEATURES, G4 k=s DECONV lowering, G5 GN1 decomposition, G6 softmax
  denominator wrap risk (warning). hcc runs it on every winner (hcc.json guard / guard_ok). dynmm_check.py is
  superseded (it trusted signed operands).
* yolo26m val with the edge-fixed executor: mAP50 0.886052 == chip. Saturating the softmax denominators of the
  QAT-trained HAR: 0.8841 / 0.8162 (worse): the model learned the wrap -> headroom only before QAT.
* A5 (16-bit 1-LSB flips) open: not APU rounding / acc truncation / byte-plane MAC / product truncation.

## 28. Every workaround closed and chip-verified (2026-10-26, runs/forum: cx_*, dynmm_r4, own_*)
* Dilated conv rule (chip, d = 2..4): a compiled piece is wrong iff 9 <= width <= 8 + d - 1. The compiler cuts a row
  into 8-aligned pieces + ONE remainder piece (W50 -> 16+16+8+10, W18 -> 8+10, W17 -> 8+9, W11 d3 -> 8+3), so an
  output width that is a multiple of 8 never makes a bad piece. dil_pad now pads the OUTPUT width (stride-aware).
  d >= 5 takes other routes (d5: width_feature_reshape; d6 W13 undivided exact): guard warns only.
  cx_dil_* (W9 d2, W10 d3, W11 d4, W17 d2, W18 d3, W50 d3/d4) all chip == emulator, 37.7-38.3 dB.
* ConvTranspose shape: the parser builds EVERY deconv as TF-SAME (out = in * stride, odd pad at the END) and drops the
  ONNX begin pad: k3s2p1 on 24 -> 48 x 48 = onnx 47 x 47 plus one leading row/column (hailo[1:,1:] == onnx, 139 dB;
  in the emulator too, so not chip-only). compat4 convt_same: SAME-padded ConvTranspose + Slice -> chip 35.0 dB, exact.
* kernel == stride deconv: compat4 convt_ks (was convt_k2s2) does any k = s: k4s4 -> Conv1x1 16C + DepthToSpace(4):
  chip exact 38.2 dB (was -6.2). R23 covers it in our compiler for HARs that skip the front end.
* G1 margin: the forced weights-operand scale is range/255 (qp_out 2.513/255) while the matmul reads int8, so values
  above HALF the forced range wrap. force_range_out=[0, 2*max] left 4.33% wrong (chip 26.7 vs emu 33.4);
  [0, 4*max] is bit-exact at amp 1 AND 2 (32.2 dB). Symmetric [-R, R] is -10 dB on chip AND emulator (zp defect).
  Guard / run.py --fix-dynmm now print 4*max.
* compile_sub.py self-repair: after every sub-compile the compiler's own auto script is read; an INPUT_FEATURES
  defuse of ANY dynamic matmul -> SC pin, a DECONV lowering of a k = s deconv -> SUPER_DECONV; recompiled once,
  dropped if it survives (res["repair"]). hcc guards every benchmarked candidate and ships the fastest guard-clean one.
* Our compiler on the probes (runs/forum/own_*): k4s4 via R23 and via compile_sub repair alone (R23 removed) both exact
  38.2 dB; plain dynamic matmul: OUR sub-compile chose INPUT_FEATURES itself -> repair pinned it, the full compile then
  hit "Can't set BufferFormat: DIVIDE_BY_ROWS of layer conv2 to matmul1" (assemble removes the format_conversion the
  sub-compile buffered for) -> hcc.repair sets that layer's buffer format automatic -> exact, BIT-EXACT vs stock HEF.
  k3s2p1 (convt_same), dil W50 d4 (dil_pad), gn1rw: exact. Guard G1 reads the quantized HAR's script (a compiled
  HAR's script is the compiler script: forced ranges were invisible -> false S1).
* yolo26m regression (turbo/t/m_w_regress_20261026, same pins as c0plain_b): same full.alls, BIT-EXACT, guard ok;
  re-benched side by side today: old 24.5/33.4, new 24.5/33.4, stock 24.0/35.3 (b1/b4) -> no change from the patches.

## 29. 16-bit compile stalls: super-defuse, token rows, partitioner start, solve server (2026-11-22, PP-DocLayoutV3 mix16)

Model: convert/runs/layout_g3 (r5_ord5, mix16, upsample blocks 16-bit). Tools: probe/layer_cost.py, turbo/compile_sub.py,
cprof/phases.py (named stack profile), turbo/turbo2.cpp hooks.

**A. "Assignment of the node needs super-defuse" = 16-bit tensors on a 784-wide token row.**
* Localised by sub-HAR bisect: only the AIFI encoder context fails. Alone, the 16-bit positional-embedding const_input
  (1x784x256, 392 KiB/row) is "Agent infeasible", and the 8->16 precision_change after the token reshape fails
  "more than 1 subclusters are needed for 16bit L2 biases". Manual SUPER_CONV / feature defuse do not help.
* Cut rules for bisecting: start a sub-HAR BEFORE a format_conversion and include const_input producers (else
  "A16_W16_A16 is not supported in tf_rgb_to_hailo_rgb..."); a cut ending at a model output gives map::at.
* FIX (float-exact): convert/recipes/aifi_spatial.py keeps every per-token op on 28x28 (1x1 conv WITH folded bias, LN
  over axis 1, pos-emb as a 28x28 const, P.V bias folded into o_proj, qkv identity layers dropped). The parser still
  puts the conv producing a matmul's 2nd operand (K, V) behind the 8-bit token format_conversion -> those two must be
  a8_w8_a8 (convert/recipes/kv8_alls.py), or quantization re-adds an 8->16 precision_change on the token row.
  Encoder alone: 1 context, 339 FPS. Box-AP gate PASS (max drop .0022).
* A bias-free Conv + separate Add is parsed as a `mul_and_add` normalization layer, not folded: emit Conv with bias.

**B. The stall is the Slotter's starting point, not its speed.**
* Stack profile of the running compile: 19/20 samples in allocator code (Slotter::solve_and_validate_partition ->
  "Adjust Edges" -> Shiftman/Racehorse::Automri), 1/20 in CP-SAT. So the CP-SAT cache/server cannot help here.
* hailo_sdk.core.log of each candidate: ~1,200 iterations in 4 h, ~85% "Automri finished with too many resources on
  context_N", 0 valid partitions; the context count crept 2 -> 10 at ~1 per hour.
* Decoded (fn 0x15f5960, called once before find_initial_partition): per-context budget
  B = max(1, floor(min(graph_estimate, ceil(hw_units * x0)) * x1)), x0 = resources_param cap: 128 * 0.6 = 77.
  find_initial_partition fills each context greedily to B estimated units. Raising the cap (u0.7..0.9) packs fuller
  contexts = worse; context_switch_param max_*_utilization (0.3 -> 0.15/0.10) does NOT change the start.
* Hook: HAILO_INIT_SCALE=s (B*s) / HAILO_INIT_UNITS=n / HAILO_INIT_LOG=1. RESULT: s=0.12 (B=9) found the FIRST valid
  partition of this net (28 contexts, Unikorn est. 1.97 FPS) 2 h 40 min after the search started; stock (B=77) and
  s=0.5/0.3/0.2 had none after 3-7 h. A performance_param(fps=5/10/20) target does NOT change the search (same ~270
  failed iterations at context 2); logger_param(default, file_verbosity=trace, ...) adds no detail (needs a logger name;
  console_verbosity on `default` is refused: no console sink).
* Compile-verified contexts (turbo/ctx_grow.py): grow each context by real single-context compiles of candidate spans
  (context_switch_param(mode=disabled)), 8 ends in parallel. Layout: ctx0 = 29 layers (stem), ctx1 = 15. A TIMEOUT is
  not "does not fit": infeasible spans fail fast (4-6 min), tight feasible ones search long (> 7 min).
* Budget-hook results on layout_g3: B=9 (s 0.12) -> 28 contexts after 3 h 9 min, but final mapping of context 5 hit
  the dynamic overall timeout (~4 h 15 min, "Resolver didn't find possible solution / Splitter shutdown timeout"):
  the Slotter's "valid" is weaker than the final per-context mapping. B=6 (s 0.08) -> valid 41 contexts after 53 min.
  Raise the overall limit with allocator_param(timeout=SECONDS) (mapping_timeout default is model-size dependent).
* ctx_grow on layout_g3: 10 compile-verified contexts for layers 0-134 (29,15,1,13,4,12,4,15,18,24). 16-bit weights
  make single layers fill a context (conv30 1664->512 1x1 = 1.7 MB; neck 3x3 256->256 ~1.2 MB). Stopped at 135:
  conv67 alone = map::at. CORRECTED (F below): not a subhar bug, the compiler crashes in its utilization raise.

**C. A layer's footprint follows the THROUGHPUT TARGET, not its width.** (probe/layer_cost.py: a layer of the real
q.har compiled alone at its real shape/precision, resources read from the HEF.)
* Compiled alone at the default level, the compiler spreads a layer over the idle chip: 112-wide 16-bit conv4 = 15
  HW nodes / 113 subclusters (124 FPS), 16-bit 256->1024 1x1 conv65 = 15 nodes. These are UPPER bounds (an earlier
  note here claiming "fixed ceil(W/8) pieces" was wrong).
* With `performance_param(fps=20)`: conv4 = 4 nodes / 10 SC (21 FPS), conv65 = 1 node / 7 SC (85 FPS). With a 0.15 cap:
  9 / 65 and 8 / 57. Measure footprints under a realistic FPS target, never at the default.
* Consequence for B: contexts overflow because Automri sizes layers for an FPS goal the 16-bit net cannot reach;
  test = full compile with performance_param(fps=N) at a realistic N.

**D. Modern-solver server only for big objective models.** All 236 models PP-DocLayoutV3 sent were < 500 vars:
server 15.6 s per INFEASIBLE, 62 s per UNKNOWN; the layer-option phase ran 40+ min instead of 4. turbo2.cpp now sends
only models with an objective and >= HAILO_CPSERVER_MINVARS (2000) variables (wire scan, exact on 423 requests).

**E. Process traps.** Killing compile_hef.py leaves its `compiler` child alive (ppid 1) with the OLD env/hook: kill
compilers by /proc/PID/cwd. Never pkill/pgrep -f a pattern that appears in your own command line (exit 144).

**F. map::at in "Trying to apply higher utilization solution" (2026-11-23).** conv67 (3x3 256->256, 2 inputs, 56x56)
compiled alone: "Model fits in single context" -> converged 71/384 SC -> "Trying to apply higher utilization solution"
-> map::at. It FITS; the crash is in the spread-over-the-idle-chip step. performance_param(fps=20) = OK in 12 s,
fps=100 = map::at, fps=400 = "Failed to reach fps" (max 136.5). ctx_grow.py now retries map::at / fps-miss spans down
CTXG_FPS_LADDER (default 400,200,100,50,20) and records fps_target. Relative OUT paths break its worker (it chdirs).
* Full-model mapping failures (s=0.12, 28 ctx, splitter_timeout=3600 cluster_timeout=1800): context 5 again, 22
  cluster-mapping reverts on the 16 conv30 pieces fed by shortcuts from the 1664-ch 16-bit concat4; ctx_grow found
  conv30 fits only ALONE in a context. Longer timeouts do not fix a Slotter context that cannot be mapped.


**G. The Slotter start budget is a NODE COUNT, not a cost (2026-11-23, static RE of compiler.dis).** 0x15f5960:
`graph_est` = call 0xe1c670(*self) = number of graph nodes passing 0xe14980 (three exclusion predicates 0xe12960 /
0xe12930 / vtable+0x48 and node type != 0x15: compute nodes only); `hw_units` = hw->0xb4 * hw2->0x1fc = 128 (layer
controllers). B = max(1, floor(min(n_nodes, ceil(128 * 0.6)) * x1)) = at most 77 NODES per starting context, every
node counted 1 whatever its size. Check: B=9 -> 28 contexts, B=6 -> 41 contexts, both ~250 nodes / B. A 1.7 MB
16-bit conv30 piece weighs the same as a tiny ew_add, so the even start overloads 16-bit nets and the hill-climb
never digs out. Proper fix (open): seed find_initial_partition (0x1608e70) with a size-weighted / measured split
(ctx_grow / part_pack output) instead of the count-even one.
* Confirmed in find_initial_partition (allocator::Slotter, slotter.cpp, 0x1608e70, 0x9d0 bytes; objdump, Ghidra not
  needed): n_ctx = ceil(n_compute_nodes / B) (divsd + ceil at 0x1608f14..f51), then nodes in topological order, a
  context closes when its compute-node count reaches the quota (e14980 filter + cmp at 0x16091cc..dd). Pseudo-model
  check (probe/runs/slotcount, conv chain n=24, 16-bit 256 ch at 56x56): hook log "stock 25" = 24 convs + 1 node = min(n, 77).
* rea (Ghidra 12.1.4) on the 50 MB compiler: import exceeds the 330 s startup deadline; with analyzers disabled it
  fails in 17 s. Use cprof/compiler.dis + fnmap_lib.strings_of (__PRETTY_FUNCTION__ / assert strings) instead.

**H. Compiler FPS estimate vs live chip, conv-chain pseudo-models (2026-11-23, probe/runs/slotcount, n=24 3x3 at
56x56, hailortcli run -t 5 on 0000:02:00.0).** est / chip FPS, compile time:
small 64ch 8-bit 1 ctx 1907 / 1679 (64 s); 64ch 16-bit 1 ctx 265 / 263 (65 s); 256ch 8-bit 1 ctx 144 / 143 (121 s);
256ch 16-bit 2 ctx (stock B 25, 73 Slotter iterations, 3 m 41 s) 23.1 / 7.99, batch 8 = 7.99, batch 16 = 6.99.
Single-context estimates are right (<= 12%); the multi-context estimate is ~2.9x optimistic for 16-bit weights
(context switch reloads them every frame). 16-bit costs 6.3x (small) and 18x (big, 2 ctx) of 8-bit on the chip.
Expect the layout HEF well below its 1.97 FPS estimate.
* n=100 chains (same probe, all stock B=77 -> start = ceil(100/77) = 2 contexts): small 8-bit 2 ctx 76 iterations
  7 m 20 s; small 16-bit 4 ctx 243 it 15 m 26 s; big 8-bit 6 ctx 283 it 29 m 12 s; big 16-bit 9 ctx 440 it 1 h 1 m.
  Search effort grows with the distance between the count-even start and the real context count = section G.

## 30. HEF back end: config writes, address map, weight layout, chip-verified edit (2026-11-23, hefre/)
Full notes: `hefre/HEF_BACKEND_20261123.md`. Tools: `hefre/ccwdec.py`, `hefpatch.py`, `chiprun.py`, `wexp/`.
* A context's config = CCW stream: `u32 nwords-1, u32 address, data, pad 8` (HailoRT parse_ccw_buffer).
* Cluster k = address window `0x1100_0000 + k * 0x0200_0000` (1,814 / 1,814 grid HEF-cluster pairs).
  `+0x00_8000..` subcluster L2 (32 KB slots); `+0x40_0000` = same memory through the decompressor.
* Default `hef_param(params_load_time_compression=allowed)` compresses the images (62-entry byte dictionary at
  `0x1180_0000` / `0x1980_0000` + nibble codes). Decode with `params_load_time_compression=disabled,
  should_compress_sequencer_data=False`. `compress_l3_weights` is unrelated (L3 only).
* 1x1 conv 8->8 int8: plain int8, 16 B per input channel (cin descending), words `[w(c,co), w(c,co+2), 0, 0]`
  duplicated per subcluster; cout split across clusters by defuse. Bias/zero-point words per channel at ~+7360.
* CHIP: patching 2 weight bytes + XXH3 rehash -> HailoRT loads it; only that output channel changes on hailo0.

## 31. The layout tail: a 16-bit dw with a fused residual add needs a forced feature defuse (2026-11-23, probe/dw31)
* layout_g3 dw31 = dw 3x3 VALID on 226x226x64 + `elementwise_add` of conv14 (a skip from context 0), a16_w16_a16.
  Every context holding it failed: alone / with conv108-109 "Splitter failed"; with neighbours (177.., 207.., 210..)
  the compiler's own 1 h allocator watchdog. Contexts 0-13 without it compiled (ctx_grow).
* Cause, from the compiler's message with a manual SC count: its own dw rewrite (`dw31_defuse_width_feature_reshape`
  -> `dw31_defuse_1x1` -> `reshape_hxf_to_w_transposed`, via a DDR portal) makes a 1x1 piece that "needs more than
  1 subclusters for 16bit L2 biases and contexts" = the same wall as the AIFI precision_change (section 29A).
* NOT the op itself: standalone dw3x3 c64 (+/- fused add) x 112/224 x 8/16-bit = 8/8 compile (probe/dw31/iso.py).
* Variants on the real sub-HAR: defuse(dw31, 2) / (4) map::at; defuse_spatial_w Splitter; manual 8/16 SC the
  L2-bias error; **defuse(dw31, 8) compiles (40 s)**. With it every tail span compiles in 30-40 s (214.., 210..,
  207.., 200.., 177..216), so context 13 = layers 177..216 and the partition is complete (14 contexts).
* CHIP (hailo0): the defuse(dw31, 8) sub-HEF vs float64 dw + bias + residual from the native weights, inputs inside
  the calibrated ranges: max |d| 4.7e-4 = 1.5 output LSB (rel 8e-5), all 64 channels. (Inputs outside the
  calibrated range clip on the chip: check limvals before any chip-vs-reference test.)
* Hook: `CTXG_EXTRA="line;line"` adds model-script lines to ctx_grow span compiles (only lines naming span layers).

## 32. Weighted Slotter seed: the 29G fix (2026-12-20, turbo2.cpp HAILO_INIT_WEIGHTS, turbo/wseed.py, probe/runs/wseed)
* find_initial_partition (0x1608e70) decoded in full: n_ctx = ceil(e1c670() / B) (e1c670 = compute-node count);
  nodes in the order of arg 4 (std::vector<Node*>, topological); per ready node its must-stay-together group
  (0x1600f20) is counted (`call e14980; cmp $1,%al; sbb $-1,%ebp` at 0x160931c) and added while
  used + group < B + 5 (quota 0x44(%rsp) = B + 5), each member adding 1 to used (`sbbl $-1,0x14(%rsp)` at 0x1609626);
  a context closes when used >= B (0x16091cc); the last context takes the rest.
* Patch (everything else stock): entry hook sums the weights; 0x1608ee1 `call e1c670` -> total weight; the two
  sbb sites -> `call weight(node); add %eax,...` through near stubs (rel32 reach). Weight = by node NAME: the node's
  std::string name is at +0xa0 (HN short names, e.g. `conv1`, `precision_change0`; HAILO_INIT_PROBE=1 scans for it).
  Budget = HAILO_INIT_UNITS (default 100 = one context). Probe mode with stock counting reproduces the stock count
  (25 = "stock 25").
* turbo/wseed.py: weight = 100 / (compute layers sharing its context) in a partition that compiled: a previous
  compile (--prior HAR:auto.alls, by name or by layer signature) or ctx_grow / hcc contexts (--parts HAR:DIR).
* Mixed chain probe (30 x 3x3 64ch 8-bit + 1x1 + 30 x 3x3 256ch 16-bit, 56x56; weights by SIGNATURE from the
  pure small8 n=100 and big16 seed11 compiles, never from this net):
  | arm | Slotter | failed iterations | contexts | compile total | sim. FPS 1/sum(1/ctx) |
  | stock (B 61 -> 1 ctx start) | 8 m 04 s, 92 it | many (ctx0/1 overloaded) | 3 | 1,449 s | ~9.3 |
  | count B=16 (same context count known) | 8 m 39 s, 75 it | yes | 5 | 1,453 s | lower |
  | weighted (total 335 -> 4 ctx) | 4 m 24 s, 61 it | 0 (seed itself valid) | 4 | 1,207 s (-17%) | ~8.4 |
  The seed was valid as-is; it kept the 4 contexts its (conservative, 0.6-util) weights implied, stock merged to 3.
  Chip FPS not measured (chips owned by the docparse Hailo server). HAILO_INIT_SCALE > 1 packs heavier.
* layout_g3 mix16 (stock: no valid partition in 3-7 h) from the weighted seed (probe/runs/wseed/layout, weights = the
  14 ctx_grow contexts by name; 268 compute nodes, 208 named, 60 compiler helpers at 1; total 1452 -> 15 contexts):
  the seed is NOT valid as-is: context 8 (AIFI span, also where hcc failed "no variant compiled") is over budget, then
  the climb hits `concat2` Agent infeasible; 7 failed iterations in the first 30 min (2-4 min each). Verdict pending
  (run.out / sdk core log; 10 h timeout). ctx_grow spans verified ALONE under-weigh spans whose full-model context
  differs (inter-context entry rules R3).
* CHIP (2026-12-20, hailo1 0000:02:00.0, hailortcli run -t 10, one HEF at a time; Hailo server stopped on the owner's
  order): mixed probe FPS b1 / b4 / b8 = stock 6.88 / 8.77 / 8.77, count16 6.48 / 8.37 / 8.77, weighted 6.38 / 7.97 / 7.97.
  The simulator's ranking holds on silicon: the weighted seed's extra context costs 7-9 %.
* Rounding trap (N11): 100 units per context + compiler helper nodes (concat_f_from_*, sh_from_*) at weight 1 drift the
  seed cuts away from the measured ones (layout: concat2 Agent infeasible 13x). Use `wseed.py --units 1000` +
  HAILO_INIT_UNITS=1000 HAILO_INIT_WDEF=0 (helpers belong to their layer).
* HAILO_INIT_SCALE=1.3 (budget 130 -> 3 contexts like stock): Slotter 4m58 (64 it, 1 failed), compile 781 s vs stock
  1,449 s (-46 %); chip b1 6.58 vs 6.88 (-4.4 %), b4 8.37 vs 8.77, b8 8.77 = 8.77. Same context count, a slightly
  different cut: the seed is a fast route to a near-stock partition, not yet a better one.

## 33. HGNetV2 aggregation concat: "Agent infeasible" reproduced in a 3-conv net; stock then keeps a 10x slower plan (2026-12-20, probe/runs/hg)
Tools: runs/hg/mk_hg.py (HGNetV2-like stages: n chained 3x3 + concat(input, all outputs) + 1x1, stride-2 dw between
stages; SPEC H:cin:cmid:cout:n:blocks), sweep.py `@DIR` now honours SWEEP_Q=16 (every layer a16_w16).
* layout_g3 backbone = 5 such 7-way concats, all 16-bit: 224x224x336 (concat2), 112x112x704 (concat3), 56x56x1664,
  2x 56x56x2176, 28x28x3328. concat2/concat3 "Agent infeasible" dominate the failed Slotter iterations of the layout runs.
* STOCK compiles every backbone stage alone (16-bit, 1 ctx unless noted), chip FPS = hailortcli b1 (b4):
  A2 224 n=3 8.37 (8.37), 23 s | A 224 n=6 89.4, 1497 s | B 112 n=6 107.3, 382 s | AB 51.2, 1616 s |
  C1 56 n=6 (1664) 19.9, 136 s | C 56 n=6 x3 blocks 3.61 (3.98) est 10.0 (multi-ctx, 911 s).
* BUG (speed, silent): A2's "higher utilization solution" fails validation "concat1 with Agent infeasible"; the
  compiler then takes a weaker fallback and ships 8.4 FPS (one SC per layer) while the BIGGER A (6 convs) gets 89.4.
  The layout error reproduces in a 23-s compile. Bisect sweep (H, n, cmid, 8/16-bit): runs/hg/cs/results.tsv.
* Where "Agent infeasible" comes from (static + gdb, DFC 3.33): the validator (0x12639e2) prints
  "Validator failed on node: X" + " with " + a status name; "Agent infeasible" is one of the per-CLUSTER solver
  results ('agent unknown' / 'Cluster agent timeout reached' / 'Agent infeasible', table fn 0x113c2d0). gdb breakpoints
  on all 9 "Agent infeasible by resources sanity" sites (0x112bf20 l4/shmifo totals, 0x1135c90 lcu/sc/apu/ib/ob
  totals) did NOT fire on A2 while the error did: the concat fails inside the cluster agent's CP model, not the
  resource-sanity totals. Tool: runs/hg/gdb/trace_sites.sh (attach to the compiler child, break + bt).
* RULE (bisect, cs/results.tsv): fails = a concat with EXACTLY 4 inputs (input + 3 convs), 16-bit, width 192-256,
  cmid 32-64, any cin/cout (14/14 fail, 7-13 FPS). Passes: 3 inputs (153), 5 inputs (142), cmid 16 (273) / 96 (67),
  8-bit (287), width <= 112. allocator_param(seed=1..4) = same 8.45 FPS (deterministic).
* CAUSE: stock pre-merges a concat only when it has > 4 inputs (`concat_f_from_conv1-3_precision_change0_to_concat1 =
  concat([4 inputs], concat1)`), and the pieces it leaves can again be 4-input; with 3-input groups (C1's own tree)
  it maps. FIX = pre-merge into a tree of 3-input feature concats: `p = concat([precision_change0, conv1, conv2],
  concat1)` -> A2 153.5 FPS on chip vs 8.37 (18.3x), output BIT-IDENTICAL on hailo0 (2x224x224x64 uint16, chiprun.py).
  Pre-merging only 2 inputs does not help. Tool: turbo/concat_tree.py Q.HAR [MAX_IN=3] -> alls lines.
* Tree on 7-input stages that stock already maps: A (224, n=6) 89.1 FPS vs 89.6 but compile 102 s vs 1497 s
  (14.7x faster); B (112) 107.5 vs 107.3 FPS, 318 vs 382 s. Safe where it does not help speed; big compile-time win at
  224 width. layout_g3 + tree (12 lines) running: wseed/layout/tree/t1 (stock start), t2 (weighted 1000, scale 1.0).
* STOCK-FAILING PSEUDO-MODEL (M4.10 test): hg/D = one HGNet stage at 28x28: 1024 in, 6x 3x3 384, concat 3328, 1x1 2048,
  all 16-bit, 15 layers, 17 M params. Stock: 51 failed + 5 "valid" Slotter partitions, then "Resolver didn't find
  possible solution. Watchdog expired after 1h 4m / Mapping Failed (Timeout, 1h 20m)". Failures: 40x "Automri too many
  resources on context_0/1", 1x conv5_d0 Agent infeasible, 1x "Too many l3 mems (963 > 819.2)".
  The full 4-stage ABCD (contains D) DID compile: 3377 s, est 10.0 FPS, 202 failed iterations.
* D + concat tree / + performance_param(fps=5) / + both: identical Slotter path to stock D (51 failed, 5 valid, same
  27x ctx0 / 13x ctx1 "too many resources") until killed at the 1 h probe limit. Neither lever changes D's search
  (fps target agrees with 29B). D's blocker is the resource estimate on contexts 0/1, not the concat.

**§33 layout result (2026-12-21).** layout_g3 mix16 + dw31 + concat tree:
- t2 = tree + weighted seed (1000 units, scale 1.0): FIRST valid partition ever for layout mix16 — 16 contexts at 04:14
  (iteration 146, partitioner 221 it / 5h42m). Final mapping: ctx 0 fast, ctx 1 ~1,920 split/map iterations, ctx 2-5 fast,
  then "Mapping Failed (allocation time 8h27m) / Resolver didn't find possible solution" during ctx 6 — the budget ran out
  (allocator_param timeout=32000), no context reported infeasible. Log: tree/t2/run.summary.txt.
- t1 = tree alone (stock start): 1,597+ failed iterations, 0 valid (top: too many resources on ctx 3-6).
- v1 / v5 = weighted seed alone (no tree): 348 / 433 failed, 0 valid, killed at 10 h.
- Rule (corrected below): the concat tree is essential, the weighted seed only speeds the search; the next blocker is time (partition 5.7 h + ctx 1 mapping).
- cpcache writes failed with ENOSPC on compile_cache/cpsat although the disk had 156 GB free: the directory hit ext4's
  per-directory index limit (millions of entries). Cache is best-effort; the result is unaffected, but no reuse either.

**§33 correction (2026-12-21): the concat tree ALONE is enough to partition layout.** t1 (tree, stock start) found a valid
14-context partition at 06:49 (7h43m, after ~1,770 failed iterations; improved 3.6% at 06:52), partitioner 1,836 it / 8h45m.
Final mapping then timed out at 9h17m in context 2/13 (contexts 0 and 1 mapped). So: the tree is the essential fix; the
weighted seed (t2) reached a valid partition sooner (5h08m, 146 iterations) but with 16 contexts. The earlier line "layout
needs BOTH" is wrong.

**34. `splitter_timeout` (default 600 s) ends a whole compile, not just one try (2026-12-21).**
* CORRECTS section 33: t1 did NOT fail because of the overall budget. t1 (overall limit 32000 s) and t6 (2000000 s) stopped at the
  same point: context 2, 44 iterations, 12 split reverts, about 10 min after a long split phase began, with
  "Splitter shutdown timeout reached (status: 31)" -> "Resolver didn't find possible solution". allocator_param(timeout=...)
  does not raise this limit; it needs allocator_param(splitter_timeout=SECONDS) as well.
* Context 2 has the same 7 layers in t1 and t6: dw7 conv29 dw8 concat4 conv30 conv31 conv32 (1664-ch 16-bit concat4 + conv30).
* Reproducer, 43 min instead of 6-9 h: runs/wseed/layout/ctx2 (members.py = layers from the log, subhar cut, run.sh ARM SPLITTER_S FPS).
  s600: failed 10 min 15 s into the split of iteration 122, same error. s7200: identical up to iteration 122 and still running past
  that point. So the limit is what ENDS the run. OPEN: whether this context can be mapped at all (s7200, s7200f20 running);
  section 29 found conv30 fits only alone in a context.
* UPDATE 16:00: s7200 FAILED too, same error, no layout. The split of iteration 122 ended after 69 min (4163 s), not at 7200 s, so
  splitter_timeout is not the only thing that sets when it ends (unexplained). A longer limit does NOT rescue this context
  (N7 confirmed). It is a timeout, not a proof that the 7 layers cannot fit. s7200f20 (20 FPS): 1,384 tries, no layout, still running.

**35. One-factor register probes: the stream / converter registers follow short formulas (2026-12-21, hefre/onefac).**
* Method: one pinned conv (place), compression off, one setting changed per case (12 s each, 12-20 in parallel); fit each 32-bit word on the
  training shapes, score only on random shapes never used for fitting. Tools: one.py, run.sh, diff.py, fit2.py -> regmap_conv.json.
* Result: 879 non-cluster words vary; 829 are predicted exactly on all 48 unseen shapes (79 training shapes). Limits: a single
  8-bit conv, performance_param(fps=200), one LCU; no unseen shape has EVERY word right yet.
* Examples (W, C, O padded up to 8 = W8, C8, O8): 0x30000030 = Hout<<16 | Wout*O; 0x30000034 = Hin<<16 | Win*C; 0x2020xxxx loop counters
  such as W8*O8/8 - W/8; 0x2020889c = input rows per cut + 1. Moving the layer to another cluster changes only 0x2904xxxx (routing) and
  one bit of 0x00200684.
* Block 0x20208000 (input format converter) with 0x2062/0x2071 is used only when Cin % 8 == 0; otherwise the input enters through
  another port (0x30000000 / 04 instead of 0x30000030 / 34).
* Output converter crossbar: 128 words at 0x202005cc, entry[2*(col*8+ch) + nibble] = src_ch<<4 | src_col<<1 | src_nibble (an 8 col x 8 ch
  block, 4 bits per entry). CHIP-VERIFIED (hailo0): our own tables (reverse channels, mirror columns, swap nibbles, random permutation)
  written with hefpatch.py; chip output == prediction on 100% of bytes, 5/5 (xbar2.py). Verified for Cout = 32, 8-bit output only.

**36. 8-bit conv weight layout: address rule, chip-verified (2026-12-21, hefre/onefac/{wfind,wrule,wchip}.py).**
* Method: 6 random weight sets per shape = a fingerprint per byte. Stored byte = round(scale * w) as plain int8, one scale per layer
  (can be below 127/max|w|), one contiguous region in cluster + 0x8000. A channel can be all zero in one model: likely Hailo zeroing a dead output.
* k=3, one subcluster (SC): cin descending > y desc > x desc > blocks of 8 cout (desc) > lanes 0,2,4,6,1,3,5,7.
* k=3, two SCs: same, but each 16-byte word interleaves cout b.. (SC 0) and b + O/2.. (SC 1), 4 lanes at a time.
* k=1: 8-cout block outermost, then cin desc. k=5: 16-cout block outermost, cin desc, x desc, y ASCENDING, lanes 0,2..14,1,3..15.
* Checked: rounding error <= 0.58 over all bytes and channels for k=5 c32 o32, k=3 c64 o32, c32 o64, c32 o32. CHIP (hailo0): shuffled
  inputs, mirror x, mirror y = 12/12 bit-identical to prediction; control (image only shuffled) 40-47%.
* Not covered: 16-bit, depthwise, >2 SCs, k=5 at other sizes, L3 weights; per-channel params (16 varying bytes) still open.
* Layout t5 (tree + seed 1.0, no overall limit): EXIT 1 at 16:17 after 8h33m, splitter timeout in context 6, like t2. t7 stopped on
  owner request (16:39). No layout mix16 HEF exists.

**37. Config compression solved; bias, activation and whole-image build (2026-12-21 evening, hefre/codec.py, codec.c, onefac/build.py).**
* Codec (cluster window + 0x400000; dictionary D = 62 u32 at 0x11800000 for clusters 0-3, 0x19800000 for 4-7). Bits LSB first:
  `1 iii` -> D[1+i]; `01 iiii` -> D[9+i]; `001 iiiii` -> D[25+i]; `000 bbbbbbbb 0` -> raw byte. Zero = 4 bits.
  10/10 twins (same net with and without compression) decode byte-identical. Our encoder reproduces Hailo's stream (17,096 B) exactly, and a
  re-encoded image with shuffled weights runs on the chip as predicted (100%, control 40.9%).
* Zoo: all 201 zoo/hef_ref HEFs, 164,871 compressed blocks, 2.91 GB -> 4.10 GB, 0 bad codes (zoo_dec.py). No plain truth there: the check is
  valid codes + clean block ends only.
* Conv k3 c32 o32 h16 w16 (1 SC) memory image, offsets for THIS shape: weights 0x2468; bias 0x2260 = int16 bias_q, 8 copies per cout;
  activation slope 0x21ac = 8 x u32 (exponent << 12 | mantissa) from slopes_e / slopes_m of q.har; x points 0x7fff.
* build.py: image from a template + quantized kernel, bias, slope = Hailo's image, 12/12 byte-identical (2 of the 12 equal the template, so
  10 real tests); whole configuration identical 8/8. The control program and tables around them are still COPIED from the template.
* Registers, CORRECTS section 35: the narrow-output mode needs Cout <= 8 AND Wout % 8 == 0 (36/36 cases), the 4-lane table Cout < 8 in that mode.
  After fixing it: 851/886 varying words right on 30 fresh shapes (153 training). 6 words have no formula: 0x202004a4, 0x2020889c, 0x29040000,
  0x29040018, 0x30000034, 0x300000f8. Input port (0x30000030 or 0x30000000) and rows per cut are compiler choices taken as inputs.
  Trap: with mixed modes the fitter invents nonsense formulas; fit4.py now needs >= 6 examples per term.
* Open: 24 zoo HEFs (yolov8m, yolov7x, ...) have 541 MB after the last referenced block, same write format; yolov8m is flagged multi-context (SDK 3.34)
  but our reader sees 0 contexts.

**38. Layer control program: container and instruction check code solved (2026-12-21 evening, onefac/blk.py, ecc.py, ctlmap.py, blkvar.py, eccchip.py).**
* Cluster image from +0x8000 = list of blocks: u32 header (bits 0-12 = data length in words, bits 13+ = flags, type), u32 destination
  (bit 31 makes the parity of the 8 header bytes odd), data, padded to 8 bytes. A chunk is cut at 32 KiB (flag bits 16 / 18). 255/255 images parse to
  the exact last byte; header parity odd in 1167/1167 headers sampled.
* Program = block at 0x9b0000: 16-byte instructions = 120 data bits + byte 15 = SECDED Hamming (bits 0-6 = xor of the positions of set data bits,
  positions 3,5,6,7,9.. skipping powers of two; bit 7 = parity). 27,775/27,775 instructions right in 241 images; random rows pass 0.38%.
* CHIP: one flipped data bit with the old check byte -> output identical 3/3 (the silicon repairs it). Same bits with a recomputed check byte ->
  timeout / no effect / 64.65% of output bytes equal. So a wrong check byte does not show up at once: always recompute it.
* Other blocks: 0x9a00 / 0x9c00 bias and weights (base shape), 0xc00000 activation slopes. Constant over every one-layer probe: 0x9a0120, 0x9ab000,
  0xb00000, 0xe01194, 0xe0119c, 0xe012a0, 0xe01308.
* Height changes ONE instruction field (offset 0x340 of the k3 program, bits 11+): H - 3 for H = 8, 9, 10, 16, 24, 32. Width, stride, kernel, Cin, Cout
  change more; the opcodes are NOT decoded yet.

**39. 16-bit conv by one-factor probes: same container, weights placed (2026-12-21 evening, onefac/one.py b16=, w16.py, w16map.py).**
* Stock DFC compiles tiny 16-bit convs in ~11 s: a16_w16 21/21 first-round cases plus one compressed, a8_w8_a16 1/1. a16_w8 is refused for a conv
  ("Unsupported value"), 2/2. 8/8 HEFs tried run on the chip (outputs uint16; values not compared to the emulator here).
* RULES 38 holds unchanged: 21/21 plain images parse to the end, 5296/5296 instruction check bytes right.
* Weights = quantized int16 kernel, low byte then high byte, adjacent. k3 c32 o32: 18,372 of 18,432 byte positions identified from 5 seeds, all right on 2 unseen
  seeds (60 ambiguous, 80 more bytes in the block are not weights). Order inside a word: cout 12,14,28,30,13,15,29,31, ...; kernel rows / columns and
  cin reversed; cin 16-31 first, then 0-15. ONE shape only: no general rule yet, no chip test of rewritten 16-bit weights yet.
* 16-bit c32 k3 uses a second cluster image as well (block list repeated, extra program-type blocks at 0x87xxxx / 0x86xxxx): 38,720 B vs 19,016 B at 8 bit.

**40. Control program of a small 8-bit conv generated by us (2026-12-21 evening, onefac/prog.py, progfit.py, k3t.py).**
* One template per group + loop counters = bits 11-25 of word 0 (count - 1); byte 15 recomputed (RULES 38). Fit on half the shapes, scored on the rest:
  k=1 s=1: 41/41 unseen shapes byte-exact. k=3 s=1: 30/47; nearly all misses are groups with 1-2 training shapes, 21 more groups had one shape only (untested).
* k=1 counters: H-1, ceil(O/8)-1, ceil(W/8)-1, C-3, ceil(O/8)-3 (3 rows), 8*ceil(O/8)-1. Templates: ceil(O/8) = 1, 2, 3, >= 4, each with W <= 8 or not.
* k=3 template key: ceil(O/8) = 1, 2, >= 3; ceil(W/8) = 1, 2, 3, >= 4; W % 8; 1 or 2 SCs; C <= 4. Not covered: stride 2, k=5, dilation, 16-bit.

**41. Why layout context 2 does not map: two separate causes, from a build-up of pseudo layers at the real sizes (2026-12-21, hefre/buildup/sec.py, res.py, st.sh).**
* "Memory Utilization" = (L3 weight cuts + L3 output cuts) / 1024, exact on p=30, 31, 32, 31.32. The real section (s600, last table): 922/1024 = 90%, of
  which 834 are OUTPUT BUFFERS between pieces and 88 weights; 257/512 SC.
* Cause A, speed target: at the default target 16-bit conv30 (1664->512, 1x1, 56x56) is cut into ~16 pieces + shuffles/concats: 700 L3 cuts alone. With
  performance_param(fps=5..20): 78 cuts, 17 SC; fps=40: 92 cuts. 30+31+32 and concat+30+31+32 at 16 bit then FIT at fps 5-20 (3 nodes; mapping 1 s at fps 5,
  ~150 s of compile is graph preparation); 30+31+32 also at fps 40.
* Cause B, 16-bit 5x5 depthwise: the DFC turns it into reshape pieces (defuse_width_feature_reshape, reshape_hxf_to_w_transposed, 1x1), some via DDR. At fps=5 ONE layer
  fails ("Splitter failed to find a possible solution"): 96 and 128 ch at 56x56, 192 ch at 28x28; fits: 32, 64 ch, 192 ch at 20x20 and 40x40; 3x3 fits.
  Not monotone in size, so a search / rule defect, not a capacity limit. The dw+conv+dw block maps at the default fps, not at fps 5 / 20 (so far).
* Fix B: 5x5 depthwise = sum of four 3x3 depthwise tiles (offset pads, shared row/column zeroed), exact in float (5e-15): fits at 192 ch 56x56 fps 5 and 20
  (~72 s) and 28x28. Not yet checked: 16-bit accuracy of the sums, chip output.
* 8-bit whole section (dw+cat+30+31+32): fits in 30 s. manual_scs_selection=8 on the convs without an fps: FAIL.
* These are random-weight copies; the real layers have the same shapes but other quantization.
* WHOLE SECTION at 16 bit with both 5x5 depthwise replaced by 3x3 (a different network): FITS at fps 20 and 40, allocation 2 s, 224/1024 L3 cuts, 45 SC.
  With the exact four-tile 5x5: block dw+conv+dw fits (126 s) but the whole section FAILS at fps 20 (35 s; the DFC first says "Model fits in single
  context", then mapping fails) -> open; fps 5/30/40/60 queued (buildup/run5.log).
* Chip speed, batch 1, random weights, FPS: 30+31+32 16-bit 27.9 / 27.6 / 42.2 at fps target 5 / 20 / 40, 8-bit 73.2; conv30 alone 16-bit default target 132.6;
  dw block 5x5 default 609, 3x3 at target 20: 107.8; one tiled 5x5: 35.9. A low target makes the section fit but slow.

**42. FIRST HEF WRITTEN BY US FOR A SHAPE THE DFC NEVER COMPILED (2026-12-21 night, onefac/filefit.py, hdr.py, fileform.py, own.py, ownrun.py; files in onefac/self/).**
* 1x1 stride-1 8-bit conv, (h, w, cin, cout) = (22,48,48,40) and (13,24,40,56), our own random int8 kernel, zero bias. HailoRT loads both; on hailo0 / hailo1 every output is
  within 1 LSB of clip(round(f * sum K x)) with ONE f for all pixels and channels (95.4% / 96.2% equal; f = 0.0010547 = 553 / 2^19). Control
  (channels shifted by one): 9.0% / 19.0% within 1.
* Family covered: C%8==0, C>=32, O%8==0, O>=32, W%8==0, W>8, one cluster, one layer. Everything shape-dependent is generated: header, registers, tables, program, block list.
  Still taken from ONE Hailo file (k=1, 16x16x32x32): the ~3,650 words that are constant over all 109 probes, block / record order, activation slopes.
* Of 4,571 words 3,648 are constant. Hidden-shape check: 3 known shapes left out of the fit, all 4,571 words + the header right in each.
* Formulas (x = C4*W8/8 = bytes per input row): n = min(255, 4096 // x) rows; 0xa00000+44.. = n; 0x9a8000+36 = 0xa08000+16 = (n-1)*x; +132 / +72 = x; 0x9aa000+8 = (O8-1)*W8/8;
  0x9a8000+12 = (C4-1)*W8/8; 0x9ae000+24 = 1024 - up4(O8*C4/16 + O8); 0x202004b0 = O8*(W8/8-1); 0x30000030 = H<<16|W*O, 0x30000034 = H<<16|W*C.
  Block dest: weights end at 0xc000, bias (16 B per cout) just before. 0x9aa000+44 / 0xe00000+2440.. = an on/off compiler choice (1 used here).
* Block 0x0 word 0 = 0x2f000 | (2*O - 4): only 33 of 43 files; the other 10 have a slightly smaller value (rule open). A wrong value here (O=32's) gave scrambled outputs, so it matters.
* CORRECTION to section 36: the 1x1 weight order in wrule.py was wrong (loops swapped); chip tests there covered k=3 and k=5 only. Now: cin descending outermost,
  then cout groups descending. 1.000 match on the files checked.
* Control programs (RULES 40) after pooling evidence over templates: 51 of 52 brand-new shapes byte-exact; all held-out shapes k=1 61/61, k=3 112/118.

**43. Layout context 2: the 5x5 depthwise at 8 bit makes the section fit (2026-12-21 night, buildup).**
* dw7, dw8 at a8_w8, conv29..32 + concat at a16_w16, fps 20: FITS in one context (126 s). Accuracy effect on the real layout model NOT measured.
* Exact 5x5 rewrites at 16 bit: four 3x3 tiles fail in the whole section at fps 5/20/30/40; two 5x3 or 3x5 halves fail already as a single layer (192 ch, 56x56). 5x3 / 3x5 alone:
  192 ch fits at 28x28, fails at 56x56; 96 ch fits at 56x56; 5x1 and 1x5 fit at 28x28.

**44. 3x3 HEFs written by us, and the accumulator wrap measured (2026-12-21 night, onefac: `K=3 ./py.sh own.py 0`, k3tab.py, k3blk.py, ownrun.py; files self/own_*k3*).**
* Family: 3x3, stride 1, 8 bit, 1 SC (C*O <= 1024), C%8==0, C>=16, O%8==0, O>=24, W%8==0, W>=16. 54 new probes (batchk3.txt); 92 words of the config vary inside this family (C=8 included).
* Hidden shapes (left out of the fit; the hand-read formulas below were read from a table that included them): (28,48,24,32), (14,40,40,24), (42,32,16,40), (34,16,24,40): all 4,548 table + register words, header fields
  (offsets excluded, they follow from the layout), program and block list equal to Hailo's file. Not compared: bias / weights / slope.
* Never compiled shapes (22,48,24,40), (13,32,40,24), (29,24,16,56), (18,16,40,24): run on the chips, see below.
* Formulas (w8 = W/8, x = C*w8, n = min(255, 4096 // x)): 0x9a8000 +108 = x, +112 = 1, +116 = w8, +12 = (n-1)*x, +16 = w8-2, +20 = x - w8; 0xa00000+44..72 = n-3; 0x9ad000+12 = 9*C*O/8 - 1;
  0x9a0000+8 = 2048 - 2*O; 0x9ae000+24 = +120 = 1024 - O - 9*C*O/16; registers as for 1x1 (RULES 42); weights end at 0xc000, bias before; block 0 word 0 = 0x2f000 | (2*O - 4).
  Known exception: C=8, O=56 uses another mode (2 examples), left out.
* ACCUMULATOR: 16-bit signed, holds sum/16 with this layer setting, WRAPS: outputs are clip(f * w), w = ((S + 2^19) mod 2^20) - 2^19. This predicts 1,177,336 of 1,177,344 outputs (8 runs, 2 kernels per shape) within
  1 LSB; the 8 others have |S| within 110 of 2^19. Cause of the overflow: my random weights with a slope copied from a file calibrated for smaller sums, not a wrong file. An own quantizer must pick the
  shift from the largest possible |S|; a saturating sum does not exist in this mode, a too large sum gives 0 where 255 is expected.

**45. 16-bit 1x1 HEFs written by us (2026-12-21 night, onefac/own16.py, ord16b.py, prog16fit.py, tab16.py, ownrun.py; files self/own_*k1b16.hef).**
* a16_w16, 8-bit host input, stride 1, 16<=W<=48 with W%8==0, 16<=C<=64, 16<=O<=64, both multiples of 8. 42 new probes (batch16.txt) + 1 old.
* A 16-bit file has TWO cluster images: 0x11008000 (the layer; program 0x9b0000) and 0x1f008000 (input side, probably the 8 -> 16 bit conversion; program 0x870000).
* Control programs: 2 templates for the layer (O<=32, O>32), 2 for the second image (W/8 even, odd); 42 of 42 programs of shapes not used for the fit byte-exact. The last three counter formulas (4*O8-1 and
  (W8//2)*C8-1) were read from all examples, so for those rows it is a fit, not a blind test. No dependence on the width beyond even/odd: simpler than 8-bit.
* All 105 shape-dependent words have closed formulas (own16.words()), 0 wrong on 43 shapes. Rebuilding 12 known shapes from ANOTHER file: 0-2 of ~4,500 image words differ apart from the scale block
  (last 8 bytes = weight zero point; 0x4f0000+4 = 0 or 1, rule open, 4 of 43 files have 1; one bias word), registers all equal.
* Weight order 1x1 16-bit: int16 little endian, cin descending, groups of 4 cout descending, lanes 0,2,1,3. O<=32: one piece. O>32: first the upper half of the outputs, then the lower half. After each piece
  2 bytes per output (zero for zero bias); at the very end 4 x u16 = the weight ZERO POINT (stored weight = true weight + zp, here 14,561; stored values 3,362..28,542). 42 of 42 files.
* Chip, four never compiled shapes (22,16,24,24), (13,24,48,32), (19,32,56,56), (27,40,32,48), random weights: 100.0000% of outputs within 4 of 65,535 of one linear scale once two things are modelled:
  (a) the output stops at 32,767 (15 bit) here, (b) a sum above about 40,330 output units (measured once per file as the smallest sum that gives 0) wraps to 0. Control (channels shifted) 0.2-11%.
  Without (b): 99.2-100%. First tries were wrong because the zero point was missing.

**46. 16-bit 3x3 HEFs written by us (2026-12-21 night, onefac: `K=3 ./py.sh own16.py`; files self/own_*k3b16.hef).**
* Range: W%8==0, 16<=W<=64; C, O multiples of 8; 64 < (C/8)*(O/8)*64 <= 1024. Three classes: A one subcluster (O<=32, C*O<960), C one subcluster in two passes (O>32, C*O<960), B two subclusters
  (C*O>=960). 47 new probes + 6 old; formulas 0 wrong on 53 shapes; 47 of 49 held-out programs byte-exact (the 2 misses: C=8 O=8, outside the range).
* Weight order: cin desc, y desc, x desc, then groups of 4 cout desc with lanes 0,2,1,3. C: upper half of the outputs first, then the lower. B: each group = [a+0, a+2, a+O/2+0, a+O/2+2, a+1, a+3, a+O/2+1,
  a+O/2+3]. After the weights 2 bytes per output, then the zero point 4 x u16 (B: 8 x u16). Start address 0xc000 - length (B: 0xc000 - length/2, each subcluster holds half).
* Block 0: 0x6b000 | (32*O/8 - 15) for A, 0x6b000 | (16*O/8 - 15) for C and B (B: the word twice).
* Rebuild of 12 known shapes from another file: 0-2 words of 6,600-9,600 differ (0x4f0000+4 choice, one bias / zero point word) + 17 scale words, registers equal.
* Chip, never compiled shapes (21,40,24,24) A, (12,24,16,48) C, (18,32,32,32) B, (26,16,24,40) B: 100.0000% within 4 of 65,535 (99.99-100% within 1). Control 2.9-5.6%. With 2.4x larger weights the sums
  overflow (outputs 0 where the maximum is expected), as in RULES 44 / 45.

**47. THE REAL layout context 2 COMPILES (2026-12-21 20:03, convert/runs/dw8_gate.sh, dw8_section.sh, layout_g3_dw78/, layout_g3_dw5all/).**
* Real weights, dw7 + dw8 requantized a16_w16 -> a8_w8, everything else 16-bit, conversion layers precision_change* included in the cut, fps target 20 / 40, contexts disabled: fits in ONE context in 119 / 133 s.
  The 16-bit original found no layout (7200 s splitter limit; s7200f20 still running after 5.5 h).
* Chip: 27.3 fps (target 20), 42.5 fps (target 40), batch 1, random input.
* VALUES CHECKED on the chip (convert/runs/dw8_chipcmp.py, one real page, inputs and references = exact emulator capture): conv31 97.45% bit exact, 99.97% within 1, max 11 of 26,554; conv32 90.01% bit exact, 99.98%
  within 1, max 4 of 32,767. Same numbers for the 20 and 40 fps files. Control (channels shifted) 74.9% (conv31, mostly zero) and 0.57% (conv32) within 16.
* D9 (wrapping 16-bit accumulator of a8_w8_a16 layers) does NOT hurt here (dw8_wrap2.py, one page, all 24 layers): the raw 5x5 sum leaves 16 bits in up to 10% of the values (dw11), but the stored bias is folded by
  65,536 too, so the value after the bias is exact in every channel. What must fit in 16 bits is (sum + bias), not the sum; it uses at most 58% of the range (dw11), 18-45% elsewhere. One page only.
* ACCURACY GATE PASS, both variants (exact emulator, 1,500 pages, box AP drop vs FP; limit .005): thesis / d4la / photo_thesis / photo_d4la
  dw78 (2 layers 8-bit)  +.0009 / -.0020 / +.0018 / +.0008;  dw5all (24 layers 8-bit)  +.0014 / -.0009 / +.0024 / +.0016.  Max drop .0018 / .0024 (all-16-bit version: .0022).
* Full layout compile t8a / t8b (dw5all, fps 20 / 40, runs/wseed/layout/tree8.sh) running. Captures deleted after reading; layout_g3_*/keep/ holds the section layers of one page and the first 48 emulator outputs.

**48. TWO CONNECTED LAYERS written by us (2026-12-21 night, onefac: `N=2 K=1` for filefit.py / hdr.py / fileform.py, progn2.py, own2.py, ownrun2.py; files self/own2_*.hef).**
* Range: 1x1 8-bit relu c -> o -> o, both layers in one cluster, one subcluster each; C 32..64, O 32..56 (multiples of 8), W 16..64 (multiple of 8). 57 probe files.
* A pair = two single-layer table sets at 0x800000 + n*0x20000 (single-layer files write 0x9a0000 = broadcast) + few connecting words. The 17 shared external register records are identical to the one-layer file (base shape).
* Block header low 3 bits of the type = interleave between subclusters: 19 weights, 18 output stage (0xc00000), 17 block 0, 20 0x410000: one 32-bit word per layer in turn. Weights: lane 1 = layer 1, lane 0 = layer 2,
  each in the known 1x1 order, right aligned at 0xc000, block start 0xc000 - (max(C,O)+16)*O.
* Programs: one template per layer (28 and 27 rows), 56 of 56 held-out programs byte-exact.
* The compiler chooses a depth mode per buffer (one line / several / 4096). Given those modes every table word has a formula. We copy the modes from an existing file; how the compiler picks them is OPEN.
* 8 real files hidden from the fit: 4,886 words each, 0 wrong; header 0 wrong; programs, block list, block 0 equal.
* Chip, 4 never compiled shapes (21,24,48,40) (13,48,40,40) (18,56,40,48) (25,40,56,48), random weights in both layers: 100.0000% within 2 of 255, 99.93-99.99% within 1, 85-87% exact. Two unknown scales were
  searched on part of image 1 and tested on images 2-6. Control: weights of layer 2 shifted 27-36%, layer 1 shifted 40-49% within 2.
* Not covered: O=64 (bias area differs), (11,48,64,56) uses another data address (0x3dae80), own output scale, 16-bit or 3x3 pairs, layers in different clusters or contexts.

## 49. Full layout stuck in context 4: the context fits, the full compile's CHOICE for it does not (2026-12-22, wseed/layout/ctx4, parts8)
* t8a (fps 20) and t8b (fps 40) were the same job: "REQUIRED_FPS is not currently supported for multi context, reverting to MAX_FPS".
  Same partition (15 contexts), contexts 0-3 mapped in < 9 min, then > 1,150 failed split/map iterations in context 4
  (conv31 .. dw14 + first part of concat5). t8b stopped 02:05 as a duplicate; t8a left running.
* WRONG first explanation, disproved by the control: "context 4 is too big (315 SC), cut it in two". The WHOLE span
  conv31..concat5 compiles alone in 173 s (234 fps). Difference from the full model: conv31 in 17 pieces / 129 SC there vs
  12 / 89 alone (total 315 vs 255 SC), and the skip conv31 -> concat5 through an L4 portal there vs a DDR portal alone.
  Which of the two blocks it is OPEN.
* Alone, no fps target: conv31 348 fps 193 s; conv32 498 fps 38 s; conv31-32 348 fps 174 s; dw9..concat5 234 fps 70 s.
  conv30..conv32 fails (Splitter shutdown timeout, 460 s): conv30 stays in its own context.
* Route now: every context of t8a's partition compiled alone (parts8/members.py -> part_fix -> prep.py adds the concat tree and
  dw31 lines -> turbo/hcc.py), then assembled. At fps 20 contexts 0-4, 6, 8, 14 compile in 16-225 s. Context 11 cannot:
  conv76 max 9.94 fps -> 5 fps variant. Assembly not reached yet at the time of writing.
* Pairs (N=2 probes, onefac/batchpair*.txt): a 3x3 8-bit pair has exactly the block list of the 1x1 pair (4,917 words, only weights
  and programs longer). A 1x1 16-bit pair = that list + the 8->16-bit conversion image in the second cluster (6,611 words).
  A 3x3 16-bit pair differs: one layer's tables go to 0x9c0000 / 0x9d0000 (8,024 words, base shape). Formulas not fitted yet.
* CHIP, ctx4/chipeq.py (hailo0, 4 random 16-bit inputs): cutting never changes a bit. b32(a32(x)) == whole(x) and b33(a33(x)) == whole(x)
  on concat5, 100% equal (control, another image: 58.8%); conv31 / conv32 identical at 20 fps and full speed, alone or together.
  So the separately compiled contexts can also run as a chain of separate HEFs if the assembly fails (switch cost not measured).
* CHIP speed vs the compiler's estimate: right for the fps-20 parts (ctx 1, 3, 4, 6, 8, 14: within 3%), far off at full speed: whole 47.5 hw-only
  vs 234 estimated, b32 56 vs 234 (streaming), c31 244 vs 348, a32 277 (hw-only) vs 348. The slow ones hold concat5; likely its skip data
  through PC memory (DDR portals), not proven.
* Pairs: 1x1 16-bit pair family: 25 shapes, 6,454 of 6,611 words constant, 31-37 wrong words per held-out
  shape when fitted on 12 shapes -> needs more shapes. 3x3 8-bit pairs come in two layouts (some shapes use 0x9c0000 / 0x9d0000).

## 50. Trial and error instead of the stock partitioner: every layout context, and the compiler's speed rule per layer (2026-12-22 03:00)
Tools: parts8/span2.sh CTX A B FPS [layer:N,..] (layers [A:B] of a context alone, N = defuse pieces) + spanstat.sh; hefre/maxfps/mf3.py + run3.sh.
* ORACLE: performance_param(fps=1000000) makes the compiler answer "X max reached fps: F" in ~20-40 s = its own speed limit of a layer.
* RULE, 16-bit 3x3 stride-1 conv, cycles per pixel at 400 MHz = 0.7271*in + 0.005022*in*out + 0.0213*out + 0.61. 40 cases, worst error 0.09%
  (in 64-256, out 64-256; several resolutions and activations are repeats of the same shape). 0.005022 = 9/1792.
  CHIP: 64->64 1842 fps (rule 1847), 128->128 712 (714), 64->256 944 (946), 256->128 359 (360). Compiled at the limit, streaming.
* 1x1 16-bit: 2 cases at 256 wide sides = max(in, out)/4 cycles = 8 bytes per cycle stream; not the whole story (256->256: 93.8). CHIP 64->64 3989 of 5472.
  8-bit 3x3: ~0.8*in, independent of out up to 256; the CHIP beats the estimate (2630 vs 2357, 1429 vs 1222).
* Activation and fused skip add do not change the limit (none, relu, silu, sigmoid, tanh, hardswish, elu, softplus at 16-bit 3x3; Gelu is not parsed).
* SOFTWARE fault: defuse() makes slow pieces. 16-bit 3x3 64->64: 69 cycles whole, 808 as defuse 2; 128->128: 179 vs 1901; 256->256: defuse 2 = 4951, while
  the same split done in the ONNX (2 convs + concat) = 708, 4 convs = 540. CHIP: 256->256 at 112x112 split in the ONNX 25.6 fps, vs the cap of 9.94 for conv76.
  Cause inside defuse OPEN. ONNX-level split of a layer with a fused skip add needs the skip split too: not built yet.
* Layout contexts: ctx 9 hung > 35 min on conv55 (1x1 16-bit 3328->1024): defuse(conv55, 8) -> whole context in 262 s, 65 fps. ctx 11 compiles at fps 5 (67 s, 6.3 fps).
  ctx 13: conv98 / conv100 / conv102 (3x3 16-bit 256->256 + skip + silu, 28x28) do not fit even alone, defuse(conv100, 2) -> 16 s; all three in 2 -> the WHOLE context compiles in 69 s. So all 15 contexts of t8a's partition compile alone
  (assembly running: parts8/go4.sh, work dir f1). A same-shape pseudo layer
  without the skip DOES compile whole at fps 20, so shape alone does not explain it.
* TOOL TRAP: "Shapes at dim #1 aren't equal at dw layer dw28/dw30" and similar come from the PROFILER after a successful compile (m.hef is written first). The span
  status then says EXIT 1. The first compile with a cut before dw28 is fine.

## 51. One slow software mode behind three "different" problems; stride 2 is 2.3x faster as stride 1 + slice (2026-12-22 03:06, hefre/maxfps)
* 56x56 oracle, 16-bit 3x3, cycles: stride 2 = 12.5 * in + 4 per OUTPUT pixel (64: 805, 128: 1603), any out. defuse(2 or 4) 64->64: 808 / 804 per pixel. conv76 (in 256): 3217 =
  12.57 * 256. Stride 1 whole: 69 / 179. So stride 2, defuse pieces and conv76 look like ONE slow mode (~12.6 cycles per input channel). What selects it inside the DFC: OPEN.
* FIX for stride 2: Conv stride 1 + Slice step 2 (same function). CHIP 64->64 at 56x56, 16-bit: 1841 fps vs 800 for the stock stride-2 layer (stock estimate 634); output
  equal within 0.05% of full range (mean 0.005%; control 7.4%). MaxPool k1 s2 has the same speed but came out 8-bit (max diff 3.7%): use Slice.
* 1x1: 8-bit max(in,out)/8 + ~2 (6.2 .. 67 cycles); 16-bit max(in,out)/4 + 0.33 when one side dominates, more when both are large (256->256 93.8, 384->384 137.6).
* Depthwise 16-bit 3x3: 0.39*ch + 0.5; 8-bit 3x3: ~ch/8 + 0.5; 8-bit 5x5 ~20% more. 16-bit 5x5 64 ch: 60 vs 13 at 8-bit = 4.6x.
  Stride-2 depthwise also costs more: 16-bit 3x3 46 per INPUT pixel vs 26 at stride 1.
* 8-bit 5x5 conv 119 (in 64) / 233 (in 128), independent of out.
* File formulas for a 1x1 16-bit PAIR: same as 8-bit with 2 bytes per value; first data block = 4*max(C,O)*O + 4*O + 16.
  Fit on 41 shapes: 6,611 words, 5 wrong per held-out shape (was 37): first-block length when O = 48 (split in two, 8808 not 9424) and 4 buffer-choice words. Not built or run on a chip yet.

## 52. The "slow mode" of 51 is the number of WIDTH STRIPS; order them by hand (2026-12-22 03:40, extends section 14 to 16-bit and stride 2)
* From the resource tables: 64->64 3x3 16-bit at 56 wide, stride 1 = 14 strips x 8 SC; stride 2 = the DFC picks only 2 strips x 6 SC; a layer cut by defuse(L, N) gets NO strips.
  Same law as section 14 (8-bit, feature defuse replaces the spatial split), not a new hardware effect. Section 51's "stride 1 + slice" is superseded.
* FIX: `L_sd0, .., L_sdc = defuse(L, N, defuse_type=SPATIAL)`; for big layers first feature pieces, then strips on every piece (parts8/defz.py "conv76:2x14").
  Section 14's "count fixed at ceil(W/8)" does not hold here: 16-bit stride 2 accepted 2, 3, 4 and 7 (out width 28), stride 1 accepted 7 and 14 (width 56 -> 4-column strips).
  Compiler limit 64->64 s2: 2 / 3 / 4 / 7 strips = 924 / 1232 / 1845 / 3675 fps (stock 634). 128->128 s2, 7 strips: 1424 (stock 318).
* CHIP: 64->64 s2 3664 vs 800 fps stock, output 100% bit equal; 128->128 s2 1421 vs 319; 256->256 s1 at 112x112 as 2 x 14: 89.6 (limit 90.0), conv76's stock cap 9.94.
* Real conv76 (skip + silu): 1xN strips -> "max reached fps 0" (N = 3, 4, 7: 256 outputs in one piece do not fit); 2x14 -> "could not fit in single context" after 266 s, although the
  pseudo layer without skip / silu compiles (203 s). Cause being tested (hefre/maxfps/l11.txt).
* Context 9: the matmul2 8-SC pin (part_fix, against D5) makes the compile hang > 30 min; without it 262 s and matmul2 stays whole anyway (checked in the auto script).

## 53. Assembling the 15 layout parts by hand: script fixes, and the I/O-cluster ("prepost") wall (2026-12-22 04:50, runs/wseed/layout/parts8/asm)
* Six script fixes turn the per-part solutions (f2) into one script that the compiler accepts (fix2..fix6.py): concat-tree lines for cut inputs, the
  transpose_concat of concat19, defused names in context lists, part 9's exit spatial reshapes, no host auto_reshape at cuts, concat4/5/6 3-input
  groups in the producer's part. Moving concat7_t1 alone into part 8 is refused ("in later context than its successor"); move its reshapes with it (fix7.py).
* Then always: "Failed to resolve prepost, internal error: PrePostAgent Agent infeasible" after ~44 s of allocation (no part named, trace logging adds nothing).
  prepost = the I/O cluster (PPU in/out buffers, softmax / NMS / resize units, PREPOST_CLUSTER__N_PPU_IOS ports); it is solved before the 8 clusters.
* TRAP (cost one bisection): a variant that drops a layer's compilation_param and then fails "No successful assignments: conv56_d0 ... Needed 3, requests 1"
  did NOT pass prepost; that check runs first. Bisect only with the blocking layers' lines kept.
* Not the cause (each tested alone, all still prepost): all place() lines; compilation_params of parts 0-3, 8, 9, 8-11, 12-14; the conv57->conv61 L4 portal;
  mixed_mem off; conv56 at 3..7 subclusters or as stock's 6 pieces x 8 SC; part 9 split in two (16 parts); part 9's DDR inputs cut 14 -> 6.
* The same solution of part 9 compiles with context_switch_param(mode=enabled) as 1 context; stock splits part 9 into 2 contexts (concat7+conv55+conv56 | rest,
  conv56 = defuse 6 x 8 SC) in 377 s. Span [0:15] of part 9 gives the only detailed form: "context 0 non shmifo l4 capacity exceeded (available 28, required 29)".
* FOUND by truncation (asm/trunc.py SRC K OUT [A]: keep parts A..K, renumber, unpin cut producers; ~1-10 min each): parts 0-5 and 0-7 pass the I/O
  check; 0-10 -> "Validator failed on node: conv56_d0 with Agent infeasible"; 0-12 and full -> the PrePostAgent error. Parts 8-10 alone reproduce it in 78 s.
  So "PrePostAgent infeasible" = a layer the validator should have named; here conv56 (1x1 1024->2048) as 3 pieces x 7 SC, the pin from part 9's
  SINGLE-context compile. Stock's MULTI-context answer (6 pieces x 8 SC, mc/a) passes on parts 8-10. Working theory: in multi-context a piece's weights
  per subcluster have a lower cap (3x7 = ~100k weights/SC fails, 6x8 = ~44k passes); to test on a probe conv.
* Rule for hcc: compile each part's sub-model in multi-context mode (or re-check its big-weight layers), not single-context; single-context pins can be illegal.
* Also wrong: fix6's move of concat4_t1/_t2 into the producer's part (validator "concat4_t2 Agent infeasible" in truncations); base = m5, not m6.
* Shmifo budget seen on a truncation: 16 input / 16 output channels per context switch, inputs = boundary in + max DDR readers + 2 config,
  outputs = boundary out + max DDR writers. A tensor read by N layers in the next part costs N readers unless a shortcut fans it out on chip (fix10.py).

## 54. Multi-context weight cap: one layer piece <= 1 MiB of weights (2026-12-22 05:50, hefre/mcw, synthetic probe)
* Probe mcw.py: 28x28 conv1 64->CI, conv2 1x1 CI->CO cut into D feature pieces of S subclusters, conv3 CO->256, forced into 2 contexts
  (context_switch_param(mode=enabled) + m_context_0/1 lists). 8-bit: 3x7 of 1024->2048 compiles. 16-bit (a16_w16):
  piece 256->1024 (262k w) OK, 1024->512 (524k = 1 MiB) OK, 1024->640 / 1024->683 / 1024->1024 / 2048->512 FAIL
  "Validator failed on node: conv2_d0 with Agent infeasible"; S (2..8 subclusters) does not matter. Same pieces in a SINGLE context compile.
* Rule: in multi-context, the weights of one layer piece must fit 1 MiB (2^19 16-bit or 2^20 8-bit values, to be confirmed for 8-bit).
  Fix = feature defuse (not SPATIAL strips, which keep all weights) until each piece <= 1 MiB.
* Why the layout assembly failed: part 9's single-context solution cut conv56 (1024->2048, 16-bit, 4 MiB) into 3 pieces (1.33 MiB each).
  When the validator misses the layer it surfaces later as "Failed to resolve prepost, internal error: PrePostAgent Agent infeasible".
  Only other layer over the cap: conv94 (3x3 256->256 16-bit, 1.12 MiB, whole) -> defuse 2 (asm/n9.alls).
* For hcc / our compiler: check every piece's weight bytes before assembly; the single-context sub-compiles do not enforce it.
* (05:00-06:40) Second cause = L4 portals copied from the single-context part compiles. Full model: 13 portals -> PrePostAgent; 7 (part 11's six
  removed) -> PrePostAgent; 1 (conv57->conv61 only) -> PASSES prepost (n12); 0 -> "Validator failed on node: conv57" (that skip needs its portal).
  Truncations agree: parts 11-13 fail with part 11's 6 portals, pass with 3 or 0. Budget not yet pinned (per network, not per part).
  Not the cause: DDR reader/writer counts per part (max 8 readers / 8 writers in the full model are fine).
* "Number of output dimensions exceeds maximal for layer sh_..." = a shortcut() to 8 consumers is too many; stock builds trees of 4 then 2.
* Stock full compile with its own 15-part partition (tree/t8a, started 2026-12-21 20:03): FAILED after 9 h 45 min, "Resolver didn't find possible
  solution" (it had added l4_portal_from_concat4_t1_to_concat4_t2 itself). Stock cannot compile the layout model; the hand assembly is the only route.
* n13 (only the conv57 portal, no fan-out shortcuts): prepost resolved, per-part mapping started; part 0 "Splitter failed" after 12 iterations
  (its pinned solution expected the removed concat1 / conv13 portals). Truncations 0-1 .. 0-7 WITH part 0's portals pass prepost, so the
  portal limit depends on the whole network, not on part 0 alone (open).
* (06:55) n16 = n13 with ALL of part 0's pins / places dropped (asm/unpin.py): parts 0-7 MAPPED (first time the full layout model gets past
  any part in multi-context), part 8 "Splitter failed" after 8 iterations. Unpinning only part 0's portal-adjacent layers (n17) is not enough.
  Recipe so far: m5 + conv56 6x8 (fix8) + conv94 defuse 2 + boundary writers unpinned + only the conv57 L4 portal + parts whose portals were
  removed fully unpinned. Next: n18 (part 8 unpinned), n19 (parts 8, 11, 14 unpinned).
* (07:20) n18/n19 (part 8 unpinned; n19 also 11, 14): parts 0-8 MAP, part 9 "Splitter failed" (4 iterations; its conv56 6x8 lines come from
  stock's 2-context answer and do not fit part 9's other pins). Next n20 (part 9 unpinned) / n21 (part 9 unpinned except conv56_d0-5 at 8 SC).
* (07:50) n20 (parts 0, 8, 9, 11, 14 unpinned): parts 0-9 MAP (part 9 took ~170 splitter iterations, 35 min total), part 10 "Splitter failed".
  Pins from single-context part compiles generally do not survive the multi-context assembly; next n23 = parts 0, 8-14 all unpinned.
* (08:40) n24 = 16 parts (part 9 split as stock: concat7+conv55+conv56 | rest), parts 0 and 8-15 unpinned, only the conv57 portal:
  parts 0-14 MAP (old part 11 = 84 iterations, part 9b = 160), the LAST part (old 14: concat19, dw31 x8 super-DW, conv108 strips, conv109)
  fails at its first split attempt. In its own compile it used l4_portal(dw31_dc -> conv108); n25 restores that one portal (2 portals in total).

**55. 16-bit PAIRS written by us, on the chip (2026-12-22 09:30, onefac: B16=1 progn2.py, w16n2.py, own2b16.py, ownrun2b16.py; files self/own2b16_*.hef).**
* Range: two 1x1 a16_w16 convs c -> o -> o (relu), one cluster; C, O multiples of 8 in 16..48, W%8==0 16..56, and O <= 40 or C == O. 41 probe files (batchpair*.txt b16).
* Same block list as the 8-bit pair (RULES 48) + the second image 0x1f008000 of the single 16-bit file (RULES 45; built with own16.words / cluster unchanged).
* Programs 0x810000 / 0x830000: template key = O > 32 (as the single 16-bit layer); 40 of 40 held-out programs byte-exact (8-bit pairs still 56 / 56 with the old key).
* Weights (type 19 block): two u32 lanes, lane 1 = layer 1, lane 0 = layer 2, each = the single-layer 16-bit block (order1 pieces + 2*O/pieces zero bias bytes each, then 4 x u16 zero point),
  right aligned; dst = 0xc000 - len/2; len = 2 * max(2CO+2O+8, 2O^2+2O+8). 34 of 34 files in range. EXCEPTION O=48 with C<48 (7 files): len fixed 8,808, layer 2's head spills into
  both lanes (memory-contiguous), layer 1 in lane 1 right-aligned: another mode, left out.
* Words by hand: 0x80d000 (layer 1) / 0x82d000 (layer 2, C:=O): +116 = C*O/4 (O<=32) else C*O/8; +20 = 0 else C*O/8; +120 = 2*O/8 else O/8; +8 = that - 1. Block 0 = 0x6b000 | (32*O/8-15) (O<=32)
  else (16*O/8-15), written twice. 0x30000030 = H<<16 | 2WO, 0x30000034 = H<<16 | WC. 0x410000 +8 / +12 = compiler on/off choice (taken from the template). Output stage 0xc00000: 344 B, from template.
* Truth: 4 known shapes hidden from the fit rebuilt from another file with their own weights: both images 0 different words apart from the template's scale words (0xc00000 / 0xc70000), registers 0 different.
* CHIP, 4 never compiled shapes (21,24,40,24) (33,48,48,32) (19,32,32,40) (27,40,16,40), random weights (35% amplitude), hailo1: 100.0000 / 99.9976 / 100.0000 / 100.0000 % of outputs within 4 of 32,767 of
  y2 = clip(s2 * clip(s1 * x K1) K2) with two scales searched on image 0 and tested on images 1-5 (max error 3-5); control (one layer's weights shifted) 6-21%. At full amplitude 78-99.96%: the sums overflow
  (template slopes calibrated for smaller sums), as in RULES 44 / 45.

**56. Other layer types by the same method: depthwise, concat, add, pools (2026-12-22 morning, onefac: ops.py, ops_batch.sh, opsfit.py, opswords.py, lincomb.py, dwmap.py, cctab.py; out/ops/).** 8-bit, one cluster. NOTHING here was written by us or run on a chip yet.
* A layer = one unit: base + 0x10000 program, + 0x0 / 0xcc / 0x120 / 0x8000 / 0xa000 / 0xb000 / 0xd000 / 0xe000 tables (0x9000 too for two-input layers: add, concat). Units seen: 0x80, 0x82, 0x86, 0x9a, 0x9c.
* +0xcc table = entry points (row numbers) into the unit's program; it follows the program template alone: 380 of 380 unit files, 77 templates, one table each.
* Depthwise weights (47 of 47 files, k=3 / 5, stride 1 / 2): channel group of 8 descending; in it taps y desc, x desc; channels 0,2,4,6,1,3,5,7; right aligned in lane 0 of the shared block, conv1 in lane 1.
* Programs, held-out byte-exact: concat 21 of 21; depthwise 34 of 46 (stride 2 and k=5 need more files). Group key: conv unit min(O/8, 4); dw (k, stride, min(W/8, 4), O <= 16). Pools: rows depend on W, sweep running.
* Shape words (lincomb.py = exact sum of <= 3 shape terms, fit on 2/3, tested on 1/3): concat 84 of 86 varying words right on all 5 held-out shapes; depthwise 81 of 97 on 8, 13 of the other 16 are the entry
  table above, 0x8000cc the same kind; left: 0x410000 +8 / +12, 0x400000 +12 = compiler on/off choices. Weakness: few held-out shapes and many candidate terms.

**57. Sliding window LCU -> input aligner, exact; what the patents say (2026-12-22 09:15, hwwin.py, winfit.py, apufit.py; hwwin.jsonl).**
* Each cluster is a ring: LCU n (0-15) can use input aligners 2n-3 .. 2n+4 (mod 32), 8 of 32. Read off 619 distinct one-LCU clusters, tested on 5,855 other distinct clusters with 2-16 LCUs: 0 of 53,687 active aligners
  outside. Every narrower or shifted window breaks 408-881 clusters. Source: enable_lcu + enable_sequencer bitmaps of our own HEFs (scan stopped at its 110 s limit, most files read, not all).
* LCU -> APU: also local on the ring of 20, NOT exact yet: best fit 9 wide, start about floor(5n/4) - 3, 0 broken of 2,188 fit clusters, 2 of 2,187 held out. OPEN.
* LCU -> subcluster: CORRECTED in RULES 60. (First version said "not windowed"; the compiler has a 32-wide table that small layers obey and large ones do not.) Subcluster -> L3 block window (patent: H-2 .. H+1): not tested; the bitmaps do not hold it.
* Consequence for an own placer: a layer that needs many aligners must sit on an LCU whose 8 aligners are free. Totals (RULES 10) are necessary, not sufficient. Not shown: that this is what breaks our layout contexts.
* Our "unit" of RULES 56 = one LCU: base 0x800000 + n * 0x20000, n = 0-15. +0x10000 = its microcode; the patent (US11237894B1) says loops / jumps are fields beside the hardware control bits and there are no conditional
  instructions, which fits our template + counter model. US11216717B2: 8 clusters x 64 subclusters x 64 PEs; subclusters of a layer are split in "timing groups" that take turns on the L3 write port.
* Forum (community.hailo.ai 5873, 12880): the same "Failed recording best-effort buffers ... portal ... not found in toposort recipe" on other people's models (one all-16-bit with a split depthwise); it is a
  warning printed with a timeout, no fix given. No public register map or compiler found.
* OWN MISTAKE: all asm/*.alls had allocator_param(timeout=3600), although no time limit was intended. n23 died of it at 1 h ("Watchdog expired after 1h 0m 6s", context 9, 344 iterations), it was not proved infeasible. n26 = n25 without limits.

**58. WHY context 15 of the layout model never mapped: ONE STREAM entering a context can feed at most 4 consumers (scope corrected in RULES 60) (2026-12-22 09:20, cpcore1.py, coreview.py, fanrule.py, asm/fix11.py).**
* Method that found it: capture the compiler's own CP-SAT models (HAILO_GFLAGS=cp_model_dump_file=P + HAILO_DUMP_SEQ=P; without DUMP_SEQ the file ends up empty), solve the rejected one with modern OR-tools
  (INFEASIBLE in 0.25 s), reduce it to a minimal core (47 of 3,301 constraints, 54 s), read the core. A context cut out with trunc.py fails or maps in 90 s instead of 33 min.
* The rule in the splitter model: for a node with E edges, at least E - 4 of them must stay inside that node's own cluster (E = 8 -> at least 4; E = 4 -> at least 1, i.e. 3 may leave, for a node placed in a cluster).
  A boundary tensor (context input / output) is in no cluster (its row sums to 0), so none of its edges can stay: more than 4 consumers = infeasible for every placement, pinned or not. Seen for E = 8; 5-7 not tested.
* Here: the skip conv14 -> dw31 crosses contexts and dw31 is defused into 8. Alone (single context) the part compiles, so the rule never showed.
* Fix: two shortcuts of 4 consumers each, inserted before the pieces are split further (fix11.py). Parts 13-14 cut out: 3 of 3 runs without it fail ("Splitter failed"), 2 of 2 with it map and give a HEF
  (pinned 80 s, unpinned 82 s). Restoring the dw31 -> conv108 portal (n25) did NOT help. Full model with the fix = n27, running. Not on the chip yet.
* Supersedes the note "fan-out shortcuts unnecessary" of RULES 53: they are unnecessary up to 4 consumers and required above; one shortcut with 8 consumers is not legal either, use a tree of <= 4.

**59. The I/O-cluster ("prepost") wall of RULES 53 is a count limit: 8 (2026-12-22 09:30, cpcore1.py, ppview.py, ppd.py; model n9cap / d.pbtxt.00092).**
* n9 (13 L4 portals) recaptured: the rejected model has 291 variables / 386 constraints and its minimal core is ONE all_diff: 18 distinct variables, no offsets, domain 0..7 -> 18 > 8, impossible for any placement.
  Two such constraints exist (the two ends of the same 18 items). Presumably 0..7 = the clusters / core-top buses and 0..27 = the 28 L4 memories; each 0..7 value reaches a 12-wide window of the 28 (tables in the
  small model of op=add), 0..15 = stream ports, which enter through L4 memories 0, 1, 7, 8, 14, 15, 21, 22 only. The names are my reading, the numbers are from the model.
* 18 items with 13 portals -> 5 are something else -> at most 3 portals should fit. Known runs agree: 1 (n12, n27) and 2 (n25) pass, 4, 7, 13 fail. PREDICTION under test: 3 passes (n28), 4 fails (n29).
* RESULT of the RULES 59 prediction (09:37): n29 (4 portals) = 9 items over 8 values, "PrePostAgent infeasible"; n28 (3 portals) gets past that step and stops later on the 8-consumer shortcut of that old script
  ("Number of output dimensions exceeds maximal"). 13 -> 18 items, 4 -> 9 items: items = portals + 5 for this model.

**60. The compiler's own wiring tables, and the exact scope of the 4-consumer rule (2026-12-22 09:45, wiring.py, wirecheck.py, wiring_hailo8.json; hefre/fan/).**
* The cluster placement models (CP-SAT) hold the wiring as lookup tables. Reach of unit a, all rings (centre = a x ratio): LCU(16) -> aligner(32): 8 wide from 2a-3; LCU -> APU(20): 10 wide, about 1.25a-4 .. +5;
  LCU -> 64: 32 wide from 4a-14; LCU -> 128: 64 wide from 8a-28; aligner -> 64: 16 wide from 2a-7; 64 -> APU: 5 wide; 64 -> 128: 16 wide from 2a-8; APU -> 128: 22-23 wide; 128 -> aligner: 6 wide; 128 -> LCU: 8 wide.
  64 / 128 are read as subclusters / L3 blocks (sizes match RULES 10); full tables in wiring_hailo8.json. Taken from ONE compile (context 0 of ot_tpc, 5 models).
* Against 6,179 distinct real clusters: LCU -> aligner 0 of 54,048 and LCU -> APU 0 of 48,436 outside (shifts break 445 / 879 and 8 / 31): both settled; the aligner table equals the rule found by statistics in RULES 57.
  The three tables with 64: exceptions exist (LCU 212, aligner 353, 64 -> APU 664 clusters). One-LCU clusters: 124 of 324 break the LCU -> 64 table; every layer with 16+ subclusters does. OPEN how large layers get around it.
* 4-consumer rule, synthetic (conv in context 0 feeds E convs in context 1), all compile. Streams between the contexts in the HEF: E = 3, 4 -> 1; E = 5 -> 2; E = 8 -> 3; E = 8 with two shortcuts -> 1.
  So the limit is per STREAM. Stock sends the tensor several times; in our layout script it crossed as one stream, hence infeasible. Not known which setting of ours stops the duplication.
  Shortcuts change no value: E = 5 and 8, all outputs bit-identical with / without, on both chips.
* The fixed layout parts 13-14 (of_p, of_u) run on the chip: 10.7 / 11.5 fps, outputs of the two builds 100% identical. NOT yet compared with the emulator or with an unfixed build.

**61. THE FULL LAYOUT MODEL COMPILES AND RUNS ON ONE CHIP (2026-12-22 09:58, asm/n27.alls = n24 + fix11 (conv14_sdc -> dw31) + no time limits; convert/runs/layout_g3_dw5all/layout_n27.hef, 68 MB, 16 contexts).**
* Allocation 29 min 42 s, 36 min in all. The stock compiler (t8a) ended without a HEF after 9 h 45 min. "EXIT 1" = a Python shape check after the HEF is written (dw31 226 vs 224), harmless.
* Speed, one chip: 1.12 FPS (batch 1), 0.97 (batch 8), 0.85 s per page with inference in batches. Simulated context times add up to 774 ms: context 12 (conv76) 159 ms, contexts 4, 5, 7 (conv31 / 39 / 47,
  1x1 512 -> 1024 on 56x56, 11.05 fps each) 91 ms each = 56% of the total in 4 of 16 contexts.
* Values on 48 real pages vs the emulator (saved as float16), 24 pages per chip: correlation .9990-.9997, mean error 15-45 of 65,536 steps, max 700-3,300; within 4 steps 7-23% (wrong page: 1-2%). So NOT bit exact, unlike the
  single sections checked before (97% / 90% exact, RULES 47). Where the difference starts is OPEN. Box AP gate on chip outputs (1,500 pages): running.
* (10:20) Speed fixes under test. conv31 / conv39 (1x1 512 -> 1024) in 4 feature pieces: their whole contexts go from 11 to 52 / 46 fps (compiler estimate, single context, 30-40 s compiles; 1x4 strips similar).
  conv76-80 at 2x7 strips: only one fits per context (622 of 1,024 L3 cuts), and the single-context solution used about 14 L4 portals, impossible in the full model (RULES 59), so it is retried without portals
  (fix13.py), context 12 cut in three. "Spatial concat doesn't support more than 4 inputs": strips need join trees of <= 4, which our scripts must write out (stock adds them only in its own flow).
* Program formulas (RULES 56): with floor(H/2) / ceil(H/2) counters every group of max, avg and depthwise has ONE template and no missing formula; held-out byte-exact max 63/84, avg 78/88, dw 117/144, add 51/51; the
  misses are groups with 1-2 training files.
* (10:25) ACCURACY GATE ON THE CHIP: PASS. All 1,500 eval pages through layout_n27.hef on the two chips (750 each), host decoder, box AP drop vs FP (limit .005): thesis +.0002, d4la -.0015, photo_thesis +.0039, photo_d4la
  +.0005 (emulator: +.0014 / -.0009 / +.0024 / +.0016). So the value differences above do not matter for boxes; photo_thesis is the closest to the limit. Log: convert/runs/layout_g3_dw5all/gate_chip_n27.log.
* (10:45) n30 = n27 + conv31 / conv39 / conv47 in 4 feature pieces (fix12.py): full compile 34 min, HEF 68.6 MB, one chip MEASURED 1.50 FPS batch 1, 1.59 batch 8 (n27: 1.12 / 0.97). Contexts 4, 5, 7: 91 -> 15 / 35 / 35 ms,
  simulated sum 774 -> 586 ms. Largest left: context 12 (conv76) 159 ms. Accuracy gate of n30 running (gate_chip_n30.log).
* cu_b7 (conv76 / 78 / 80 at 2x7 strips in three contexts, no portals) failed after 821 s: "Number of output dimensions exceeds maximal for layer conv74".
* (11:11) n30 ACCURACY GATE ON THE CHIP: PASS, box AP and AP75 equal to n27 to 4 decimals on all four sets (drops +.0002 / -.0015 / +.0039 / +.0005). Fastest accurate file now: convert/runs/layout_g3_dw5all/layout_n30.hef.

**62. Placement rules of one cluster, the splitter, routing and buffers (2026-12-22, subagent; folder probe/place/: net.py, units.py, legal.py, own.py, run.sh, batch.sh). [V] = rechecked by the main session, the rest as reported.**
* [V] CORRECTS RULES 60 (and 57): there is no way around the subcluster windows. The bitmaps in MULTI-context HEFs are mostly the same in every context (2,259 of 2,796 reused clusters), so they are not per context. In 1,893
  single-context HEFs (3,481 clusters): LCU -> SC and aligner -> SC 0 of 73,654 outside, SC -> APU 0 of 28,056 outside; windows shifted by 2 break 7 / 960 / 678. The 64-unit of the tables is the subcluster.
* A placed piece has at most 8 SC, 2 aligners, 2 APUs (about 1.2 M script lines); larger layers are defused.
* Cluster model: one variable per unit (LCU 16, aligner 32, APU 20, SC 64, L3 128, input ports 8, output ports 8), one wiring table per wire, all_diff per type, buffer blocks consecutive. Rebuilt from the compiler's own placed
  graph: 214 of 214 clusters exact (about 179 not used to find it).
* Splitter limits per cluster: 16 LCU, 64 SC, 128 L3 blocks (inputs + weights + leaving outputs), 8 output ports (1 per leaving layer + 1 per L4-portal stream), 8 input ports (1 per 2 consumers of one source; some exceptions, open),
  4-input node: at most 3 inputs from outside; source with 8 consumers: at most 4 outside; producer + its in-cluster copies must fit the APU reach (22-23 blocks). No objective.
* CORRECTS RULES 58: the row "E = 4, at least 1 stays" is fan-IN of a concat, not fan-out.
* RULES 59 explained: the two 0..7 sets are the input and output ports of the I/O cluster; every L4 portal takes one of each.
* Routing between clusters: 4 hubs in a ring, hub h = clusters 2h, 2h+1 (+ I/O ports 2h, 2h+1, PCIe ports with s % 4 = h); 8 streams per link and direction, 6 on link 3-0. Same verdict as the compiler on 1,185 of 1,185 models.
* Buffers are formulas, not solver variables: L3 block = 32,768 B; consecutive: rows = min(255, 32768 * blocks // row bytes); or 1 row per block; each consumer has its own copy; 0 wrong of 1,364 block counts. Weight blocks per SC =
  ceil((bytes - free L2) / 32768), 57 of 57. OPEN: when row-per-block is chosen, block counts of skips.
* Tools: allocator_param(agent=melg) forces CP-SAT for every cluster; force_mapping(layer, L|SC|IA|APU|mem, i, unit) pins single units. legal.py says legal / illegal + reason; own.py places a one-cluster net itself:
  6 of 6 compiled exactly as dictated, 6 of 6 with one illegal unit rejected. Not covered: own placement over several clusters / contexts, fan 5-7.

**63. THE CHIP IS BIT EXACT, OUR "EXACT" EMULATOR WAS NOT: four arithmetic defects, corrected (2026-12-22, subagent; rechecked by the main session; convert/runs/layout_chipdiff/emu2.py, FIX=bxsa).**
* Corrected emulator vs the full layout HEF on the chip, integers, all 4 outputs: layout_n27 pages 0-47 (subagent) and layout_n30 pages 700-715 (main session, unseen pages and other HEF): 100.00000% equal, max 0.
  Same 700-702 with the old arithmetic (FIX=none): 0.8-2.6% equal, mean 14-47 steps, max 3,128. Control (next page) 0.09-0.19%. Explains the open point of RULES 61.
* b: the emulator recomputed the stored 16-bit bias from floats, off by 1 unit from the HAR's bias_q (which the chip uses) in 15 channels of 11 layers. x: bias product as float32 instead of the exact integer (also reduce_mean in
  layer norms). s: the first APU shift is ARITHMETIC on the signed value for 32-bit accumulators AND for every layer with 16-bit output (a8_w8_a16; corrected in RULES 70); pure 8-bit layers do shift the magnitude; the emulator always shifted the magnitude. a: fused conv + add summed in float32 instead of integers.
* Each is +-1 step; the 16 -> 8 bit precision_change before every 8-bit depthwise turns a step into a rounding flip, and it grows along the chain to 15-45 steps.
* "243/243 layers exact" compared only with the vendor's emulator, which shares these defects. Other 16-bit models checked or trained (QAT) with it are probably affected; NOT tested. Box effect unknown: chip gate is the true number.
* Nothing to change in the .alls: cutting, strips, contexts, copies and tables change no value.

**64. Layer types, 8 bit: programs and settings words done for depthwise (3x3 s1 / s2, 5x5), max, avg, add, concat (2026-12-22, subagent; F = hefre/onefac: rules_layers.json, gen_rules.py, fk4.py, opswords2.py, lincomb2.py, forms/).**
* 391 new probes. Own test by the main session on 56 shapes compiled afterwards (batchMAIN.txt, 8 per type): programs byte-exact dw 47/48 (the miss: a group without any training file), max 16/16, avg 16/16, add 24/24, cat 24/24.
  Settings words right on all 8 shapes: dw3x3 96/96, dw3x3 s2 131/131, dw5x5 97/97, max 114/114, avg 136/136, add 366/366, cat 930/933 (wrong: regs 0x202084b0, 0x2071800c, 0x9800cc+0).
* Weakness: "flag" words (e.g. add 157, cat 874) are predicted FROM another word that is itself the compiler's choice; "lookup" words (add 140) are tables of seen shapes. Real shape formulas: dw 82 / 71 / 79, max 73, avg 67, add 69, cat 57.
* Unexplained words: dw 1 / 10 / 3, max 3, avg 9, add 25, cat 1. Main family: buffer fill 4096 - r (see the buffer formula in RULES 62). 16-bit depthwise, resize nearest / bilinear only started (20/75, 17/20, 6/30 programs).

**65. OWN HEFs FOR SEVEN 8-BIT LAYER TYPES, BIT EXACT ON THE CHIP (2026-12-22 12:30, subagent + main session check; F = hefre/onefac: lay.py, lay_ref.py, lay_chip.sh, lay_cmp.py, files lay_out/).**
* Nets x -> conv 1x1 -> layer (depthwise 3x3 s1 / s2, 5x5, max 2x2, avg 2x2, residual add, concat), random weights, shapes the vendor compiler never saw. Reference = plain integer arithmetic (lay_ref.py), nothing fitted.
  Subagent: 77 of 77 files 100% exact on 6 images each. Main session: 14 further random shapes (2 per type), 14 of 14 built and 100% exact first time, max error 0; control (weights shifted one channel) 1-55% within 1.
* Our file vs the vendor's file compiled afterwards (50 shapes): 43 without any different word outside the scale words; 7 where the compiler picked another mode, all 7 of ours still exact.
* First tries: 5 files failed (1 timeout, 4 at 24-56% exact), each a fault of the engine, fixed; the chip stayed healthy.
* Rules: 0x400000 / 0x410000 words = 2^(accumulator shift); block 0 word = 0x2f000 + 2*O + 4*shift - 20 (O = 8 for depthwise; probably settles the open point of RULES 42); shared weight block = one u32 per subcluster in turn, start
  0xc000 - length / lanes, depthwise lane = max(C, k*k)*O rounded up to 16, + 16*O; add: third lane = add bias, scales at 0x1104 / 0x1107 / 0x110a0000 (8 bytes input 1, 8 bytes input 2 per channel).
* Limits: h 10-40, W 16-64, C 16-48, O 16-56 (multiples of 8), one cluster, two layers. Still copied from a template file: scales (slope block), buffer depth mode, input register mode 0x20620018, unit placement. Biases were zero.

**66. The conv76 context: 159 -> 57 ms (compiler simulation) in two contexts, no portals (2026-12-22 12:55, subagent; asm/pl_m3, pl_n33.alls; tools place/mplace.py, cfit.py, asm/pl_mk.py, pl_pin.py, pl_full.py).**
* Contexts {concat9, resize2, conv73-77} + {conv78-81}, simulated 44.1 / 29.4 fps. What made it work: (1) mixed_mem=enabled on the pieces (off by default in multi-context; without it a 2x7 piece takes 45 L3 blocks instead of 32 and
  the search did not end in 124 iterations); (2) the 1x1 conv74 / 75 cut in 2 (whole: 25.9 fps); (3) at most 4 outputs per layer counting EVERY consumer (cu_b7: conv74 had 4 copies + conv77); (4) buffers() of 4 rows for the main and
  5 for the skip input of strips (4 and 3 deadlock).
* Speed limit of a 3x3 256->256 16-bit conv at 112x112 with 2 inputs, by cut (feature x width), fps: 4x2 16.7, 2x4 25.4, 2x5 29.6, 4x4 33.3, 2x6 35.5, 8x4 39.6, 2x7 / 2x8 44.4, 3x7 50.4, 4x7 58.3, 2x14 88.7.
* Why the free search (cu_b4, stopped at > 500 iterations) fails: 87 of 176 cluster mappings infeasible because of window reach (L3 or aligner wiring), not unit counts; routing only 2 of 26.
* Full model n33 = n30 + this, 17 contexts, compiling. Simulated sum 586 -> about 483 ms. Not on the chip / no accuracy gate yet.

**67. Buffer words explained; resize and 16-bit depthwise (2026-12-22 13:35, subagent, rechecked on 32 shapes of the main session; F = hefre/onefac: rules_layers2.json, gen_rules2.py, lincomb3.py, fk5.py, ops2.py, ops3.py, forms3/).**
* The 4096 - r words: (rows - 1) * row_bytes / 8 for a consecutive buffer, rows = min(255, 32768 * blocks // row_bytes), row_bytes = 8 * ceil(width / 8) * channels; exactly 4096 when the buffer is one row per block.
  93 of 93 consecutive output buffers of the pool probes.
* Real compiler choices that are left (8 bit): the FORMAT (consecutive / one row per block) and block count of each buffer: max 3 combinations, avg 5, depthwise s2 3, add 6, concat 2 (+ an extra unit 0x990000 for C = 16, O = 24),
  depthwise s1 none. Given these, most mode words follow (avg 50 of 56, max 30 of 35, dw s2 48 of 58, add 282 of 288, concat 824 of 836). WHEN the compiler picks which format is still open.
* Concat misses of RULES 64: one anomaly (W = 16, O = 16, C >= 32: 16*wc instead of 8*wc), now a term. Reported fresh: 933 of 933 words on 9 shapes.
* Resize x2, 8 bit (main-session shapes): nearest programs 16/16, words 80/80 on 8 shapes; bilinear programs 24/24, words not fitted (19,206 varying, mostly big tables).
* 16-bit depthwise (main-session shapes): programs 78/80. Words 3x3 s2: NOT solved, only 64 of 102 formulas and 441 of 461 flags held on 8 new shapes (tables 0x828000 / 0x82a000). 3x3 s1 and 5x5 s1 words not fitted.

**68. Every slow layout context has a faster split: simulated 586 (n30) -> 283 ms per page, 14 contexts (2026-12-22 12:50, subagent; asm/s2_speed.alls = full compile n35, running; tools asm/mk.py, trunc3.py, pin.py, addbuf.py).**
* Simulated ms old -> new: ctx0 46.7 -> 39.9; 1+2 merged 49.7 -> 13.4; 3+4 merged 45.1 -> 17.3; 5+6 merged 53.9 -> 18.1; 7 34.8 -> 17.5; 11 40.5 -> 20.3; 12 (conv76) 159 -> 56.7; 13 43.1 -> 21.6; 14 31.5 -> 15.9; 15 41.1 -> 21.7.
  Proven by multi-context cut-outs (0-4, 4-8, 9-13). NOT proven: the whole model together, chip speed, accuracy.
* Rules seen: feature pieces alone keep a 3x3 slow, width strips give the speed; merge contexts so that a wide concat stands at the START of a context (inside one it needs DDR portals); wide 1x1 inputs behind such a concat need
  buffers(.., 2, FULL_ROW). Pinned solutions cut the search of the attention context from about 150 iterations to 4.
* Failed: merging old 7+8, 1+2+3, 4+5; ctx0 at 29 fps (327 instead of 149 L3 weight cuts in multi-context); conv78 at 2x10 without mixed_mem.

**69. Own scales, chains and two clusters (2026-12-22 13:30, subagent, rechecked; F = hefre/onefac: layq.py, lay_os.py, own16q.py, layc.py, two.py).**
* Bit exact on the chip against integer arithmetic: own quantizer 8 bit 36 of 36 files, 16-bit conv 8 of 8; chains conv -> dw -> conv (+ skip add -> max pool) in one cluster 12 of 12; two 1x1 convs in two clusters 18 of 18.
  Main session: 8 random shapes on 8 cluster pairs never used before, 8 of 8 exact.
* Slope block 0xc00000 / 0xc70000: 43 words per unit: mode, 0, 8 x points, 9 slopes (e << 12 | m), 9 offsets (8 * zero point), 0xa, zeros. 8-bit bias: int16, 8 copies per channel, before the weights, 64-byte aligned. 16-bit bias:
  sign-magnitude after each weight piece, 0x4f0000+4 = bias factor. Accumulator shift at 8 bit must be <= 4 (13 of 13 files with 5-8 were wrong): larger sums need smaller weights.
* Routing: hub h (clusters 2h, 2h+1) = 0x29040000 + 0x4000*h, one register per DESTINATION port, value = SOURCE port, 0x3f = off; one-way ring h -> h-1. Destinations 0x00 / 0x20 even / odd cluster, 0x60 + 4*lane link, 0x80 host; sources
  0 / 8 clusters, 0x10 + lane link, 0x21 host. Triggers 0x2024 unchanged.
* First tries: 13 of 35 quantizer files and 2 of 8 cluster files were wrong, causes found. Still from a template: crossbar block 0xe00000 + unit placement, buffer / input modes, graph-specific constants, action list. Untested: chains
  across clusters, 3x3 / 16 bit across clusters, both clusters above 3.

**70. The corrected arithmetic is in the shared emulator and QAT code; 7 models match the chip bit for bit (2026-12-22 13:50, subagent; hailo8-exact-qat/hailoqat: silicon.py, har_bias.py, intops, atomic, graph26, qatfast, qatnet, hq.cu; default on, HQ_SILICON=0 = old).**
* Pages exact, old -> new: orient3, flat3d, yolo26m top-8 w16, yolo26m box w16, yolo26n all-16 0/32 -> 32/32 each, GridNet 0/16 -> 16/16, yolo26m int8 32/32 both, layout 72 pages. Regression test without a chip: tests/test_silicon.py
  (rerun by the main session: all passed). Box gate of the layout model with the emulator = the chip's four numbers exactly.
* RULES 47's 97 / 90% were emulator error: both sections are 100% exact.
* M2.6 (gap at 16 bit) stays: mAP50-95 old -> new arithmetic nano all-16 .6441 -> .6434, box .8313 -> .8319, top-8 .8297 -> .8285. M2.5: the bias part is exact now, the kernel re-quantization is untouched.
* Captures need har_bias.npz (har_bias.py HAR CAPTURE), else a warning. hailo_re/hailoqat is an OLD copy without the fix (used by evalgpu.sh, exp*.sh, har_pipeline.sh). Originals: convert/runs/layout_chipdiff/orig, diff port.patch.
* (RULES 66 / 68 results, 13:22, one chip, MEASURED) n33 (conv76 fix, 17 contexts): 1.75 FPS batch 1, 2.00 batch 8. n35 (= s2_speed.alls with one line moved up, 14 contexts, compile 31 min, HEF 101 MB): 2.74 / 3.33 FPS; simulated sum
  283.4 ms, measured 365 ms at batch 1 and 300 ms at batch 8. n27 was 1.12 / 0.97, n30 1.50 / 1.59. Accuracy gate of n35: running.
* A context-spanning link used before its definition broke the first n35 at parse time (39 s): cut-outs cannot see this; check "used before defined" over the whole script.
* (RULES 68 result) ACCURACY GATE OF n35 ON THE CHIP: PASS, 1,500 pages, scores equal to n27 / n30 to 4 decimals (+.0002 / -.0015 / +.0039 / +.0005). Best file: convert/runs/layout_g3_dw5all/layout_n35.hef, 2.69-2.74 FPS at batch 1,
  3.20-3.33 at batch 8 on both chips. All splits, strips, merges, portals and mixed_mem changed no box score.

**71. Buffer format rules, 8-bit matmul / softmax structure, 16-bit depthwise words (2026-12-22 17:40, subagent; F = hefre/onefac: bufrule.py, ops3.py, ops3b.py, dwpieces.py, dwfit.py, ops4.py, mm4prog.py, mm4fit.py, rules_layers3.json).**
* The speed target does NOT change buffer formats or block counts (fps 50 / 200 / 1000 equal on 39 of 39 shapes).
* One row per block instead of consecutive (8 bit; learned from probes, no reason known): avg-pool output iff C = 16, or C = 24 and W/8 odd; conv buffer before a 3x3 s2 depthwise iff C = 48 and W = 48 or 64. Main-session test on 22 new
  shapes: 22 of 22. Max pool: always consecutive except C = 16, W = 24 (seen twice only). Residual add: no rule found (69% against 55% baseline).
* 16-bit depthwise, fitted piece by piece on its own shape: all 3,567 testable words right on 36 fresh shapes (reported; 3,313 of them follow another word). 131 varying words are still not assigned. RULES 67's failed fit is replaced.
* Matmul / softmax 8 bit (8-49 tokens x 32-128): built from conv, reshape and transpose pieces, matmul, and softmax = reduce_max, sub, reduce_sum, mult. Fresh programs 145 of 173, words 229 of 231 formulas, 233 of 279 lookups: NOT complete.
* Concat conv buffers: 2 blocks iff C = 16 and O <= 32, else 1: main-session test on 16 new shapes, 16 of 16 (3 of them with 2 blocks).

**72. The 16-bit accuracy gap is mostly the SiLU table (2026-12-22 17:50, subagent + chip runs of the main session; hailo_re/turbo/accuracy/: apu_refit.py, softmax_fix.py, ev2.py, sgn/, prb/).**
* yolo26n all-16 (no QAT), 2,770 bench pages, mAP50-95, paired bootstrap: chip arithmetic .7055, every step ideal .7287 = FP, gap .0232. Made ideal one at a time: SiLU table +.0143 [.0114, .0163] (62%), 8-bit head convs + inputs +.0037
  (16%), 8-bit residual adds +.0033 (14%); 8-bit attention, clipping, 16-bit rounding, weights, normalisation: noise. The first three together .7307.
* Reason: the APU table has no falling segments; the stock table draws the part x < -1.28 of SiLU as 4 flat steps (max error about .05).
* CHIP TEST: no hidden sign bit. Bits 10, 11, 16, 17, 31 of the slope word change nothing on 256 inputs at 8 and 16 bit; the control (slope halved) changed exactly the 12 inputs of that segment. Falling segments are not available this way.
* Refitted 9-segment tables (constants only, same graph): simulated +.0057 mAP [.0019, .0081]; with ideal heads and adds .7231 (76% of the gap). On the chip, synthetic residual nets, dB against float: 16-bit conv 32.3 -> 33.0, all 16-bit
  34.3 -> 35.0 (16 of 16 images better; control 2.7). No mAP on the chip yet.
* Softmax wrap (M3.6): possible only if N * round_half_even(255 * rho) > 65,535, rho = |kernel| / 2^shift; at rho = 1 from N = 258 tokens. Layout (784 tokens) 0 of 150,528 rows on 24 pages, nano 0 of 76,800. The larger loss is the 8-bit
  probability: layout attention 15.2 dB, 19.4 with the new table + gain, 18.8 with the wrap-safe one (simulated). The chip probes att_20 / att_28 are USELESS (their signal is no better than a wrong image: broken test nets).

**73. General tool: speed model and first benchmark of the stock compiler (2026-12-22 22:15; hailo_re/turbo/speedmodel, turbo/bench, turbo/autoasm).**
* speedmodel/speed.py predicts the speed limit of a layer for a given split: held-out median error 0.8%, 90% within 11.9%, worst 1.69x (322 layers; weak: 8-bit conv p90 15.9%, 8-bit depthwise p90 33.6%, 10 layers). Chip: 31 one-layer
  nets at a median .96 of the prediction (reported). Outputs above about 1.3 GB/s are limited by the host link.
* Stock DFC 3.33 on 97 benchmark cases (random weights): 83 HEFs. 13 of the 14 failures are refusals before compiling: every transformer-like case at some precision ("matmul does not support shift delta", 16 bit "Unsupported layers",
  5D reshape) and global average pooling on large maps; 1 compile failure (largek_l_mix). 26-70 min for many medium / large nets; res_t_8 (29k weights) 41 min.
* CORRECTED 22:50: chip FPS agrees with the simulation up to about 3,000 FPS when measured with hailortcli (hw only / simulated: res_s_8 1.00, unet_s_8 1.00, res_s_16 1.07, bott_s_8 .84, det_s_8 .83, dws_s_8 .91, fpn_s_8 .83, plain_s_8 .78,
  dws_t_8 .75). The earlier .17-.92 came from our Python script chipfps.py (blocking InferVStreams calls), which is slow itself: do not use its FPS. Use hailortcli `-m hw_only` for the chip and `--batch-size 8` for chip + host.
* First pass of autoasm: better on res_16 (37.2 vs 53.9 ms) and plain_8, equal on two, WORSE on three single-context nets, crashes on three. Not usable yet.
* (2026-12-22 22:57) Stopped as superseded: buildup p=dw.cat / p=dw.cat.30.31.32,fps=10 / p=dw.cat,dk=v,fps=20 (28 h), ctx2 s7200f20 (32 h), ctx4 whole_f20 (21 h), spans c11_0_11_f9 and c11_4_11_f9 (20 h): the free compiler found no layout for any of them in that time; the hand / rule based layout (n35) did.

**74. The checker hailo_verify: coverage, and compiler faults with a guard (2026-12-22 23:35, subagent + main-session checks; hailo_re/turbo/verify).** [V] = rechecked by the main session.
* [V, recounted from the raw files] 2,712 existing nets of the stock compiler: 2,354 exact on the chip, 154 not exact, 204 without a result (a quantizer refusal, not a wrong HEF); 20,944 layers, 667 million values. Of the nets with a result
  5.9 % gave a wrong HEF (many were built to provoke faults: not a rate for user models). Random nets: 45 exact, 6 wrong, 34 no result (25 no HEF, 9 quantizer errors) of 85.
* Corrected claim: engine = vendor simulator in all nets EXCEPT 2 (reduce_sum of a 784-token softmax, 229 of 784 values); there the final output of the chip equals our engine.
* NEW fault [V, chip, other size (24 channels, 20 x 20)]: ew_mult with a tanh / silu / sigmoid table read only by conv / dw / activation: wrong (tanh: 58 % of the outputs right, max 28); relu right; read by a max pool right. No fix known.
* NEW fault [V, same]: conv with a fused skip add + table activation whose skip is a concat output: wrong (tanh: 48 % right, max 42); relu right. FIX [V]: 1x1 conv between concat and add: exact. Cause unknown.
* Reported, not rechecked: dilated conv wrong if width > 8 and 1 <= width mod 8 <= dilation-1 (20 of 20; fix: pad the width to a multiple of 8); avgpool a8_w8_a16 with window 2 or 4 wrong 4 of 4 (use a16_w16); deconv kernel = stride 30 of 37
  wrong; GroupNorm(1) 66 of 66 wrong; stand-alone 16-bit 1/x, x^-0.5 6 of 6 wrong; 16-bit deconv stride 2 2 of 3 wrong.
* guard.py flags these before compiling: 124 of 154 wrong nets, 10 of 2,091 exact ones by mistake (reported). 30 wrong nets have no rule, so the chip or exact check stays necessary.
* Trap: on this box `import torch` in hailo_env needs LD_PRELOAD of its own libnccl.so.2 (an old one in /usr/local/lib wins) and PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python.

**75. General tool against stock on the chip: first six pairs, all bit exact (2026-12-23 03:30, main session; turbo/bench/results/pairs.jsonl, turbo/autoasm).** 8 bit unless said; hailortcli FPS ours / stock; random weights.
* Exact check (hailo_verify, 3 random inputs each): 6 of 6 of our HEFs equal the engine in every output value.
* Repeated (2 + 2 runs): dws_8 b1 2025 / 1541 (1.31), b8 1999 / 1534 (1.30); largek_8 b1 1977 / 1331 (1.49), b8 1967 / 1330 (1.48); dws_l_16 b1 50.1 / 48.5 (1.03), b8 50.1 / 81.5 (.62 = LOSS).
* Measured once only (chip busy at the repeat): plain_8 b8 1249 / 1028, wide_8 hw 80.1 / 83.7 and b8 281 / 202, fpn_l_8 b8 181.5 / 128.6 (ours 181.6 again in the repeat).
* REGRESSION: the first largek_8 file (2198 FPS b8) was replaced by a slower one from --quick (1967). The tool must keep the best earlier file.
* Lesson: one context gains nothing from batch, several contexts do: never choose by the batch-1 time alone. Agent's model: several contexts = sum of simulated times + 2.85 ms x contexts / batch.
* Of the first 9 cases of the big benchmark 2 got an own file, 7 kept the stock file (bench/results/ours).
* Well-known architectures through the stock chain, as exported, random weights (bench/arch, 46 results, running): ResNet, MobileNet, RegNet, ShuffleNet, HGNet, U-Net, FCN, Inception compile; YOLOv5 / 8 / 11, SSDLite, RetinaNet, FCOS mostly
  refused at the box decoding reshape (users cut there by hand), Swin / MobileViT / ViT-tiny in attention. FileNotFoundError rows are faults of our harness, not of the compiler: must be repeated.

**76. Front end checked on unseen transformers; the own compiler runs end to end, coverage still low (2026-12-23 04:35, main session; turbo/frontend, turbo/owncc, turbo/owncc_accept).**
* Support table recounted: 409 op nets, 8 bit ok 278 -> 382, 16 bit 270 -> 365, silently wrong 62 -> 11 (about 60 of the 16-bit rows from older passes, rerun going). DEFECT: 5 cases became silently wrong that were refused or inaccurate before
  (hardmax_c 8 / 16, lrn 16, pow_-1 16, pow_-0.5 16): given back.
* Two torch ViTs never seen by the agent: d48 h3 L2 patch 8: chip = engine at 8 bit (34.4 dB, wrong-image control 19.0) and all-16 (41.0 / 19.1); d80 h5 patch 16: all-16 exact (44.7 / 19.1), 8 bit REFUSED at compile (space_to_depth1 of the patch stem).
* Multiplication + table activation (RULES 74, "no fix") HAS a fix: a depthwise 1x1 identity conv between them. Main-session check, seed 11, 40 channels, 28x28: mult + tanh .60 -> exact, mult + silu exact with the pass (not run without), concat skip + tanh
  .57 -> exact; cost 0.6 dB and 0.2 dB (tanh cases).
* OWN COMPILER (owncc.py compile HAR OUT): file written with no container and no template file. Reported: 141 of 152 relocated nets equal on the chip. Main-session acceptance test, 30 random nets of 2-6 layers from another generator: 2 exact on the
  chip (1.3-1.5 s compile), 28 refused, 0 wrong. 26 refusals = "program class" (controller program looked up in a library of seen templates: conv 3x3 s1 15, 1x1 6, 3x3 s2 4, dw 1), 2 = add of two inputs. So: correct when it answers, but not general:
  programs must be GENERATED, not looked up.

**77. Front end: no silent wrong results left in the table, detection heads split, patch-16 stem (2026-12-23 06:20, subagent; [V] = main session; turbo/frontend).**
* [V, recounted] 409 op nets: 8 bit ok 278 -> 382, 16 bit 270 -> 372; WRONG without a message 62 -> 0. Not ok after: 24 inaccurate, 37 refused, 3 chip runs failed (gather_h at 8 bit gives a file that never answers: keep it off a shared chip). One case
  worse than stock: matmul_qk_signed 16 bit 20.0 -> 18.0 dB.
* [V] Patch-16 ViT that failed at 8 bit (RULES 76): now exact, 33.7 dB (wrong-image control 18.9); a second new ViT (d64 h4 L2, 160x128, patch 16) exact, 30.7 (21.7). Cause: the parser folds the token flattening into space_to_depth; fix: zero-pad the
  kernel to 17x17. Reported: ViT-224/16 with random weights only 5 dB at 8 bit (class token about 14x smaller than the patches), 37 dB at 16 bit in the emulator; a trained ViT has not been tested.
* [V] split.py: chip part + host part = original, difference 0.0 on YOLO11n, RetinaNet and an own unseen head (12-bin box distance, sqrt of two sigmoids), control with one map in the wrong axis order differs. In the own head it cut 3 maps early (at the
  backbone relu instead of the 1-channel conv: that conv has fewer than 256 weights and counts as a fixed filter): correct, but more data to the host than needed.
* Reported: YOLOv8n end to end 32.0 dB on the chip (emulator 31.8); SSDLite 3.4 dB (emulator 3.3: lost in 8-bit quantization, random weights).
* Tool against stock, chip, 10 bench nets done: 3 wins (largek_l_8 1.45, fpn_l_8 1.41, res_m_8 1.21), 7 return the stock file, 0 slower.
* Own compiler (reported): program GENERATOR for 3x3 stride 2: 1766 of 1766 stock programs rebuilt as identical loop trees, hold-out over whole classes 1687 identical, 0 wrong, 79 refused; 4 nets exact on the chip. Equal timing streams do NOT prove a program:
  programs with folded / unrolled loops had equal streams and were wrong on the chip.

**78. Own compiler passes an independent test on small 8-bit nets; one-command tool runs end to end; first C++ part (2026-12-23 07:05, main session; [V] = checked by the main session; turbo/owncc, turbo/tool, turbo/cpp).**
* [V] Acceptance on 40 random nets with seeds never used before (2001-2040, 2-6 layers, 8 bit, chip against hailo_verify): 38 exact, 0 wrong, 1 refused (max pool program class), 1 crash without a clean refusal (add with a bias). Before (RULES 76): 2 of 30.
  Compile time 0.5-4 s. Reason for the jump: controller programs are generated (phrase books on loop trees + encoder) instead of looked up. The phrases and tables were learned from Hailo's files; the output file contains no copied container.
* Reported, not checked: benchmark nets: 3 of 91 compile (dws_t_8, plain_s_8, dws_s_8), exact on the chip but 7-10x SLOWER than stock (1536 / 11226, 1086 / 11424, 1025 / 7746 FPS). Main refusals: 16 bit about 40, fused add 9, outputs 8, conv over 8 subclusters 7, concat of 3+ 6.
* Reported: class hold-out 3x3 s2 1766 of 1766 loop trees identical, 3x3 s1 order col 883 of 934 (51 refused, 0 wrong); inside stock files 78 of 80 and 47 of 51 nets exact. Fused 3x3 generator failed its hold-out (31 of 201 wrong) and was removed.
* [V] turbo/tool/hailotool.py, first end-to-end test: own detector and res_t compile, chip = exact engine in every integer; wrong calibration file refused with a clear message. Both files came from the stock allocator, not from owncc (not connected yet).
* [V] turbo/cpp/engine = exact engine in C++17: equal to 14 of 14 recorded chip outputs and to the Python engine on 2,288 of 2,289 corpus nets (441 million values, 0 different, 0 refused; engine/corpus_20261223.jsonl). The last one (C_LayerNorm_W) cannot be run by the Python engine either. Sum of times 343 s Python, 151 s C++ on a busy machine. Two nets were refused at first: softmax over 784 tokens, the vendor
  quantizer stores activation breakpoints OUT OF ORDER; rule on the chip: the last breakpoint at or below the value wins.
* TRAP: two acceptance runs shared one temp folder and mixed their results; each run has its own folder now. Never edit a script another job is using without testing it with that job's Python version.

**79. New vendor fault: depthwise layers split into compute lanes; and "ask the chip which equation it computes" (2026-12-23, main session, all on both chips against hailo_verify unless noted; turbo/blackbox).**
* FAULT: when the stock compiler turns a depthwise layer into SUPER_DW and then splits its 1x1 part with `defuse(.., 2, defuse_type=COMPUTE_LANES, axis=FEATURES)`, the output is garbage: forced on 8 small nets (kernel 3/5/7, stride 1/2, 16-128 channels, 8 and 16 bit) 8 of 8 wrong; the same nets with
  SUPER_DW only: 7 of 8 exact, and in the 8th the compiler had added the lanes by itself. The output correlates with nothing in the input (|r| <= 0.065) and can differ between the chips (6 % to 96 % of values): undefined data is read, so there is no equation. Max pools with a forced lanes split: 5 of 5 exact.
* The compiler chooses it by itself in larger nets: 4 of the stock bench files are wrong this way (hard_dw5_16, dws_s_16, invres_s_16, largek_s_mix: 0.0-0.02 % of values right). So their old stock FPS are speeds of WRONG files.
* FIX: `allocator_param(enable_lanes=False)`: all 4 bit exact on both chips. FPS wrong file -> right file: 2448 -> 2392, 301 -> 298, 523 -> 524, 552 -> 503 (one short run each). In autoasm/worker.py (all tool compiles of nets with such layers) and frontend/guard.py (lanes_dw, reads the auto script of a compiled HAR). autoasm/rules.py had it off already.
* METHOD (blackbox/bb.py): one linear layer, random input, least squares of the chip output on all input values in a window: R2 = 1 gives the exact equation, compare it with the right one. Fit per row and per column when the fault depends on the position.
* DECONV kernel = stride, 8 bit, solved: weights right, constant wrong: offset(phase p) = -x0 * (S[p] - S[K*K-1-p]), x0 = lowest value of the input range (its zero point), S[p] = sum of the kernel over the inputs for phase p: the kernel phases are flipped, their zero-point correction is not. Fits K=2 and K=4 within 1-3 % of the offset
  (not testable at K=2, input -2..1: the output clips). Predictions held: input range starting at 0 (after relu) exact, 3 of 3, and 6 of 6 new shapes (16-128 channels); K=3 exact at every range tried. Rule in the guard NOT narrowed (its fix SUPER_DECONV is right); narrowing is only a possible speed gain.
* DILATED width fault, form found: 3x3 dilation 2, width 17, 4 channels: columns 0-7 right, from column 8 on the output is still an exact linear function of the input (R2 1.00 held out, 2048 images, each row fitted alone) but uses columns at -8, -4, -2, +6, +8 instead of -2, 0, +2, and the pattern repeats every 4 rows: a wrong fixed
  order of the row buffers. With 1 channel widths 9, 17, 25 are exact. Fix stays: pad the width.
* AVGPOOL 8 -> 16 bit: 4x4 stride 4 wrong (90 %, chips differ), 4x4 stride 1 and 2x2 stride 1 exact, 2x2 stride 2 exact at 8 channels, 6 % off at 32. Fix stays a16_w16.
* SCAN: 11,328 HEF files on disk, the rewrite is in those 4 bench files only (string test "defuse_1x1_lanes_concat").
* TRAP: never scan all HEF files with a parallel tool: one reader per core put the disk at 70 % pressure. One file at a time, ionice idle.

**80. Softmax breaks on rows only 2-3 times flatter than the calibration (corrects RULES 72); accuracy step in the tool; integer write-back proven (2026-12-23, main session, on the chip).**
* CORRECTION of RULES 72 "never below 258 tokens": that assumed factor rho = |kernel| / 2^shift = 1. The compiler derives rho from the largest sum of the CALIBRATION rows; read out: rho = 16 at N = 200, 512 and 1024 (other sizes not read). In units of the exp code (row maximum = 127): the 16-bit sum leaves the signed half at 2,048, where the stock table has no piece (garbage starts there), and wraps fully at 4,096, at any N with N * round(emax * rho) > 65,535 (emax = exp code of the row maximum, 127 here).
* Stock files (conv + softmax, 8 bit, N 50-1024): calibration rows fine; test logits 1/2-1/3 of the calibration size: single values off by up to 0.96 and totals up to 21 instead of 1 (N = 512, 784, 1024, and 100); flatter: totals 17-1,020 at every size. The exact engine predicts every integer, so the emulator shows it if flat rows are fed.
* FIX (turbo/accuracy/softmax.py): smaller rho + refitted reciprocal table. The terms are integers, so rho >= 1 loses nothing in the sum; only the table needs a steeper slope (limit 1023 / 2^shift): rho 2 costs 0.2-0.9 dB of P, rho 1 costs 5-6 dB. Choice: the smallest rho within 1 dB; one that can never wrap may cost 2 dB. The compiler refuses mult_shift 0, so rho 2 is written 4 >> 1.
* Chip after the fix, chip = engine in 100 % of values: N 50, 100, 200: no wrong row left (totals 0.0-1.7 for flat rows = 8-bit rounding of tiny probabilities, largest error 0.16). N 300-1024: right up to 9 times flatter than the calibration; still wrong for much flatter rows (code sum above 32,768 at rho 2). In-distribution accuracy unchanged (-0.03 to +0.02 dB).
  Open: N > 257 with nearly constant rows. Quantizer advice: put flat rows into the calibration images.
* CHECKER BUG fixed (hailo_verify/harconst.py): a new table with another number of pieces, and a changed softmax sum factor, were silently skipped, so right files were called WRONG (GELU net: now exact on 3 of 3 files). C++ engine plans come from the same loader.
* TOOL: hailotool step 3/5 "improve the accuracy" (--no-improve leaves it out). Chip dB against float on images the fit never saw, without -> with: mish 22.0 -> 24.1, silu 25.4 -> 26.1, gelu 24.2 -> 25.5, res_t 16 bit 36.7 -> 36.7, xf_t 17.4 -> 17.3. FPS on one chip, one file at a time: 5786/5783, 5783/5780, 5779/5776, 2012/2019: no cost.
* xf_t: the first run found no file (stock router failed at every asked speed), the second with other constants did: 9,198 FPS. Routing luck, not a rule; the tool should retry with other seeds.
* M2.5 write-back: random new integers in every conv (a third of the layers with kernels <= 15) of res_t_16, dws_s_16, hard_dw5_16, res_s_16: chip = engine with exactly these integers, 100 %; control with the old integers 0.01-0.04 %. Trainers: put biases on the grid with writeback_exact.snap().

## 81. A transpose loses the scale of the channels (2026-12-23, sweep of operations; chip and emulator agree on the wrong answer)

* [V] Height-width Transpose (layer format_conversion): 12 dB at 8 AND at 16 bit while the parsed float net is exact. A first survey had only called it "inaccurate".
* [V] Equation: output = right output with channel k multiplied by s_declared / s_k. The quantizer's equalization gives each output channel of the layer in front its own scale (0.05, 0.05, 0.03 ..); the transpose cannot rescale; the quantizer
  writes one scale (0.05) behind it. Measured gains 1.0 - 1.75 = ratio of layer_params/input_scales to layer_params/output_scales of the transpose.
* [V] Repair: `pre_quantization_optimization(equalization, layers=[the layers in front], policy=disabled)`. Chip: 11.9 -> 32.9 dB (8 bit), 12.0 -> 72.8 dB (16 bit).
* General check (guard `scale-lost`): a layer that only moves data must have equal input and output scales per channel.
* Method: a net where 16 bit is no better than 8 bit does not suffer from rounding. Look for another cause (list: 8-bit multipliers, 9-piece tables, or a fault like this one and 82).

## 82. The offset of a table piece at 16 bit is cut at 2^18 - 1 (2026-12-23)

* [V] 16-bit output: offsets of the activation table are cut at 262143 without a message. The offset is the value of the piece's line at the middle of the input, so steep end pieces (tan, atanh) leave the range. tan needs about 439,000. 8 bit has more
  room (3,428 of the same line), therefore 8 bit was BETTER than 16.
* [V] Repair: output range x 3 (`quantization_param(layer, force_range_out=[3 lo, 3 hi])`, costs 1.6 of 16 bits). Chip: tan 7.9 -> 36.4 dB, atanh 12.4 -> 42.8 dB; both now at the limit of the 9 pieces. Guard `table-offset`.

## 83. Front end: a check of our own refused every table function; already quantized models (2026-12-23)

* Our parser check compared a net with table functions (Erf, Sin, Selu ..) with the model that holds the ReLU placeholders, not with the original: all were refused although they were right (44 dB). Fixed; 33 of 34 such nets right on the chip.
* onnxruntime overflows in 8-bit convolutions on processors without VNNI (this one): up to 35 % wrong against the ONNX reference evaluator. Session option `session.x64quantprecision=1` is set wherever a model is run as the reference.
* New passes (frontend/ops2.py): quantized models (QDQ, QLinear*, *Integer, dynamic) -> float, the integer range stays as a Clip because exporters drop a ReLU whose zero is the zero point; Einsum; MeanVarianceNormalization over rows + columns or
  channels; ScatterND / ScatterElements with constants; RoiAlign / GridSample with constant positions; GatherND over one axis; CastLike; Conv without kernel_shape. 13 of 17 refused operators right on the chip.
* Open: RNN (host), constant that only changes along the width, added to a tensor (compiler: map::at), GridSample when two output columns read the same place (quantizer), ConvTranspose followed by PRelu per channel (parser).
* SUPER_DW written by hand on a depthwise layer: 99 % wrong with lanes on, a compiler crash with lanes off (dw3, 64x64x64).

## 84. Multiplication with a curve merged into it: the cause is equalization (2026-12-23; closes the open case "ew_mult with table read by a convolution")

* [V] Fault: ew_mult with a merged sigmoid / tanh / softplus / mish / hardsigmoid / relu6 / clip gives other values on the chip than in the emulator (avgpool + sigmoid: 96 % of the values, up to 30 steps; 38 -> 12 dB). ReLU, leaky ReLU, linear: right.
* [V] An AveragePool with padding is parsed into avgpool + ew_mult with a constant (border correction), so every curve behind such a pool is hit. All 6 wrong nets of 300 random chains were this one fault.
* [V] Cause: equalization gives every channel its own scale (0.0032 - 0.0060), but the multiplication has ONE table for all channels. A plain-copy convolution behind it, with equalization off, reads all values exactly: the unit itself is right.
* [V] The same cause, noticed by the quantizer itself: "AccelerasNumerizationError: the vector must be a scalar" (3 of 300 chains).
* [V] Repair: `pre_quantization_optimization(equalization, layers=[layers with a kernel in front], policy=disabled)`; when the finding stays, equalization off in the whole net. Chip: 34 of 34 pool / multiply runs, all 10 chains, 8 and 16 bit.
* Rules 81 and 84 are one defect: the quantizer spreads a scale per channel through layers that cannot carry it.

## 85. Hidden modes, found by flipping every configuration bit on the chip (2026-12-23; turbo/hidden)

* Method: `scan.py` flips one bit at a time in the cluster image of a small file (16x16x16, conv + SiLU, 8 bit), 82,272 flips on the chip, each compared with the normal output; what fails twice counts. `unused.py`: bits that act but are never set in 221 of Hailo's files. `perm.py`: random input, so every output value can be traced back to its place in the normal picture.
* [V] Activation unit, words 0xc00000 / 0xc00004 (first / second 8 channels), mode bits: bit 0 = table skipped, the raw sum comes out with 16 bits; bit 1 = 16-bit input; bit 2 = piece 0 always (a constant); bit 3 = 16-bit output. Hailo uses 0, 8 and 0xa only. Bits 0 and 2 were never seen in its files.
* [V] Raw sum, exact law: out16 = round_half_to_even(weight * input / 2^shift) + bias. 43,008 of 43,008 values, the same on three fresh loads. (One weight per output in this net; sums over several weights not tested yet.)
* Use: a direct view of the accumulator, and a 16-bit linear output of an 8-bit layer without the error of the 9-piece table.
* 0xc000e0: common factor of all slopes (bits 0-9 mantissa, bits 12-15 a right shift, one bit = one power of the exponent). 0xc0014c: value added to every output after the curve (13 bits, two's complement).
* Not hidden modes: most "never set" bits in 0x80x000 are the upper bits of 17-bit counters that small files do not need.
* Do not use: 0x80010c bits 7, 9, 10, 0xe00bb0, 0x800014 / 24 / 64 bits 1-7: the chip gives no answer; closing and opening the device was always enough.

## 86. The address generators: 12 loops, and what they give for nothing (2026-12-23; turbo/hidden/agu.py, agumode.py)

* [V] Table of 44 words at LCU + 0x8000 (read, first input), + 0xa000 (write), + 0xb000, + 0x9000 (second input): word 0 = start, word 1 = ring mask, words 2-13 = last offset of loop 0-11, words 14-25 = mode of the loop, words 26-37 = step. All 17 bits, two's complement.
* [V] address = start + sum of the loop offsets. Mode 0: the loop never moves; 1: moves at every access; 2: moves when the loop before it has ended (carry). Modes 4-7: other moments, not decoded. A loop ends when its offset equals the last offset, then it starts again at 0.
* [V] Checked by prediction, 100.00 % of the values each, by changing only these words in the read generator: channels reversed; the two 8-pixel halves of a row swapped; both; channel shuffle with 2, 4, 8 groups; shuffle + reversed; three loops (2 x 2 x 4, axes turned round); the first 4 channels repeated.
* A channel shuffle needs loop 1 (last (g-1)*2c/g, step 2c/g, mode 2) and loop 2 (last 2c/g - 2, step 2, mode 2) for a row of 2 words of 8 pixels.
* Stock adds a layer for each of these: `feature_shuffle` (shuffle) or one more conv (Gather, Slice with step -1). Speed gain not measured: the test nets were limited by the transfer, not by the chip.
* Limits: 8 neighbouring pixels are one word and cannot be turned round by addresses. Rows upside down need the whole picture in the buffer; not tried. A depthwise or element-wise layer reads the same way, not tried yet.
* A shuffle in front of a normal conv is free anyway (move the weights); the gain is in front of grouped, depthwise and element-wise layers and at outputs.

## 87. Parser faults found with random nets, all repaired in the front end (2026-12-23; frontend/ops2.py)

* [V] SILENT: a constant step (Mul, Div, Add, Sub, Neg) right before PRelu with one slope per channel, or before Abs: another function is built (23 of 23 such pairs, -0.5 to 9.4 dB). Repair `const_act`: the constants become one 1x1 depthwise Conv. 221 of 221 pairs right.
* [V] SILENT: x * (value per channel) + (one value), also Div and Sub: 2-19 dB. Repair `two_const`: the single value is written once per channel.
* [V] Stop "'concat1' is not in list": the activation after a ConvTranspose has two or more readers, whatever they are. Stop "list index out of range": a square (t * t, t ** 2) has two or more readers, one of them Sub, Mul, Max or Min. Repair `fanout`: a 1x1 depthwise Conv with weight 1. Costs one layer. 170 of 170 variants right (119 of 170 before).
* These numbers are the parsed model against ONNX; on the chip so far 3 random nets: 31.0 and 36.2 dB, and 15.4 dB limited by an Exp at 8 bit.

## 88. Audit of the "unused" registers 0x800200-0x800210, 0x80a09c, 0xe00738 (2026-12-23; turbo/hidden/delay.py, audit.py, merge.py)

* [V] 0x80809c (read generator, word 39) and 0x80a09c (write generator): mask of loops left out of the address; bit k = loop k. Predictions equal on 100.00 % of the values: all unused loops masked = no change; bit 0 = the first half row twice; bit 1 = channel 0 in every channel (broadcast); bits 0 + 1 = both; bit 7 = one row for the whole frame. In the write generator the same mask writes several values to one place (useless, the last one stays).
* Hailo sets the read mask in a few layers: 0xf74 in element-wise layers; 0xff8 with word 40 = 0xfc7 and word 43 = 1 in fpn_s_8 / res_s_8: loops 0-2 for one address, loops 3-5 for a second one, so one generator gives two address streams (read from its files, not tested by us). The write mask is always 0 in 452 blocks.
* [V] 0x800200, 0x800204: time trims, one signed 2-bit field per control signal: 1 = one step early, 3 = one step late, 2 = two steps late. Fields that act here: 0 (channel loop of the read generator: the picture moves by +1 / -1 / -2 channels), 8, 13, 16 (only the values at the start or end of a run move). 0x800208 bit 2: the half-row signal one step off. Always 0 in 450 blocks: no arithmetic behind it, no use for models; a wrong value only shifts data.
* [V, measured] 0x800210 bit 0: output c gets input 2c + input 2c+1, outputs 8-15 only the bias. [explanation that fits all 16 channels] the weight pointer moves every second step, so one weight serves two inputs in a row. Per LCU. Always 0 in 450 blocks. Possible use: sums of neighbouring channels, or low and high byte of a 16-bit value with one stored weight.
* [V] With two contributions the rounding comes BEFORE the addition: out = rhe(w x1 / 2^s) + rhe(w x2 / 2^s) + bias (channel 0, 64 places x 21 frames, exact).
* CORRECTION: 0xe00738 is not hidden. 0xe00734 + 4 * unit = which input buffer (IA) of its LCU a unit is, a wire select of the crossbar (owncc/xbar.py has the formula); Hailo sets it in 3 of 291 blocks. A wrong value cuts the wire: constant output.

## 89. Exp and other steep functions: where the pieces are, and 16 bits only where needed (2026-12-23; frontend/compat/pwl.py, quant.py wide_layers)

* [V] Exp was poor at 8 AND 16 bit behind every layer (0-22 dB). Two causes. (1) The 9 pieces: spread evenly they follow Exp to 4 M / (8 * 81) = 0.6 % of its maximum M everywhere, while most values are far smaller (computed for a normal input with spread 1.5: 13 dB). Best places for the same 9 pieces: 29 dB; a second table: 39 dB (new data, not the fitted data).
* [V] The old search for the places used 4,000 sampled values and stayed in poor places. Now: all values in weighted bins, start from the exact optimum of free lines (dynamic programming). A function below 35 dB gets a second table. All conv + Sin nets pass at 8 bit now (28-30 dB on the chip; all refused before).
* [V] (2) Range against typical value: 8 bits give 58.9 - 20 log10(range / rms) dB. Above 35 (28 dB) `wide_layers` gives the layer and its readers 16 bits, the rest stays 8. Chip: conv + Exp 13.8 -> 31.9 dB, add + Exp 8.5 -> 27.9, concat + Exp -9.3 -> 30.4.
* Open: conv1 / dw3 / dw5 + Exp (7-11 dB): the table itself reaches only 13-19 dB on the test inputs; mul + Exp (values up to 4 million).

## 90. SILENT chip fault: 8-bit depthwise convolution with 16-bit output at width mod 16 = 9 ... 12 (2026-12-23)

* [V] Chip against the exact emulator: the last whole word of 4 pixels of every row is wrong, by any amount (dw5 + Exp: 7 dB in the emulator, -22 on the chip). Wrong at 9, 10, 11, 12, 25, 26, 27, 28, 41, 42, 44, 57, 59, 60, 74, 76, 92; right at 8, 13, 14, 16, 20, 24, 29, 30, 32, 36, 40, 45, 52, 56, 61. Kernels 3, 5, 7. Stock compiler; lanes on or off is the same.
* [V] Right: stride 2, max and average pooling (3x3), normal and grouped convolutions, and the same layer with 16-bit input.
* Law found on 14 widths, then 18 new widths predicted, 18 right. Repair: a16_w16 for that layer (`guard.py dw16_width`, automatic); 4 of 4 formerly wrong widths right.
* It hits every mixed 8 / 16-bit model with depthwise layers at such widths.

## 91. Subtraction loses its sign; negative factors after a product (2026-12-23)
**SILENT stock fault, `a - conv(x)`.** A layer without an activation (conv, depthwise, constant factor) that only the subtraction reads is merged into it by the quantizer, always as "that layer - the other input".
- 8 bit: opposite sign (-6.0 dB) when the merged layer was the second input; no message. With two such layers the earlier one is merged.
- 16 bit: every such merge is refused ("Unexpected value in unsigned decomposition logic").
- Evidence: 140 stock-only runs (6 x 6 producers, both file orders, both widths; sweep/cases3.py `subo_*`), all explained by the rule. Not affected: the layer has an activation or a second reader.
- Repair `sub_sign` (frontend/ops2.py): a + conv'(x) with negated weights, no extra layer; at 16 bit conv(x) - b needs one 1x1 depthwise layer. Guard: `sub-sign`. Chip: 140 of 140 right.

**Stock refusal, NaN.** Mul(a, b) with a or b straight from a convolution, (Relu,) then Neg / constant factor / 1x1 depthwise with at least one negative factor: "Unsupported NaN values". Right: 3x3 depthwise, full 1x1 Conv, factors behind Sigmoid.
- Repair `neg_mul`: the sign moves into the weights of one factor, else a 3x3 depthwise with the factor in the middle. Chip: 130 of 130 right (65 per chip).

**Own fault:** the resize rewrite never ran, because its helper asked for opset 17 with attributes of opset 18. Fixed; bilinear nets are right at 8 and 16 bit.

Tally after this: 2,833 nets, 2,728 usable at one width at least; random nets 1,637 of 1,722. No net where chip and emulator disagree. Open: products of products (16-20 dB, 8-bit inputs), Exp after an unbounded convolution, single refusals.
