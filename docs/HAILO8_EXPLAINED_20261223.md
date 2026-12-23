# Hailo-8 explained: how the chip and its compiler work, what goes wrong, and how to fix it

State of 2026-12-23. Tested with Dataflow Compiler (DFC) 3.33, HailoRT and firmware 4.23, on real Hailo-8 chips.

This is for people who convert models to the Hailo-8 and want to know why a model is refused, slow or wrong.
Numbers were measured on the chip unless the text says "simulated" or "reported" (measured once, not repeated by a second check).
"§ n" is the section with the full evidence in [`hailo_re_src/probe/RULES.md`](../hailo_re_src/probe/RULES.md).
The text names scripts that are not all in this repository yet; the method is described so that you can repeat it.

**Contents:** [1 Summary](#1-summary) · [2 The chip](#2-the-chip) · [3 The arithmetic](#3-the-arithmetic) ·
[4 Silent faults and repairs](#4-silent-faults-and-repairs) · [5 Operator support](#5-operator-support) ·
[6 Accuracy](#6-accuracy) · [7 Why the compiler is slow or fails](#7-why-the-compiler-is-slow-or-fails) ·
[8 Speed](#8-speed) · [9 The HEF file and our own compiler](#9-the-hef-file-and-our-own-compiler) ·
[10 Looking inside the running chip](#10-looking-inside-the-running-chip) · [11 Hidden modes](#11-hidden-modes) ·
[12 Method](#12-method) · [13 What does not work yet](#13-what-does-not-work-yet)

## 1. Summary

| Topic | Result |
|---|---|
| Operators and activations | 2,897 small test nets; 2,824 (97.5 %) give a usable result at 8 or 16 bit. Of these, 1,786 are random nets: 1,722 usable. |
| Chip against exact integer model | No net of that test set is left where the two disagree, after the repairs of section 4. |
| Silent faults | More than ten patterns where the stock tools write a file without any message and the values are wrong. Each has a repair except where section 4 says otherwise. |
| Hard model | A 16-bit-heavy document layout detector (PP-DocLayoutV3): stock ended without a file after 9 h 45 min. With the rules below: 31 min, 2.7 FPS, accuracy within the limit. |
| Own compiler | Small 8-bit nets: 38 of 40 unseen random nets bit exact, 0 wrong, 0.5-4 s compile time. Still much slower on the chip than stock files, and few layer types. |
| Live view | Registers and data buffers can be read over PCIe while a network is loaded, and compared layer by layer. |

"Usable" means at least 25 dB against the float model, or above the pass limit (20 dB at 8 bit, 35 dB at 16 bit).

## 2. The chip

* **8 clusters.** Each has 16 layer controllers (LCU), 64 subclusters (SC, the multipliers and weight memory), 32 input aligners (IA),
  20 activation units (APU) and 128 data memory blocks (L3) of 32 KB, so 4 MB per cluster.
* **A layer** gets one controller, some subclusters, aligners, activation units and L3 blocks. One placed piece has at most 8 SC, 2 IA and 2 APU;
  bigger layers are cut into pieces ("defuse").
* **Data moves in words of 8 neighbouring pixels of one channel.** This explains many width rules: widths that are not a multiple of 8 are where the faults are.
* **Units reach only their neighbours.** They sit on rings. Controller n can use aligners 2n-3 ... 2n+4 (8 of 32) and about 10 of the 20 activation units.
  A layer can therefore fail to fit although enough units are free. Checked against thousands of real clusters without an exception (§ 57, 60, 62).
* **Between clusters** there are 4 hubs in a ring, two clusters each, with 8 streams per link (6 on one of them) (§ 62, 69).
* **Contexts.** A network that does not fit is cut into contexts, and the chip loads one after the other over PCIe. Each switch costs time, which larger batches share.

**Buffers (L3)** are rings of rows. In consecutive mode: rows = min(255, 32768 x blocks / row bytes); row bytes = 8 x ceil(width/8) x channels.

## 3. The arithmetic

One output value of an 8-bit layer is made in these steps:

1. sum of weight x input (integers);
2. shift right by the accumulator shift, rounded half to even. When a value has two contributions, each is rounded before the addition (§ 88);
3. add the bias;
4. the activation table: 9 straight pieces. The piece is chosen by the input; result = slope x value + offset;
5. rounding and clipping to 8 or 16 bit.

What follows from this:

* **The accumulator wraps, it does not saturate** (§ 44). A sum that is too large gives 0 where the maximum is expected.
  Only the sum *after* the bias has to fit; an overflow in between cancels out (§ 47).
* **Every activation is 9 straight lines.** Steep or wavy functions (exp, tan, sin) are limited by this, also at 16 bit.
* **Vendor emulator and chip differ in small steps at 16 bit.** We found four differences: stored bias against recomputed bias, exact against float32 bias product, an arithmetic
  shift for signed values, and integer sums in fused conv + add. With these corrected, seven models match the chip in every value on the pages tested,
  among them the full layout detector (§ 63, 70). Before, 16-bit models matched in only a few percent of the values.

## 4. Silent faults and repairs

In all these cases the stock tools finish without a warning and the results are wrong. "Script line" means a line in the model script (`.alls`).

| Pattern | What happens | Repair | § |
|---|---|---|---|
| `a - conv(x)`, where only the subtraction reads the conv and it has no activation | The conv is merged as "conv - other", so at 8 bit the sign is opposite. At 16 bit it is refused. | Use `a + conv'(x)` with negated weights. 140 of 140 right. | 91 |
| Depthwise conv, 8-bit input, 16-bit output, width mod 16 = 9 ... 12 | Last whole group of 4 pixels in every row is wrong. | Make the layer `a16_w16`. | 90 |
| Depthwise conv that the compiler splits into "compute lanes" | Output is undefined memory and can differ between two chips. | `allocator_param(enable_lanes=False)` | 79 |
| Dilated conv, width > 8 and width mod 8 between 1 and dilation-1 | Rows are read in a wrong order from column 8 on. | Pad the width to a multiple of 8. | 25, 74, 79 |
| Transposed conv with kernel = stride, 8 bit | Offset computed for the flipped kernel phases. | `SUPER_DECONV`, or conv + depth-to-space. | 26, 79 |
| GroupNorm with one group | Wrong with stock. | Rewrite it as basic operations. | 23, 26 |
| Matmul of two tensors | The second operand is read as signed 8-bit, so large values wrap. | Force a range that is symmetric around zero for signed data; `0 ... 4 max` for data that is never negative. | 22, 77 |
| Multiplication with sigmoid / tanh / SiLU / Mish merged into it, or average pooling with padding followed by such a curve | Channels have different scales, but the multiplication has one table. | Switch equalization off for the layers in front. | 84 |
| Height-width transpose | Channel scales are lost: 12 dB at 8 *and* 16 bit. | The same: equalization off in front. 11.9 -> 32.9 dB. | 81 |
| Steep functions (tan, atanh) at 16 bit | Offsets of the table are cut at 2^18 - 1. | `force_range_out` three times as wide. tan 7.9 -> 36.4 dB. | 82 |
| Softmax on rows much flatter than the calibration data | The 16-bit sum wraps; totals far from 1. | Put flat rows into the calibration set; use a smaller sum factor with a refitted table. | 80 |
| Concat into a fused add with a curve | Wrong values. | 1x1 identity conv behind the concat. | 74, 77 |
| Average pooling, window 2 or 4, 8 -> 16 bit | Mostly wrong. | Make it `a16_w16`. | 74, 79 |
| Stand-alone 1/x and x^-0.5 at 16 bit | Wrong. | 8-bit input, or 8 bit throughout. | 74 |
| Constant step before PReLU (slope per channel) or Abs | The parser builds another function. | Fold the constants into one 1x1 depthwise conv. | 87 |
| `x * (value per channel) + (one value)` | The parser builds another function. | Write the single value once per channel. | 87 |

Also wrong in the stock parser and repaired by rewriting the ONNX file: many transposed convs, padding modes other than zero, `Floor`, ELU with alpha other than 1,
Clip with only a lower limit, Gather along the height. The [support table](HAILO8_OPERATOR_SUPPORT.md) lists them one by one.

**Advice:** compare every new HEF with an exact integer model, on the chip, with real inputs. In 2,712 HEF checks, 5.9 % of the nets with a result were wrong
(many were built to provoke faults, so this is not the rate for normal models).

## 5. Operator support

The front end changes the ONNX model before the stock parser sees it and checks in float that the function is still the same.
First survey, 409 nets with one operator each:

| | 8 bit ok | 16 bit ok | wrong without a message |
|---|---|---|---|
| stock | 278 | 270 | 62 |
| after rewriting | 382 | 372 | 0 |

The full table is in [HAILO8_OPERATOR_SUPPORT.md](HAILO8_OPERATOR_SUPPORT.md). Later work added already quantized models (QDQ, QLinear), Einsum, ScatterND, GatherND, MeanVarianceNormalization,
RoiAlign and GridSample with constant positions, and bilinear resize with antialias or fixed aspect ratio.

* **Transformers:** heads, channels and tokens are traced through the graph, so it does not matter which exporter wrote it. Matmul and softmax exist in 8 bit only. Swin windows work, natively or cut.
* **Detection heads:** box decoding that the parser refuses is cut off into a small ONNX file for the host. For YOLO11n and RetinaNet, chip part + host part equals the original exactly in float.
* **NaN refusal** ("Unsupported NaN values"): a product of two tensors followed by a negative factor. Moving the sign into the weights fixes it, 130 of 130 (§ 91).

## 6. Accuracy

* **Know your ceiling.** 8 bit gives about 59 - 20 log10(range / typical value) dB. A layer whose range is much larger than its typical value needs 16 bit; its neighbours often do not (§ 89).
* **If 16 bit is no better than 8 bit, rounding is not the problem.** Look for a fault of section 4 or for the 9-piece table (§ 81).
* **Place the 9 pieces where the data is.** For Exp, evenly spread pieces give 13 dB, well placed ones 29 dB, two tables 39 dB (computed). conv + Exp on the chip: 13.8 -> 31.9 dB (§ 89).
* **SiLU is the largest 16-bit loss in YOLO26n:** 62 % of the gap to float comes from its table, because the stock table draws the falling part as flat steps (§ 72).
* **Products of two tensors at 16 bit:** use `a16_w16` for the multiplication and write squares as `t * copy(t)`. Median gain about 10 dB over 84 nets, up to 34 dB; the largest loss was 0.1 dB.
* **Quantization-aware training on the exact integer model** beat the stock level-2 optimization on YOLO26m by .017-.020 mAP50-95.

## 7. Why the compiler is slow or fails

* **One thread does the work.** The placement search is a hill climb with single-thread solver calls, and the same problem is solved again and again. A cache for the solver answers gives the same chip configuration.
* **Concats with exactly 4 inputs at 16 bit** on wide maps are refused inside the solver, and the compiler falls back to a very slow plan without a message.
  Joining in groups of at most 3 gives 153 instead of 8.4 FPS with the same output (§ 33).
* **At most 4 consumers per stream** that enters a context. With 8 readers no placement exists; use two copies with 4 readers each (§ 58, 60).
* **Few L4 portals.** Each takes one of 8 input and 8 output ports of the I/O cluster. In our model 3 fitted and 4 did not (§ 59).
* **5x5 depthwise at 16 bit** cannot be placed at some sizes. At 8 bit it fits, and the layout model stayed within its accuracy limit (§ 43, 47).
* **Hidden time limit:** `allocator_param(timeout=...)` does not cover `splitter_timeout` (600 s). Raising it helps only if a solution exists (§ 34).
* **One layer piece can hold at most 1 MiB of weights** in a network with several contexts (§ 54).

These rules together made the layout detector compile. The versions marked "yes" passed the accuracy check on 1,500 pages on the chip (largest box AP drop .0039, limit .005):

| Version | Compile | FPS, batch 1 | FPS, batch 8 | Accuracy check |
|---|---|---|---|---|
| stock compiler | no file after 9 h 45 min | - | - | - |
| first that worked, 16 contexts | 36 min | 1.12 | 0.97 | yes |
| wide 1x1 layers cut in 4 | 34 min | 1.50 | 1.59 | yes |
| upsampling block in two contexts | not noted | 1.75 | 2.00 | not run |
| all slow contexts split, 14 contexts | 31 min | 2.74 | 3.33 | yes |

## 8. Speed

* **Width strips give the speed for 3x3 layers;** cutting by features alone does not. Order them by hand when the compiler does not (§ 52, 68).
* **`mixed_mem=enabled`** is off by default with several contexts. Switching it on can save data memory: 32 instead of 45 blocks for one piece (§ 66).
* **Several contexts gain from batching, one context gains nothing.** Never choose a file by its batch-1 speed alone (§ 75).
* **Measure with `hailortcli`.** A simple Python loop with blocking calls showed as little as a sixth of the real speed (§ 73).
* **Outputs above about 1.3 GB/s** are limited by the host link, not by the chip.
* A formula predicts the speed limit of a layer from its shape and split: median error 0.8 %, 90 % of layers within 12 % (§ 73).
* **Our tool against stock,** same nets: 21 to 49 % faster on several of them, equal on others, because it keeps the stock file when that is faster. An early version was slower in one case (depthwise net, 16 bit, batch 8). Only a few of the 97 benchmark nets have been compared (§ 75, 77).

## 9. The HEF file and our own compiler

What is decoded and proven by writing files and running them:

* **Compression** of the configuration data: read and written, identical to the vendor's stream (§ 37).
* **Weights:** order for 1x1, 3x3 and 5x5 at 8 bit, 1x1 and 3x3 at 16 bit, and depthwise (§ 36, 42, 45, 46, 56).
* **Controller programs:** 16-byte instructions. Byte 15 is an error-correcting code; the chip really repairs a flipped bit (§ 38). Programs are nested loops with counters.
* **Registers and tables** for conv, depthwise, pooling, add and concat follow short formulas of the shape (§ 35, 42, 64).
* **Routing** between clusters, triggers, activation slopes, bias and header (§ 69).

With this, HEFs are written from nothing, without the vendor compiler. Independent test: 40 random 8-bit nets with 2-6 layers, 38 bit exact, 0 wrong, 1 refused, 1 crash (§ 78).
Limits today: 8 bit, small nets, only 3 of 91 benchmark nets compile, and those run 7-10 times slower than stock files. Quantization still uses the vendor's tool.

## 10. Looking inside the running chip

The firmware has a UART logger, but its pins are physical. The same log comes over PCIe with `hailortcli fw-logger`, so no UART is needed.
The control interface can also read memory, up to 1,024 bytes per call, while a network is loaded.

**Address = 0x10000000 + cluster x 0x2000000 + offset**

| Offset | Content |
|---|---|
| 0x000000 - 0x3fffff | 64 windows of 64 KB, one per subcluster: settings and weights |
| 0x400000, 0x410000 | accumulator shifts |
| 0x800000 + n x 0x20000 | layer controller n: tables, program at + 0x10000 |
| 0xc00000 | activation units |
| 0xe00000 | crossbar |
| 0x1000000 + k x 0x8000 | data buffer (L3 block) k = 0 ... 127 |

* A buffer holds 8 columns of one channel as neighbouring bytes, then the next channel. It is a ring, so of a large image only the last rows are left.
* 1,009 of 1,040 registers read back exactly as written; the others are status words and counters. Reading does not disturb the network. 0xdeadbeef means no hardware at that address.
* **Layer check:** the buffers of each layer are compared with the exact integer model. On two test nets every layer was right and the output was equal. This should show the first wrong layer of a faulty net,
  **but that has not been shown on a faulty net yet**.
* Reading is slow (about 2.4 MB/s). The memory of the chip's own processors is locked by the firmware, and we leave it that way.

## 11. Hidden modes

Found by flipping 82,272 configuration bits one at a time on the chip and looking at the output (§ 85, 86, 88):

* **Raw output:** bit 0 of the activation mode skips the table and gives the accumulator with 16 bits. Good for debugging, and for linear outputs without table error.
* **Address generators** have 12 nested loops. Changing only the table reverses channels, swaps half rows, shuffles channels or repeats them. The stock compiler adds a layer for this. The speed gain is not measured yet.
* **Loop masks** broadcast one channel or one row to all.
* 0x800200-0x800208 are time trims, not arithmetic. 0xe00738 is an ordinary wire select.

Some bits stop the chip from answering. Closing and opening the device was always enough.

## 12. Method

1. **One factor at a time.** Compile tiny nets that differ in one number and compare the files. Fit a formula on some shapes, test it on shapes never used for the fit.
2. **The chip decides.** A rule counts when a file changed or written by it gives the predicted output. Always run a control that must fail.
3. **Ask the chip for its equation.** For one linear layer, a least-squares fit from random input to output shows what the chip really computes. Compare with what it should compute.
4. **Random nets** find faults nobody looks for. Several entries of section 4 came from them.
5. **Failed ideas are written down too.** RULES.md keeps corrections next to the old text.

## 13. What does not work yet

* Exp directly behind a convolution with a wide range (7-11 dB), and multiplication followed by Exp.
* ConvTranspose followed by PReLU with a slope per channel; AffineGrid; RNN layers (run them on the host).
* GELU, SiLU and Mish at 16 bit reach 29-35 dB only: the 9-piece table is the limit.
* Softmax over more than 257 tokens with nearly constant rows.
* About 60 random nets: compiler crashes, parser errors and single refusals.
* `Gather` along the height at 8 bit can give a file that never answers.
* Own compiler: 16 bit inside whole nets, large convs, several outputs, resize, matmul, softmax, speed.
* One command for any model, with clear messages and an installer, is not finished. The final tools are planned in C/C++; so far the exact integer engine is ported.
