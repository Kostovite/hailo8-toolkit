# Scheduling rules of the Hailo-8, measured on the chip

What limits a compiled network besides the steps of its layers. Each rule was predicted first and then measured; refuted ideas are listed too, so that nobody has to test them again. The compiler in `src/compiler/cc_n46` applies all of them.

Speed of a network = 400,000,000 / steps of its slowest part. A part is a layer controller, a memory block or a port between clusters.

## Rules

1. **One 32 KB memory block serves one access per step.** A writer and a reader of packed rows share a block and take turns. Rows in blocks of their own never meet. This also holds for copies: a stream with many readers is copied as a *tree*, with few readers per copy (`legal.fanout`, `LEAF`).
2. **Waiting is free while a layer has time to spare.** Only the slowest layer gets longer (`access.stall`).
3. **One output unit reaches 22 blocks:** rows x blocks per row x readers must stay within that, which is why few readers per copy matter.
4. **A port between clusters moves 8 bytes in 2 steps.** Streams heavier than that need two joined ports (p and p xor 1) at both ends and two lanes, and the division into clusters must count both (`parter.py`, `owncc.widen`).
5. **Stride 2, pieces along the width:** edge pieces of 3 strips only have slow programs. Use 2 strips at both edges (`legal.splitw`).
6. **Space to depth, 2 x 2:** the next channel can follow like the next strip, so the pipeline never drains. 4 steps per pair of strips instead of 4 plus a pause per channel (`att.s2d`). The layer can also be cut by channels.
7. **A reader of 8 rows at a time does not make its writer wait.** It stands a whole group of rows behind.
8. **The picture from the host obeys rule 4 as well.** 224 x 224 x 3 through one port = 37,632 steps; the chip ran 37,707. It needs two joined ports to go faster (`owncc.widen`, now part of the estimate).

## Compiler findings (not properties of the chip)

- **Division into clusters** is answered by `src/compiler/cpp/parter_fast.cpp` (annealing, a fixed number of moves, repeatable), with the exact solver as fallback. Without the built program only the solver is used.
- **Pieces read side by side:** the division allows at most 2 pieces of a reader to come from other clusters. A reader of 3 pieces therefore needs one beside it. hyb_s_8 failed on this alone; a joining layer behind the light tensor conv5 makes a division possible. This is not automatic yet.
- **Repair loop:** when the finished file is slower than its plan, the same plan is divided again from other starts and with fewer readers per copy.

## Refuted

- A left-edge program for pieces of width 3, derived from wider ones: wrong in every column.
- Aligning groups of 8 rows with memory blocks: no gain (4,683 and 4,678 FPS).

## Measuring

Compare files with `hailortcli run FILE -m hw_only`. In the default streaming mode the host can be the limit: with 224 x 224 x 3 inputs the test machine feeds roughly 9,000 to 9,900 frames per second, and two files of very different speed look the same.

## Results

One chip, same network and same quantization, output bytes identical to those of the vendor's file (0 differ), `hw_only` mode. Small synthetic test networks, compiled automatically unless noted. The division into clusters is a search with time limits: res_t_8 came out as 11,417 in one automatic build and 10,269 in another. The repair loop, started from the slower build, reached 11,418.

| Network | Vendor's compiler, FPS | This compiler, FPS |
|---|---|---|
| res_t_8 | 9,227 | 10,269 to 11,417 |
| xf_t_8 | 9,194 | 9,950 |
| invres_s_8 | 5,182 | 5,211 |

Not solved: on hyb_s_8 the vendor's file (8,967 FPS) is still faster. The fast plan can be divided into 8 clusters with a joining layer set by hand, but the layers of some clusters do not find a placement yet.
