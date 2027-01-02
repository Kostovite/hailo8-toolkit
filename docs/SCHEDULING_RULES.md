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

- **Result stream to the PC:** a row takes 1.0262 x words + 16.5 steps (1 word = 8 bytes). Checked on shapes that were not used for the fit: 0.997 to 1.011. Why the fixed part exists is not known.
- **The ring the PC writes** obeys the memory-block law as well: one access per step, so a frame needs at least the stores of the PC plus the fetches of its reader. The PC stores the real channels (3 of a picture), not groups of 8. 9 shapes: 1.004 to 1.012.
- **Store loop of a layer with a second input:** it always writes 8 x units per strip x groups x rounds channels. When that is more than the layer has, the surplus overwrites good values without a message. Such forms are refused.
- **Bursts:** a 1x1 layer with one group fetches in every step, c steps in a row (c = its input channels). When its rows share a memory block with a depthwise writer that stores every d steps, the writer loses about c - d / 2 steps per burst: up to 12 % of the speed. Rows in blocks of their own do not meet, and the compiler now chooses that by itself. 17 shapes within 1.1 %.
- **Second aligner:** it keeps its last number until it is cleared by its own bits (0x1000 + 0x100).

## Compiler findings (not properties of the chip)

- **Division into clusters** is answered by `src/compiler/cpp/parter_fast.cpp` (annealing, a fixed number of moves, repeatable), with the exact solver as fallback. Without the built program only the solver is used.
- **Pieces read side by side:** the division allows at most 2 pieces of a reader to come from other clusters. A reader of 3 pieces therefore needs one beside it. hyb_s_8 failed on this alone; a joining layer behind the light tensor conv5 makes a division possible. This is not automatic yet.
- **Repair loop:** when the finished file is slower than its plan, the same plan is divided again from other starts and with fewer readers per copy.

- **Padding word of a rewritten layer (wrong values, fixed 2 January 2027):** a layer with padding written as an own step (usual in files exported from PyTorch) was rewritten with equal padding, but kept the word "no padding". The calculated 8-bit writer then started the window one pixel late, without a message. Affected: 3x3 layers with stride 2 or 4 behind another layer, in forms without a learned program. Files of such networks made by an earlier version should be compiled again.
- **Joining layers** never read more than 4 pieces; joined tensors still need the two-port tries and the free cluster search. hyb_s_8 with a plan made by hand: 1,350 before, 8,829 FPS after, exact.
- **A working file early:** the plain form is written first and is only replaced by a faster file. Stopping the compiler early therefore leaves a correct but slow file.

- **Several inputs from the PC:** every input gets a stream of its own (up to 16 streams, inputs and outputs together) and the file is written like one context of a net with several contexts. Checked on the chip, exact: two to five inputs, also of different sizes, 8 and 16 bit inside, sums, products, joins, a product of two input matrices, a GRU step and attention from three inputs. Limits: inputs need 4 dimensions and arrive as 8-bit values.

- **The first field of a program word is a code, not a time (rule 325):** 2 = wait for a free output row, 4 = wait for an input row. When the row is there the word takes one step like any other. Counting it as 2 or 4 extra steps made conversions between 8 and 16 bit, depth-to-space and deconvolutions look 14 to 58 % slower than they are, and the planner spent units on them. Proof: a 16 to 8 bit conversion with this field set to 0, 1 and 2 takes 644,397 / 644,148 / 643,785 steps with exact results; words counted: 641,332. Six shapes now within 1.4 %, a deconvolution net 163,092 calculated, 163,103 measured.

## Refuted

- A left-edge program for pieces of width 3, derived from wider ones: wrong in every column.
- Aligning groups of 8 rows with memory blocks: no gain (4,683 and 4,678 FPS).

## Measuring

Runs of one second count the filling of the pipeline as working time and read 0.5 to 2 % too slow. Use 8 seconds, or two lengths: (3 x FPS of 3 s - FPS of 1 s) / 2. With 8 to 10 s two checked files were within 0.1 % of the estimate.

Compare files with `hailortcli run FILE -m hw_only`. In the default streaming mode the host can be the limit: with 224 x 224 x 3 inputs the test machine feeds roughly 9,000 to 9,900 frames per second, and two files of very different speed look the same.

## Long skip connections, pools and PC memory (rules 326 to 336)

- **326 Relay.** One output unit reaches 22 memory blocks. A skip connection that has to wait longer gets exact copies in between (`want "A>K:relay": n`); each copy adds as many blocks. On unet_m_8: calculated 620,498 steps, chip 620,400 (329 -> 645 FPS, vendor 478).
- **327 Softmax heads and joining layers together.** Plans with joining layers must keep the division of the softmax into heads; otherwise they look slower than they are and are dropped.
- **328 Waiting for a reader.** A writer with time to spare and a ring of at least 2 blocks loses nothing to its readers. Only the slowest layer, or a ring in a single block, gets longer.
- **329 Whole-image pools** add row by row and never store the image. Rings of joined tensors that are too short have to be deepened together; one alone gains nothing.
- **330 Broadcast of a 1x1 map** unpacks all channels once per picture before its first row (about 2,500 steps for 192 channels). The ring behind it needs about 2 rows more.
- **331 16-bit 2x2 max pooling** takes 4(n - 1) + 1 steps more per channel and output row (n = pairs of input strips).
- **332 Waiting in PC memory.** A tensor can leave the chip and come back in the same load (`want "A>K:park": rows`): an output and an input stream joined by the runtime through a ring of that many rows. A row must be a multiple of 512 bytes. It costs twice the tensor on the PCIe link. The planner uses relays as long as they fit, and the PC only for the rest. First file checked byte for byte: hard_se_global_8.
- **333 The PCIe link.** Both directions share one limit, about 3.9 GB/s on a 4-lane chip: two independent files gave 3.93 and 3.88 GB/s. FPS with parked tensors is at most 3.9e9 / (2 x parked bytes + input + output).
- **334 Group norm.** A 16-bit product whose first factor has one channel for several outputs can be cut by whole groups of outputs.
- **335 No division into clusters.** Pieces that are read together have to sit in one cluster. Joining layers behind the other joined tensors separate them; the planner adds them by itself.
- **336 Short rings.** In a chain of relays use rings of about 10 blocks: two of them have to lie within the reach of one unit. hard_groupnorm_8 keeps all eight waits on the chip this way: calculated 209 FPS, chip 208.6, the vendor's file (five tensors in PC memory) 183.6, output identical.

## Inside the chip: memory banks, address generators, planner (rules 337 to 349)

These come from a simulation of the whole chip, one clock step at a time, that gets its input only from the finished file: programs, address tables, rings, ports and placement. Nothing in it is fitted to measured speeds.

- **338 Layer controllers are scarce** in deep 16-bit depthwise nets: 128 on the chip. Row lanes need about half as many as 64-channel pieces; the planner tries both.
- **339 At most 12 strips** for one 16-bit layer. With 16, one cluster would need 9 input ports; it has 8.
- **340 Ring behind a reader that takes rows in groups:** at least reach + stride x lanes rows.
- **341, 349 Refused plans.** The planner goes on with slower plans when none of its list finds a place, and it also tries faster plans it had skipped. A refused plan says nothing about a faster one of another form. Not solved by this: a skipped plan of hard_gelu_16 gives 996 FPS when the cluster search goes on long enough, but the automatic build stops after 12 divisions, refuses it and stays at 715. Since rule 350 the automatic build finds it.
- **343 Two banks.** A 32 KB memory block serves two accesses per step, one to the even and one to the odd words. Reads go first and a writing controller waits as a whole. A reader with an even address step stays on one bank and can lock a writer out.
- **344** Program bit 3.12 selects the second write generator, as 3.13 does for reading.
- **347 How programs move addresses.** A carry reaches only the loop directly behind the one that turned over. Addresses count modulo 32 blocks. Bit 3.22 moves the address stream of one read generator, the one named by 3.13. A word that gives a row back and waits for the next one gives back first, then waits.

## Why one file is fast and another is slow (rules 350 to 361)

A file is as fast as its slowest layer. A layer is slow because of ONE demand that its units cannot share, and every way of cutting a layer divides only some of these demands:

| Way to cut a layer | Multiplying | Reading the input | Writing the result | Weight memory |
|---|---|---|---|---|
| More units | divided | same | same | same |
| By outputs | divided | **same** (every piece reads the whole input) | divided | divided once, no copies |
| Along the width | divided | divided | divided | **one more copy of all weights per piece** |
| By outputs and width | divided | divided | divided | one copy per width piece only |
| Row lanes (depthwise) by channels | divided | divided | divided | divided; pieces of fewer than 8 channels are allowed (356) |

So the right cut follows from what the layer waits for. More units do not help a layer that waits for its input; cutting by outputs does not either.

- **356** When a layer has no form as fast as the target, no search can reach the target. First compare the fastest form of every layer with the target, then search.
- **357** Layers with many inputs wait for reading. Cut them by outputs *and* width.
- **361** Wide 16-bit layers run out of memory blocks: 256 -> 256 channels, 3x3: 200 blocks in five width pieces, 104 in two by three pieces, same units and same speed target.

**Placing.** The plan with the fewest units is often the hardest to place:

- **359** Pieces that the next layer reads directly must stand in its cluster. A joining layer behind a cut layer costs about one unit and makes the clusters nearly independent.
- **360** Collect 16-bit pieces in threes. Five pieces behind one collector must all stand in its cluster, of three only one must.
- **350** When good plans are refused, the thriftiest ones get every division into clusters (`OWN_DEEP`).

The planner now searches over the joins: it starts with a joining layer behind every cut layer, keeps the plans that could be placed, and changes joins, speed target and division (`OWN_EVO` = number of generations, 0 = off). All forms are exact, so the output stays the same.

**How well it predicts.** Files of this compiler: 9 of 9 within 0.1 % of the chip. Files of the vendor's compiler: more than 50 of 61 within 1 %. Not explained yet: bott_s_8 and largek_s_8 (the chip is 8 % slower than simulated), hard_dw7_8 and res_t_8 (about 2 %), hard_convT_8 (1.5 % the other way), and invres_s_16, where the decoding of the file itself is in doubt. So the model of the hardware is good, but not complete.

## Results

One chip, same network and same quantization, output bytes identical to those of the vendor's file (0 differ), `hw_only` mode. Small synthetic test networks, compiled automatically unless noted. The division into clusters is a search with time limits: res_t_8 came out as 11,417 in one automatic build and 10,269 in another. The repair loop, started from the slower build, reached 11,418.

| Network | Vendor's compiler, FPS | This compiler, FPS |
|---|---|---|
| res_t_8 | 9,227 | 10,269 to 11,417 |
| xf_t_8 | 9,194 | 9,950 |
| invres_s_8 | 5,182 | 5,211 |
| hyb_s_8 | 8,975 | 9,108 |
| bott_s_8 | 3,721 | 6,795 |
| hard_se_global_8 | 7,810 | 9,192 |
| dws_t_mix | 6,647 | 7,690 |
| unet_m_8 | 479 | 644 |
| hyb_m_8 | 741 | 776 |
| dense_m_8 | 932 | 1,010 |
| dws_m_mix | 387 | 574 |
| dense_m_16 | 121 | 134 |
| largek_s_8 | 4,146 | 7,584 |
| hard_gelu_16 | 925 | 996 |
| plain_m_8 (speed target chosen by hand) | 2,544 | 2,797 |
| plain_m_16 (speed target chosen by hand) | 455 | 499 |
| res_s_16 | 307 | 395 |
| unet_m_mix | 153 | 168 |

Still slower than the vendor's file:

| Network | Vendor's compiler, FPS | This compiler, FPS |
|---|---|---|
| det_s_8 | 3,596 | 2,980 |
| det_m_8 | 314 | 207 |
| largek_l_8 | 280 | 273 |
| det_m_16 | 38.5 | 19.5 |
| fpn_m_mix | 173 | 14.4 |
