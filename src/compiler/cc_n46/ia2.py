"""ia2.py: Multi-IA (ia = 2) spatial 2-strip parallelism for 8-bit 3x3 stride-1 convolutions (RULES 282).
Calculated from first principles: IA0 feeds SC[0..n/2-1] (strip 0), IA1 feeds SC[n/2..n-1] (strip 1),
with duplicated weights (WT = W1 + W1) and symmetric w2 bit encoding (IA0: 0x20/<<1/0x2000/0x200; IA1: 0x40/<<3/0x4000/0x400).
Env switch: OWN_IA2=0 disables; default on (1)."""
import os
import wcol, lib2, tabs, num

ON = lambda: os.environ.get("OWN_IA2", "1") != "0"
COL_ON = lambda: os.environ.get("OWN_IA2_COL", "1") != "0"


def _lp(n, body):
    """Exact hardware loop node (never unrolls SAVE2/LOAD_SAV/ROW_OUT/STORE!)."""
    body = tuple(body)
    return () if n < 1 else body if n == 1 else (("l", n, body),)


def _can_col2(x, n_tot, G):
    """True when 11-step 2-IA col mode (SC=0x2f028, 3x faster than re-read) applies."""
    if not COL_ON() or G != 1 or len(x.inp) not in (1, 2):
        return False
    if num.i0(x.P.get("zero_point_in", 0)) != 0:
        return False
    _, _, _, _, _, rem = _geom(x)
    if rem != 8:
        return False
    n_per = n_tot // 2
    O8 = up(x.o, 8)
    if O8 != n_per:
        return False
    # Needs 48 words (768 B) of SC RAM for 3 rolling partial-sum rows + bias
    wb = up(128 + 8 * x.c * 9, 64) * 64
    return wb <= 0x4000 - 48 * 16


def _col2_tree(x, n_tot):
    """100% calculated 11-step 2-IA col program tree (G=1, R=1, rem=8, zp_in==0, 1 or 2 inputs)."""
    _, _, _, left_pad, right_pad, _ = _geom(x)
    h, c = x.h, x.c
    fu = len(x.inp) == 2
    RDW = rd(WORD)
    B_TOG = r(0, 0, 0x20000)
    t0_rd, t0_w2, t0_fe = (0, 0x2200, 0) if left_pad else (RDW, 0x2000, FETCH)
    t3_rd, t3_w2, t3_fe = (0, 0x447c, 0) if right_pad else (RDW, 0x407c, FETCH)

    LOAD0 = (
        r(0, 0, 0x20), r(0, 0x1100, 0), r(0, 0x20000880, 0x808002),
        r(4, TAKE, 0x220), r(4, 0, 0x220),
    ) + ((("l", 2, (r(0, 0, 0x800000),)),) if fu else (r(0, 0, 0x800000),))
    LOAD_SKIP_CORE = (
        _lp(n_tot, (
            ("l", 8, (r(0, 0, 0x20), ("l", 2, (r(0, 0x90001800, 0xa80a),)), r(0, 0x10000000, 0xa00a))),
            r(0x88000, 0x10000000, 0xa02b),
        ))
    ) if fu else ()
    LOAD_SKIP_TOP = (LOAD_SKIP_CORE + (("l", 2, (r(0x40, 0x10000000, 0),)), DOT)) if fu else ()
    LOAD_SKIP_ROW = (LOAD_SKIP_CORE + (r(0x40, 0x10000000, 0), DOT)) if fu else ()
    LOAD_SAV = _lp(2, (r(0, 0x1100, 0), r(0, 0x20000880, 0x8002), r(8, TAKE, 0x220), r(8, 0, 0x220)))
    SAVE2 = _lp(2, (r(14, 0, 0), r(0, 0, 0x120), r(8, 0, 0x120))) + (r(8, 0, 0),)
    PRE0 = (
        r(t0_rd, t0_w2, t0_fe),
        r(RDW,   0x6026, FETCH),
        r(RDW,   0x607e, FETCH),
        r(t3_rd, t3_w2, t3_fe),
        r(0,     0x0070, 0),
        r(WT,    0x20000040, 0x8000),
        r(8, TAKE, 0x220), r(8, 0, 0x220),
        DOT,
        ("l", 2, (r(WT, 0x20000000, 0x8000),)),
        r(8, 0, 0x220),
    )
    BODY = (
        DOT,
        r(WT, 0x0060, MUL),
        r(WT, TAKE, MUL),
        r(WT, 0, MUL),
        r(WT, 0x0060, MUL),
        r(WT | t0_rd, TAKE | t0_w2, MUL | t0_fe),
        r(WT | RDW,   0x6026,       MUL | FETCH),
        r(WT | RDW,   0x607e,       MUL | FETCH),
        r(t3_rd,      t3_w2,        t3_fe),
        r(0,          0x0070,       0),
        r(WT,         TAKE | 0x0040, MUL),
    )
    TAIL_BASE = _lp(2, (r(WT, 0, MUL), r(WT, 0x0060, MUL), r(WT, TAKE, MUL)))
    TAIL_NO_OUT = TAIL_BASE + (r(WT, 0, MUL), r(WT, 0x0060, MUL), DOT, r(0, 0, 0x20))
    TAIL_WITH_OUT = TAIL_BASE + (r(WT, 0, MUL), r(WT, 0x0060, MUL, 2))
    STORE = _lp(n_tot, (("l", 7, (DOT,)), OUT)) + (OUTB,)
    ROW_REL = (DOT, r(0x28000, 0, 0), r(0x40000, 0, 0x80000))
    ROW_REL_FU = (DOT, r(0x28000, 0, 0), r(0x40000, 0, 0x80000), DOT, B_TOG, ROWIN, B_TOG)
    ROW_OUT = (DOT,) + _lp(8, (ROWOUT,)) + (DOT,)

    if not fu:
        row_top = LOAD0 + LOAD_SAV + (DOT, r(0, 0, 0x20), DOT, r(0, 0, 0x20)) + SAVE2
        row_0   = (r(0, 0, 0, 4), DOT, ("l", 2, (DOT,))) + LOAD0 + PRE0 + _lp(c - 1, BODY) + TAIL_NO_OUT + SAVE2 + ROW_REL
        row_mid = (r(0, 0, 0, 4), DOT, ("l", 2, (DOT,))) + LOAD0 + PRE0 + _lp(c - 1, BODY) + TAIL_WITH_OUT + STORE + SAVE2 + ROW_REL + ROW_OUT
        row_bot = (DOT,) + LOAD_SAV + (DOT, r(0, 0, 0x20, 2)) + STORE + SAVE2 + (("l", 2, (DOT,)), DOT) + ROW_OUT
        return (DOT, ("l", 16, (DOT,)), r(0, 0, 0xa0), ("l", 2, (r(0x14),))) + row_top + row_0 + _lp(h - 1, row_mid) + row_bot + (DOT, r(0x14))
    else:
        # Fused-add col: in1 (skip-add) is read 1 row ahead during LOAD0+LOAD_SKIP (row_top=y0, row_0=y1, row_mid=y2..y_{h-1}, row_last=none!)
        row_top  = (r(0, 0, 0x20000, 4), DOT, ("l", 2, (DOT,))) + LOAD0 + LOAD_SKIP_TOP + LOAD_SAV + (DOT, r(0, 0, 0x20), DOT, r(0, 0, 0x20)) + SAVE2 + (DOT, ROWIN, DOT)
        row_0    = (r(0, 0, 0x20000, 4), DOT, DOT, r(0, 0, 0x20000, 4), DOT, DOT, ("l", 2, (B_TOG,))) + LOAD0 + LOAD_SKIP_ROW + PRE0 + _lp(c - 1, BODY) + TAIL_NO_OUT + SAVE2 + ROW_REL_FU
        row_mid  = (r(0, 0, 0, 4), DOT, DOT, r(0, 0, 0x20000, 4), DOT, DOT, ("l", 2, (B_TOG,))) + LOAD0 + LOAD_SKIP_ROW + PRE0 + _lp(c - 1, BODY) + TAIL_WITH_OUT + STORE + SAVE2 + ROW_REL_FU + ROW_OUT
        row_last = (r(0, 0, 0, 4), DOT, DOT) + PRE0 + _lp(c - 1, BODY) + TAIL_WITH_OUT + STORE + SAVE2 + ROW_REL + ROW_OUT
        row_bot  = (DOT,) + LOAD_SAV + (DOT, r(0, 0, 0x20, 2)) + STORE + SAVE2 + (("l", 2, (DOT,)), DOT) + ROW_OUT
        return (DOT, ("l", 16, (DOT,)), r(0, 0, 0xa0), r(0x14)) + row_top + row_0 + _lp(h - 2, row_mid) + row_last + row_bot + (DOT, r(0x14))


def _col2_tables(x, I, O, n_tot, boff):
    W_in, v0, x0, left_pad, right_pad, _ = _geom(x)
    S_in, S_out = I[0]["S"], O[0]["S"]
    fu = len(x.inp) == 2
    nf = 2 + (0 if left_pad else 1) + (0 if right_pad else 1)
    H0 = tabs.head(O, x.o, n_tot, [0] * len(O))
    H0[2] = 2048 - 48
    if fu:
        H0[5] = 2
        H0[6] = 1
        H0[25] = 4
        H0[38] = 0
        H0[49] = 16
    T = {
        0: H0,
        0xcc: [0] * 20,
        0x120: tabs.tab({3: 2, 59: 3871, 62: 0xff800}, 65),
        0x8000: tabs.tab({0: x0, 1: 4095, 2: nf - 1, 3: (x.c - 1) * W_in, 9: (I[0]["n"] - 1) * S_in,
                          15: 2, 26: 1, 27: W_in, 33: S_in}, 44),
        0xa000: tabs.tab({1: 4095, 2: (x.o - 1) * 2, 3: 1, 11: (O[0]["n"] - 1) * S_out,
                          15: 2, 16: 2, 17: 2, 26: 2, 27: 1, 28: x.o * 2, 29: 2, 35: S_out}, 44),
        0xb000: tabs.tab({1: 4095}, 44),
        0xd000: tabs.tab({1: 4095, 3: x.c * 9 - 1, 27: 1}, 39),
        0xe000: tabs.tab({1: 4095, 2: 4, 3: 12, 6: boff, 16: 2, 26: 4, 27: 4, 28: 16, 30: boff,
                          39: 0xf91, 40: 0xfee, 41: 1}, 42),
    }
    if fu:
        S_in2 = I[1]["S"]
        T[0x9000] = tabs.tab({0: v0, 1: 4095, 2: (x.o - 1) * W_in, 3: 1, 6: (I[1]["n"] - 1) * S_in2,
                              15: 2, 16: 2, 17: 2, 18: 2, 26: W_in, 27: 1, 28: x.o * W_in, 29: 2, 30: S_in2}, 44)
    return T

SHC = {1: 0, 2: 1, 6: 2, 8: 3}
SHV = {0: 1, 1: 2, 2: 6, 3: 8}
rd, WT, FETCH, TAKE, MUL = wcol.rd, wcol.WT, wcol.FETCH, wcol.TAKE, wcol.MUL
WORD, CHAN, ROW = wcol.WORD, wcol.CHAN, wcol.ROW
r, DOT, up, many, times, runs, loops, go, short = (
    wcol.r, wcol.DOT, wcol.up, wcol.many, wcol.times, wcol.runs, wcol.loops, wcol.go, wcol.short
)
OUT, OUTB, ROWIN, ROWOUT = wcol.OUT, wcol.OUTB, wcol.ROWIN, wcol.ROWOUT
Z, XL, LD, NEXTSUM = wcol.Z, wcol.XL, wcol.LD, wcol.NEXTSUM


def _enc_sh(s0, s1):
    w2 = 0
    if s0:
        w2 |= 0x20 | (SHC[s0] << 1)
    if s1:
        w2 |= 0x40 | (SHC[s1] << 3)
    return w2


def cell2(left_pad, right_pad, rem=8, G=1):
    """Build 2-IA cell instructions for one channel of one kernel row (3x3, s=1, V=2 strips).
    left_pad: strip s-1 is left-edge zero padding (v0 == 0).
    right_pad: strip s2 is right-edge zero padding (v0 + 2 >= W_in).
    rem: valid pixels in strip 1 (1..8).
    G: output groups per round (>= 1).
    """
    # Build (s0, s1, ld0, ld1, fetch, take, mul) list
    # ld0/ld1 in {None, 'w', 'p'}
    steps = []
    # t0: load s-1 into IA0 (or left zero-pad)
    steps.append((0, 0, "p" if left_pad else "w", None, not left_pad, False, False))
    # t1: IA0<<8; load s0 into IA0 & IA1
    steps.append((8, 0, "w", "w", True, False, False))
    # t2: IA0<<8, IA1<<8; load s1 into IA0 & IA1
    steps.append((8, 8, "w", "w", True, False, False))
    if rem == 8:
        # t3: IA0<<6, IA1<<8; load s2 into IA1 (or right zero-pad)
        steps.append((6, 8, None, "p" if right_pad else "w", not right_pad, False, False))
        # t4: IA0<<1 (col0 ready!), IA1<<6
        steps.append((1, 6, None, None, False, False, False))
        # t5: IA1<<1 (col0 ready!), TAKE + MUL col 0
        steps.append((0, 1, None, None, False, True, True))
    else:
        # Partial right edge (1 <= rem <= 7): after t2, IA1 has s0 at [8..15], s1 at [16..23].
        # Shift IA1 by rem and zero-pad [16..23] to overwrite s1[rem..7] with padding!
        # Total IA1 shift needed from t2 to col0 is 15 (8 + 6 + 1).
        t_pre = list(wcol.turns(rem, 8))
        t_post = list(wcol.turns(15 - rem, 8))
        # IA0 needs total shift 7 (6 + 1) from t2 to col0.
        t0_all = [6, 1]
        # Align IA1's pre-pad + post-pad shifts with IA0's shifts
        ia1_ops = [(s, "p" if i == len(t_pre) - 1 else None) for i, s in enumerate(t_pre)] + [(s, None) for s in t_post]
        # Pad shorter list at the front so both finish together at TAKE col0
        while len(t0_all) < len(ia1_ops):
            t0_all.insert(0, 0)
        while len(ia1_ops) < len(t0_all):
            ia1_ops.insert(0, (0, None))
        for idx, (s0, (s1, ld1)) in enumerate(zip(t0_all, ia1_ops)):
            is_last = idx == len(ia1_ops) - 1
            steps.append((s0, s1, None, ld1, False, is_last, is_last))
    # Remaining G-1 muls for col 0
    for _ in range(G - 1):
        steps.append((0, 0, None, None, False, False, True))
    # col 1 and col 2
    for _ in range(2):
        steps.append((1, 1, None, None, False, True, True))
        for _ in range(G - 1):
            steps.append((0, 0, None, None, False, False, True))

    # Assign address generator ops (rd(WORD), rd(WORD, 1), rd(CHAN))
    nf = sum(1 for st in steps if st[4])
    f = 0
    todo = []
    out = []
    for s0, s1, ld0, ld1, fetch, take, mul in steps:
        w1 = w2 = w3 = 0
        w2 |= _enc_sh(s0, s1)
        if ld0 == "w":
            w2 |= 0x2000
        elif ld0 == "p":
            w2 |= 0x2200
        if ld1 == "w":
            w2 |= 0x4000
        elif ld1 == "p":
            w2 |= 0x4400
        if fetch:
            w3 |= FETCH
            f += 1
            if f < nf:
                w1 |= rd(WORD)
            else:
                todo = [rd(WORD, 1)] * (nf - 1) + [rd(CHAN)]
        if not (w1 & (0x1f << 14)) and todo:
            w1 |= todo.pop(0)
        if take:
            w2 |= TAKE
        if mul:
            w1 |= WT
            w3 |= MUL
        out.append(r(w1, w2, w3))
    for m in todo:
        out.append(r(m))
    return tuple(out)


def sim2(insns, left_pad, right_pad, rem=8, G=1):
    """Simulate a 2-IA cell on two 24-pixel rings; asserts exact col0, col1, col2 on BOTH IA0 and IA1."""
    r0, r1 = [None] * 24, [None] * 24
    # Stream of fetched strips: s-1 (if not left_pad), s0, s1, s2 (if not right_pad and rem == 8)
    f_idx = 0 if not left_pad else 1
    seen = []
    mul_cnt = 0
    for _, _, (w1, w2, w3) in insns:
        if w2 & 0x20:
            s0 = SHV[(w2 >> 1) & 3]
            r0 = r0[s0:] + r0[:s0]
        if w2 & 0x40:
            s1 = SHV[(w2 >> 3) & 3]
            r1 = r1[s1:] + r1[:s1]
        data = None
        if w3 & FETCH:
            # f_idx: 0 -> s-1 ([-8..-1]), 1 -> s0 ([0..7]), 2 -> s1 ([8..15]), 3 -> s2 ([16..23])
            base = 8 * (f_idx - 1)
            data = [base + i if (not right_pad or (base + i) < 8 + rem) else -99 for i in range(8)]
            f_idx += 1
        if w2 & 0x2000:
            r0[16:24] = [-1] * 8 if (w2 & 0x0200) else list(data)
        if w2 & 0x4000:
            r1[16:24] = [-1] * 8 if (w2 & 0x0400) else list(data)
        if w2 & TAKE:
            seen.append((list(r0[:8]), list(r1[:8])))
        if w3 & MUL:
            mul_cnt += 1
    assert mul_cnt == 3 * G, f"mul_cnt {mul_cnt} != {3 * G}"
    assert len(seen) == 3, f"takes {len(seen)} != 3"
    for col in range(3):
        exp0 = [(-1 if (col - 1 + i < 0 and left_pad) else col - 1 + i) for i in range(8)]
        exp1 = [
            (-1 if (8 + col - 1 + i >= 8 + rem and (right_pad or rem < 8)) else 8 + col - 1 + i)
            for i in range(rem)
        ]
        assert seen[col][0] == exp0, f"IA0 col={col} got {seen[col][0]} != {exp0}"
        assert seen[col][1][:rem] == exp1, f"IA1 col={col} got {seen[col][1][:rem]} != {exp1}"
    return True


def can(x):
    """True when layer x can use our calculated 2-IA 3x3 stride-1 writer."""
    if len(x.inp) == 2 and num.i0(x.P.get("elementwise_addition/feed_repeat", 1)) != 4: return False   # the programs below feed the second input 4 times; another count gave a wrong strength without a message (RULES 303)
    if not ON():
        return False
    if x.op != "conv" or x.bits != "a8_w8_a8" or x.k != 3 or x.kw != 3 or x.s != 1 or x.sw != 1:
        return False
    if int(getattr(x, "groups", 1) or 1) != 1 or len(x.inp) not in (1, 2):
        return False
    if getattr(x, "tr", 0) or getattr(x, "ex", None) or getattr(x, "gr", 0):
        return False
    # 2-strip width pieces (9 <= wo <= 16) or full 2-strip layers
    if not (9 <= x.wo <= 16):
        return False
    # Must be standard padding (h == ho, w == wo for full or sd piece)
    if x.h != x.ho:
        return False
    if getattr(x, "sd", None):
        if "WF" not in x.sd or "v0" not in x.sd or "x0" not in x.sd:
            return False
    else:
        if x.w != x.wo:
            return False
    return True


def _geom(x):
    sd = getattr(x, "sd", None)
    if sd:
        W_in = sd["WF"]
        v0 = sd["v0"]
        x0 = sd["x0"]
    else:
        W_in = up(x.w, 8)
        v0 = 0
        x0 = 0
    left_pad = v0 == 0
    right_pad = v0 + 2 >= W_in
    rem = x.wo - 8  # 1..8
    return W_in, v0, x0, left_pad, right_pad, rem


def variants(x, l3room):
    """Yield (est_steps, n_tot, ('ia2', G, 0)) for valid 2-IA configs (n_tot = 2*n_per in {2,4,6,8})."""
    if not can(x):
        return
    O8 = up(x.o, 8)
    _, _, _, lp, rp, rem = _geom(x)
    for n_per in range(1, 5):
        n_tot = 2 * n_per
        if n_per > O8:
            continue
        for G in range(1, 9):
            if G > 1 and n_per * G >= O8 + n_per:
                continue
            R = up(O8, n_per * G)
            if n_per * G * R != O8: continue   # the store loop always writes 8*n_per*G*R channels: 72 into a row of 64 overwrote good values without a message (RULES 315)
            # Check weight memory fits in 16 KB SC RAM (16*8*G*R bias + 8*G*R*c*9 weights)
            o1 = 8 * G * R
            wb = up(16 * o1 + o1 * x.c * 9, 64) * 64
            if wb > 0x4000:
                continue
            if _can_col2(x, n_tot, G):
                est = x.ho * (x.c * 11 + 8 * n_tot + 50)
            else:
                c_len = len(cell2(lp, rp, rem, G))
                est = x.ho * R * (3 * x.c * c_len + 8 * G * n_tot + 30)
            yield est, n_tot, ("ia2", G, 0)


def tree(x, n_ring, n_tot, G):
    """Build 2-IA LCU program tree for 3x3 stride-1 conv (2 strips simultaneously, 1 or 2 inputs)."""
    h, ho, c = x.h, x.ho, x.c
    fu = len(x.inp) == 2
    n_per = n_tot // 2
    O8 = up(x.o, 8)
    R = up(O8, n_per * G)
    _, _, _, lp, rp, rem = _geom(x)
    cx = cell2(lp, rp, rem, G)
    Z1 = r(0, 0x1100, 0)   # aligner 1: ring and last number := 0 (Z does the same to aligner 0 with 0x880). Without it the second strip gets the last second-input value of the row before added to all its channels (RULES 312)
    LOAD = (DOT,) + sum(((Z1, Z, XL, LD) for _ in range(G)), ()) + (DOT,)
    B_TOG = r(0, 0, 0x20000)
    ADD2 = (
        DOT,
        B_TOG, DOT, r(0, 0, 0, 4), DOT, B_TOG,  # wait for input 1 row (H[6]) via bank toggle
        ("l", 2, (r(0, 0, 0x800000),)),
        ("l", n_tot, (
            ("l", 8 * G, (
                r(0, 0, 0x20),
                ("l", 2, (r(0, 0x90001800, 0xa80a),)),
                r(0, 0x10000000, 0xa00a),
            )),
            r(0x88000, 0x10000000, 0xa02b),
        )),
        ("l", 2, (r(0x40, 0x10000000, 0),)),
        DOT,
        B_TOG, DOT, ROWIN, DOT, B_TOG,          # release input 1 row (H[6]) after reading! (0x9000 auto-wraps via 15..18:2)
    ) if fu else ()
    STORE = (DOT,) * 4 + sum(((("l", 8 * G - 2, (OUT,)), OUT, OUTB) for _ in range(n_tot)), ()) + (DOT,)

    def walk(y):
        rows = [y - 1 + k for k in range(3)]
        b = ()
        chans = many(c, cx)
        for inn, m in runs([0 <= q < h for q in rows]):
            if inn:
                b += (("l", m, (DOT,) + chans + go(ROW, 1)),) if m > 1 else (DOT,) + chans + go(ROW, 1)
            else:
                b += (DOT, r(0, 0x1e00, 0), r(WT, TAKE, MUL)) + times(m * 3 * G * c - 1, r(WT, 0, MUL))
            b += (DOT,)
        Y = [q for q in rows if 0 <= q < h]
        return b + go(ROW, short(-len(Y), n_ring))

    out = []
    got = 0
    for y in range(ho):
        want = min(y + 1, h - 1) + 1 if y < ho - 1 else h
        b = ()
        for _ in range(want - got):
            b += (r(0, 0, 0, 4), DOT, DOT, ROWIN)
        got = max(got, want)
        b += (DOT,) * 6
        nxt = 2 if y == ho - 1 else (1 if y >= 1 else 0)
        rnd = loops([LOAD + walk(y) + ADD2 + STORE] * R)
        out.append(b + rnd + go(ROW, nxt) + (DOT,) * 7 + (ROWOUT, ("l", 7, (DOT,)), DOT, r(sy=2), DOT))
    top = (r(NEXTSUM),)
    return (DOT, ("l", 16, (DOT,)), r(0, 0, 0xa0), DOT) + top + loops(out) + (DOT,) + top + (DOT,)


def tables(x, I, O, n_tot, G, boff):
    n_per = n_tot // 2
    fu = len(x.inp) == 2
    O8 = up(x.o, 8)
    R = up(O8, n_per * G)
    W_in, v0, x0, _, _, _ = _geom(x)
    S_in, S_out = I[0]["S"], O[0]["S"]
    H0 = tabs.head(O, x.o, n_tot, [0] * len(O))
    H0[2] = 2048 - 16 * G * R
    if fu:
        H0[5] = 1
        H0[6] = 2
        H0[25] = 4
        H0[38] = 0
        H0[49] = 16
    u_per = 8 * G * n_per
    if R == 1:
        a0 = {1: 4095, 2: (x.o - 1) * 2, 3: 1, 11: (O[0]["n"] - 1) * S_out, 15: 2, 16: 2, 17: 2,
              26: 2, 27: 1, 28: x.o * 2, 29: 2, 35: S_out}
    else:
        a0 = {1: 4095, 2: (u_per - 1) * 2, 3: 1, 4: (R - 1) * u_per * 2, 11: (O[0]["n"] - 1) * S_out,
              15: 2, 16: 2, 17: 2, 26: 2, 27: 1, 28: u_per * 2, 29: 2, 35: S_out}
    T = {
        0: H0,
        0xcc: [0] * 20,
        0x120: tabs.tab({3: 2, 59: 3871, 62: 0xff800}, 65),
        0x8000: tabs.tab({0: x0, 1: 4095, 2: W_in - 1, 3: (x.c - 1) * W_in, 4: (I[0]["n"] - 1) * S_in,
                          26: 1, 27: W_in, 28: S_in}, 44),
        0xa000: tabs.tab(a0, 44),
        0xb000: tabs.tab({1: 4095}, 44),
        0xd000: tabs.tab({1: 4095, 3: x.c * 9 * G * R - 1, 27: 1}, 39),
        0xe000: tabs.tab({1: 4095, 2: 8 * G * R - 4, 6: boff, 26: 4, 30: boff}, 42),
    }
    if fu:
        S_in2 = I[1]["S"]
        t9 = {0: v0, 1: 4095, 2: (u_per - 1) * W_in, 3: 1, 6: (I[1]["n"] - 1) * S_in2,
              15: 2, 16: 2, 17: 2, 18: 2, 26: W_in, 27: 1, 28: u_per * W_in, 29: 2, 30: S_in2}
        if R > 1:
            t9[4] = (R - 1) * u_per * W_in
        T[0x9000] = tabs.tab(t9, 44)
    return T


def ready(x, I, O, n_tot, v):
    if any(b["p"] for b in I + O):
        raise KeyError("ia2: full rows only")
    G = v[1]
    n_per = n_tot // 2
    O8 = up(x.o, 8)
    R = up(O8, n_per * G)
    if _can_col2(x, n_tot, G):
        if I[0]["n"] < 2:
            raise KeyError("ia2: col2 input ring < 2 rows")
        W1 = num.wt("conv", x.P, n_per, "col", 1)
        boff = (0x4000 - max(map(len, W1))) // 16
        if boff < 0x30:
            raise KeyError("ia2: col2 weights > SC RAM")
        return _col2_tree(x, n_tot), _col2_tables(x, I, O, n_tot, boff)
    if I[0]["n"] < 4:
        raise KeyError("ia2: input ring < 4 rows")
    if R > 1 and (O8 % (n_per * G)) != 0:
        raise KeyError("ia2: uneven rounds not yet supported")
    t = tree(x, I[0]["n"], n_tot, G)
    P = x.P
    W1 = num.wt("conv", P, n_per, "kc", G)
    if max(map(len, W1)) > 0x4000:
        raise KeyError("ia2: weights > 16 KB")
    boff = (0x4000 - max(map(len, W1))) // 16
    L = tables(x, I, O, n_tot, G, boff)
    return t, L


def content(x, I, O, n_tot, v):
    G = v[1]
    n_per = n_tot // 2
    t, L = ready(x, I, O, n_tot, v)
    p, lab, _ = lib2.encode(t)
    L[0xcc] = lab + [0] * (20 - len(lab))
    P = x.P
    i0 = num.i0
    sh = i0(P["output_stage/mult_shift"])
    is_col = _can_col2(x, n_tot, G)
    W1 = num.wt("conv", P, n_per, "col" if is_col else "kc", G)
    ia_cfg = [0, 1 << sh, i0(P["zero_point_in"]), 0, 0, 0]
    sc_cfg = [0x2f000 | (0x20 if is_col else (G - 1) << 4) | (sh - 1) << 2,
              i0(P["elementwise_addition/input_factor"]) if len(x.inp) == 2 else 0,
              0, 0, 0, 0, 0]
    lane = num.lane(P)
    lane[42] = int(bool(x.qp.get("signed_output")))
    _, v0, x0, _, _, _ = _geom(x)
    return dict(L=L, PROG=p, x0=(x0, v0), IA=[ia_cfg, ia_cfg], APU=[lane], SC=[sc_cfg] * n_tot, WT=W1 + W1)


if __name__ == "__main__":
    # Self-test 2-ring simulator across ALL edge combinations, rem=1..8, and G=1..4!
    cnt = 0
    for lp in (False, True):
        for rp in (False, True):
            for rem in (range(1, 9) if rp else (8,)):
                for G in (1, 2, 4):
                    ins = cell2(lp, rp, rem, G)
                    sim2(ins, lp, rp, rem, G)
                    cnt += 1
    print(f"ia2.py self-test PASSED: {cnt}/{cnt} cell configs exact on both IA0 and IA1!")
