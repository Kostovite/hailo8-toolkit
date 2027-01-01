"""add8.py: 8-bit add of two maps, calculated.  Per word of 8 pixels: load map 1 with the bias, add map 2, write.  The bias address steps once per 4 channels (store of 1,024 values: at most 1,024 channels with biases of their own).
The learned library has no program for one word per row with more than 8 channels, two words with more than 16 and for 9 to 16 channels at most widths (RULES 103.115); where it has one, the executed words are the same (addchk.py)"""
from se import r, lpl, lp, HEAD, Z, up
A, M, O, OC, OE, S = r(0x108000, 0xb0000800, 0x8a00), r(0x188000, 0x90000800, 0xa800), r(0x200, 0x10800000, 0x420), r(0x300200, 0x10800000, 0x421), r(0x300200, 0x10800000, 0x429), r(4, 0x10000000)
ON = True
def can(x, I, O_): return x.op == "ew_add" and x.bits == "a8_w8_a8" and 8 <= x.o <= 1024 and x.o % 8 == 0 and x.c == x.o and not any(b["p"] for b in (*I, *O_)) and not getattr(x, "tr", 0) and not getattr(x, "sd", None)
def tree(x):
    W, G = up(x.w, 8), x.o // 4; ch = lambda *e: (*lpl(W - 1, (A, M, O), (A, M, O)), A, M, *e); four = lambda *e: (*lp(3, *ch(OC)), *ch(*e))
    return (Z, *lp(16, Z), *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, *lp(G - 1, *four(S, OC)), *four(OE, S), r(0x40000, 0, 0x80000), Z, r(0xc0000, 0, 0x2000), *lp(8, r(0x1000, 0, 0x40000)), Z), Z)
def tables(x, I, O_):
    W, c = up(x.w, 8), x.o; one = 0x1010001; o = O_[0]
    rd = lambda b: {1: 4095, 3: W - 1, 5: W * (c - 1), 9: (b["n"] - 1) * b["S"], 15: 2, 16: 2, 17: 2, 26: W, 27: 1, 28: 1, 29: W, 33: b["S"], 39: 3956}
    T = {0: {0: 1, 1: 1, 5: 3, 25: 4, **{i: one for i in (*range(9, 17), *range(29, 37))}}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0x8000: rd(I[0]), 0x9000: rd(I[1]), 0xa000: {1: 4095, 2: W * c - 1, 9: (o["n"] - 1) * o["S"], 26: 1, 33: o["S"]},
         0xb000: {1: 4095}, 0xd000: {1: 4095, 3: 1, 4: 2 * (c - 1), 15: 2, 26: 1, 27: 1, 28: 2}, 0xe000: {0: 1024 - c, 1: 4095, 2: c - 4, 26: 4}}
    return T
def lists(x, I, O):
    import kcol; T = tables(x, I, O); L = kcol.lists(T); L[0x9000] = [None] + [T[0x9000].get(j, 0) for j in range(1, 44)]; return L
