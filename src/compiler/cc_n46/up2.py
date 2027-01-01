"""up2.py: nearest neighbour resize by 2, whole layer by formula from stock files (lab/rules/up2chk.py compares every sample), 8 and 16 bit, every width and channel count.
Every input row is written twice. A channel = the strips of the row one behind the other: fetch, store the low half doubled, store the high half doubled; the last high half only if the output has an even number of strips."""
from w16 import r, DOT, lpn, up
import kcol
WAIT = lpn(8, (r(0, 0x1000, 0, 0x40000),))
F8 = (r(0, 0, 0x2020, 0x800), r(2, 0, 0x20, 0)); LO8 = r(0, 0x8000, 0x80000024, 0x8032); HI8 = r(0, 0x200, 0x90800026, 0x843a); NX8 = r(0, 0x200, 0x10802000, 0xc28)
F16 = r(2, 0x100000, 0x80000800, 0x8810); LO16 = r(0, 0x108000, 0x80000022, 0x8020); HI16 = r(0, 0x200, 0x10800000, 0x429); NX16 = r(2, 0x100200, 0x90800800, 0x8c31); END16 = r(0, 0x200, 0x10800000, 0x421)
def tree(h, w, c, wide):
    s = 4 if wide else 8; V = up(w, s); even = up(2 * w, s) % 2 == 0
    if wide: ch = (DOT, F16) + lpn(V - 1, (LO16, HI16, NX16)) + (LO16,) + ((END16,) if even else ()); end = END16 if even else r(0, 0x200, 0x10800000, 0x420)
    else: ch = (DOT, r(0, 0, 0x2000, 0x800)) + F8 + lpn(V - 1, (LO8, HI8, NX8) + F8) + (LO8,) + ((HI8,) if even else ()); end = r(0, 0x200, 0x10800000, 0x428)
    return (DOT,) + lpn(16, (DOT,)) + lpn(h, (r(4, 0, 0, 0xa0), DOT) + lpn(2, lpn(c, ch) + (end,) + WAIT + (DOT,)) + (DOT, r(0, 0x40000, 0, 0x80000))) + (DOT,)
def tables(w, c, wide, I, O):
    s = 4 if wide else 8; R = lambda b: {9: (b["n"] - 1) * b["S"], 33: b["S"]}
    return {0: {0: 1, 1: 1, **({2: 2} if wide else {}), 4: 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0x8000: {1: 0xfff, 2: up(w, s) * c - 1, 26: 1, **R(I[0])}, 0xa000: {1: 0xfff, 2: up(2 * w, s) * c - 1, 26: 1, **R(O[0])},
            0xd000: {1: 0xfff, 2: 1, 26: 1}, 0xe000: {1: 0xfff}}
def mine(x): return x.op == "resize" and (x.ho, x.wo) == (2 * x.h, 2 * x.w) and x.c == x.o
def ready(x, I, O):
    if any(b["p"] for b in I + O): raise KeyError("resize: full rows")
    return tree(x.h, x.w, x.o, x.bits.endswith("a16")), kcol.lists(tables(x.w, x.o, x.bits.endswith("a16"), I, O))
