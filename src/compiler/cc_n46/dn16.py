"""dn16.py: 16 -> 8 bit conversion ("activation" with 16-bit input, 8-bit output), whole layer by formula from stock files (lab/rules/dn16chk.py compares every sample).
Outer loop: pairs of input strips (2 x 4 columns = one output strip; the last one may be single), inner loop: groups of 4 channels.  A group = 4 reads, then the stores of its 4 rows of results.
A partial group (q = channels % 4) reads q words and fills up with 3 - q stores without data + one marker word (q = 3: one store)."""
from w16 import r, DOT, lpn, up
import kcol
WAIT = lpn(8, (r(0, 0x1000, 0, 0x40000),)); RD = r(2, 0, 0xa0000880, 0x8032); RD2 = r(2, 0x8000, 0x80000800, 0x882a); FULL = r(0, 0x8000, 0x80000800, 0x882b); LONE = r(0, 0x8000, 0x80000000, 0x802b); LRD = r(2, 0, 0, 0x22)
G = lpn(3, (r(0, 0, 0x10880000, 0xa),)); Hh = r(0, 0, 0x10100000, 2); I_ = r(0, 0, 0x10100000, 0x2a); END = r(0, 0x200, 0x10100000, 0x42b); K = r(0, 0, 0, 2); MK = r(0, 0, 0, 3); RD0 = r(0, 0, 0xa0000880, 0x8032)
def out(n, s): return lpn(n, (s,) + G + (Hh, I_) + G + (Hh,))
def reads(q, form): return lpn(q, {2: (RD, RD2), 1: (RD,), 0: (LRD, RD2)}[form])
def group(q, form):
    """form: 2 = pair of strips, 1 = the only strip, 0 = single strip behind pairs"""
    gap = {2: lpn(2, (DOT,)) if q == 4 else lpn(2, (K,)), 1: (DOT,) if q == 4 else (K,), 0: (K, RD0)}[form]; w = LONE if form == 0 else FULL
    return gap + reads(q, form) + (out(4, w) if q == 4 else ((w,) if q == 3 else lpn(3 - q, (w,)) + (MK,)) + out(4, MK)) + (END,)
def runs(L):
    o = []
    for x in L:
        if o and o[-1][1] == x: o[-1][0] += 1
        else: o.append([1, x])
    return tuple(y for n, x in o for y in (lpn(n, x) if n > 1 else x))
def tree(h, w, c):
    V = up(w, 4); n = V // 2; form = [2] * n + ([0] if n and V % 2 else [] if n else [1])
    if c >= 4:
        P = [[group(min(4, c - 4 * g), f) for g in range(up(c, 4))] for f in form]
        row = (runs([runs(b) for b in P]) if c % 4 else runs([u for b in P for u in b])) + (K,)
    elif n == 0: row = (DOT,) + reads(c, 1) + out(c, FULL) + (END,)
    else:
        row = (lpn(n, lpn(2, (DOT,)) + reads(1, 2) + out(1, FULL)) if c == 1 else lpn(n, (DOT, RD0) + reads(c, 2) + out(c, FULL))) + (END,)   # the closing word stands behind the loop over the pairs
        if V % 2: row += (RD0,) + reads(c, 0) + out(c, LONE) + (END,)
    return (DOT,) + lpn(16, (DOT,)) + (r(0, 0, 0, 0xa0),) + lpn(h, (r(4, 0, 0, 0), DOT) + row + (r(0, 0x40000, 0, 0x80000), DOT) + WAIT + (DOT,)) + (DOT, DOT)
def tables(w, c, I, O, wF=None):
    V = up(w, 4); VF = up(wF or w, 4); W = up(w, 8); g = up(c, 4); t = V > 1; R = lambda b: {9: (b["n"] - 1) * b["S"], 33: b["S"]}
    return {0: {0: 1, 1: 1, 4: 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800},
            0x8000: {1: 0xfff, 2: int(t), 3: VF * (c - 1), 4: 2 * (up(V, 2) - 1), 15: 2, 16: 2, 26: 1, 27: VF, 28: 2 if t else 1, **R(I[0])},
            0xa000: {1: 0xfff, 3: (min(c, 4) - 1) * W, 5: 4 * W * (g - 1), 6: W - 1, 15: 2, 16: 2, 17: 2, 18: 2, 26: 1, 27: W, 29: 4 * W, 30: int(t), **R(O[0])}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff}, 0xe000: {1: 0xfff}}
def sc(w, c): return 0x68001 | min(c, 4) - 1 << 12 | (0x10 if w > 4 else 0)   # settings word: rows of a group, second strip?
def ready(x, I, O):
    if any(b["p"] for b in I + O): raise KeyError("16 -> 8 bit: full rows")
    return tree(x.h, x.w, x.o), kcol.lists(tables(x.w, x.o, I, O, (getattr(x, "sd", None) or {}).get("wF")))   # sd: a piece along the width (RULES 255)
