"""max2.py: maxpool 2x2 stride 2, whole layer by formula from stock files (lab/rules/max2chk.py compares every sample), 8 and 16 bit, every width and channel count.
One output strip takes two input strips (the second is missing at the end when their number is odd): both strips of the upper row, both of the lower row; the result of a strip leaves while the next one is read."""
from w16 import r, lpn, up
import kcol
D = r(0, 0, 0, 8); DOT = r(0, 0, 0, 0); WAIT = lpn(8, (r(0, 0x1000, 0, 0x40008),)); LEAD = (r(0, 0, 0x80000880, 0x803a), r(0, 0, 0x80000000, 0x803a))
R1 = r(0, 0x8000, 0x90800800, 0x883a); R2 = r(0, 0x8000, 0x90880800, 0x883a); NO = r(0, 0x8000, 0x10880000, 0x28); P = r(0, 0, 0x10940000, 8); Q = r(0, 0, 0x10840000, 8); P1 = r(0, 0x14000, 0x10940000, 8); Q1 = r(0, 0x14000, 0x10840000, 8)
OUT = r(0, 0x200, 0x10980000, 0x408); Z = r(0, 0x18000, 0, 8)
def strip(two, first=False): b = R2 if two else NO; return (LEAD if first else ()) + (R1, b, P, Q) + (() if first else (OUT,)) + (R1, b, P1, Q1)
def channel(V, first):
    n = V // 2; odd = V % 2; S = strip(True); a = strip(n > 0, True) if first else S if n else strip(False); tail = (Z,) + strip(False) + (Z,)
    if n == 0: return (D,) + a + (Z,)
    if n == 2 and not odd and not first: return lpn(2, (D,) + S) + (Z,)   # loops exactly as stock (law of loops, RULES 102): the word behind the loop replaces the empty word of the second turn
    if n == 1: return (D,) + a + (tail if odd else (Z,))
    if odd: return (D,) + a + lpn(n - 1, (Z,) + S) + tail
    return (D,) + a + lpn(n - 2, (Z,) + S) + (Z,) + S + (Z,)
def tree(h, ho, w, c, wide):   # w = true input width
    z = 4 if wide else 8; V = min(up(w, z), 2 * up(w // 2, z))   # a strip whose columns are all dropped (odd width) is read too when it is the partner of a needed one
    row = lpn(2, (r(4, 0, 0, 0xa0), D, D, r(0, 0, 0, 0x80008))) + channel(V, True) + lpn(c - 1, channel(V, False)) + (D, r(0, 0, 0x10800000, 0x28), r(0, 0, 0x10880000, 0x28), P, Q) + lpn(7, (OUT,)) + lpn(2, (D,)) + (r(0, 0x10000, 0, 8),) + WAIT + (D, r(2, 0, 0, 8), D)
    return (DOT,) + lpn(16, (DOT,)) + lpn(ho, row) + ((r(4, 0, 0, 8), D, D, r(0, 0, 0, 0x80008)) if h % 2 else ()) + (D,) + ((r(0, 0x10000, 0, 8),) if h % 2 else ())   # odd height: the last row is read and dropped
def tables(w, wo, c, wide, I, O):
    s = 4 if wide else 8; V = up(w, s); Vo = up(wo, s); i, o = I[0], O[0]
    return {0: {0: 1, 1: 1, 4: 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0x8000: {1: 0xfff, 2: 1, 3: (i["n"] - 1) * i["S"], 4: 2 * (Vo - 1), 5: V * (c - 1), 15: 2, 17: 2, 26: 1, 27: i["S"], 28: 2, 29: V},
            0xa000: {1: 0xfff, 2: Vo * c - 1, 26: 1, 9: (o["n"] - 1) * o["S"], 33: o["S"]}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff}, 0xe000: {1: 0xfff}}
def mine(x): return x.op == "maxpool" and (x.k, x.s) == (2, 2) and (x.h // 2, x.w // 2) == (x.ho, x.wo)
def ready(x, I, O): return tree(x.h, x.ho, x.w, x.o, x.bits.endswith("a16")), kcol.lists(tables(x.w, x.wo, x.o, x.bits.endswith("a16"), I, O))
