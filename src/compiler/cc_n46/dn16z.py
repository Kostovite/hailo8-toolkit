"""dn16z.py: 16 -> 8 bit conversion with an offset (the layer in front has no relu: zero point not 0), whole layer by formula from stock files (lab/rules/dn16zchk.py compares every sample).
As dn16.py, plus: every group first sets its offset, once per strip of 4 columns, and the word T stands between two groups and closes the row.  The first empty word of a loop is the lead: DOT for the first run, T for the later ones."""
from w16 import r, DOT, lpn, up
import dn16, kcol
D = r(0, 0, 0xe0000001, 0x8010); E = r(0, 0, 0xa0000001, 0x8040); F = r(0, 0, 0, 0x20); A2 = r(2, 0x100000, 0, 0x20); B2 = r(2, 0x8000, 0x80000800, 0x8828); I = r(0, 0x208000, 0x80000800, 0x8829); J = r(0, 0x100000, 0, 0); K = r(0, 0, 0x10880000, 8)
L = r(0, 0, 0x10100000, 0); M = r(0, 0, 0x10100000, 0x28); N = r(0, 0x200, 0x10100000, 0x429); T = r(0, 0x300000, 0, 0); O = r(0, 0x100000, 0, 0x20); P = r(2, 0, 0, 0x20); Q = r(0, 0x208000, 0x80000000, 0x8029); U = r(0, 0, 0, 1); V1 = r(0, 0x100000, 0, 1)
def group(q, form, small=False):
    """q channels; form: 2 = pair of strips, 1 = the only strip, 0 = single strip behind pairs"""
    i = I if form else Q; part = q < 4 and not small; s = V1 if part else J
    return {2: (D, E, F, D, E) + lpn(q, (A2, B2)), 1: (D, E) + lpn(q, (A2,)), 0: (D, E, O) + lpn(q, (P, B2))}[form] + (lpn(3 - q, (i,)) + (U,) if part and q < 3 else (i,)) + lpn(q if small else 4, (s,) + lpn(3, (K,)) + (L, M) + lpn(3, (K,)) + (L,))
def seq(items, lead):
    o = []
    for x in items:
        if o and o[-1][1] == x: o[-1][0] += 1
        else: o.append([1, x])
    return tuple(y for n, (m, x) in enumerate(o) for g in [lead if n == 0 else (T,)] for y in lpn(m, seq(x[1], g) if x[0] == "seq" else g + x[1]))
def tree(h, w, c):
    V = up(w, 4); n = V // 2; forms = [2] * n + ([0] if n and V % 2 else [] if n else [1])
    if c >= 4:
        S = [("seq", tuple(("g", group(min(4, c - 4 * g), f) + (N,)) for g in range(up(c, 4)))) for f in forms]
        row = seq(S if c % 4 else [u for s in S for u in s[1]], (DOT,)) + (T,)
    else: row = lpn(max(n, 1), (DOT,) + group(c, forms[0], True)) + (N,) + (group(c, 0, True) + (N,) if forms[-1] == 0 else ())   # the closing word stands behind the loop over the pairs
    return (DOT,) + lpn(16, (DOT,)) + (r(0, 0, 0, 0xa0),) + lpn(h, (r(4, 0, 0, 0), DOT) + row + (r(0, 0x40000, 0, 0x80000), DOT) + dn16.WAIT + (DOT,)) + (DOT, DOT)
def tables(w, c, I, O, wF=None): t = dn16.tables(w, c, I, O, wF); t[0][2] = 2048; t[0xd000] = {1: 0xfff, 2: 1, 4: 2 * (up(c, 4) - 1), 26: 1, 27: 1, 28: 2}; return t
def ready(x, I, O):
    if any(b["p"] for b in I + O): raise KeyError("16 -> 8 bit: full rows")
    return tree(x.h, x.w, x.o), kcol.lists(tables(x.w, x.o, I, O, (getattr(x, "sd", None) or {}).get("wF")))
