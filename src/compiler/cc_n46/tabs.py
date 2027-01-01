"""tabs.py: the L tables of a layer from its shape and buffers (semantic formulas, no fit data)"""
c8 = lambda x: -(-x // 8) * 8
def tab(d, n): v = [0] * n; [v.__setitem__(i, x & 0xffffffff) for i, x in d.items()]; return v
MASK = 0xfff
def agu_in(b, c, w):
    """read address generator of one input: b = buffer dict(n rows/units, S distance, p partial), c = real channels"""
    W8 = -(-w // 8); s = 1 if b["p"] else W8
    return tab({1: MASK, 2: 2, 3: s * (c - 1), 6: s - 1, 9: (b["n"] - 1) * b["S"], 15: 2, 26: 1, 27: s, 30: int(not b["p"]), 33: b["S"]}, 44)
def agu_out(b, o, w):
    W8 = -(-w // 8); s = 1 if b["p"] else W8; f = int(not b["p"])
    return tab({1: MASK, 2: s * (c8(o) - 1), 4: s - 1, 11: (b["n"] - 1) * b["S"], 15: 2, 16: 2 * f, 26: s, 27: s * o, 28: f, 35: b["S"]}, 44)
def head(O, o, nsc, hold, extra=0): return tab({0: 1, 1: 1, 2: 2048 - 2 * c8(o) - extra, 3: nsc - 1, 4: nsc - 1, 5: 1, **{i: 0x1010001 for i in (*range(9, 17), *range(29, 37))}, 25: sum(2 << i for i in range(len(O))), **{38 + i: b["n"] - h for i, (b, h) in enumerate(zip(O, hold))}}, 50)
L120 = tab({3: 2, 59: 0xf1f, 62: 0xff800}, 65)
