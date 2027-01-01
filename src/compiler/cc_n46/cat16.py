"""cat16.py: 16-bit join of two maps along the channels, full rows in and out, by formula from stock files (lab/rules/cat16chk.py compares every sample): per row all words (4 columns of one channel) of input 1, then all of input 2"""
from w16 import r, DOT, lpn, up, words
D, E, F, G, H = r(0, 0x8000, 0x80000800, 0x8812), r(0, 0x8200, 0x80800800, 0x8c3a), r(0, 0x200, 0x800000, 0x428), r(0, 0x88000, 0x80000800, 0xa812), r(0, 0x88200, 0x80800800, 0xac3a)
def tree(h, w, a, b):
    V = up(w, 4); row = (r(4, 0, 0, 0xa0), DOT, r(2, 0, 0, 0), DOT, DOT) + words(V * a - 1, D, E) + (E if V * a > 1 else D, F) + words(V * b - 1, G, H) + (H if V * b > 1 else G, F, r(0, 0, 0, 0x80000), DOT) + lpn(8, (r(0, 0x1000, 0, 0x40000),)) + (DOT,)
    return (DOT,) + lpn(16, (DOT,)) + lpn(h, row) + (DOT,)
def tables(w, a, b, I, O):
    V = up(w, 4); f = lambda n, x: {1: 0xfff, 2: V * n - 1, 3: (x["n"] - 1) * x["S"], 15: 2, 26: 1, 27: x["S"]}; o = O[0]
    return {0: {0: 1, 1: 1, 4: 1, 5: 3, 25: (2 ** len(O) - 1) << 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff}, 0xe000: {1: 0xfff}, 0x8000: f(a, I[0]), 0x9000: f(b, I[1]), 0xa000: {1: 0xfff, 2: V * (a + b) - 1, 9: (o["n"] - 1) * o["S"], 26: 1, 33: o["S"]}}
def mine(x): return x.op == "concat" and x.bits == "a16_w16_a16" and len(x.inp) == 2
def ready(x, I, O):
    import kcol
    T = tables(x.w, x.cs[0], x.cs[1], I, O); L = kcol.lists(T); L[0x9000] = [None] + [T[0x9000].get(j, 0) for j in range(1, 44)]; return tree(x.h, x.w, *x.cs), L
