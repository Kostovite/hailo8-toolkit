"""mx3.py: maxpool 3x3 with one pixel of padding, stride 1 and 2, whole layer by formula from stock files (lab/rules/mx3chk.py compares every sample), 8 and 16 bit, every width and channel count, two rows or more.
An output row reads two input rows (first, or last when a padding row lies below it) or three. Order: channel, output strip, input row. The columns of the last strip decide its own words (END*)."""
from w16 import r, lpn, up
import kcol
w_ = lambda a, b, c: r(0, a, b, c)
D = w_(0, 0, 8); DOT = w_(0, 0, 0); D8 = w_(0, 0, 0x80008); N4 = r(4, 0, 0, 8); L1 = w_(0, 0x80000880, 0x803a); L2 = w_(0, 0x80000000, 0x803a); IN0 = w_(0x8000, 0x10802080, 0x28); IN = w_(0x8000, 0x10802000, 0x828)
T1 = w_(0, 0x10800000, 0x28); T2 = w_(0, 0x10880000, 0x28); T3 = w_(0, 0x10940000, 8); T4 = w_(0, 0x10840000, 8); OUT = w_(0x200, 0x10980000, 0x408); FREE = w_(0x10000, 0, 8); WAIT = lpn(8, (w_(0x1000, 0, 0x40008),)); NEXT = r(2, 0, 0, 8)
m = lambda v: w_(0, 0x80000 + v, 8); st = lambda v: w_(0x8000, 0x80000 + v, 8)   # one step of a window that ends at the last column, without / with the next input word
def fold(q):
    """equal neighbours in the words of the last columns are a loop of two (law of loops); the last word of a window (l) is not"""
    o = []
    for a in q:
        if o and o[-1] == a and a != l: o[-1] = ("l", 2, (a,))
        else: o.append(a)
    return tuple(o)
l = m(0x24)
# ---- stride 1
B1 = w_(0x8000, 0x10882026, 0x828); C1 = w_(0x8000, 0x10942026, 0x808); CE = w_(0x8000, 0x109420a6, 8); K1 = w_(0, 0x10940024, 8); K2 = w_(0x14000, 0x10940024, 8); M = w_(0, 0x80000026, 0x803a); S1 = w_(0x200, 0x90980026, 0x843a); P = w_(0x18000, 0x80000026, 0x803a); A = w_(0x14000, 0x80000026, 0x803a); B = w_(0x18000, 0, 8)
f1 = lambda v: w_(0, 0x10940000 + v, 8); f2 = lambda v: w_(0x14000, 0x10940000 + v, 8)
END1 = {8: {1: ((st(0x20a0), m(0x24)), 0x20), 2: ((st(0x20a2), st(0x20a2)), None), 3: ((m(0x22), st(0x20a0), st(0x20a0), m(0x22)), 0x20), 6: ((st(0x20a4),), 0x22), 4: ((m(0x22), st(0x20a2), m(0x22)), 0x22), 5: ((B1, m(0x22), st(0x20a0), m(0x22)), 0x20), 7: ((m(0x24), st(0x20a0)), 0x20)},
        4: {1: ((st(0x20a2), st(0x20a2)), None), 2: ((m(0x22), st(0x20a2), m(0x22)), 0x22), 3: ((st(0x20a4),), 0x22)}}
def strip1(z, n, first, v, last, e, top):
    """one output strip, stride 1: n = input rows; e = columns of the last strip that is not full, else 0"""
    q = 0x20 if z == 8 else 0; L = w_(0, 0x90840000 + q, 0x803a); O = w_(0x14000, 0x90840000 + q, 0x803a); G = w_(0x18000, 0x90840000 + q, 0x803a); o = (); part = last and e
    for i in range(n):
        o += (IN if v else IN0,); end = i == n - 1
        if part:
            a, f = END1[z][e]
            if f is None: a = (a[0], K1) if i == 1 and not end else a; f = ()
            else: f = ((f2 if end else f1)(f),)
            o += fold((B1,) + a) + f
        else: o += (B1, CE if last else C1)
        if not end: o += (K1, L, S1 if i == 0 and (v or not first) else M)
        elif part: o += (K2, G, M) if top else (K2, O, P)
        else: o += (K2, O, P) if top else (K2, O, A, B)
    return o
def chan1(z, w, n, first):
    V = up(w, z); e = w % z; q = [strip1(z, n, first, v, v == V - 1, e, n == 2) for v in range(V)]; o = q[0]
    if V > 2:
        mid = q[1]
        if V - 3 >= 2: o = o[:-1] + lpn(V - 3, mid[-1:] + mid[:-1]) + mid[-1:] + mid
        else: o += mid * (V - 2)
    return (L1, L2) * bool(first) + o + (q[-1] if V > 1 else ())
def tree1(h, w, c, z):
    def row(n): return chan1(z, w, n, True) + lpn(c - 1, (D,) + chan1(z, w, n, False)) + (D, T1, T2, T3, T3, T4)
    head = (N4, D, D, D8, D); top = row(2) + lpn(7, (OUT,)) + (D,) + WAIT + (D, NEXT, D); tail = lpn(7, (OUT,)) + (D, FREE) + WAIT + (D, NEXT, D)
    return (DOT,) + lpn(16, (DOT,)) + (r(4, 0, 0, 0xa0), D, D, D8) + head + top + lpn(h - 2, head + row(3) + tail) + (D,) + row(2) + tail + (D, FREE)
# ---- stride 2
B2 = w_(0x8000, 0x10882026, 0x8a8); KK = w_(0x8000, 0x82026, 0x808); N2 = w_(0, 0x90940026, 0x803a); N3 = w_(0x14000, 0x90940026, 0x803a); O2 = w_(0, 0x90880022, 0x803a); O3 = w_(0x14000, 0x90880022, 0x803a); Q2 = w_(0, 0x10840000, 8); Q3 = w_(0x18000, 0x10840000, 8); SE = st(0x2080); GE = m(0x2080)
FULL = (KK, l)
END2 = {8: {2: ((m(0x22), SE, l, l), 0), 3: ((m(0x22), m(0x20), SE, SE, m(0x22), m(0x20), l), 0), 6: ((l, SE, m(0x22), l), 0), 10: (FULL, 0), 11: ((KK, m(0x22), m(0x20), GE, GE, m(0x22)), 1), 13: ((KK, KK, m(0x22), m(0x20), GE, m(0x22)), 1), 14: (FULL, 0),
            1: ((m(0x20), SE, l, m(0x20), l), 0), 4: ((B2, m(0x22), SE, SE, m(0x22), l), 0), 5: ((B2, m(0x22), m(0x20), SE, m(0x22), m(0x20), l), 0), 7: ((l, m(0x20), SE, m(0x20), l), 0), 8: ((m(0x26), SE, l), 0), 9: ((KK, m(0x20), GE, l), 1), 12: (FULL, 0), 15: ((KK, l, m(0x20), GE), 1), 16: (FULL, 0)},
        4: {1: ((m(0x22), SE, l, l), 0), 2: ((B2, m(0x22), SE, SE, m(0x22), l), 0), 3: ((l, SE, m(0x22), l), 0), 6: (FULL, 1), 4: ((m(0x26), SE, l), 0), 5: ((KK, m(0x22), GE, GE, m(0x22)), 1), 7: ((KK, l, GE), 1), 8: (FULL, 1)}}
def strip2(z, n, first, v, e, top):
    """one output strip, stride 2; e = its input columns"""
    a, f = END2[z][e]; q = 0x20 if z == 8 and not f else 0; o = ()
    for i in range(n):
        o += (IN if v else IN0,) + fold((B2,) + a); end = i == n - 1; o += (w_(0x14000 if end else 0, 0x90940000 + q, 0x803a), N3 if end else N2) + ((m(0x22),) if z == 4 and f else ())
        o += (O2 if top else O3, Q3) if end else (O2, Q2) + ((OUT,) if i == 0 and (v or not first) else ())
    return o
def chan2(z, w, n, first):
    Z = 2 * z; V = up(up(w, 2), z); e = w - Z * (V - 1); g = lambda v: strip2(z, n, first, v, Z if v < V - 1 else e, n == 2); o = g(0)
    if V > 2: mid = g(1); o = o[:-1] + lpn(V - 2, mid[-1:] + mid[:-1]) + mid[-1:]
    return (L1, L2, L2) * bool(first) + o + (g(V - 1) if V > 1 else ())
def tree2(h, w, c, z):
    def row(n): return (D,) + chan2(z, w, n, True) + lpn(c - 1, (D,) + chan2(z, w, n, False)) + (D, T1, T2, T3, T3, T2, T4)
    A0 = w_(0, 0, 0xa0); tail = lpn(7, (OUT,)) + lpn(2, (D,)) + (FREE,) + WAIT + (D, NEXT, D); two = lpn(2, (N4, D, D, D8)); mid = two + row(3) + tail; n = up(h, 2) - 1 - h % 2   # output rows with three input rows
    o = (DOT,) + lpn(18, (DOT,)) + (A0,) + lpn(11, (w_(0, 0, 0x20),)) + lpn(3, (A0,)) + lpn(2, (r(4, 0, 0, 0x20), D, D, D8)) + row(2) + lpn(7, (OUT,)) + (D, FREE) + WAIT + (D, NEXT, D)
    if h == 2: return o + (D, FREE)
    return o + (lpn(n, mid) + (N4, D, D, D8) + row(2) + tail + (D,) if h % 2 else lpn(n - 1, mid) + mid + (D, FREE))
def tree(h, w, c, s, z): return (tree1 if s == 1 else tree2)(h, w, c, z)
def tables(w, c, s, z, I, O):
    V = up(w, z); Vo = up(up(w, s), z); i, o = I[0], O[0]
    return {0: {0: 1, 1: 1, 4: 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0x8000: {0: 0x1ffff, 1: 0xfff, 2: 2, 3: (i["n"] - 1) * i["S"], 4: s * (Vo - 1), 5: V * (c - 1), 15: 2, 17: 2, 26: 1, 27: i["S"], 28: s, 29: V},
            0xa000: {1: 0xfff, 2: Vo * c - 1, 26: 1, 9: (o["n"] - 1) * o["S"], 33: o["S"]}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff}, 0xe000: {1: 0xfff}}
def mine(x): return x.op == "maxpool" and x.k == 3 and x.s in (1, 2) and (up(x.h, x.s), up(x.w, x.s)) == (x.ho, x.wo) and (x.pad == "SAME" or x.pad == "SAME_TENSORFLOW" and (x.s == 1 or x.h % 2 and x.w % 2))   # one zero row on top: SAME puts the odd one there
def ready(x, I, O):
    z = 4 if x.bits.endswith("a16") else 8
    if x.h < 2: raise KeyError("maxpool 3x3 of a single row")
    L = kcol.lists(tables(x.w, x.o, x.s, z, I, O)); L[0x8000][0] = 0x1ffff   # start = -1, only in this layer type (stock 153 of 153)
    return tree(x.h, x.w, x.o, x.s, z), L
