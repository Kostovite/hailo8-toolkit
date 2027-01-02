"""c1.py: 8-bit and 16-bit 1x1 stride-1 convolution (order r1, full rows in and out, 1 input), calculated from first principles of the Hailo-8 silicon (Rule 295).
Replaces l2_conv_1_1_0.pkl and l2_conv_1_1_0.a16_w16_a16.pkl with zero learned templates and zero unseen-(G,R) refusals.
Inner MAC loop runs at 1.0 cycle/MAC (c * G cycles per strip per round) using the hardware loop delay-slot trick."""
import os
from w16 import r, DOT, lpn, up
import kcol, c16

Z = r(0, 0, 0x20000880, 0x8002)
XL = r(0, 4, 0x80000000, 0x220)
LD = r(0, 4, 0, 0x220)
OUT = r(0, 0x200, 0x10800000, 0x429)
OUTB = r(0, 0x2c0, 0x10800000, 0x429)
M1 = r(0, 0x210000, 0x80000800, 0x8820)
M1E = r(2, 0x210000, 0x80000800, 0x8820)
M0 = r(0, 0x200000, 0, 0x8020)
M0E = r(2, 0x200000, 0, 0x8020)
ZP1 = r(0, 0x10000, 0x80000800, 0x8810)
ZP0 = r(0, 0x10000, 0x80000800, 0x8800)
SAVE = r(0, 0, 0, 0x100)
ZPK = r(0, 0x700000, 0, 0)
NEXTB = r(0, 0x500000, 0, 0)
NEXTSUM = r(0, 20, 0, 0)

def _mac(c, G):
    """Exact c*G cycle inner MAC loop using the hardware delay-slot."""
    if G == 1:
        if c == 1: return (M1E,)
        if c == 2: return (M1, M1E)
        return (lpn(c - 2, (M1,)) + (M1, M1E))
    tail = lpn(G - 2, (M0,)) if G > 2 else ()
    if c == 1:
        return (M1,) + tail + (M0E,)
    if c == 2:
        return (M1,) + tail + (M0, M1) + tail + (M0E,)
    return (M1,) + tail + lpn(c - 2, (M0, M1) + tail) + (M0, M1) + tail + (M0E,)

def _store(U, G, n):
    """Drain U*G outputs per SC using the loop delay-slot (DOT once, then U*G OUTs)."""
    if n == 1:
        return lpn(U * G, (DOT,)) + (OUT,)
    return lpn(n, lpn(U * G - 1, (DOT,)) + (OUT,)) + (OUTB,)

def feeds(f, x):
    """second input fed f times (elementwise_addition/feed_repeat): f - 2 open steps and one closing step; f = 2 has the open step alone (law of gp81.second). Until 2 January 2027 this was the fixed sequence of f = 4: every other count gave a residual of the wrong strength without a message (RULES 303)"""
    a, b = r(0, 0, 0x80000800 | x, 0xa80a), r(0, 0, x, 0xa00a)
    return (DOT, a) if f == 2 else (DOT,) + lpn(f - 2, (a,)) + (b,)
def rep2(x):
    import numpy as np
    return int(np.asarray(x.P.get("elementwise_addition/feed_repeat", 1)).reshape(-1)[0])

def tree8(h, w, c, G, R, n, fu=0):
    """fu = 0: one input; else the feed repeats of the second input"""
    V = up(w, 8)
    load = lpn(G, (DOT, Z, XL, LD)) + (DOT,)
    mac = _mac(c, G)
    if fu:
        if n == 1:
            add = lpn(8 * G, feeds(fu, 0)) + lpn(8 * G, (r(0, 0x88000, 0, 0xa02b),)) + (OUT,)
        else:
            add = lpn(n, lpn(8 * G, feeds(fu, 0x10000000)) + (r(0, 0x88000, 0x10000000, 0xa02b),)) + (r(0, 0x40, 0x10000000, 0),) + _store(8, G, n)
        rnd = load + mac + add
    else:
        rnd = load + mac + _store(8, G, n)
    strip = lpn(R, rnd) + (DOT,)
    row = (r(4, 20, 0, 0), DOT) + lpn(V, strip) + (r(0, 0x28000, 0, 0), r(0, 0x40000, 0, 0x80000), DOT) + lpn(8, (r(0, 0x1400, 0, 0x40000),)) + (DOT,)
    return (DOT,) + lpn(16, (DOT,)) + (r(0, 0, 0, 0xa0),) + lpn(h, row) + (DOT, NEXTSUM)

def tree16(h, w, c, G, R, n, rep=1):
    V = up(w, 4)
    first = (DOT,) + (lpn(c - 1, (ZP1,)) if c > 1 else ()) + (ZP0, SAVE, SAVE, DOT, DOT)
    if G == 1:
        load = (ZPK, Z, XL) + lpn(2, (LD,)) + c16.bias(1, rep) + (NEXTB,)
    else:
        load = lpn(G, (ZPK, Z, XL, LD)) + c16.bias(G, rep) + (NEXTB,)
    mac = _mac(c, G)
    st = _store(4, G, n)
    rnd = load + mac + st
    strip = first + lpn(R, rnd) + (DOT, NEXTB, ZPK)
    row = (r(4, 0, 0, 0xa0), DOT) + lpn(V, strip) + (r(0, 0x28000, 0, 0), r(0, 0x40000, 0, 0x80000), DOT) + lpn(8, (r(0, 0x1400, 0, 0x40000),)) + (DOT,)
    return (DOT,) + lpn(16, (DOT,)) + lpn(h, row) + (DOT,)

def tables(x, I, O, n, G, R, wide):
    U = 4 if wide else 8
    W = up(x.w, U); V = up(x.wo, U); i, o = I[0], O[0]; u = U * n * G; fu = len(I) == 2
    T = {
        0: {0: 1, 1: 1, 2: 2032 if wide else 2048 - 16 * G * R, 3: n - 1, 4: n - 1, 5: 3 if fu else 1, 25: (2 ** (len(O) + 1) - 2) << int(fu)},
        0x120: {3: 2, 59: 0xf1f, 62: 0xff800},
        0xb000: {1: 0xfff},
        0x8000: {1: 0xfff, 2: 2, 3: W * (x.c - 1), 6: W - 1, 9: (i["n"] - 1) * i["S"], 15: 2, 26: 1, 27: W, 30: 1, 33: i["S"]},
        0xa000: {1: 0xfff, 2: V * (u * R - 1), 4: V - 1, 11: (o["n"] - 1) * o["S"], 15: 2, 16: 2, 26: V, 27: V * x.o, 28: 1, 35: o["S"]},
    }
    if fu:
        i2 = I[1]
        T[0x9000] = {1: 0xfff, 3: W * (u - 1), 4: W * u * (R - 1), 5: W - 1, 6: (i2["n"] - 1) * i2["S"], 15: 2, 16: 2, 17: 2, 18: 2, 26: 1, 27: W, 28: W * u, 29: 1, 30: i2["S"]}
    if wide:
        k = x.c * G
        rep = c16.reps(x)
        T[0xe000] = {1: 0xfff}
        T[0xd000] = {1: 0xfff, 2: G - 1, 3: k * R - 1, 5: 0 if rep > 1 else k * (R - 1), 6: G * R, 8: 1, 26: 1, 27: 1, 29: 0 if rep > 1 else k, 30: G, 32: 1}
    else:
        T[0xd000] = {1: 0xfff, 3: x.c * G * R - 1, 27: 1}
        T[0xe000] = {1: 0xfff, 2: 8 * G * R - 4, 6: None, 26: 4, 30: None}
    return T

def mine(x, I, O, n, v):
    if os.environ.get("OWN_C1", "1") == "0": return False
    if x.op != "conv" or x.k != 1 or x.kw != 1 or x.s != 1 or x.sw != 1: return False
    if len(x.inp) not in (1, 2) or (len(x.inp) == 2 and x.bits != "a8_w8_a8"): return False
    if len(x.inp) == 2 and (rep2(x) < 2 or x.o % 8): return False   # fed once, or a partial last group: other step words (gp81.py)
    if getattr(x, "sd", None) or getattr(x, "tr", 0) or getattr(x, "g", None): return False
    if x.bits not in ("a8_w8_a8", "a16_w16_a16") or v[0] != "r1" or v[2] != 0: return False
    if any(b["p"] for b in I + O) or any(b.get("host") for b in I): return False
    return True

def ready(x, I, O, n, v):
    wide = x.bits == "a16_w16_a16"
    U = 4 if wide else 8
    G = v[1]; R = up(up(x.o, U), n * G)
    t = tree16(x.h, x.w, x.c, G, R, n, c16.reps(x)) if wide else tree8(x.h, x.w, x.c, G, R, n, fu=rep2(x) if len(I) == 2 else 0)
    T = tables(x, I, O, n, G, R, wide); L = kcol.lists(T)
    if 0x9000 in T:
        L[0x9000] = [T[0x9000].get(j, 0) for j in range(len(L[0x8000]))]; L[0x9000][0] = None
    return t, L
