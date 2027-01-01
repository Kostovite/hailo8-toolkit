"""c16.py: 16-bit conv 3x3 stride 1, whole layer by formula from stock files (lab/rules/c16chk.py compares every sample). Rows (first / inner / last / only one) x strips of 4 columns (first / inner / last / only one):
phase 1 brings the 3x3 windows of all channels into the buffer (missing rows as empty steps), phase 2 multiplies them for G groups of 4 outputs, R rounds."""
from w16 import r, DOT, lpn, up
import kcol
A = {k: r(int(z.split(":")[0]), *(int(q, 16) for q in z.split(":")[1].split("/"))) for k, z in (y.split("=") for y in """a=0:0/0/0  b=0:0/0/a0  c=4:0/0/0  d=0:0/0/80000  e=0:0/a00/10  f=0:0/80000000/8010  g=0:0/80000000/8000  h=0:0/2200/0  i=0:8000/2026/800
j=0:0/24/0  k=0:8000/80000000/8000  l=0:0/80000022/8000  m=0:14000/0/0  n=0:20000/0/0  o=0:0/a00/0  p=0:0/0/100  q=0:700000/0/0  r=0:0/20000880/8002  s=0:4/80000000/220  t=0:4/0/220  u=0:100000/e0000001/8020  v=0:100000/a0000001/8060
w=0:500000/0/0  x=0:200000/80000000/8020  y=0:200000/0/8020  z=0:208000/80000000/8020  A=0:200000/80000022/8020  B=0:200/10800000/429  C=0:2c0/10800000/429  D=0:8000/2000/800  E=0:18000/0/0  F=0:8000/2226/0  G=0:1400/0/40000  H=2:0/0/0
I=0:0/2200/10  J=0:8000/2026/810  K=0:0/24/10  L=0:8000/80000000/8010  M=0:8000/2000/810  N=0:8000/2226/10  O=0:10000/0/0  P=0:0/22/0  Q=0:8000/2200/0  R=0:0/26/0  S=0:0/22/10  T=0:8000/2200/10  U=0:0/26/10""".split())}
w = lambda s: tuple(A[c] for c in s); two = lambda c: lpn(2, w(c)); FLAG = dict(zip("hijDFPQR", "IJKMNSTU"))
def fill(first, last, m, fold=False, flag=False):
    """columns of a strip into the shift registers; m = columns of the last strip % 4"""
    s = "h" if first else "D"; f = (lambda t: "".join(FLAG[c] for c in t)) if flag else lambda t: t
    if not last: return two(f(s)) + w(f("ij")) if fold else w(f(s + "iij"))
    return {0: w(f(s + "iFj")), 1: w(f(s + "iP")) + two(f("Q")) + w(f("j")), 2: w(f(s)) + two(f("i")) + w(f("PQRP")), 3: w(f(s + "ijQR"))}[m]
def strip(row, first, last, m, c, G, R, n):
    """row: O the only one, T first, M inner, B last"""
    X = fill(first, last, m); Y = fill(first, last, m, True); g2, k2 = two("g"), two("k" if first else "g"); z = "z" if first else "x"
    if row in "MB": head = fill(first, last, m, flag=True) + two("L" if first else "f")
    else: head = w("e") + two("f")
    p = {"O": (w("g") + X + k2 + w("lo") + g2 + w("gm"), w("no") + g2 + w("g") + X + k2 + w("lo") + g2 + w("gm")), "T": (lpn(2, w("g") + X + k2) + two("l") + w("m"), w("no") + g2 + lpn(2, w("g") + X + k2) + two("l") + w("m")),
         "M": (lpn(2, w("l") + X + k2) + lpn(3, w("l")) + w("m"), lpn(3, w("n") + X + k2) + lpn(3, w("l")) + w("m")), "B": (w("l") + X + k2 + w("lo") + g2 * 2 + w("m"), lpn(2, w("n") + X + k2) + w("lo") + g2 * 2 + w("m"))}[row]
    e = lambda s: lpn(G - 1, w(s)) + w("y"); q = lpn(G - 1, w("A"))
    if G > 1:
        S = lpn(2, e(z)); N = lpn(3, w("o") + lpn(G - 1, w("x"))); mac = {"O": w("w") + N + w("y") + Y + S + q + w("y") + N + w("ym"), "T": w("w") + lpn(2, w("o") + lpn(G - 1, w("x"))) + w("y") + lpn(2, e("x") + Y + S) + q + two("y") + w("m"),
             "M": lpn(3, w("w") + Y + S + q) + lpn(3, w("y")) + w("m"), "B": lpn(2, w("w") + Y + S + q) + w("y") + N + two("y") + w("m")}[row]
        cfg = lpn(G, w("qrst")) + bias(G, REP)
    else:
        S = two(z); N = lpn(3, w("o")); mac = {"O": w("w") + N + w("x") + Y + S + w("A") + N + w("xm"), "T": w("w") + N + lpn(2, w("x") + Y + S) + two("A") + w("m"), "M": lpn(3, w("w") + Y + S) + lpn(3, w("A")) + w("m"), "B": lpn(2, w("w") + Y + S) + w("A") + N + two("x") + w("m")}[row]
        cfg = w("qrs") + two("t") + bias(1, REP)
    out = lpn(4 * G, w("n")) if n == 1 else None
    if n == 1: end = lpn(R, cfg + lpn(c, mac) + out) + w("B")
    else: end = lpn(R, cfg + lpn(c, mac) + lpn(n, lpn(4 * G - 1, w("n")) + w("B"))) + w("C")
    return head + p[0] + lpn(c - 1, p[1]) + w("nppaa") + end + w("q")
def bias(G, rep):
    """the bias of G groups enters the sums: once, or rep times (offset at the input: 16 bits are too few for the correction, stock adds a smaller one several times)"""
    W = lambda a, b, c: (r(0, a, b, c),); X = lambda p, z: p if rep == 2 else lpn(max(rep - 2, 0), p) + z; e = X(W(0, 0xe0000001, 0x8000), W(0, 0x60000001, 0x8000)); f = X(W(0, 0xa0000001, 0x8040), W(0, 0x20000001, 0x8000))   # one more time = the plain word (count of one)
    if rep == 1: return (DOT,) + (lpn(G, (DOT,)) if G > 1 else ()) + lpn(G, W(0x100000, 0xe0000001, 0x8020)) + W(0x100000, 0xa0000001, 0x8060)
    return (DOT,) + (lpn(G, (DOT,) + e) if G > 1 else e) + lpn(G, W(0x100000, 0x60000001, 0x8020) + f) + W(0x100000, 0x20000001, 0x8020)
REP = 1   # set by ready(): how often the bias is added
def tree(h, wd, c, G, R, n):
    V = up(wd, 4); m = wd % 4
    def row(k):
        S = lambda v: strip(k, v == 0, v == V - 1, m, c, G, R, n)
        if V == 1: return S(0) + w("w")
        return S(0) + (lpn(V - 2, w("w") + S(1) + w("w")) + w("E") if V > 2 else w("w")) + S(V - 1) + w("w")
    E = lpn(7, w("E")) + w("a"); X = lpn(8, w("G")) + w("aHa"); t = w("a") + lpn(16, w("a")) + w("b")
    if h == 1: return t + w("caada") + row("O") + E + X + w("aOa")
    return t + w("caadcaada") + row("T") + E + X + lpn(h - 2, w("caada") + row("M") + E + w("O") + X if h > 2 else ()) + w("a") + row("B") + E + w("O") + X + w("aOa")
def tables(wd, c, o, G, R, n, I, O):
    V = up(wd, 4); i, u = I[0], O[0]; o4 = 4 * n * G * R; k = 9 * c * G
    return {0: {0: 1, 1: 1, 2: 2032, 3: n - 1, 4: n - 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0xb000: {1: 0xfff}, 0xe000: {1: 0xfff}, 0xd000: {1: 0xfff, 2: G - 1, 3: k * R - 1, 5: k * (R - 1), 6: G * R, 8: 1, 26: 1, 27: 1, 29: k, 30: G, 32: 1},
            0x8000: {1: 0xfff, 2: 2, 3: (i["n"] - 1) * i["S"], 4: max(V - 2, 0), 5: V * (c - 1), 15: 2, 26: 1, 27: i["S"], 28: 1, 29: V}, 0xa000: {1: 0xfff, 2: V * (o4 - 1), 4: V - 1, 11: (u["n"] - 1) * u["S"], 15: 2, 16: 2, 26: V, 27: V * o, 28: 1, 35: u["S"]}}
def mine(x, v): return x.op == "conv" and (x.k, x.kw, x.s, x.sw) == (3, 3, 1, 1) and x.bits == "a16_w16_a16" and len(x.inp) == 1 and v[0] == "r1" and not getattr(x, "sd", None) and (x.ho, x.wo) == (x.h, x.w)
def once(T):
    """with a repeated bias the read of the biases does not step on its own"""
    if REP > 1: T[0xd000][5] = T[0xd000][29] = 0
    return T
def reps(x):
    import num
    return num.i0(x.P.get("bias_feed_repeat", 1))
def ready(x, I, O, n, v):
    global REP
    G = v[1]; R = up(up(x.o, 4), n * G); REP = reps(x)
    try: return tree(x.h, x.w, x.c, G, R, n), kcol.lists(once(tables(x.w, x.c, x.o, G, R, n, I, O)))
    finally: REP = 1
