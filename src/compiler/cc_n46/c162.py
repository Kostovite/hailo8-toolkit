"""c162.py: 16-bit conv 3x3 stride 2 (one pixel of padding), whole layer by formula from stock files (lab/rules/c162chk.py compares every sample). As c16.py, but a strip of 4 output columns takes 8 input columns: the shifts of the last
strip depend on (width - 1) % 8 + 1.  Rows: T first (kernel row above missing), M inner, B last of an odd height (row below missing), O the only one."""
from w16 import r, DOT, lpn, up
import kcol, c16
A = {k: r(int(z.split(":")[0]), *(int(q, 16) for q in z.split(":")[1].split("/"))) for k, z in (y.split("=") for y in """a=0:0/0/0  b=0:0/0/a0  c=4:0/0/0  d=0:0/0/80000  e=0:0/2200/10  f=0:0/2226/10  g=0:0/80000000/8010  h=0:0/80000000/8000  i=0:0/2200/0  j=0:8000/2026/800  k=0:0/24/0  l=0:40008000/80000000/8000  m=0:40000000/80000022/8000  n=0:14000/0/0  o=0:20000/0/0  p=0:0/2226/0  q=0:0/0/100  r=0:700000/0/0  s=0:0/2080/0  t=0:0/20a6/0  u=0:0/26/0  v=0:0/20000000/8000  w=0:4/80000000/220  x=0:4/0/220  y=0:100000/e0000001/8020  z=0:100000/a0000001/8060  A=0:500000/0/0  B=0:200000/80000000/8020  C=0:200000/0/8020  D=0:40208000/80000000/8020  E=0:40200000/80000022/8020  F=0:200/10800000/429  G=0:2c0/10800000/429  H=0:38000/0/0  I=0:8000/2000/800  J=0:40000000/80000000/8000  K=0:40200000/80000000/8020  L=0:18000/0/0  M=0:10000/0/0  N=0:1400/0/40000  O=2:0/0/0  P=0:8000/2026/810  Q=0:0/24/10  R=0:40008000/80000000/8010  S=0:8000/2000/810  T=0:40000000/80000000/8010  U=0:0/22/0  V=0:0/22/10  W=0:8000/26/0  X=0:8000/26/10  Y=0:8000/2200/0  Z=0:8000/2200/10""".split())}
w = lambda s: tuple(A[c] for c in s); two = lambda c: lpn(2, w(c)); FLAG = dict(zip("iIjkUWY", "eSPQVXZ"))
def fill(first, last, m):
    """(phase 1, phase 2, phase 1 with the start flag)"""
    s = "i" if first else "I"
    P = [(2, s), (1, "jk")] if not last else {8: [(1, s + "jjk")], 7: [(2, s), (1, "jki")], 6: [(1, s + "j"), (2, "j"), (1, "UiU")], 5: [(2, s), (1, "jU"), (2, "i"), (1, "U")], 4: [(1, s + "jWk")], 2: [(1, s + "jWk")], 3: [(1, s + "jkYUk")], 1: [(1, s + "jUYkk")]}[m]
    Q = {8: [(2, s), (1, "jk")], 6: [(2, s), (2, "j"), (1, "UiU")], 1: [(1, s + "jU"), (2, "Y"), (1, "k")]}.get(m, P) if last else P
    f = lambda L, t=lambda c: c: sum((lpn(n, w("".join(map(t, z)))) for n, z in L), ())
    return f(P), f(Q), f(P, lambda c: FLAG[c])
def strip(row, first, last, m, c, G, R, n):
    P, Q, F = fill(first, last, m); l2 = two("l" if first else "J"); D = "D" if first else "K"; h2 = two("h"); i2 = two("i"); N = lambda s: lpn(G - 1, w(s)); no = i2 + w("p") + h2
    if row in "MB": head = F + two("R" if first else "T")
    else: head = two("e") + w("f") + two("g")
    p = {"T": (lpn(2, w("h") + P + l2) + two("m") + w("n"), w("o") + no + lpn(2, w("h") + P + l2) + two("m") + w("n")), "O": (w("h") + P + l2 + w("m") + no + w("hn"), w("o") + no + w("h") + P + l2 + w("m") + no + w("hn")),
         "M": (lpn(2, w("m") + P + l2) + lpn(3, w("m")) + w("n"), lpn(3, w("o") + P + l2) + lpn(3, w("m")) + w("n")), "B": (w("m") + P + l2 + w("m") + no + h2 + w("n"), lpn(2, w("o") + P + l2) + w("m") + no + h2 + w("n"))}[row]
    if G > 1:
        S = lpn(2, N(D) + w("C")); K = lambda k: i2 + lpn(k, w("p") + N("B")); X = w("A") + Q + S + N("E")
        mac = {"T": w("A") + K(2) + w("C") + lpn(2, N("B") + w("C") + Q + S) + N("E") + two("C"), "O": w("A") + K(3) + w("C") + Q + S + N("E") + w("C") + K(3) + w("C"), "M": lpn(3, X) + lpn(3, w("C")), "B": lpn(2, X) + w("C") + K(3) + two("C")}[row]
        cfg = w("rst") + lpn(G, w("uvwx")) + c16.bias(G, c16.REP)
    else:
        S = two(D); K = i2 + lpn(3, w("p")); X = w("A") + Q + S
        mac = {"T": w("A") + K + lpn(2, w("B") + Q + S) + two("E"), "O": w("A") + K + w("B") + Q + S + w("E") + K + w("B"), "M": lpn(3, X) + lpn(3, w("E")), "B": lpn(2, X) + w("E") + K + two("B")}[row]
        cfg = w("rstuvw") + two("x") + c16.bias(1, c16.REP)
    mac = cfg + lpn(c, mac + w("n"))
    end = lpn(R, mac + lpn(4 * G, w("o"))) + w("Fr") if n == 1 else lpn(R, mac + lpn(n, lpn(4 * G - 1, w("o")) + w("F"))) + w("Gr")
    return head + p[0] + lpn(c - 1, p[1]) + w("oqqaa") + end
def tree(h, wd, c, G, R, n):
    V = up(wd, 8); m = (wd - 1) % 8 + 1
    def row(k):
        S = lambda v: strip(k, v == 0, v == V - 1, m, c, G, R, n)
        return S(0) + w("A") + (w("HL") if V == 1 else (lpn(V - 2, w("H") + S(1) + w("A")) + w("L") if V > 2 else w("H")) + S(V - 1) + w("AL"))
    e7 = lpn(7, w("H")); x = lpn(8, w("N")) + w("aOa"); t = w("a") + lpn(16, w("a")) + w("b"); inner = (h + 1) // 2 - 1 - h % 2
    if h == 1: return t + w("caada") + row("O") + e7 + w("aM") + x + w("aa")
    t += lpn(2, w("caad")) + w("a") + row("T") + e7 + w("aM") + x + lpn(inner, w("caadcaada") + row("M") + e7 + two("a") + w("M") + x if inner else ())
    return t + (w("caada") + row("B") + e7 + two("a") + w("M") + x + w("aa") if h % 2 else w("aMa"))
def tables(wd, c, o, G, R, n, I, O):
    import c16
    V = up(wd, 8); i = I[0]; T = c16.tables(wd, c, o, G, R, n, I, O); W4 = up(wd, 4); o4 = 4 * n * G * R
    T[0x8000] = {1: 0xfff, 2: 2, 3: (i["n"] - 1) * i["S"], 4: 2 * max(V - 2, 0), 5: W4 * (c - 1), 8: 1, 15: 2, 26: 1, 27: i["S"], 28: 2, 29: W4, 32: 1}
    T[0xa000].update({2: V * (o4 - 1), 4: V - 1, 26: V, 27: V * o}); return T
def mine(x, v): return x.op == "conv" and (x.k, x.kw, x.s, x.sw) == (3, 3, 2, 2) and x.bits == "a16_w16_a16" and len(x.inp) == 1 and v[0] == "r1" and not getattr(x, "sd", None) and (x.ho, x.wo) == (up(x.h, 2), up(x.w, 2))
def ready(x, I, O, n, v):
    G = v[1]; R = up(up(x.o, 4), n * G); c16.REP = c16.reps(x)
    try: return tree(x.h, x.w, x.c, G, R, n), kcol.lists(c16.once(tables(x.w, x.c, x.o, G, R, n, I, O)))
    finally: c16.REP = 1
