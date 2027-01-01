"""dw52.py: 8-bit depthwise 5x5 stride 2, whole layer by formula from stock files (lab/rules/dw52chk.py compares every sample). Three nested parts:
rows (missing kernel rows above / below), channels in groups of 8, strips of the output (each takes two input strips and the neighbours). The shifts of the last strip depend only on w % 8 and on the parity of the input strips."""
from w16 import r, DOT, lpn, up
import kcol
def W(s): a, b, c, d = (int(z, 16) for z in s.split("/")); return r(a, b, c, d)
A = {k: W(v) for k, v in (z.split() for z in "a 0/0/0/0,b 0/0/0/a0,c 0/14/0/8,d 4/0/0/8,e 0/0/0/8,f 0/0/0/80008,g 2/0/0/8,h 0/0/20000880/800a,i 0/0/80000000/228,j 0/0/0/228,k 0/0/a00/8,l 0/100000/80000000/8008,m 0/0/2200/8,n 0/8000/2026/808,o 0/0/22/8,p 0/8000/2200/8,q 0/0/24/8,r 0/0/26/8,s 0/40108000/80000000/8008,t 0/40100000/80000020/8008,u 0/200/10800000/428,v 0/14000/0/8,w 0/28000/0/8,x 0/18000/0/8,y 0/0/0/9,z 0/4/0/9,A 0/200004/0/8,B 0/1000/0/40008,C 0/10000/0/8,D 0/14/0/0,E 0/8000/2226/8,F 0/200000/0/8,G 0/4/0/8,H 0/8000/2000/808,I 0/40100000/80000000/8008,J 0/0/20/8".split(","))}
w = lambda s: tuple(A[c] for c in s); two = lambda c: lpn(2, w(c))
CORE = {1: w("nJpqJ"), 2: w("nopq"), 3: w("noJ") + two("p") + w("oJ"), 4: two("n") + w("o") + two("p") + w("o"), 5: two("n") + w("oJpoJ"), 6: w("nqpo"), 7: w("nqJpJ"), 8: w("nE")}   # by the columns of the last input strip
def shifts(v, V, wd):
    """output strip v of a row"""
    M = "H" if v else "m"; Vo = up(V, 2)
    if v < Vo - 1: return w(M + "nnnrq")
    c = CORE[(wd - 1) % 8 + 1]; return (w(M) + c + w("Eqr")) if V % 2 else (two(M) + c + w("qr"))
def cell(v, V, wd, mt, mb):
    """mt, mb: kernel rows above / below the picture"""
    n = 5 - mt - mb; P = shifts(v, V, wd) + lpn(4, w("I" if v else "s"))
    top = w("hije") + lpn(mt, w("k") + lpn(4, w("l"))) + lpn(n, w("l") + P) if mt else w("hij") + lpn(n, w("e") + P)
    return top + (lpn(mb, w("tk") + lpn(4, w("l"))) + w("l") if mb else w("t")) + lpn(n, w("u"))
def strips(wd, mt, mb):
    V = up(wd, 8); Vo = up(V, 2); X = lambda v: cell(v, V, wd, mt, mb)
    if Vo == 1: return X(0) + w("vwxw")
    return X(0) + w("v") + lpn(Vo - 2, w("w") + X(1) + w("v")) + w("w" if Vo == 2 else "x") + X(Vo - 1) + w("vxw")
def channels(c, X):
    G = up(c, 8); q = c - 8 * (G - 1); s = w("F" if G > 1 else "e") + X; y = w("y") + X; z = w("z") + X
    head = lpn(G - 1, lpn(2, lpn(3, w("e") + X) + y) + w("z")) if G > 1 else ()
    if q <= 4: return head + lpn(q, s) + w("y") + lpn(8 - q, w("G")) + w("y")
    return head + lpn(3, s) + y + lpn(q - 4, z) + (lpn(8 - q, w("y")) if q < 8 else ()) + w("y")
def tree(h, wd, c):
    ho = up(h, 2); load = w("deef"); O = []
    for y in range(ho):
        mt = max(0, 2 - 2 * y); mb = max(0, 2 * y + 2 - (h - 1)); new = 3 if y == 0 else 2 - (mb if mb < 2 else 2)
        O.append((load * new if new else (), channels(c, strips(wd, mt, mb))))
    end = lambda first: lpn(7, w("A")) + w("e" if first else "eCC") + lpn(8, w("B")) + w("ege")
    t = w("a") + lpn(16, w("a")) + w("bc") + O[0][0] + w("ge") + O[0][1] + end(True); rows = [a + b + end(False) for a, b in O[1:]]
    t += rows[0]; mid = rows[1:]; i = 0
    while i < len(mid):
        j = i
        while j < len(mid) and mid[j] == mid[i]: j += 1
        t += lpn(j - i, mid[i]); i = j
    return t + (w("e") if h % 2 else two("e")) + w("CDa")
def tables(wd, c, I, O):
    V = up(wd, 8); Vo = up(V, 2); G = up(c, 8); i, o = I[0], O[0]; P = 1024 - 4 * up(328 * G, 64)   # partial sums start behind the weights and biases (200 + 128 bytes per group), rounded up to 64 bytes
    return {0: {0: 1, 1: 1, 2: 2048 - 16 * G, 4: 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0x8000: {1: 0xfff, 2: 3, 3: (i["n"] - 1) * i["S"], 4: 2 * max(0, Vo - 2), 5: V * (c - 1), 6: 1, 15: 2, 17: 2, 26: 1, 27: i["S"], 28: 2, 29: V, 30: 1},
            0xa000: {1: 0xfff, 2: Vo * c - 1, 26: 1, 9: (o["n"] - 1) * o["S"], 33: o["S"]}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff, 2: 24, 3: 25 * (G - 1), 26: 1, 27: 25}, 0xe000: {1: 0xfff, 2: 8 * G - 4, 6: P, 26: 4, 30: P}}
def mine(x): return x.op == "dw" and (x.k, x.s) == (5, 2) and x.bits == "a8_w8_a8" and x.h >= 3 and x.ho == up(x.h, 2) and x.wo == up(x.w, 2) and not getattr(x, "sd", None)
def ready(x, I, O): return tree(x.h, x.w, x.o), kcol.lists(tables(x.w, x.o, I, O))
