"""c72.py: 16-bit conv 7x7 stride 2 (three pixels of padding) as ONE layer, by formula from stock files (lab/rules/c72chk.py compares every sample). The family of c162.py: output rows one after the other, strips of 4 output (8 input) columns,
per strip phase 1 (windows of all channels into the buffer) and phase 2 (the 49 taps of all channels for G groups of 4 outputs, R rounds).
A row is described by (a, q, b): kernel rows missing above, present, missing below. FILL: how the columns of a strip come into the shift registers; the last strip depends on its own width m = (width - 1) % 8 + 1, the strip before it only on m = 1."""
import w16, kcol, c16
from w16 import r, DOT, lpn, up
_ = {"x": (0x8000, 0x2000, 0x800), "f": (0, 0x2200, 0), "m": (0x8000, 0x2026, 0x800), "6": (0, 0x26, 0), "2": (0, 0x22, 0), "4": (0, 0x24, 0), "z": (0, 0x2222, 0), "d": (0x8000, 0x2200, 0), "p": (0x8000, 0x2226, 0), "k": (0, 0x2226, 0)}
def F(s, flag=0):
    o = (); i = 0; g = lambda c: (r(0, _[c][0], _[c][1], _[c][2] | flag),)
    while i < len(s):
        if s[i + 1:i + 2] == "(": o += lpn(int(s[i]), g(s[i + 2])); i += 4
        else: o += g(s[i]); i += 1
    return o
# (phase 1, phase 2) of the last strip by its width; x = next word of the row (f in the first strip: nothing there yet)
LAST = {1: ("xm2d4p26", "xm2d4p26"), 2: ("x2(m)22(d)2p26", "x2(m)22(d)2p26"), 3: ("xm4d2p26", "xm4d2p26"), 4: ("xmpp26", "x2(m)p26"), 5: ("2(x)m2d426", "2(x)m2d426"), 6: ("2(x)2(m)22(d)226", "2(x)2(m)23(d)26"), 7: ("2(x)m4d226", "2(x)m42(d)26"), 8: ("2(x)mp26", "2(x)mp26")}
FULL = ("2(x)mm62", "3(x)m62"); PRE1 = ("2(x)mmz42", "3(x)mz42")   # n(w) = stock writes the repeated word as a loop
def fill(first, kind, m):
    P, Q = LAST[m] if kind == "last" else PRE1 if kind == "pre" and m == 1 else FULL
    f = lambda s: s.replace("x", "f") if first else s
    return f(P), f(Q)
W0 = lambda *a: (r(0, *a),)
NEXT, BG = W0(0x20000, 0, 0), W0(0x500000, 0, 0); END = W0(0x14000, 0, 0)
def parts(a, q, b):
    """(separator before a present row, end word of the pipeline) as letters: i = plain, p = with the shift of a finished row"""
    return "i" if a else "p", "i" if b else "p"
def strip(row, first, kind, m, c, G, R, n):
    a, q, b = row; P, Q = fill(first, kind, m); hi = 0x40008000 if first else 0x40000000; sep, clo = parts(a, q, b)
    i_, p_ = W0(0, 0x80000000, 0x8000), W0(0x40000000, 0x80000022, 0x8000); w1 = dict(i=i_, p=p_); sh = lpn(6, W0(hi, 0x80000000, 0x8000)); none = lpn(2, F("f")) + lpn(2, F("k")) + F("6") + lpn(6, i_)
    if a: head = lpn(2, F("f", 16)) + lpn(2, F("k", 16)) + F("6", 16) + lpn(6, W0(0, 0x80000000, 0x8010))
    else: head = tuple(F(P, 16)) + lpn(6, W0(hi, 0x80000000, 0x8010))
    body = F(P) + sh
    one = lpn(max(a - 1, 0), i_ + none) + lpn(q - (not a), w1[sep] + body) + lpn(b, p_ + none) + lpn(q, w1[clo]) + END
    more = lpn(a, NEXT + none) + lpn(q, (w1[sep] if a else NEXT) + body) + lpn(b, p_ + none) + lpn(q, w1[clo]) + END
    lo = 0x40208000 if first else 0x40200000; D = W0(lo, 0x80000000, 0x8020); C = W0(0x200000, 0x80000000, 0x8020); C0 = W0(0x200000, 0, 0x8020); E = W0(0x40200000, 0x80000022, 0x8020); L = F("6"); pre = lpn(2, F("f")) + lpn(2, F("k"))
    w2 = dict(i=C, p=E); g = G - 1
    t3 = (lpn(1, W0(0x700000, 0, 0))); u, v = W0(0, 0x2080, 0), W0(0, 0x20a6, 0); ww, x1, x2 = W0(0, 0x20000000, 0x8000), W0(4, 0x80000000, 0x220), W0(4, 0, 0x220); z1, z2 = W0(0x100000, 0xe0000001, 0x8020), W0(0x100000, 0xa0000001, 0x8060); dot = (DOT,)
    if G == 1:
        miss = pre + lpn(7, L); mac = lpn(a, BG + miss) + lpn(q, (C if a else BG) + F(Q) + lpn(6, D)) + lpn(b, E + miss) + lpn(q, w2[clo]) + END
        cfg = t3 + lpn(2, u + v) + L + ww + x1 + lpn(2, x2) + c16.bias(1, c16.REP)
    else:
        N = lambda s: lpn(g, s); S = lpn(6, N(D) + C0)
        if a and q <= 3: mac = lpn(a, BG + pre + lpn(7, L + N(C))) + lpn(q, C0 + F(Q) + S + N(E)) + lpn(b, C0 + pre + lpn(7, L + N(C))) + lpn(q, C0) + END   # at most half of the kernel rows present (maps of 1 - 3 rows)
        elif a: mac = lpn(a - 1, BG + pre + lpn(7, L + N(C))) + (C0 if a > 1 else BG) + pre + lpn(6, L + N(C)) + C0 + lpn(q, N(C) + C0 + F(Q) + S) + N(E) + lpn(b, C0 + pre + lpn(7, L + N(C))) + lpn(q, C0) + END
        else: mac = lpn(q, BG + F(Q) + S + N(E)) + lpn(b, C0 + pre + lpn(7, L + N(C))) + lpn(q, C0) + END
        cfg = t3 + lpn(2, u + v) + lpn(G, L + ww + x1 + x2) + c16.bias(G, c16.REP)
    mac = cfg + lpn(c, mac)
    end = lpn(R, mac + lpn(4 * G, NEXT)) + W0(0x200, 0x10800000, 0x429) if n == 1 else lpn(R, mac + lpn(n, lpn(4 * G - 1, NEXT) + W0(0x200, 0x10800000, 0x429))) + W0(0x2c0, 0x10800000, 0x429)
    s1 = W0(0, 0, 0x100); return head + one + lpn(c - 1, more) + NEXT + s1 * 2 + dot * 2 + end + t3
def rows(h):
    """(missing above, present, missing below, input rows to load, input rows done with) per output row"""
    ho = up(h, 2); o = []; have = 0
    for k in range(ho):
        a = max(0, 3 - 2 * k); b = max(0, 2 * k + 4 - h); top = max(0, 2 * k - 3); need = min(h, 2 * k + 4); o.append((a, 7 - a - b, b, need - have, max(0, 2 * k - 1) - top)); have = need
    return o, h - max(0, 2 * ho - 3)   # second value: rows left at the end of the frame
def tree(h, wd, c, G, R, n):
    V = up(wd, 8); m = (wd - 1) % 8 + 1; H, L, Mk = W0(0x38000, 0, 0), W0(0x18000, 0, 0), W0(0x10000, 0, 0); dot = (DOT,); LOAD = (r(4, 0, 0, 0), DOT, DOT, r(0, 0, 0, 0x80000))
    x = lpn(8, W0(0x1400, 0, 0x40000)) + dot + (r(2, 0, 0, 0),) + dot; e7 = lpn(7, H); RR, left = rows(h)
    rel = lambda k: dot if k <= 0 else lpn(k, dot) + Mk
    def row(k):
        S = lambda first, kind: strip(k, first, kind, m, c, G, R, n) + BG
        if V == 1: return S(True, "last") + H + L
        if V == 2: return S(True, "pre") + H + S(False, "last") + L
        if m == 1: return S(True, "full") + lpn(V - 3, H + S(False, "full")) + (L if V > 3 else H) + S(False, "pre") + L + S(False, "last") + L
        return S(True, "full") + lpn(V - 2, H + S(False, "full")) + L + S(False, "last") + L
    body = [(lpn(nl, LOAD) if a else LOAD * nl) + dot + row((a, q, b)) + e7 + rel(d) + x for a, q, b, nl, d in RR]; t = dot + lpn(16, dot) + (r(0, 0, 0, 0xa0),); i = 0
    while i < len(body):
        j = i
        while j < len(body) and body[j] == body[i]: j += 1
        t += lpn(j - i, body[i]); i = j
    return t + rel(left) + dot
def tables(wd, c, o, G, R, n, I, O):
    import c16
    V = up(wd, 8); i = I[0]; T = c16.tables(wd, c, o, G, R, n, I, O); W4 = up(wd, 4); o4 = 4 * n * G * R; k = 49 * c * G
    T[0x8000] = {1: 0xfff, 2: 3, 3: (i["n"] - 1) * i["S"], 4: 2 * max(V - 2, 0), 5: W4 * (c - 1), 8: 1, 15: 2, 26: 1, 27: i["S"], 28: 2, 29: W4, 32: 1}
    T[0xa000].update({2: V * (o4 - 1), 4: V - 1, 26: V, 27: V * o}); T[0xd000].update({3: k * R - 1, 5: k * (R - 1), 29: k}); return T
def mine(x, v): return x.op == "conv" and (x.k, x.kw, x.s, x.sw) == (7, 7, 2, 2) and x.bits == "a16_w16_a16" and len(x.inp) == 1 and v[0] == "r1" and not getattr(x, "sd", None) and (x.ho, x.wo) == (up(x.h, 2), up(x.w, 2))
def ready(x, I, O, n, v):
    G = v[1]; R = up(up(x.o, 4), n * G); c16.REP = c16.reps(x)
    try: return tree(x.h, x.w, x.c, G, R, n), kcol.lists(c16.once(tables(x.w, x.c, x.o, G, R, n, I, O)))
    finally: c16.REP = 1
