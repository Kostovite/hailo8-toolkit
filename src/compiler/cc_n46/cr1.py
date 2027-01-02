"""cr1.py: First-principles 8-bit convolution in weight order r1 (channel, kernel_row, kernel_col, G) for ANY k, s in {1,2}, pad, h, w, c, o, n, G, R (Rule 296).
Uses wcol.plan() for exact shortest 24-pixel ring shift schedules and the 3-loop 0x8000 generator (WORD, CHAN, ROW) — zero learned lib2 templates."""
import os
import wcol, kcol
from wcol import r, DOT, rd, many, runs, loops, short, go, times, SHC, FETCH, ENDW, ENDP, TAKE, WT, Z, XL, LD, MUL, NEXTSUM, OUT, OUTB, ROWIN, ROWOUT, WORD, CHAN, ROW, up

def cell_r1(pl, kw, G, st=1):
    """One kernel row of one channel in r1 order: leaves WORD back at strip's first word (does NOT step CHAN)."""
    steps, words = pl; o = []; f = 0; todo = []
    for sh, ld, k, col, mul in steps:
        a = b = c = 0
        if sh: b |= 0x20 | (SHC[8][sh] << 1)
        if ld == "p": b |= ENDP
        if ld == "w":
            b |= ENDW; c |= FETCH; f += 1
            if f < len(words): a |= rd(WORD)
            else: todo = [rd(WORD, 1)] * (len(words) - 1)   # rewind WORD back to first word of strip
        elif todo: a |= todo.pop(0)
        if col is not None: b |= TAKE; a |= (st == 2) << 30
        if mul: a |= WT; c |= MUL
        o.append(r(a, b, c))
    for x in todo: o.append(r(x))
    return tuple(o)

def tree(g, n_ring, N=16):
    kh, kw, dh, dw, h, ho, w, wo, c, G, n, R, Wd, V, st = (g[k] for k in ("kh", "kw", "dh", "dw", "h", "ho", "w", "wo", "c", "G", "n", "R", "W", "V", "s"))
    ext = (kh - 1) * dh
    pl = [wcol.plan(st * 8 * v - g["pl"], kw, dw, w, min(8, wo - 8 * v), Wd, G, 8, st) for v in range(V)]
    CELL = [cell_r1(p, kw, G, st) for p in pl]
    F = []; last = 0
    for p in pl: last = p[1][0] if p[1] else last; F.append(last)
    rows = lambda y: [st * y - g["pt"] + k * dh for k in range(kh)]
    Y = [[q for q in rows(y) if 0 <= q < h] for y in range(ho)]
    nxt = [next((q[0] for q in Y[y:] if q), h) for y in range(ho + 1)]
    STORE = (DOT,) * 4 + sum(((("l", 8 * G - 2, (OUT,)), OUT, OUT if n == 1 else OUTB) for _ in range(n)), ()) + (DOT,)
    LOAD = (DOT,) + sum(((DOT, Z, XL, LD) for _ in range(G)), ()) + (DOT,)
    m1 = r(WT | ((st == 2) << 30), TAKE, MUL); m0 = r(WT, 0, MUL)

    def one_chan(y, cell_v):
        """All kh kernel rows for 1 channel, then rewind ROW and advance CHAN (+1)."""
        b = ()
        for inn, m in runs([0 <= q < h for q in rows(y)]):
            if inn:
                body = (DOT,) + cell_v + go(ROW, dh)
                b += (("l", m, body),) if m > 1 else body
            else:
                if st == 2:
                    b += (DOT, r(0, 0x2200, 0), r(0, 0x2226, 0), r(0, 0x2226, 0), m1) + times(m * kw * G - 1, m0)
                else:
                    b += (DOT, r(0, 0xa00, 0), m1) + times(m * kw * G - 1, m0)
            b += (DOT,)
        return b + go(ROW, short(-len(Y[y]) * dh, n_ring)) + (r(rd(CHAN)), DOT)

    def strip(y, v):
        ch_loop = many(c, one_chan(y, CELL[v]))
        return loops([LOAD + ch_loop + STORE] * R)

    out = []; got = 0
    for y in range(ho):
        want = (max(max(Y[y], default=0), min(max(st * y - g["pt"] + ext, 0), h - 1)) + 1) if y < ho - 1 else h
        b = ()
        for _ in range(want - got): b += (r(0, 0, 0, 4), DOT, DOT, ROWIN)
        got = max(got, want); b += (DOT,) * 6
        S = [strip(y, v) + (DOT,) + go(WORD, short(F[(v + 1) % V] - F[v], Wd)) for v in range(V)]
        out.append(b + loops(S) + go(ROW, short(nxt[y + 1] - nxt[y], n_ring)) + (DOT,) * 7 + (ROWOUT, ("l", 7, (DOT,)), DOT, r(sy=2), DOT))
    return (DOT, ("l", N, (DOT,)), r(0, 0, 0xa0), DOT, r(NEXTSUM)) + go(WORD, short(F[0], Wd)) + go(ROW, short(nxt[0], n_ring)) + loops(out) + (DOT,) + go(WORD, short(-F[0], Wd)) + (DOT, r(NEXTSUM), DOT)

def tables(g, I, O):
    i, o = I[0], O[0]; R, G, n, c, V, W = (g[k] for k in ("R", "G", "n", "c", "V", "W")); u = 8 * n * G; kw, kh = g["kw"], g["kh"]
    return {
        0: {0: 1, 1: 1, 2: 2048 - 16 * G * R, 3: n - 1, 4: n - 1, 5: 1, 25: 2 ** (len(O) + 1) - 2},
        0x120: {3: 2, 59: 0xf1f, 62: 0xff800},
        0xb000: {1: 0xfff},
        0xd000: {1: 0xfff, 3: c * kh * kw * G * R - 1, 27: 1},
        0x8000: {1: 0xfff, 2: W - 1, 3: W * (c - 1), 4: (i["n"] - 1) * i["S"], 26: 1, 27: W, 28: i["S"]},
        0xa000: {1: 0xfff, 2: V * (u * R - 1), 4: V - 1, 11: (o["n"] - 1) * o["S"], 15: 2, 16: 2, 26: V, 27: V * g["o"], 28: 1, 35: o["S"]},
        0xe000: {1: 0xfff, 2: 8 * G * R - 4, 6: None, 26: 4, 30: None},
    }

def ready(x, I, O, n, v):
    ph = max((x.ho - 1) * x.s + x.k - x.h, 0); pw = max((x.wo - 1) * x.sw + x.kw - x.w, 0)
    if not str(x.pad).startswith("SAME") and (ph or pw): raise KeyError("the layer says no padding, its output size needs some")   # never guess: the window would start one pixel late without a message (RULES 321)
    pads = (ph - ph // 2, ph // 2, pw - pw // 2, pw // 2) if x.pad == "SAME" else (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2) if str(x.pad).startswith("SAME") else (0, 0, 0, 0)
    g = dict(kcol.geom(x.k, x.kw, 1, 1, *pads), h=x.h, ho=x.ho, w=x.w, wo=x.wo, W=up(x.w, 8), V=up(x.wo, 8), R=up(up(x.o, 8), n * v[1]), G=v[1], n=n, c=x.c, s=x.s, o=x.o)
    return tree(g, I[0]["n"]), kcol.lists(tables(g, I, O))
