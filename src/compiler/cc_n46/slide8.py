"""slide8.py: 8-bit depthwise layer whose window GLIDES over up to 9 strips (RULES 103.232).  Built from the limits of the chip, not from a stock program:
 * one step reads one channel, so the 8 lanes of a unit hold 8 output ROWS of that channel (wcol.lanekernel): one input row serves k output rows at once
 * a unit has 9 places for sums: one strip of 8 columns each.  The window (ring of 24 pixels) goes on from strip to strip: 1 load and kw products per strip instead of a new start
 * pointers cost nothing: loops of the address generators as long as their pattern wrap by themselves; the way back over the rows rides on the output steps, whose read field is free
 Order: block of 8 output rows, channel, group of G strips, kernel row, strip, kernel column.  Groups may overlap: strips calculated twice are written twice with the same values."""
import kcol, wcol, functools
from wcol import OUTB, r, DOT, rd, many, runs, loops, short, turns, SHC, Z, XL, LD, OUT, ROWIN, ROWOUT, NEXTSUM, TAKE, ENDW, ENDP, FETCH, up
WORD, CHAN, ROW, GRP, ONE = 0, 1, 2, 3, 4   # loops of the read generator
SKW = int(__import__('os').environ.get('OWN_SKW', 0)); SKD = int(__import__('os').environ.get('OWN_SKD', 0)); SKIP, ECH = [int(z) for z in __import__('os').environ.get('OWN_SKL', '5,6').split(',')]   # read loops: from the main channels to the ones of the second input, next channel there
KCOL, KROW, KCHAN = 2 << 20, 3 << 20, 4 << 20   # weights: next column, row, channel (loops 1, 2, 3)
SUMCH = 8   # sums: biases of the next channel (loop 1)
@functools.lru_cache(None)
def groups(V, kh, kw, st=1, cin=1, ex=0):
    """(strips per group, groups, distance of two groups) with the fewest steps"""
    best = None
    for ng in range(1, V + 1):
        for d in ([1] if ng == 1 else range(1, 10)):
            G = V - (ng - 1) * d
            if not 1 <= G <= 9 or ng > 1 and d > G: continue
            c = ng * ((kh * cin + ex) * (kw * G + (5 * G if st == 2 and kw >= 7 else G if kw == 5 or st == 2 else 0) + 4) + 12 * G + 8)
            if best is None or c < best[0]: best = c, G, ng, d
    return best
def rowplan(g, G, ng, d, i):
    """steps of one kernel row and channel for group i -> (steps, number of word moves)"""
    st = g["s"]; v0 = g.get("v0", 0); p0 = 8 * st * (v0 + d * i) - g["pl"]; show = [p0 + 8 * st * s + j * g["dw"] for s in range(G) for j in range(g["kw"])]
    if g["kw"] > 1 and g["dw"] > 1: show = sorted(show)
    assert show == sorted(show), "columns of two strips interleave"
    pl, words = wcol.plan(p0, G * g["kw"], g["dw"], g.get("wF") or g["w"], min(8, (g.get("woF") or g["wo"]) - 8 * (v0 + d * i)), g["W"], 1, 8, st, tuple(show)); return pl, words
def tree(g, n_ring, sl):
    L = g.get("rl") or 1; G, ng, d = sl; st = g["s"]; kh, h, W, C = g["kh"], g["h"], g["W"], g["R"]; B = up(g["ho"], L); cin = g["cr"]; dh = g["dh"]; n = g["n"]; kw = g["kw"]
    N, lo = span(g, sl); x0 = g.get("x0", 0); rows = lambda y: [st * L * y - g["pt"] + k * dh for k in range(kh)]; Y = [[q for q in rows(y) if 0 <= q < h] for y in range(B)]; nxt = [next((q[0] for q in Y[y:] if q), h) for y in range(B + 1)]
    ex = g.get("ex"); kc = (kh - 1) // 2
    if ex: assert st == 1 and cin > 1 and g["pt"] == kc * dh and 2 * g["pl"] == (kw - 1) * g["dw"], "second input: window not centred"
    def row(i, extra=False):
        """one kernel row: the moves ride on the steps"""
        if extra:   # one channel of the second input: every strip meets the centre column, kw copies of the factor; the word is taken once and held
            v = g.get("v0", 0) + d * i; pl, words = wcol.plan(8 * v, G, 1, g.get("wF") or g["w"], min(8, (g.get("woF") or g["wo"]) - 8 * v), W, 1, 8, 1, tuple(8 * (v + s) for s in range(G)))
            pl = [z for q in pl for z in ([q] if q[3] is None else [(*q[:3], 0, q[4])] + [(0, None, None, j, True) for j in range(1, kw)])]
        else: pl, words = rowplan(g, G, ng, d, i)
        first = x0 + st * d * i + (lo if i else 0); assert all(first <= w < first + N for w in words), (words, first, N)
        lead = (words[0] - first) if words else N; o = []; todo = [rd(WORD)] * lead; seen = 0
        for sh, ld, k, col, mul in pl:
            a = b = c = 0
            if sh: b |= 0x20 | SHC[8][sh] << 1
            if ld == "p": b |= ENDP
            if ld == "w":
                while todo: a_ = todo.pop(0); o.append((a_, 0, 0))   # pointer not there yet
                b |= ENDW; c |= FETCH; a |= rd(WORD); seen += 1
                if seen == len(words): todo = [rd(WORD)] * (N - lead - len(words)) + [rd(ECH if extra else ROW if cin == 1 else CHAN)]
            elif todo and (seen < len(words) and lead or seen == len(words)): a |= todo.pop(0)
            if col is not None: b |= TAKE if not extra or col == 0 else 0; a |= KCOL | (st == 2) << 30; c |= 0x8020 if col % kw == kw - 1 else 0x8000   # the place for the sum changes with the strip
            o.append((a, b, c))
        o += [(q, 0, 0) for q in todo]
        if o[0][0] >> 20 & 7: o.insert(0, (0, 0, 0))
        if extra: o = [(0, 0, 0)] * SKD + o
        o[0] = (o[0][0] | KROW, *o[0][1:]); return tuple(r(*q) for q in o)   # weights: rows are stored one place later, so the move stands in front
    pad = (r(KROW), r(0, 0xa00, 0)) + tuple(r(KCOL, TAKE if j == 0 else 0, 0x8020 if j % kw == kw - 1 else 0x8000) for j in range(G * kw))   # a row outside the picture: the padding value for all weights
    R_ = [row(i) for i in range(ng)]; E_ = [row(i, True) for i in range(ng)] if ex else None; LOAD = (DOT,) + (DOT, Z, XL, LD) * G + (DOT,); out = []; got = 0
    def group(y, i):
        b = LOAD
        for inn, m in runs([2 if ex and k == kc else int(0 <= q < h) for k, q in enumerate(rows(y))]):
            if not inn: b += many(m * cin, pad)
            elif cin == 1: b += many(m, R_[i])
            elif inn == 2: b += (DOT,) + many(cin, R_[i]) + (DOT,) * SKW + (r(rd(SKIP)),) + (DOT,) * (3 + SKW) + many(ex["n"] * ex["p"], E_[i]) + (DOT,) * SKW + (r(rd(SKIP)),) + (DOT,) * (2 + SKW) + go(ROW, dh) + (DOT,)   # the second input stands under the middle of the kernel
            else: k_ = (DOT,) + many(cin, R_[i]) + go(ROW, dh); b += (("l", m, k_),) + (DOT,) if m > 1 else k_ + (DOT,)   # all input channels of a kernel row, then the next row
        back = short(-len(Y[y]) * dh, n_ring); mv = rd(ROW, int(back < 0)); back = abs(back); last = i == ng - 1; q = [r(rd(GRP) if ng > 1 else 0), r((KCHAN | SUMCH | (rd(CHAN) if cin == 1 else 0)) if last else 0), DOT, DOT]
        if ng > 1 and lo and (i == 0 or last): q[2] = r(rd(ONE))   # word in front of the group: from the second group on
        E = (([OUT] * L + [r(0, OUT[2][1], OUT[2][2] & ~0x400)] * (8 - L)) * G if g.get("rl") else ([OUT] * (8 * G - 1) + [OUT if n == 1 else OUTB]) * n); m = min(back, len(E)); E[:m] = [r(q_[2][0] | mv, *q_[2][1:]) for q_ in E[:m]]   # lanes without a row: no store, the write pointer stands
        return b + tuple(q) + many(back - m, (r(mv),)) + sum((many(n, (w,)) for w, n in runs(E)), ()) + (DOT,)
    for y in range(B):
        want = min(max(max(Y[y], default=0), min(max(st * L * y - g["pt"] + (kh - 1) * dh, 0), h - 1)) + 1, h) if y < B - 1 else h; b = ()
        for _ in range(want - got): b += (r(0, 0, 0, 4), DOT, DOT, ROWIN)
        got = max(got, want); ch = loops([group(y, i) for i in range(ng)]); b += (DOT,) * 6 + ((("l", C, (DOT,) + ch), DOT) if C > 1 else ch)
        out.append(b + go(ROW, short(nxt[y + 1] - nxt[y], n_ring)) + (DOT,) * 7 + (ROWOUT, ("l", 7, (DOT,)), DOT, r(sy=2), DOT) * L)
    return (DOT, ("l", lcm16(G), (DOT,)), r(0, 0, 0xa0), DOT, r(NEXTSUM)) + go(ROW, short(nxt[0], n_ring)) + loops(out) + (DOT, r(NEXTSUM), DOT)
go = wcol.go
def lcm16(G): return 16   # the start brings the counter of the places to 0 (short cycle 1)
def span(g, sl):
    """(words a row of a group takes from memory, 0 or -1 = first of them seen from the group's first strip)"""
    G, ng, d = sl
    if "v0" in g:   # piece along the width: the pointer starts at strip x0 of the row; exactly the words the groups see
        w = [(rowplan(g, G, ng, d, i)[1], g["x0"] + g["s"] * d * i) for i in range(ng)]; lo = min([0] + [a[0] - f for a, f in w[1:] if a]); w = [(a, f + (lo if i else 0)) for i, (a, f) in enumerate(w)]; return max([1] + [a[-1] - f + 1 for a, f in w if a]), lo
    if ng == 1: return g["W"], 0
    lo = -1 if g["pl"] > 0 else 0; st = g["s"]; return (8 * st * (G - 1) + 7 * st - g["pl"] + (g["kw"] - 1) * g["dw"]) // 8 - lo + 1, lo
def tables(g, I, O, sl):
    G, ng, d = sl; i, o = I[0], O[0]; W, C, V = g["W"], g["o"], g["V"]; kw, kh = g["kw"], g["kh"]; N, lo = span(g, sl); T = wcol.tables(g, I, O)
    c = g["cr"]; R = g["R"]; T[0x8000] = {1: 0xfff, 2: N - 1, 3: W * ((C if c == 1 else c) - 1), 4: (i["n"] - 1) * i["S"], 5: g["s"] * d * (ng - 1), 6: lo & 0x1ffff if ng > 1 else 0, 26: 1, 27: W, 28: i["S"], 29: g["s"] * d if ng > 1 else 0, 30: lo & 0x1ffff if ng > 1 else 0}
    T[0xd000] = {1: 0xfff, 3: kw - 1, 4: kw * (kh * c - 1), 5: kw * kh * c * (R - 1), 27: 1, 28: kw, 29: kw * kh * c}
    if g.get("ex"):   # behind the centre row of the kernel: n channels of the second input, p times
        e = g["ex"]; a = W * (e["C"] + e["at"]); k_ = kh * c + e["n"] * e["p"]; T[0x8000].update({2 + SKIP: a, 26 + SKIP: a, 2 + ECH: W * (e["n"] - 1), 26 + ECH: W if e["n"] > 1 else 0}); T[0xd000].update({4: kw * (k_ - 1), 5: kw * k_ * (R - 1), 29: kw * k_})
    T[0xe000].update({2: 4, 26: 4, 3: 8 * (R - 1), 27: 8})
    if not g.get("rl"): n = g["n"]; T[0xa000] = {1: 0xfff, 2: 7 * V, 3: G - 1, 4: 8 * V * (n - 1), 5: d * (ng - 1), 6: 8 * V * n * (R - 1), 11: (o["n"] - 1) * o["S"], 15: 2, 16: 2, 17: 2, 18: 2, 26: V, 27: 1, 28: 8 * V, 29: d if ng > 1 else 0, 30: 8 * V * n if R > 1 else 0, 35: o["S"]}; return T   # lane = channel, strip, unit, group of strips, round
    T[0xa000] = {1: 0xfff, 2: (g["rl"] - 1) * o["S"], 3: G - 1, 4: d * (ng - 1), 5: V * (C - 1), 11: (o["n"] - 1) * o["S"], 15: 2, 16: 2, 17: 2, 26: o["S"], 27: 1, 28: d if ng > 1 else 0, 29: V, 35: o["S"]}
    return T
