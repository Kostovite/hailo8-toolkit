"""wcol.py: 8-bit convolution with ANY window (height, width, dilation, padding) at stride 1, calculated from the laws of the chip; nothing is learned from stock programs.
Every output row reads its kernel rows again from the input ring (no stored partial sums).  Order: output row, strip of 8 columns, round, kernel row, channel, kernel column, slot; weights lie in the order they are read (num.wsteps kc), so that they can also stream in from L3.
PIXELS: the window is a ring of 24 places (3 words), multipliers take places 0 - 7.  A step may turn the ring by 1, 2, 6 or 8, then load a word (input or padding value) at places 16 - 23, then hand places 0 - 7 to the multipliers.
 plan() = shortest list of steps (breadth first) that shows every kernel column its 8 pixels.  Padding loaded over the unused end of the last word gives the right border at every width.
LOOPS have a delay slot: from the second turn on the word BEHIND the loop is executed in place of its first word.  many(n, body) writes the last turn out, or the body and the word behind start with an empty step.
16 BIT: a word is 4 pixels of 2 bytes, the same ring holds 12 pixels and turns by 1, 3 or 4.  The window is walked twice: first every pixel times the zero point of the weights (one address, sum stored once), then for every round
 that sum is loaded into all slots, the bias is added and the real weights follow (RULES 103.43 - 47)."""
import functools, kcol, os
r = lambda a=0, b=0, c=0, sy=0: ("r", sy, (a, b, c)); DOT = r()
SHC = {8: {1: 0, 2: 1, 6: 2, 8: 3}, 4: {1: 1, 3: 2, 4: 3}}   # pixels per word: turn in pixels -> code
FETCH, ENDW, ENDP, TAKE = 0x800, 0x2000, 0x2200, 0x80000000
rd = lambda loop, back=0: (2 * (loop + 1) + back) << 14; WT = 2 << 20   # weights: loop 1
Z, XL, LD = r(0, 0x20000880, 0x8002), r(4, TAKE, 0x220), r(4, 0, 0x220); MUL = 0x8020; NEXTSUM = 10 << 1
OUT, OUTB = r(0x200, 0x10800000, 0x429), r(0x2c0, 0x10800000, 0x429); ROWIN, ROWOUT = r(0, 0, 0x80000), r(0x1400, 0, 0x40000)
WORD, CHAN, ROW = 0, 1, 2   # loops of the read generator
up = lambda a, b: -(-a // b)
def many(n, body):
    body = tuple(body)
    return () if n < 1 else body * n if n < 3 else (("l", n - 1, body),) + body
@functools.lru_cache(None)
def turns(n, U=8):
    """fewest turns that make n places"""
    return () if n == 0 else min((turns(n - a, U) + (a,) for a in SHC[U] if a <= n), key=len)
@functools.lru_cache(None)
def plan(p0, kw, dw, w, wo, W, G, U=8, st=1, show=None):
    """steps of one channel and kernel row -> ([(turn, load, word number, kernel column that starts here, multiplies)], words).  p0 = pixel under the first kernel column for output column 0 of the strip; wo = columns wanted; U = pixels per word (the numbers below are for 8).
    Think of the ring as a window that glides over the row, q = pixel at place 0.  All stops are forced: word k can only be loaded at q = 8 k - 16, padding for the pixels from a on at q = a - 16, column j is shown at q = p0 + j dw.  Shortest turns between the stops = shortest plan"""
    show = list(show or [p0 + j * dw for j in range(kw)]); need = {q + st * i for q in show for i in range(wo)}; L = {}
    words = {q // U for q in need if 0 <= q < w}; words = list(range(min(words), max(words) + 1)) if words else [];   # without gaps: the word pointer moves on by one per fetch (RULES 103.171)
    [L.__setitem__(U * k - 2 * U, ("w", k)) for k in words]; [L.__setitem__(U * (q // U) - 2 * U, ("p", None)) for q in need if q < 0]
    right = [q for q in need if q >= w]   # pixels right of the picture; the unused end of the last word is overwritten with padding
    while right: k = min(right); b = k - (k - w) % U; assert b - 2 * U not in L; L[b - 2 * U] = ("p", None); right = [q for q in right if not b <= q < b + U]
    stops = sorted([(q, 0, x) for q, x in L.items()] + [(q, 1, j) for j, q in enumerate(show)]); at = stops[0][0]; o = []; take = -G   # take = step of the last column shown
    for i, (q, kind, x) in enumerate(stops):
        t = turns((q - at) % (3 * U) if q - at >= 3 * U else q - at, U)   # nothing that is still needed lies further back than one whole turn
        o += [[s, None, None, None] for s in t]; at = q
        if kind == 0:
            if not t: o.append([0, None, None, None])
            o[-1][1], o[-1][2] = x
        else:
            if not o or not t and o[-1][3] is not None: o.append([0, None, None, None])
            while len(o) - 1 < take + G: o.append([0, None, None, None])
            o[-1][3] = x; take = len(o) - 1
    while len(o) < take + G: o.append([0, None, None, None])
    T = [i for i, y in enumerate(o) if y[3] is not None]; busy = {i + g for i in T for g in range(G)}
    return [(s, l, k, j, i in busy) for i, (s, l, k, j) in enumerate(o)], words
def show_ok(pl, p0, kw, dw, w, wo, G, U=8, st=1):
    """runs a plan on a ring of 24 places and looks whether every column sees its pixels"""
    ring = [None] * (3 * U); seen = 0; left = 0
    for sh, ld, k, j, mul in pl[0]:
        ring = ring[sh:] + ring[:sh]
        if ld == "p": ring[2 * U:] = [-1] * U
        if ld == "w": ring[2 * U:] = [U * k + i if U * k + i < w else -2 for i in range(U)]
        if j is not None:
            if j != seen or left: return False
            seen += 1; left = G
            for i in range(wo):
                q = p0 + j * dw + st * i
                if ring[st * i] != (q if 0 <= q < w else -1): return False
        if mul != (left > 0): return False
        left -= mul
    return seen == kw and left == 0
def cell(pl, kw, G, U=8, zpk=False, st=1):
    """one channel of one kernel row; behind the last fetch the word pointer goes back to the first word and the channel pointer on"""
    steps, words = pl; o = []; f = 0; todo = []
    for sh, ld, k, col, mul in steps:
        a = b = c = 0
        if sh: b |= 0x20 | SHC[U][sh] << 1
        if ld == "p": b |= ENDP
        if ld == "w":
            b |= ENDW; c |= FETCH; f += 1
            if f < len(words): a |= rd(WORD)
            else: todo = [rd(WORD, 1)] * (len(words) - 1) + [rd(CHAN)]
        if not a and todo: a |= todo.pop(0)
        if col is not None: b |= TAKE; a |= (st == 2) << 30   # stride 2: multiplier p takes place 2p of the ring
        if mul: a |= 0 if zpk else WT; c |= 0x8000 if zpk else MUL   # zpk: first walk at 16 bit, always the same weight and slot
        o.append((a, b, c))
    if not words: todo = [rd(CHAN)]; o = [((x[0] | todo.pop()) if todo and not x[0] >> 14 & 31 else x[0], *x[1:]) for x in o]
    return tuple(r(*x) for x in o) + tuple(r(m) for m in todo)
def go(loop, n): return many(abs(n), (r(rd(loop, int(n < 0))),))
def short(n, N): n %= N; return n if n <= N - n else n - N   # turns of a loop of N, the shorter way
def times(n, x):
    """the same word n times (a loop has 14 bits)"""
    if n < 3: return (x,) * n
    if n <= 16000: return (("l", n - 1, (x,)), x)
    return (("l", n // 1000 - 1, (("l", 999, (x,)), x)),) + times(n - 1000 * (n // 1000 - 1), x)
def tree(g, n_ring, N=16, tight=False):
    """g = geometry (geo) with G slots; n_ring = rows of the input ring; tight = shorter program, one idle step more per channel"""
    kh, kw, dh, dw, h, ho, w, wo, c, G, n, R, Wd, V, U = (g[k] for k in ("kh", "kw", "dh", "dw", "h", "ho", "w", "wo", "c", "G", "n", "R", "W", "V", "U"))
    s0, x0 = g.get("v0", 0), g.get("x0", 0); w = g.get("wF", w)   # a piece along the width: strip v of the piece is strip s0 + v of the picture, the word pointer counts from strip x0 (RULES 255)
    st = g.get("s", 1); ext = (kh - 1) * dh; pl = lambda G: [plan(st * U * (s0 + v) - g["pl"], kw, dw, w, min(U, wo - U * v), Wd, G, U, st) for v in range(V)]; c = g["cr"]
    CELL = [cell(p, kw, G, U, st=st) for p in pl(G)]; FIRST = [cell(p, kw, 1, U, True, st=st) for p in pl(1)] if U == 4 else None; F = []; last = 0
    for p in pl(G): last = p[1][0] - x0 if p[1] else last; F.append(last)   # word pointer while a strip is read
    rl = g.get("rl", 0); sv = rl * st if g.get("zpr") else (rl or st); ho = up(ho, rl) if rl else ho   # row lanes: a step down is a block of rl output rows (rl*st input rows)
    rows = lambda y: [sv * y - g["pt"] + k * dh for k in range(kh)]; Y = [[q for q in rows(y) if 0 <= q < h] for y in range(ho)]; nxt = [next((q[0] for q in Y[y:] if q), h) for y in range(ho + 1)]
    STORE = (DOT,) * 4 + sum(((("l", U * G - 2, (OUT,)), OUT, OUT if n == 1 else OUTB) for _ in range(n)), ()) + (DOT,)
    if g.get("zpr") and 0 < rl < U:
        OUT_DRAIN = r(0, 0x10800000, 0x029)   # Rule 294: drains unused APU lane without stepping 0xa000 (0x200) or writing L3 (0x400)
        STORE = (DOT,) * 4 + (OUT,) * rl + (OUT_DRAIN,) * (U - rl) + (DOT,)
    if g.get("o16"): Q = (OUT, HALF); STORE = lambda v: (DOT,) * 4 + sum((many(U * G - 1, (OUT, HALF if 8 * v + 4 < wo else HALF0)) + (OUT if n == 1 else OUTB, HALF if 8 * v + 4 < wo else HALF0) for _ in range(n)), ()) + (DOT,)   # 16-bit results: a word holds 4 columns, every channel gives two words; the second one stays away when the strip has 4 columns or less
    else: S_ = STORE; STORE = lambda v: S_
    if U == 8: LOAD = (DOT,) + sum(((DOT, Z, XL, LD) for _ in range(G)), ()) + (DOT,)
    else: import c16; LOAD = (DOT, DOT) + sum(((Z, XL, LD, DOT) for _ in range(G)), ()) + (DOT,) + c16.bias(G, g["rep"]) + (NEXTB,)
    def walk(y, x, G, zpk):
        """all kernel rows of one strip; x = the steps of one channel.  The row pointer stands on the first kernel row inside the map (Y[y][0]) and comes back to it"""
        b = (); chans = (("l", c, (DOT,) + x), DOT) if tight and c > 1 else many(c, x); m1, m0 = (r(0, TAKE, 0x8000), r(0, 0, 0x8000)) if zpk else (r(WT, TAKE, MUL), r(WT, 0, MUL))
        for inn, m in runs([0 <= q < h for q in rows(y)]):
            if inn: b += (("l", m, (DOT,) + chans + go(ROW, dh)),) if m > 1 else (DOT,) + chans + go(ROW, dh)
            elif U == 4 and st == 2:
                m1_ = r(1 << 30, TAKE, 0x8000) if zpk else r(WT | (1 << 30), TAKE, MUL)
                b += (DOT, r(0, 0x2200, 0), r(0, 0x2226, 0), r(0, 0x2226, 0), m1_) + times(m * kw * G * c - 1, m0)   # 16-bit s=2 takes places 0,2,4,6: fill all 12 ring places with padding (Rule 293)
            else: b += (DOT, r(0, 0xa00, 0), m1) + times(m * kw * G * c - 1, m0)   # rows of padding: the padding value for all weights
            b += (DOT,)
        return b + go(ROW, short(-len(Y[y]) * dh, n_ring))
    def strip(y, v):
        if g.get("zpr"):
            one_rnd = (DOT, CLEAR) + walk(y, FIRST[v], 1, True) + (DOT,) * 3 + (SAVE, SAVE, DOT, DOT, NEXTB) + LOAD + walk(y, CELL[v], G, False) + STORE(v) + ((r(rd(3)), DOT) if R > 1 else ())
            return loops([one_rnd] * R) + (NEXTB,)
        rnd = loops([LOAD + walk(y, CELL[v], G, False) + STORE(v) + ((r(rd(3)), DOT) if g["gr"] and R > 1 else ())] * R)
        return rnd if U == 8 else (DOT, CLEAR) + walk(y, FIRST[v], 1, True) + (DOT,) * 3 + (SAVE, SAVE, DOT, DOT, ZPK) + rnd + (NEXTB, ZPK)
    out = []; got = 0
    for y in range(ho):
        want = (max(max(Y[y], default=0), min(max(sv * y - g["pt"] + ext, 0), h - 1)) + 1) if y < ho - 1 else h; b = ()
        for _ in range(want - got): b += (r(0, 0, 0, 4), DOT, DOT, ROWIN)
        got = max(got, want); b += (DOT,) * 6; S = [strip(y, v) + (DOT,) + go(WORD, short(F[(v + 1) % V] - F[v], Wd)) for v in range(V)]
        out.append(b + loops(S) + go(ROW, short(nxt[y + 1] - nxt[y], n_ring)) + (DOT,) * 7 + (ROWOUT, ("l", 7, (DOT,)), DOT, r(sy=2), DOT) * (rl or 1))
    top = (r(NEXTSUM),) if U == 8 else ()
    return (DOT, ("l", N, (DOT,)), r(0, 0, 0xa0), DOT) + top + go(WORD, short(F[0], Wd)) + go(ROW, short(nxt[0], n_ring)) + loops(out) + (DOT,) + go(WORD, short(-F[0], Wd)) + (DOT,) + top + (DOT,)
HALF, HALF0 = r(0x200, 0x10000000, 0x400), r(0x200, 0x10000000, 0)
CLEAR, SAVE, ZPK, NEXTB = r(0, 0x20000880, 0x8012), r(0, 0, 0x100), r(0x700000), r(0x500000)   # 16 bit: sum = 0; store half a slot; weight address: from the zero point to the first bias / back; from the biases of a round to its weights
def loops(L): return sum(((("l", m, (DOT,) + x),) if m > 1 else (DOT,) + x for x, m in runs(L)), ()) + (DOT,)   # every body and the word behind start with an empty step
def runs(L):
    o = []
    for x in L:
        if o and o[-1][0] == x: o[-1][1] += 1
        else: o.append([x, 1])
    return o
def tables(g, I, O):
    i, o = I[0], O[0]; R, G, n, c, V, W = (g[k] for k in ("R", "G", "n", "c", "V", "W")); u = g["U"] * n * G; kw, kh = g["kw"], g["kh"]
    T = {0: {0: 1, 1: 1, 2: 2048 - 16 * G * R, 3: n - 1, 4: n - 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0xb000: {1: 0xfff},
            0xd000: {1: 0xfff, 3: c * kh * kw * G * R - 1, 27: 1},
            0x8000: {1: 0xfff, 2: W - 1, 3: W * (c - 1), 4: (i["n"] - 1) * i["S"], 26: 1, 27: W, 28: i["S"]},
            0xa000: {1: 0xfff, 2: V * (u * R - 1), 4: V - 1, 11: (o["n"] - 1) * o["S"], 15: 2, 16: 2, 26: V, 27: V * g["o"], 28: 1, 35: o["S"]},
            0xe000: {1: 0xfff, 2: 8 * G * R - 4, 6: None, 26: 4, 30: None}}
    if g["gr"]: T[0x8000].update({3: W * (g["cr"] - 1), 5: W * g["cr"] * (R - 1), 29: W * g["cr"] * (R > 1)}); T[0xd000][3] = g["cr"] * kh * kw * G * R - 1   # loop 3: the next group of channels
    if g.get("rl"): T[0xa000].update({2: (g["rl"] - 1) * o["S"], 3: V * (g["o"] - 1), 4: V - 1, 17: 2, 26: o["S"], 27: V, 28: 1})   # lane -> next row, round -> next channel, strip -> next word
    if g.get("o16"): V4 = up(g["wo"], 4); T[0xa000].update({2: 1, 3: (u - 1) * V4, 4: u * V4 * (R - 1), 5: 2 * (V - 1), 17: 2, 26: 1, 27: V4, 28: u * V4, 29: 2})
    if g["U"] == 4: T[0][2] = 2032; T[0xe000] = {1: 0xfff}; T[0xd000].update({2: G - 1, 6: G * R, 8: 1, 26: 1, 30: G, 32: 1})   # weights file: zero point, then per round G biases and the weights
    if g.get("zpr"): T[0xd000] = {1: 0xfff, 2: 0, 3: kh * kw * R - 1, 6: 2 * R, 26: 1, 27: 1, 30: 1}
    return T
# ---- the compiler side
def mine(x): return x is not None and x.op == "conv" and bool((getattr(x, "g", None) or {}).get("re"))
def reach(x): return (x.g["kh"] - 1) * x.g["dh"] + 1
def lanes(x): g = getattr(x, 'g', None); return int(g.get('rl', 0)) if isinstance(g, dict) else 0   # ROW LANES: the 8 (or 4 for 16-bit) lanes of a unit hold output rows of ONE channel instead of channels
def outs(x): return px(x) * x.o if lanes(x) else x.o   # outputs as the unit counts them
def cin(x): return 1 if lanes(x) else getattr(x, "gr", 0) or x.c   # input channels of one round: 8 for a depthwise layer (a conv whose groups of 8 outputs read only their own 8 channels, with a diagonal kernel)
def diag(x):
    """depthwise -> kernel of a conv with 8 input channels per group of outputs"""
    import numpy as np; K = np.asarray(x.P["kernel"]).reshape(x.k, x.kw, x.c); D = np.zeros((x.k, x.kw, 8, x.c), K.dtype)
    for o in range(x.c): D[:, :, o % 8, o] = K[:, :, o]
    return D
def slid(x):
    """(strips per group, groups, distance) when the window glides over several strips (slide8.py), else None"""
    if not mine(x) or not x.g.get("sl"): return None
    import slide8; return slide8.groups(up(x.wo, 8), x.g["kh"], x.g["kw"], x.s, cin(x), extra(x))[1:]
def extra(x): e = getattr(x, "ex", None); return e["n"] * e["p"] if e else 0   # (row, channel) places of the second input behind the centre row of the kernel
def laneheight(k, dh, L, s): return (k - 1) * dh + s * (L - 1) + 1   # rows a block of L output rows sees
def lanekernel(x, dh, sl=0, L=8):
    """depthwise k x kw, dilation dh -> window (k - 1) dh + s*(L-1)+1 rows high, 1 channel in, U lanes out per channel; lane j = output row L y + j"""
    import numpy as np; U = px(x); K = np.asarray(x.P["kernel"]).reshape(x.k, x.kw, x.c)
    fill = int(np.asarray(x.P.get("zp_kernel", 0)).reshape(-1)[0]) if U == 4 else 0
    D = np.full((laneheight(x.k, dh, L, x.s), x.kw, 1, U * x.c), fill, K.dtype)
    for i in range(x.k):
        for j in range(L): D[i * dh + x.s * j, :, 0, j::U] = K[i]
    if sl: D = np.roll(D, 1, axis=0)   # slide8: the row pointer moves before a row is read
    b = np.asarray(x.P["bias"]).reshape(-1); return dict(x.P, kernel=D, bias=np.repeat(b if b.size > 1 else np.repeat(b, x.c), U))
def glidekernel(x):
    """weights of a conv for slide8: the pointer moves before a row of weights is read, so every (kernel row, channel) lies one place later"""
    import numpy as np; K = np.asarray(x.P["kernel"]).reshape(x.k, x.kw, x.c, x.o); F = K.transpose(0, 2, 1, 3).reshape(x.k * x.c, x.kw, x.o)
    e = getattr(x, "ex", None)
    if e:   # second input: r copies of its factor, kw per pass, channel at + i -> output i
        Z = np.zeros((e["p"] * e["n"], x.kw, x.o), F.dtype)
        for q in range(e["r"]): Z[q // x.kw * e["n"] + np.arange(e["n"]), q % x.kw, np.arange(e["n"])] = e["f"]
        m = ((x.k - 1) // 2 + 1) * x.c; F = np.concatenate([F[:m], Z, F[m:]]); return dict(x.P, kernel=np.roll(F, 1, axis=0).reshape(1, len(F), x.kw, x.o).transpose(0, 2, 1, 3))
    return dict(x.P, kernel=np.roll(F, 1, axis=0).reshape(x.k, x.c, x.kw, x.o).transpose(0, 2, 1, 3))
def canglide(x): return x.op == "conv" and x.bits == "a8_w8_a8" and x.s == x.sw in (1, 2) and int(getattr(x, "groups", 1) or 1) == 1 and len(x.inp) == 1 and 3 <= x.k <= 7 and 3 <= x.kw <= 7 and not getattr(x, "g", None) and not getattr(x, "sd", None)
def canlane(x):
    if x.op != "dw" or x.s != x.sw or x.s not in (1, 2) or len(x.inp) != 1 or up(x.h, x.s) != x.ho or up(x.w, x.s) != x.wo: return False
    if x.bits == "a8_w8_a8": return bool(lanerows(x.ho))
    return x.bits == "a16_w16_a16" and os.environ.get("OWN_LANE16", "1") != "0" and x.ho % 2 == 0 and x.ho >= 4
def cancalcw(x):
    """may the calculated window work on pieces along the width: 8 bit, 8 -> 16 bit, 16 bit; one input"""
    ge = getattr(x, "geo", None) or getattr(x, "geo0", None); U = 4 if x.bits == "a16_w16_a16" else 8
    return x.op == "conv" and x.bits in ("a8_w8_a8", "a8_w8_a16", "a16_w16_a16") and x.s == x.sw in ((1, 2) if U == 8 else (1,)) and int(getattr(x, "groups", 1) or 1) == 1 and len(x.inp) == 1 and not any(getattr(x, a, None) for a in ("g", "sd", "ex", "gr")) and ge is not None and max(ge[0][2:]) <= U and x.w == x.wo * x.s
def lanerows(h): return next((L for L in (8, 4) if h % L == 0 and h >= 2 * L), 0)   # output rows written at once
def variants(x, l3room):
    U = px(x); O8 = up(outs(x), U)
    if slid(x) and not lanes(x):   # ordinary conv, window gliding over the strips: one group of 8 outputs per unit and round
        import slide8
        for n in range(1, 9):
            if n <= O8 and l3room(x, n, ("kc", 1, 0)) is not False: yield x.ho * up(O8, n) * slide8.groups(up(x.wo, 8), x.g["kh"], x.g["kw"], x.s, x.c, extra(x))[0], n, ("kc", 1, 0)
        return
    if (getattr(x, "g", None) or {}).get("zpr"): yield up(x.ho, lanes(x)) * up(x.wo, 4) * x.o * (2 * x.g["kh"] * max(x.g["kw"], 4) + 24), 1, ("kc", 1, 0); return
    if slid(x): import slide8; yield up(x.ho, lanes(x)) * x.o * slide8.groups(up(x.wo, 8), x.g["kh"], x.g["kw"], x.s)[0], 1, ("kc", 1, 0); return
    if lanes(x): yield up(x.ho, 8) * up(x.wo, 8) * x.o * (x.g["kh"] * max(x.g["kw"], 6) + 16), 1, ("kc", 1, 0); return
    for n in range(1, 9):
        for G in range(1, 9):
            if getattr(x, "gr", 0) and n * G > 1: continue
            if G > 1 and n * G >= O8 + n or n > O8 or l3room(x, n, ("kc", G, 0)) is False: continue
            yield x.ho * up(x.wo, U) * cin(x) * x.g["kh"] * (max(x.g["kw"] * G, 6) * up(O8, n * G) + (U == 4) * max(x.g["kw"], 6)), n, ("kc", G, 0)
def px(x): return 4 if x.bits == "a16_w16_a16" else 8
def geo(x, n, G): U = px(x); return dict(x.g, h=x.h, ho=x.ho, w=x.w, wo=x.wo, W=x.sd['WF'] if getattr(x, 'sd', None) and 'wF' in x.sd else up(x.w, U), V=up(x.wo, U), R=up(up(outs(x), U), n * G), G=G, n=n, c=x.c, cr=cin(x), gr=getattr(x, "gr", 0), ex=getattr(x, "ex", None), s=x.s, o16=x.bits == "a8_w8_a16", o=x.o, U=U, rep=int(__import__("numpy").asarray(x.P.get("bias_feed_repeat", 1)).reshape(-1)[0]), **(dict(v0=x.sd['v0'], x0=x.sd['x0'], wF=x.sd['wF'], woF=x.sd['woF']) if getattr(x, 'sd', None) and 'wF' in x.sd else {}))
def ready(x, I, O, n, v):
    if lanes(x) and any(b["n"] % lanes(x) or b["n"] < 2 * lanes(x) for b in O): raise KeyError("row lanes: the output ring holds whole groups of rows, two or more")
    if any(b["p"] for b in I + O) or len(x.inp) > 1 or getattr(x, "sd", None) and "wF" not in x.sd or x.bits not in ("a8_w8_a8", "a8_w8_a16", "a16_w16_a16") or x.s != 1 and px(x) == 4 and not (getattr(x, "g", None) or {}).get("zpr"): raise KeyError("calculated window: 8 or 16 bit, one input, whole rows")
    if I[0]["n"] < reach(x) + x.s: raise KeyError("calculated window: input ring shorter than the kernel")
    if os.environ.get("WCOL_LOG"): open(os.environ["WCOL_LOG"], "a").write(f"{'dw' if getattr(x, 'gr', 0) else x.op} {x.k}x{x.kw} s{x.s} {x.bits} {x.w}x{x.h} {x.c}->{x.o}\n")
    g = geo(x, n, v[1])
    if slid(x):
        import slide8; sl = slid(x); t = slide8.tree(g, I[0]["n"], sl); return t, kcol.lists({a: {k: q or 0 for k, q in t_.items()} for a, t_ in slide8.tables(g, I, O, sl).items()})
    t = tree(g, I[0]["n"]); size = lambda t: sum(1 if q[0] == "r" else size(q[2]) for q in t)
    if size(t) > 2000: t = tree(g, I[0]["n"], tight=True)   # program memory: about 943 rows after sharing
    return t, kcol.lists({a: {k: q or 0 for k, q in t.items()} for a, t in tables(g, I, O).items()})
import contextlib, os
def can(x): return x.op == "conv" and x.bits == "a16_w16_a16" and int(getattr(x, "groups", 1) or 1) == 1 and len(x.inp) == 1 and bool(getattr(x, "geo", None))
def helps(net): return os.environ.get("OWN_WCOL") is None and any(can(x) for x in net.L.values())
@contextlib.contextmanager
def every():
    """inside: every window with a geometry of its own is calculated"""
    old = os.environ.get("OWN_WCOL"); os.environ["OWN_WCOL"] = "all"
    try: yield
    finally: os.environ.pop("OWN_WCOL") if old is None else os.environ.__setitem__("OWN_WCOL", old)
