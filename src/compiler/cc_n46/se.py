"""se.py: own writers for the layers of a squeeze-excite block, 8 bit: global average pool (h x w x c -> 1 x 1 x c), fully connected layer on a 1 x 1 map, broadcast 1 x 1 x c -> h x w x c, product of two maps.
Programs and table words are formulas of the shape (no templates).  A 1 x 1 map is stored packed: 8 channels in one 8-byte word (all other maps: 8 pixels of one channel per word).
 python se.py test : programs, table words and unit contents of every stock layer of my probes against the formulas"""
import numpy as np
up = lambda a, b: -(-a // b)
def r(a=0, b=0, c=0, s=0): return ("r", s, (a, b, c))
def lp(n, *t):
    """n times t; once = no loop, never = nothing"""
    return () if n <= 0 else tuple(t) if n == 1 else (("l", n, tuple(t)),)
TOP = 16383   # the loop counter has 14 bits
def lpl(n, t, more):
    """n times t for any n: above TOP a loop around a loop with the same last row (the word behind both runs at every turn of either, so the unrolled program is the same, RULES 103.110); more = one time t behind the loop, for a remainder"""
    if n <= TOP: return lp(n, *t)
    k = 0
    while True:
        m = next((m for m in range(2, 2000) if (n - k) % m == 0 and (n - k) // m <= TOP), 0)
        if m: return lp(m, *lp((n - k) // m, *t)) + tuple(more) * k
        k += 1
Z = r(); OPS = ("gap", "fc", "bcast", "ew_mult", "pcat", "mred", "mpost", "kpool")
HEAD = (Z, *lp(16, Z))
def ln(x):
    """values per 8-byte word: 8 (8 bit) or 4 (16 bit)"""
    return 4 if getattr(x, "bits", "a8_w8_a8") == "a16_w16_a16" else 8
def full(x):
    """the same layer with whole groups of 8 (16 bit: 4) input channels (the empty lanes get weight 0, or are thrown away behind the layer)"""
    import copy; y = copy.copy(x); q = ln(x); y.c = q * up(x.c, q); return y if x.op in ("gap", "fc") or x.op == "bcast" and q == 4 else x   # 16-bit broadcast: with 1 .. 3 channels in the last group the read pointer does not come round (stock files with 1 channel are wrong too); a row has room for whole groups
def bias(x):
    """pool: how often the bias (same for all channels, times the bias factor) is added, 0 = no bias.  product: which inputs have a zero point (1 first, 2 second)"""
    P = getattr(x, "P", None) or {}; nz = lambda k: bool(np.any(np.asarray(P.get(k, 0))))
    return i0(P.get("bias_feed_repeat", 1)) if x.op == "gap" and nz("bias") else nz("bias_in_a") + 2 * nz("bias_in_b") if x.op == "ew_mult" else 0
def gap(x):
    """rows are summed one after the other; one channel after the other, one pixel per step, the partial sums of a row wait beside the program; the last row hands every group of 8 sums over in one packed word"""
    P_ = getattr(x, "P", None) or {}; neg = -1 if ln(x) == 4 and i0(P_.get("kernel", 1)) < 0 else 1; q = ln(x); C, W, m = up(x.c, q), up(x.w, q), x.w - q * (up(x.w, q) - 1); A = r(0x8000, 0x90000800, 0x880a); A0 = r(0x8000, 0x90000800, 0x881a); B = r(0, 0x90000020 + 2 * (q == 4), 0x800a); Ab = r(0x8000, 0x90000800, 0x884a) if q == 4 and i0(P_.get('bias', 0)) * neg < 0 else A   # 16 bit: bias and factor are stored without sign; when their signs differ the first word turns the sign of the bias
    def strip(a, n): return (a,) if n == 1 else (*lp(n - 1, a), B)
    def row(a):
        if W == 1: return strip(a, m)
        return (*lp(q - 1, a), *lp(W - 2, B, *lp(q - 1, A)), B, *strip(A, m))
    E = r(0, 0x10000000, 1); n = bias(x); z = (Z,) if n else (); K = (E, *z, r(0, 0, 0x100), r(8, 0, 0x100), *z); ld = lambda q: (r(0, 0x20000000, 0x8002), r(4, 0x80000880, 0x202), r(4, 0, 0x200 | q)) if n else (r(4, 0x80000880, 0x8222),); st = lambda q: Z if n else r(4, 0x80000880, 0x8222 | q)
    F = r(0, 0x90000001, 0x8018); first = (r(0, 0x10000000), *(lp(n - 1, F) + (r(0, 0x10000001, 0x8008),) if n > 1 else (F,)), *row(Ab)) if n else row(A0)   # the bias opens the sum of the first row
    P = r(0, 0x10880000); give = ((E, *lp(q - 1, r(0, 0xb0000880, 0x8042), P)) if neg < 0 else lp(q - 1, E, P))
    if x.h == 1: return (*HEAD, r(0, 0, 0xa0, 4), Z, r(s=2), Z, *lp(C, Z, *lp(q, Z, *first), *give, r(0, 0x10900000, 1), P), r(0x200, 0x10900000, 0x401), Z, r(0, 0, 0x80000), Z, *lp(8, r(0x1000, 0, 0x40000)), Z, Z, Z)   # one row: opened as the first and handed out as the last row; with both parts the program waits for a second row that never comes (hang, RULES 103.123)
    t = (*HEAD, r(0, 0, 0xa0, 4), Z, Z, *lp(C, *lp(q, r(0, 0, 0x800000), *first), *K), r(8), Z, r(0, 0, 0x800000), r(0, 0, 0x80000))
    t += lp(x.h - 2, r(s=4), Z, *lp(C, Z, *ld(0x800000), *lp(q, st(0x800000), *row(A)), *K), r(8, 0, 0x800000), Z, r(0, 0, 0x80000))
    t += (r(s=4), Z, r(s=2), Z, *lp(C, Z, *ld(0), *lp(q, st(0), *row(A)), *give, r(0, 0x10900000, 1), P), r(0x200, 0x10900000, 0x401), Z, r(0, 0, 0x80000), Z, *lp(8, r(0x1000, 0, 0x40000)), Z, Z, Z)
    return t
def execd(E):
    """program tree from the rows in the order in which they really run; E = rows and (n, E).  A loop written n x (r0 X) Y runs as r0, then n x (X Y): the row behind the end of a loop runs in every round, the first row of the loop only once"""
    o = []
    for e in E:
        if e[0] == "r": o.append(e); continue
        n, b = e
        if n <= 0: continue
        if n == 1: o += execd(b); continue
        a = o.pop() if o and o[-1][0] == "r" else None
        if a is None or b[-1][0] != "r": raise KeyError("loop without a plain row in front or at its end")
        o += [("l", n, tuple(execd([a, *b[:-1]]))), b[-1]]
    return o
def kpool(x):
    """K x K average pool with stride K, any K: one pixel of one channel per step.  The weights are a diagonal, one word per output pixel: after K pixels the next weight word, so 8 sums of a row lie side by side; the partial sums of a row wait beside the program"""
    q = ln(x)
    if bias(x) or q == 8 and x.bits != "a8_w8_a8": raise KeyError("average pool: precision or zero point")
    K, C = x.kw, x.c; A, B, S, L = r(0x8000, 0x90000800, 0x8808), r(0, 0x90000020 + 2 * (q == 4), 0x8008), r(0x100000, 0x10000000), r(0, 0xb0000000, 0x8012); T = 0x10000000; d, e, R, four = r(0, T), r(0, T, 0x100), r(0, T, 0x220), r(4, T); many = lambda s, n: [(n, [s])] if n > 2 else [s] * n
    def body(g):
        """g sums (1 .. 8, 16 bit 1 .. 4) from g * K pixels, A = a new word"""
        if K % q == 0: return [(g, [*(z for _ in range(K // q) for z in (A, (q - 1, [B]))), S]), *many(S, q - g)]
        o = []; n = 0
        for i in range(g * K + 1):
            if i % K == 0 and i or i % q == 0:
                o += many(B, n); n = 0
                if i % K == 0 and i: o.append(S)
                if i == g * K: break
            if i % q == 0: o.append(A)
            else: n += 1
        return o + many(S, q - g)
    def rows(front, end):
        f, p = x.wo // q, x.wo % q; F = [*front, *body(q), *end]; G = [*front, *body(p), *end] if p else []; return [(C * f, F)] if not p else [(C, G)] if not f else [(C, [(f, F), *G])]
    t = [r(0, T, 0xa0, 4), d, d, *rows((L,), (d, e, four, d)), r(0, T, 0x80000)]; mid = [r(0, T, 0, 4), d, d, *rows((L, R, d), (d, e, four, d)), r(0, T, 0x80000)]
    M = x.k
    if M == 1: t = [r(0, T, 0xa0, 4), d, r(0, T, 0, 2), d, d, *rows((L, four, d), (d, r(0x200, 0x10800000, 0x400))), r(0, T, 0x80000)]   # one row per sum
    t += [(M - 2, mid)] if M > 2 else []; t += [] if M == 1 else [r(0, T, 0, 4), d, r(0, T, 0, 2), d, d, *rows((L, R, four, d), (d, r(0x200, 0x10800000, 0x400))), r(0, T, 0x80000)]
    return (Z, *lp(x.ho, *lp(16, Z), *execd(t), d, *lp(8, r(0x1000, T, 0x40000)), d, d), Z)
def fc(x):
    if ln(x) == 4: return fc16(x)
    G, C, m = up(x.o, 8), up(x.c, 8), x.c - 8 * (up(x.c, 8) - 1); N = r(0, 0, 8); B = lambda s: r(0x100000, 0x80000020, 0x8008, s)
    q = (r(0, 0, 0xa0), r(0x108000, 0xa0000800, 0x8818), r(8, 0, 0x208)); q += (*lp(C - 1, *lp(7, N), B(0)), *lp(m - 1, r(0x108000, 0x80000800, 0x8808))) if C > 1 else lp(m - 1, N)
    q += (B(2), N, N)
    return (Z, Z, r(0x14, s=4), Z, *lp(16, Z), *lp(G, *q), r(0x200, 0x10800000, 0x428), r(0x40000, 0, 0x80008), *lp(6, N), N, *lp(8, r(0x1000, 0, 0x40008)), N, N, N)
def fc16(x):
    """16 bit: first the sum of the inputs (for the zero point of the weights), then per group of 4 outputs: load, zero point, bias (as often as its repeat says), all inputs"""
    G, C = up(x.o, 4), up(x.c, 4); N = r(0, 0, 8); n = i0(x.P.get("bias_feed_repeat", 1)); a, b, d, e = r(0x8000, 0x80000800, 0x8812), r(0, 0x80000022, 0x8002), r(0x108000, 0x80000800, 0x8808), lambda s=0: r(0x100000, 0x80000022, 0x8008, s)
    q = (Z, r(0, 0xa0000880, 0x820a), N, *(lp(n - 1, r(0, 0xe0000001, 0x8008)) + (r(0, 0x60000001, 0x8008),) + lp(n - 1, r(0, 0xa0000001, 0x8048)) + (r(0, 0x20000001, 0x8008),) if n > 1 else (r(0, 0xe0000001, 0x8008), r(0, 0xa0000001, 0x8048))), r(0x100000, 0x20000001, 8), *lp(C - 1, *lp(3, d), e()), *lp(3, d), e(2), N, N)
    return (Z, r(s=4), Z, *lp(16, Z), r(0, 0, 0xa0), *lp(C - 1, *lp(3, a), b), *lp(3, r(0x8000, 0x80000800, 0x8802) if C > 1 else a), b, r(0, 0, 0x100), *lp(G, *q), r(0x200, 0x10800000, 0x428), r(0x40000, 0, 0x80008), *lp(6, N), N, *lp(8, r(0x1000, 0, 0x40008)), N, N)
def bcast(x):
    """every channel of a packed word is moved to all lanes (0 .. 7 single steps of one byte to the right; 16 bit: 1, 3, 5, 7), then written ho x W times"""
    q = ln(x); w = 2 * (q == 4); a, b, c, d, e = r(0, 0x10002000, 0x800), r(0, 0x10000020), r(0, 0x10002080), r(0, 0x10000024), r(0, 0x10000880); m = lambda v: r(0, 0x10000000 | v); V = lambda t=0: (*lp(q - 2, r(0, 0x90000020 + w, 0x801a)), r(0, 0x90000020 + w, 0x800a), r(t, 0x90000020 + w, 0x800b))
    first = [(a, b), (a, m(0x22)), (a, m(0x22), b), (a, a, m(0x22)), (a, a, m(0x22), b), (a, m(0x24)), (a, m(0x24), b), (a, m(0x26))]; half = (r(0, 0x10000000, 0x100), r(4, 0x10000000))   # half of the lanes are done
    def lane(i): f = first[i if q == 8 else 2 * i + 1]; f = lp(2, a) + f[2:] if f[:2] == (a, a) else f; return (*f, c, d, *((b,) if q == 8 else ()), e, *V(0x8000 if i == q - 1 else 0))
    g = (Z, *(z for i in range(q) for z in lane(i) + (half if i == q // 2 - 1 else half[:1] if i == q - 1 else ()))); n = x.c % q; end = half[1:]
    if n: end += (*lp(int(x.c < q), Z), *(z for i in range(n) for z in lane(i) + (half if i == q // 2 - 1 or i == n - 1 else ())), *lp(q - n, r(0x8000, 0x10000000)), r(0, 0x10000000, 1), *(half if n <= q // 2 else ()))   # last group: the lanes without a channel are skipped
    C, W = up(x.c, q), up(x.wo, q); w = r(0x200, 0x800000, 0x600)
    return (*HEAD, r(0, 0, 0xa0, 4), Z, *(lp(x.c // q, *g) + end if x.c >= q else end[1:]), r(0x40000, 0, 0x80000), *lp(x.ho, r(s=2), Z, *lp(x.c, Z, *((w,) if W == 1 else (*lp(W - 1, w), r(0x200, 0, 0x400)))), r(8), *lp(8, r(0x1000, 0, 0x40000)), Z), Z)
def ew_mult(x):
    """a word of the first map, then the same word of the second; the rows with 0x200 as third word fetch the zero point (bias) of the input that has one"""
    n = up(x.w, 8) * x.c; z = bias(x); a, b, e = r(0x8000, 0x80000800, 0x8812), r(0x88000, 0x80800800, 0xa81a), r(0x8200, 0x80800800, 0x8c1a); q = (r(4 * (z == 3), 0, 0x200),); u, v = q if z & 1 else (), q if z & 2 else ()
    body = (a, *lpl(n - 1, (*u, b, *v, e), (*u, b, *v, e)), *u, b, *v) if z & 1 else (*lpl(n - 1, (a, b, *v), (e, b, *v)), e, b, *v)
    return (*((Z, Z, *lp(16, r(0x14))) if z else HEAD), *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, Z, *body, r(0x200, 0x800000, 0x408), r(0x40000, 0, 0x80000), Z, r(0xc0000, 0, 0x2000), *lp(8, r(0x1000, 0, 0x40000)), Z), Z, *((r(0x14),) if z else ()))
def mred(x):
    """16-bit product, first layer: the second map is read by the subcluster as if it were weights; pixel by pixel (order 0 2 1 3 in a word), one 8-byte word (32-bit product) per pixel"""
    C, W = x.c, up(x.w, 4); m = x.w - 4 * W + 4; za, zb = zero16(x); z = (r(0, 0x80000880, 0x8002), r(0, 0, 0x200), r(0, 0, 0x200), r(0, 0xa0000800, 0x8842), r(0, 0x80000801, 0x8800)) if za and zb else (r(0, 0xa0000800, 0x8852), r(0, 0x80000801, 0x8800)) if za or zb else ()
    P = r(0x108000, 0xa0000800, 0x8840) if z else r(0x108000, 0x80000800, 0x8810); e = r(0x200, 0x800000, 0x429); full = (Z, *z, *lp(4, P))
    t = (lp(C * W, *full) if C * W <= TOP else lp(C, *lp(W, *full))) + (e,) if m == 4 else lp(C, *lp(W - 1, *full), e if W > 1 else Z, *z, *{1: (P, *lp(3, e)), 2: lp(2, P, e), 3: (*lp(3, P), e)}[m]) + (r(0x200, 0, 1),)
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, *t, r(0x40000, 0, 0x80000), Z, r(0x800000), *lp(8, r(0x1000, 0, 0x40000)), Z), Z)
def mpost(x):
    """16-bit product, second layer: four pixels into one word"""
    C, W = x.c, up(x.w, 4); m = x.w - 4 * W + 4; S, V, X = r(0x8000, 0x800, 0x800), r(0x100040, 0x90000022, 0x8000), r(0, 0x22); v, e, q, f = r(0x100040, 0x90000024, 0x8000), r(0x108240, 0x90800800, 0x8c38), r(0x108000), r(0x108040, 0x90000800, 0x8810)
    body = (S, V, S, X, V, S); word = (v, e, *body); end = r(0x200, 0x800000, 0x428)
    if m == 4: t = (f, *body, *((*lp(W - 2, *word), *word) if W > 1 else ()), *lp(C - 1, *lp(W - 1, *word), *word), v, end)
    else: tail = lambda e: {1: lp(3, e), 2: (e, S, *lp(2, V)), 3: (e, S, V, S, X, V)}[m]; k = (v, *tail(e))
    if m < 4 and W == 1: t = (*tail(f), *lp(C - 1, q, *tail(e)), q, end)
    elif m < 4: t = (f, *body, *lp(W - 2, *word), *k, *lp(C - 1, *lp(W - 1, q, e, *body), *k), q, end)
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, Z, *t, r(0x40000, 0, 0x80000), Z, *lp(8, r(0x1000, 0, 0x40000)), Z), Z)
def zero16(x): g = lambda k: i0(x.P[k]) if k in x.P else 0; return g("zero_point_in_0"), g("zero_point_in_1")
def pcat(x):
    """two packed maps behind each other"""
    a, b = up(x.cs[0], ln(x)), up(x.cs[1], ln(x)); e = r(0x200, 0x800000, 0x428)
    D, G = r(0x8000, 0x80000800, 0x8812), r(0x88000, 0x80000800, 0xa812)   # an input of ONE word has the plain word, not the last-word form: the same law as in every stock join (cat8.py, cat16.py); 16 + 8 channels were wrong in every frame
    return (*HEAD, r(0, 0, 0xa0, 4), Z, r(s=2), Z, Z, *lp(a - 1, D), r(0x8200, 0x80800800, 0x8c3a) if a > 1 else D, e, *lp(b - 1, G), r(0x88200, 0x80800800, 0xac3a) if b > 1 else G, e, r(0, 0, 0x80000), Z, *lp(8, r(0x1000, 0, 0x40000)), Z, Z)
def program(x):
    """(tree, program bytes, labels). fc: the row behind the end mark, which still runs, starts the next frame (0x14: weight and data readers), else every second frame is wrong"""
    import enc, struct; from ecc import ecc
    t = TREE[x.op](x); p, lab, _ = enc.encode(t)
    if x.op == "fc": q = struct.pack("<4I", 0x200, *((0, 0, 8) if ln(x) == 4 else (0x14, 0, 0)))[:15]; p = p[:-16] + q + bytes([ecc(q)])
    return t, p, lab
TREE = dict(gap=gap, fc=fc, bcast=bcast, ew_mult=ew_mult, pcat=pcat, mred=mred, mpost=mpost, kpool=kpool)
def kind(ty, h, w, ho, wo):
    return "ew_mult" if ty == "ew_mult" else "kpool" if ty == "avgpool" and ho * wo > 1 and h % ho == 0 and w % wo == 0 and h // ho == w // wo > 1 else "fc" if ty == "dense" and (h, w) == (1, 1) else "gap" if ty == "avgpool" and (ho, wo) == (1, 1) else "bcast" if ty == "resize" and (h, w) == (1, 1) else None
even = lambda v: v + v % 2
def pack(x): return x.op in ("gap", "fc", "pcat") or getattr(x, "pk", False)   # pk: input layer of a context that brings such a map. writes a packed 1 x 1 map
POST = bytes(38) + bytes.fromhex("2000000000002000000000002000000000002000000000000000")   # one weight per lane
def tables(x, I, O):
    """table words. I, O = buffers (n rows of S units of 8 bytes)"""
    K = 0x1010001; o = {0: [0] * 50, 0xcc: [0] * 20, 0x120: [0] * 65, 0x8000: [0] * 44, 0xa000: [0] * 44, 0xb000: [0] * 44, 0xd000: [0] * 39, 0xe000: [0] * 42}
    H, T, A, B, D, E = o[0], o[0x120], o[0x8000], o[0xa000], o[0xd000], o[0xe000]; H[0] = H[1] = 1; H[5] = 2 ** len(I) - 1; H[9:17] = H[29:37] = [K] * 8; T[3] = 2; T[59] = 3871; T[62] = 0xff800
    N = ln(x); C, G, W, Wo = up(x.c, N), up(x.o, N), up(x.w, N), up(x.wo, N); p = lambda t, k: t.__setitem__(slice(0, len(t)), [k.get(i, v) for i, v in enumerate(t)]); n, S = I[0]["n"], I[0]["S"]; m, X = O[0]["n"], O[0]["S"]; B2 = {1: 4095, 9: X * (m - 1), 26: 1, 33: X}
    if x.op not in ("bcast", "ew_mult", "mred", "mpost"): o[0xb000][1] = 4095
    else: del o[0xb000]
    D[1] = E[1] = 4095
    if x.op == "gap": H[2], H[37] = N // 4 * bool(bias(x)), 2; p(A, {0: W * (getattr(x, "sd", None) or {}).get("c0", 0), 1: 4095, 2: W - 1, 3: W * (N * C - 1), 4: S * (n - 1), 15: 2, 16: 2, 26: 1, 27: W, 28: S}); p(B, {**B2, 2: C - 1}); q = 8 * (C if N == 8 else even(C)) - 4; p(E, {1: 4095, 2: q, 3: q, 26: 4, 27: 4, 39: 4094, 40: 4093, 41: 1})
    if x.op == "kpool": H[2], H[37] = N, 2; p(A, {0: W * (getattr(x, "sd", None) or {}).get("c0", 0), 1: 4095, 2: W - 1, 3: W * (x.c - 1), 4: S * (n - 1), 15: 2, 16: 2, 26: 1, 27: W, 28: S}); p(B, {**B2, 2: Wo * x.c - 1}); p(D, {1: 4095, 2: N - 1, 3: N, 26: 1, 27: N}); p(E, {1: 4095, 2: 4 * Wo * x.c - 4, 26: 4, 39: 4094})
    if x.op == "fc" and N == 4: H[2] = 2040; H[37:45] = [2] * 8; p(A, {1: 4095, 2: C - 1, 9: S * (n - 1), 15: 2, 26: 1, 27: even(C), 33: S}); p(B, {**B2, 2: G - 1}); D[2] = G * (4 * C + 1) - 1; D[26] = 1
    elif x.op == "fc":
        H[2] = 2048 - 8 * G; H[37:45] = [2] * 8; p(A, {1: 4095, 2: C - 1, 9: S * (n - 1), 15: 2, 26: 1, 27: even(C), 33: S}); p(B, {**B2, 2: G - 1}); D[2] = x.c * G - 1; D[26] = 1; w = min(fcbytes(x), 0x4000); p(E, {1: 4095, 3: 4 * (G - 1), 6: (0x4000 - w) // 16, 27: 4, 30: (0x4000 - w) // 16})
    if x.op == "mred":
        H[37:39] = [2, 2]; p(A, {1: 4095, 4: W - 1, 5: W * (x.c - 1), 9: S * (n - 1), 15: 2, 16: 2, 17: 2, 26: 1, 27: W, 28: 1, 29: W, 33: S, 39: 3953}); n, S = I[1]["n"], I[1]["S"]
        p(B, {1: 4095, 2: 2, 3: 1, 4: 4 * (W - 1), 5: x.w * (x.c - 1), 9: X * (m - 1), 15: 2, 16: 2, 17: 2, 26: 2, 27: 1, 28: 4, 29: x.w, 33: X}); p(D, {1: 4095, 3: W - 1, 4: W * (x.c - 1), 9: S * (n - 1), 15: 2, 16: 2, 26: W, 27: 1, 28: W, 33: S}); p(E, {0: 1020, 1: 4095})
    if x.op == "mpost": H[2], H[37] = 4, 2; p(A, {1: 4095, 2: 3, 3: 4 * (W - 1), 4: x.w * (x.c - 1), 9: S * (n - 1), 15: 2, 16: 2, 26: 1, 27: 4, 28: x.w, 33: S}); p(B, {**B2, 2: W * x.c - 1}); p(D, {1: 4095, 2: 3, 26: 1})
    if x.op == "pcat":
        H[37:39] = [2, 2]; o[0x9000] = [0] * 44
        for t, b, c in zip((A, o[0x9000]), I, x.cs): p(t, {1: 4095, 2: up(c, N) - 1, 3: b["S"] * (b["n"] - 1), 15: 2, 26: 1, 27: b["S"]})
        p(B, {**B2, 2: up(x.cs[0], N) + up(x.cs[1], N) - 1})
    if x.op == "bcast": H[37] = n; p(A, {0: (getattr(x, "sd", None) or {}).get("c0", 0) // N, 1: 4095, 2: C - 1, 9: S * (n - 1), 26: 1, 33: S}); p(B, {**B2, 2: Wo * x.c - 1}); p(E, {1: 4095, 2: 8 * C - 4, 3: x.c - 1, 26: 4, 27: 1} if N == 8 else {1: 4095, 2: 8 * C - 4, 3: 1, 4: 8 * C - 4, 16: 2, 26: 4, 27: 1, 28: 4})
    if x.op == "ew_mult":
        nz = bin(bias(x)).count("1"); H[2] = 2048 - 8 * nz; T[56] = 0x10010001; o[0x9000] = [0] * 44
        for t, b in zip((A, o[0x9000]), I): p(t, {1: 4095, 2: W - 1, 4: W * (x.c - 1), 9: b["S"] * (b["n"] - 1), 15: 2, 16: 2, 26: 1, 27: 1, 28: W, 33: b["S"], 39: 3962})
        p(B, {**B2, 2: W * x.c - 1})
        if nz: p(E, {1: 4095, 2: 4 * nz - 4, 6: 1024 - 4 * nz, 26: 4 * nz - 4, 30: 1024 - 4 * nz})
    return o
def fcmax(x): return 0x4000 if ln(x) == 4 else 0xc000   # 8 bit: a block behind the subcluster holds the rest
def fcbytes(x):
    if ln(x) == 4: return 8 * up(x.o, 4) * (4 * up(x.c, 4) + 1)
    G = up(x.o, 8); return up(64 * G + 8 * G * x.c, 64) * 64
def i0(v): return int(np.asarray(v).reshape(-1)[0])
def fcweights(P, c):
    """biases (8 values, four times) and weights, last group and last channel first; c = input channels with the empty lanes of the last word"""
    K = np.asarray(P["kernel"]); K = K.reshape(-1, K.shape[-1]); b = np.asarray(P["bias"]).reshape(-1); O8 = 8 * up(K.shape[1], 8); K = np.pad(K, ((0, c - K.shape[0]), (0, O8 - K.shape[1]))); b = np.pad(np.broadcast_to(b, (max(len(b), 1),)), (0, O8 - len(b)))
    w = K[::-1].reshape(c, -1, 8)[:, ::-1].transpose(1, 0, 2).astype(np.int8).tobytes(); return b"".join(b[g:g + 8].astype("<i2").tobytes() * 4 for g in range(0, O8, 8)) + bytes(-len(w) % 64) + w
def units(x):
    """contents of aligner, activation unit, subcluster, weights"""
    import num, l3; P = x.P; w4 = ln(x) == 4; ID = [10] + num.IDENT[1:] if w4 else num.IDENT; LA = (lambda P: num.lane(P, 10, True)) if w4 else num.lane; g = lambda k, d=0: i0(P[k]) if k in P and np.asarray(P[k]).size else d; sh = g("output_stage/mult_shift")
    if x.op == "bcast": return dict(IA=[[4 * w4] + [0] * 5], APU=[ID], SC=[[0x4b005, 0x20, 0, 0, 0, 0, 0] if w4 else [0xf004, 8, 0, 0, 0, 0, 0]], WT=[None])
    if x.op == "mred": a, b = zero16(x); return dict(IA=[[4, a, 0, 0, 0, 0]], APU=[LA(P)], SC=[[0x6b001, b, 0, 0, 0, 0, 0]], WT=[int(np.asarray(P["bias"]).reshape(-1)[0]).to_bytes(4, "little", signed=True) * 16 if a and b else None])
    if x.op == "mpost": return dict(IA=[[4] + [0] * 5], APU=[ID], SC=[[0x78005, 4, 0, 0, 0, 0, 0]], WT=[POST])
    if x.op == "pcat" and w4: return dict(IA=[[4] + [0] * 5], APU=[num.IDENT], SC=[[0x28004, 8, 0, 0, 0, 0, 0]], WT=[None])
    if x.op == "pcat": return dict(IA=[[0] * 6], APU=[num.IDENT], SC=[[0x28004, 8, 0, 0, 0, 0, 0]], WT=[None])
    if x.op == "ew_mult":
        if [g("kernel_a"), g("kernel_b"), sh, g("ew_mult_apu_shift"), g("bias_factor")] != [2, 2, 1, 2, 2] or any(np.any(np.asarray(P.get(k, 0))) for k in ("zp_kernel_a", "zp_kernel_b")): raise KeyError("product with other factors")
        a = num.lane(P); a[38] = 1; z = bias(x); one = lambda k, n: np.repeat([g(k), 0], [n, 32 - n]).astype("<i2").tobytes(); w = b"".join(one(k, 32 if z == 3 else 8) for i, k in enumerate(("bias_in_a", "bias_in_b")) if z >> i & 1)
        return dict(IA=[[0, 2, 0, 0, 0, 0]], APU=[a], SC=[[0x20000, 2, 0, 0, 0, 0, 0]], WT=[w or None])
    if x.op == "kpool":
        k = np.unique(np.asarray(P["kernel"]))
        if len(k) != 1: raise KeyError("average pool with different kernel values")
        if w4: return dict(IA=[[4, 0, 0, 0, 0, 0]], APU=[LA(P)], SC=[[0x30001, 0, 0, 0, 0, 0, 0]], WT=[b"".join((int(k[0]) & 0xffff if i == 3 - j else 0).to_bytes(2, "little") for j in range(4) for i in range(4))])
        return dict(IA=[[0] * 6], APU=[LA(P)], SC=[[0x30000 | (sh - 1) << 2, 0, 0, 0, 0, 0, 0]], WT=[b"".join(bytes([int(k[0]) & 255 if i == 7 - j else 0 for i in range(8)]) for j in range(8))])
    if x.op == "gap":
        k = np.unique(np.asarray(P["kernel"])); b = np.unique(np.asarray(P.get("bias", 0)))
        if len(k) != 1 or len(b) != 1 or abs(int(b[0])) > 128 * 256 ** w4: raise KeyError("average pool with different kernel values")
        n = bias(x)
        if w4 and k[0] < 0 and not n: raise KeyError("16-bit average pool with a negative factor and no bias")   # no stock file shows this form
        return dict(IA=[[4 * w4, g("bias_factor") if n else 0, 0, 0, 0, 0]], APU=[LA(P)], SC=[[0x2b001 if w4 else 0x2f000 | (sh - 1) << 2, abs(int(k[0])) & 0xffff if w4 else int(k[0]) & 0xffff, 0, 0, 0, 0, 0]], WT=[(abs(b[:1].astype(int)).astype("<i2").tobytes() * 4 if w4 else bytes([int(b[0]) & 255] * 8)) if n else None])
    if w4:
        K, b, zp = np.asarray(P["kernel"]).astype(int), np.asarray(P["bias"]).reshape(-1).astype(int), g("zp_kernel"); K = K.reshape(-1, K.shape[-1]); o4 = 4 * up(x.o, 4); K = np.pad(K, ((0, x.c - K.shape[0]), (0, o4 - K.shape[1])), constant_values=zp); b = np.pad(np.broadcast_to(b, (max(len(b), 1),)), (0, o4 - len(b)))
        b = np.where(b < 0, 0x8000 | -b, b); w = b"".join(z.astype("<u2").tobytes() for t in range(o4 - 4, -1, -4) for z in (K[::-1, t:t + 4], b[t:t + 4]))   # last group and last input first, then the biases (sign and magnitude)
        return dict(IA=[[4, g("bias_factor"), 0, 0, 0, 0]], APU=[LA(P)], SC=[[0x70001, zp, 0, 0, 0, 0, 0]], WT=[w])
    w = fcweights(P, x.c); W3 = {}
    if len(w) > 0x4000: w, b = l3.cut(w, 64 * up(x.o, 8), 0x4000); W3 = dict(W3=[b])
    return dict(IA=[[0, 1 << sh, g("zero_point_in"), 0, 0, 0]], APU=[num.lane(P)], SC=[[0x30000 | (sh - 1) << 2] + [0] * 6], WT=[w], **W3)
if __name__ == "__main__":
    import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, "lay"); import lds, num, lp as LPM, enc, collections; from front import L_
    C = collections.Counter(); show, show2 = 0, 40; ALL = lds.rows()
    for q in [z for z in ALL if not A or z['probe'] in A]:
        h_ = q["hn"]
        if not h_: continue
        h, w, c = h_["input_shapes"][0][1:]; ho, wo, o = h_["output_shapes"][0][1:]; k = kind(h_["type"], h, w, ho, wo)
        if not k: continue
        x = L_(name="", op=k, k=h // ho if k == 'kpool' else 1, s=1, h=h, w=w, c=c, ho=ho, wo=wo, o=o, P=num.par(q["probe"]).get(q["name"], {}), bits={"a16_w16": "a16_w16_a16", "a16_w16_a16": "a16_w16_a16"}.get(h_.get("quantization_params", {}).get("precision_mode"), "a8_w8_a8")); s = LPM.tree(q["PROG"], q["L"][0xcc]); t = TREE[k](x)
        import lfit
        try: I, O = lfit.bufs(q)
        except StopIteration: C['buffers unknown', k] += 1; continue
        by = {(z["probe"], z["name"]): z for z in ALL if z["hn"]}
        for j, bb in enumerate(I): bb["S"] = q["L"][0x8000 if j == 0 else 0x9000][28 if k in ("gap", "kpool") else 33]
        O[0]["S"] = q["L"][0xa000][33]
        if (c % ln(x) == 0 or k == 'bcast') and I[0]["n"] > 1:
            w = tables(x, I, O); bad = [(hex(a), i, u, v) for a in w if a != 0xcc for i, (u, v) in enumerate(zip(w[a], q["L"].get(a) or [0] * 65)) if u != v and not (a == 0 and (i == 25 or 37 <= i < 48 and not (k in ("gap", "bcast") and i == 37))) and not (a in (0x8000, 0x9000) and i == 0)]; miss = [hex(a) for a in q["L"] if a not in w and any(q["L"][a])]
            x.P = num.par(q["probe"]).get(q["name"], {}); u = units(x); bd = [n for n in ("IA", "APU", "SC") if [list(z) for z in u[n]] != [list(z) for z in q[n]]] + (["WT"] if (u["WT"][0] or b"") != bytes(q["WT"][0] or b"")[-len(u["WT"][0] or b"x"):] else []) + (["W3"] if u.get("W3", []) != [bytes(z) for z in q["wblk"] if z] else [])
            C["last row " + k, x.bits, program(x)[1][-16:] == q["PROG"][-16:]] += 1; C["words " + k, x.bits, not bad and not miss and not bd] += 1
            if program(x)[1][-16:] != q["PROG"][-16:]: k in ("fc", "ew_mult") and bd.append("last row")
            if (bad or miss or bd) and show2: show2 -= 1; print("WORDS", q["probe"], q["name"], x, bad[:8], miss, bd)
        rt = "-"
        try: b = enc.encode(t); rt = "encoded" if LPM.tree(b[0], (b[1] + [0] * 20)[:20]) == t else "ENC BAD"
        except Exception as e: rt = repr(e)[:60]
        C[k, x.bits, s == t, rt] += 1
        if s != t and (show or k == "bcast" and C["dd"] < 2):
            C["dd"] += 1; print("DIFF", q["probe"], q["name"], x)
            import difflib; f = lambda t, d=0: [z for y in t for z in ([" " * d + f"{y[1]} {y[2][0]:x} {y[2][1]:x} {y[2][2]:x}"] if y[0] == "r" else [" " * d + f"loop {y[1]}"] + f(y[2], d + 2))]
            print("\n".join(list(difflib.unified_diff(f(s), f(t), "stock", "own", n=2))[:40]))
    for z in sorted(C.items(), key=str): print(z)
