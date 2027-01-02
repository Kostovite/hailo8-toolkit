"""mm.py: own writer of the product of two maps over all tokens (matmul), 8 bit, one subcluster, full rows. Tokens stay on their h x w grid (no reshape layer).
 op mmq = query x key: output channel (head, token of the second input); op mmv = attention x value: output channel (head, feature).
 The second input is the weight memory of the subcluster: a ring of whole frames (at least 2) that comes through an input port. mmq reads it as it is (one word = 8 pixels of a channel = 8 kernels); mmv needs one word = 8 channels of a pixel:
 the conv in front writes it that way (attribute tr of the conv: other write table, bit 16 of the subcluster word).
 f = features per head, g = heads, V = strips of a row, N = h * w tokens.  python mm.py law | learn | test REGEX"""
import json, os, numpy as np, se
from se import up, r, lp, Z
OPS = ("mmq", "mmv"); FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/mm_tail.json")
MMN = os.environ.get("OWN_MMN", "1") != "0"
ANY = os.environ.get("OWN_MMN", "1") == "2"   # 2 = also the forms that are not proven on the chip
B, D = r(0, 0, 0x20000), r(0, 0, 0x80000); K1, K2, M = r(0, 0, 0x100), r(0xc, 0, 0x100), r(0xc, 0, 0x20); QO, RO, SO = r(0x28000), r(0x210, 0x800000, 0x600), r(0x210)
E, F, G, H = r(0x700000), r(0, 0x80000001, 0x8010), r(0, 0, 0x8000), r(0x800000, 0, 0x8020)
I = lambda s=0: r(0x210000, 0x80000800, 0x8820, s); J = lambda s=0: r(0x200000, 0, 0x8020, s)   # I: multiply and add, J: step without data; + r = with the store pulse of the results before (IR, JR) or its empty turn (IS, JS)
IR = lambda s=0: r(0x210210, 0x80800800, 0x8e20, s); JR = lambda s=0: r(0x200210, 0x800000, 0x8620, s); IS = lambda s=0: r(0x210210, 0x80000800, 0x8820, s); JS = lambda s=0: r(0x200210, 0, 0x8020, s)
I8 = lambda s=0: r(0x210290, 0x80000800, 0x8820, s); J8 = lambda s=0: r(0x200290, 0, 0x8020, s); IR8 = lambda s=0: r(0x210290, 0x80800800, 0x8e20, s); JR8 = lambda s=0: r(0x200290, 0x800000, 0x8620, s); IA8 = lambda s=0: r(0x210a80, 0x80000800, 0x8820, s); JA8 = lambda s=0: r(0x200a80, 0, 0x8020, s); RO8 = r(0x290, 0x800000, 0x600)
def nscs(x):
    """valid subcluster counts for a matmul (RULES 281)"""
    if not MMN or x.bits != "a8_w8_a8": return (1,)
    if x.op == "mmq":
        V = up(x.w, 8); f = x.c // x.g
        return (1,) + tuple(n for n in range(2, 9) if f >= 8 * n and x.h >= n and (x.h % n == 0 or V >= 2 and ANY))   # rows that do not divide (pad) gave wrong numbers on the chip: 20 rows over 3 and 8 (RULES 303)
    P = up(x.o // x.g, 8); N = x.c // x.g
    return (1,) + tuple(n for n in range(2, 9) if P % n == 0 and N > 8 * n and (n in (4, 8) or ANY))   # 2 was wrong on the chip, 4 and 8 exact (RULES 303)
def pad_k(q, pad):
    """append pad dummy row handovers to the K producer so it sends ceil(h2/nsc)*nsc rows per frame to multi-SC mmq"""
    import lp as LPM, enc
    tr = LPM.tree(q["PROG"], q["L"][0xcc])
    dum = (r(s=2), Z, Z, *lp(8, r(0x1400, 0, 0x40000)), Z) * pad
    if tr[-1] == r(0x14): tr = tr[:-2] + dum + tr[-2:]
    else: tr = tr[:-1] + dum + tr[-1:]
    p, lab, _ = enc.encode(tr); q["PROG"] = p; q["L"][0xcc] = lab + [0] * (len(q["L"][0xcc]) - len(lab))
def tup(v): return tuple(tup(z) if isinstance(z, list) else z for z in v)
TAIL = {tuple(map(int, k.split())): tup(v) for k, v in (json.load(open(FILE)) if os.path.exists(FILE) else {}).items()}   # stock samples, (V, pixels in the last strip) -> same as store(); only for `mm.py law`, the writer does not use them
def pulses(V, q):
    """steps 0 .. 8V of a cell: does the step store a word of the cell before?  w = 8 (V - 1) + q words, one per pixel, the first one step after the start.  Words of full strips follow each other;
    in the last strip word i stands at step max(i, 2 i - 2 max(0, q - 4)): as late as possible at two steps per word, never later than step 7 of the strip; steps without a word are empty turns"""
    at = {1 + i for i in range(8 * (V - 1))} | {1 + 8 * (V - 1) + max(i, 2 * i - 2 * max(0, q - 4)) for i in range(q)}; return [t in at for t in range(8 * V + 1)]
def rle(t):
    """run of k equal steps -> loop of k - 1 and one behind it: the word behind the loop is the same, so the turns are right"""
    o = []; i = 0
    while i < len(t): k = next((j for j in range(i, len(t)) if t[j] != t[i]), len(t)) - i; o += [*lp(k - 1, t[i]), t[i]] if k > 2 else t[i:i + k]; i += k
    return tuple(o)
def store(V, q):
    """(first 8 V steps of a cell with the results of the cell before, results of the last cell) for any width"""
    p = pulses(V, q); full = p.index(False, 1) if False in p[1:] else 8 * V + 1; n = min(8, (full - 1) // V)   # n whole channels with a word in every step, and one more word behind them
    if V == 1: a = (*lp(n, E), *rle([IR() if z else IS() for z in p[n:8]])) if n else (E, *rle([IR() if z else IS() for z in p[1:8]]))
    else: a = (*lp(n, E, *lp(V - 1, IR())), *rle([((IR() if z else IS()) if t % V == 1 else (JR() if z else JS())) for t, z in enumerate(p[:8 * V]) if t >= n * V]))
    return a, (QO, *rle([RO if z else SO for z in p[1:]]))
def frame(h, h2, row):
    C = r(s=4); return (*se.HEAD, r(0, 0, 0xa0), Z, B, *lp(h2 - 1, C, Z, Z, D), C, Z, Z, B, *lp(h, C, Z, *row, r(0x40000, 0, 0x80000), Z, *lp(8, r(0x1400, 0, 0x40000)), Z), Z, *lp(14, r(0xc00000)), Z, B, Z, D, Z, B, Z)
def end_nsc(V, q):
    p = pulses(V, q); k = p.index(False, 1) if False in p[1:8 * V] else 8 * V
    return (*lp(k - 1, QO), RO, *rle([RO if z else SO for z in p[k:8 * V]]))
def mmq(x, nsc=1):
    V = P = up(x.w, 8); g, f = x.g, x.c // x.g; q = x.w - 8 * (V - 1); h2 = x.h
    if V > 9: raise KeyError(f"product of maps {x.w} pixels wide: more than 72 (a unit has 9 places for sums)")   # hardware, RULES 103.120-121
    if f < 8 * nsc: raise KeyError("product of maps with less than 8 features per head and subcluster")
    A, end = store(V, q); sep = lp(P, Z, K1, K2); zp = (*lp(P, E, *lp(2, F), G), H); full = q == 8
    c0 = (*zp, *lp(f, E), I(2)) if P == 1 else (*zp, *lp(f, E, *lp(P - 1, I())), J(2))
    n = (r(0x18000),) if g > 1 else ()
    if nsc == 1:
        if P == 1: a, z = (IR, IS)[not full], (IR, IS)[not full]; c1 = (*zp, *A, *lp(f - 8, a()), I(2) if f > 8 else z(2))
        else: a = JR if full else JS; c1 = (*zp, *A, *lp(f - 8, a(), *lp(P - 1, I())), J(2) if f > 8 else a(2))
        s1 = (*c0, *lp(h2 - 1, *sep, M, *c1), *sep)
        if g == 1: b = (*s1, *lp(V - 1, M, *lp(h2, QO, *c1, *sep)), M)
        else: b = (*s1, M, *lp(g - 1, *lp(h2, *n, *c1, *sep), M), *n, *lp(V - 1, *lp(g, *lp(h2, QO, *c1, *sep), M), *n))
        return frame(x.h, h2, (Z, *b, *end))
    R = up(h2, nsc); rem = h2 - (R - 1) * nsc; pad = nsc - rem
    def mk_c1(k_sc):
        rf = f - 8 * k_sc
        if k_sc == nsc:
            tl = ((*lp(rf, I8()), I(2)) if rf else (I8(2),)) if P == 1 else ((*lp(rf, J8(), *lp(P - 1, I())), J(2)) if rf else (J8(2),))
            return (*zp, *lp(nsc, *A), *tl)
        if P == 2: return (*zp, *lp(k_sc, *A), J8(), IA8(), *lp(rf - 1, JA8(), I()), J(2))
        return (*zp, *lp(k_sc, *A), J8(), *lp(rf - 1, *lp(P - 1, IA8()), J()), *lp(P - 1, I()), J(2))
    c1f = mk_c1(nsc); c1r = mk_c1(rem) if pad else c1f; ec = end_nsc(V, q)
    end_all = (*lp(rem, *ec), *lp(pad, r(0x290)), r(0xa80)) if pad else (*lp(nsc, *ec), r(0x290))
    s1 = (*c0, *lp(R - 1, *sep, M, *c1f), *sep)
    if not pad:
        if g == 1: b = (*s1, *lp(V - 1, M, *lp(R, QO, *c1f, *sep)), M)
        else: b = (*s1, M, *lp(g - 1, *lp(R, *n, *c1f, *sep), M), *n, *lp(V - 1, *lp(g, *lp(R, QO, *c1f, *sep), M), *n))
    else:
        hn = (*c1r, *lp(R - 1, *sep, M, *c1f), *sep, M)
        if g == 1: b = (*s1, M, *lp(V - 1, QO, *hn))
        elif V == 2: b = (*s1, M, *lp(g - 1, *n, *hn), *n, *lp(g, QO, *hn), *n)
        else: b = (*s1, M, *lp(g - 1, *n, *hn), *lp(V - 1, *n, *lp(g, QO, *hn)))
    return frame(x.h, R * nsc, (Z, *b, *end_all))
def mmv(x, nsc=1):
    V = up(x.w, 8); g, f, N = x.g, x.o // x.g, x.c // x.g; P_all = up(f, 8); h2 = N // x.w; e = r(0, 0xa0000001, 0x8032)
    if N < 8 * nsc + 1 or f % 8 or P_all % nsc: raise KeyError("product of maps with too few tokens or uneven feature groups")
    P = P_all // nsc; sep = lp(P, Z, K1, K2)
    c0 = (*lp(N, e), I(2)) if P == 1 else (*lp(N, e, *lp(P - 1, I())), J(2))
    if nsc == 1:
        c1 = (*lp(8, e), *lp(N - 8, IR()), I(2)) if P == 1 else (*lp(8, e, *lp(P - 1, IR())), *lp(N - 8, JR(), *lp(P - 1, I())), J(2))
        end = (*lp(8 * P, QO), RO)
    else:
        c1 = (*lp(nsc, *lp(7, e), IR()), *lp(N - 8 * nsc, IR8()), I(2)) if P == 1 else (*lp(nsc, *lp(7, e, *lp(P - 1, IR())), JR(), *lp(P - 1, IR())), *lp(N - 8 * nsc, JR8(), *lp(P - 1, I())), J(2))
        end = (*lp(nsc, *lp(8 * P - 1, QO), RO), RO8)
    return frame(x.h, h2, (*lp(P, Z), *c0, *sep, *lp(g - 1, *lp(P, M), *c1, *sep), *lp(V - 1, M, *lp(g, *lp(P, QO), *c1, *sep)), M, *end))
def tables(x, I_, O, nsc=1):
    """I_ = (ring of the first input, ring of the second), S of the second = units between two rows"""
    K = 0x1010001; V = up(x.w, 8); g, q = x.g, x.op == "mmq"; A, W, X = I_[0], I_[1], O[0]; h2 = x.h; o = {0: [0] * 50, 0xcc: [0] * 20, 0x120: [0] * 65, **{a: [0] * 44 for a in (0x8000, 0xa000, 0xb000)}, 0xd000: [0] * 39, 0xe000: [0] * 42}
    H_ = o[0]; H_[0] = H_[1] = 1; H_[3] = H_[4] = nsc - 1; H_[5], H_[6] = 1, 2; H_[9:17] = H_[29:37] = [K] * 8; H_[49] = 16; o[0x120][3] = 2; o[0x120][59] = 3871; o[0x120][62] = 1046754; o[0xb000][1] = 4095; p = lambda t, k: [t.__setitem__(i, v) for i, v in k.items()]
    f = x.c // g if q else x.o // g; k = x.w if q else f; P_all = up(k, 8); P = P_all if q else P_all // nsc; T = x.h * x.w; R = up(h2, nsc) if q else h2; fr = W["n"] // R; S2 = W["S"]
    if fr < 2: raise KeyError("second input of a product of maps: the ring holds less than two frames")
    p(o[0xe000], {1: 4095, 4: 8 * P - 4, 5: 8 * P - 1, 28: 4, 29: 1}); st = lambda b, i, w: {i: b["S"] * (b["n"] - 1), w: b["S"]}
    if q:
        p(o[0x8000], {1: 4095, 2: 2, 3: V * (f - 1), 4: V * f * (g - 1), 6: V - 1, **st(A, 9, 33), 15: 2, 26: 1, 27: V, 28: V * f * (g > 1), 30: 1})
        p(o[0xa000], {1: 4095, 3: 4 * V, 4: 3 * V, 5: 8 * V * (P - 1), 6: k * V * (nsc - 1) if nsc > 1 else 0, 8: k * V * nsc * (R - 1), 9: T * V * (g - 1), 10: V - 1, **st(X, 11, 35), **{i: 2 for i in range(15, 23)}, 26: 1, 27: 4 * V, 28: V, 29: 8 * V, 30: k * V, 31: 8 * V * P, 32: k * V * nsc, 33: T * V, 34: 1})
        p(o[0xd000], {1: 4095, 3: P - 1, 4: P * (f - 1), 6: S2 * (R - 1), 7: P * (f + 1) * (g - 1), 8: P * f, 10: V - 1, 13: S2 * R * (fr - 1), 16: 2, 17: 2, 18: 2, 19: 2, 22: 2, 27: 1, 28: P, 29: P, 30: S2, 31: P * (f + 1), 32: P * f, 33: P, 34: 1, 37: S2 * R})
    else:
        p(o[0x8000], {1: 4095, 2: 2, 3: V * (T - 1), 4: V * T * (g - 1), 6: V - 1, **st(A, 9, 33), 15: 2, 16: 2 * (g > 1), 26: 1, 27: V, 28: V * T * (g > 1), 30: 1})
        p(o[0xa000], {1: 4095, 3: 4 * V, 4: 3 * V, 5: 8 * V * (P - 1), 6: 8 * V * P * (nsc - 1) if nsc > 1 else 0, 8: k * V * (g - 1), 9: V - 1, **st(X, 11, 35), **{i: 2 for i in range(15, 22)}, 26: 1, 27: 4 * V, 28: V, 29: 8 * V, 30: 8 * V * P if nsc > 1 else k * V, 31: 8 * V * P, 32: k * V, 33: 1})
        w = P * 8 * V if x.pad8 else P * x.w + (g == 1) * (P * x.w % 2)   # step between two heads: the pixels of the last strip that do not exist are kept or not
        p(o[0xd000], {1: 4095, 3: P - 1, 4: P * (x.w - 1), 5: S2 * (h2 - 1), 7: w * (g - 1), 13: S2 * h2 * (fr - 1), **{i: 2 for i in range(16, 20)}, 27: 1, 28: P, 29: S2, 30: P, 31: w, 37: S2 * h2})
    return o
def units(x, nsc=1):
    import num; P = x.P; sh = se.i0(P["output_stage/mult_shift"]); k = up(x.w, 8) if x.op == "mmq" else up(x.o // x.g, 8) // nsc; z = se.i0(P.get("zero_point_in", 0)) if x.op == "mmq" else 0
    if np.any(np.asarray(P.get("bias", 0))): raise KeyError("product of maps with a bias")
    return dict(IA=[[0, z, z, 0, 0, 0]], APU=[num.lane(P)], SC=[[0xf000 | (k - 1) << 4 | (sh - 1) << 2, 0, 0, 0, 0, 0, 0]] * nsc, WT=[None] * nsc)
def stride(x): return se.even(up(x.wo, 8) * x.o)
def trconv(x, L, SC, n):
    """conv 1 x 1 whose 8-byte words hold 8 channels of a pixel: write table and unit word. n = heads (each head = whole groups of 8 channels, all pixels of a head behind each other)"""
    V = up(x.wo, 8); f = x.o // n; P = up(f, 8); t = L[0xa000]; S = 8 * V * P * n; m = t[11] // t[35] if t[35] else 0
    if f % 8: raise KeyError("pixel order: a partial group of channels")
    if not (V == 1 or t[26] == V and t[27] != V and t[4] == V - 1): raise KeyError("pixel order behind a conv that does not write strip after strip")
    if t[35] and t[35] != S: raise KeyError("pixel order: row step")
    new = [0] * 44
    for i, v in {0: t[0], 1: 4095, 2: 4 * P, 3: 3 * P, 4: P - 1, 6: (n - 1) * V * 8 * P, 7: (V - 1) * 8 * P, 11: t[11], **{i: 2 for i in range(15, 20)}, 26: 4 * P, 27: P, 28: 1, 30: V * 8 * P, 31: 8 * P, 35: t[35]}.items(): new[i] = v
    L[0xa000] = new; return [[w[0] | 0x10000 if w[0] else 0, *w[1:]] for w in SC]
def trweights(w, o):
    """file of one subcluster for the pixel order: the 8 biases of a group in turn (not each 8 times), the 8 weights of a step in the order of the channels"""
    import num; w = bytes(w); H8 = up(o, 8) * 128; b = np.frombuffer(w[:H8], "<i2").reshape(-1, 8, 8).transpose(0, 2, 1); k = np.frombuffer(w[H8:], np.int8).reshape(-1, 8); q = np.empty_like(k); q[:, list(num.LN)] = k; return b.astype("<i2").tobytes() + q.tobytes()
_t, _u = se.tables, se.units
if "mmq" not in se.OPS:
    se.OPS += OPS; se.TREE.update(mmq=mmq, mmv=mmv); se.tables = lambda x, I_, O: tables(x, I_, O) if x.op in OPS else _t(x, I_, O); se.units = lambda x: units(x) if x.op in OPS else _u(x)
# ---- the net
POINT = ("conv", "mmq", "mmv", "rmax", "esub", "rsum", "smul", "ew_add", "ew_mult", "concat", "activation", "feature_shuffle", "output_layer")
def grid(N):
    """h x w -> 1 x (h w) reshapes: every layer between them works on one token at a time, so the tokens keep their place on the h x w grid and the reshapes disappear"""
    from front import Unsupported
    F = lambda x: x.op == "format_conversion" and x.prm.get("conversion_type") == "spatial_reshape" and x.c == x.o and x.h * x.w == x.ho * x.wo
    G = {}; ren = {}
    for k in list(N):
        x = N[k]
        if F(x) and x.ho == 1 and x.inp[0] not in G: G[k] = (x.h, x.w); ren[k] = x.inp[0]; continue
        g = {G.get(a) for a in x.inp} - {None}
        if not g: continue
        if len(g) > 1 or any(a not in G for a in x.inp): raise Unsupported(f"layer {k}: tokens of different maps {sorted(g)}")
        h, w = g.pop()
        if F(x):
            if (x.ho, x.wo) != (h, w): raise Unsupported(f"layer {k}: tokens of a {h}x{w} map are written as {x.ho}x{x.wo}")
            ren[k] = x.inp[0]; continue
        if x.op not in POINT or x.k != 1 or x.s != 1 or x.op == "output_layer": raise Unsupported(f"layer {k} ({x.op}) on tokens")
        x.h, x.w, x.ho, x.wo = h, w, h, w; G[k] = (h, w)
    def src(a):
        while a in ren: a = ren[a]
        return a
    for x in N.values(): x.inp = [src(a) for a in x.inp]
    for k in ren: del N[k]
ONEQK = os.environ.get("OWN_ONEQK", "1") != "0"
HEADS = int(os.environ.get("OWN_HEADS", 1))
def perhead(N, want={}):
    """softmax whose heads have different factors in the difference (the usual case in stock files with 2 heads): the unit has room for one factor, so every head gets product, softmax and value product of its own; the results are put together again. Same integers.
    want "layer:heads" = n (test: OWN_HEADS): heads that share a factor are cut into n parts of g / n heads as well (speed: every part has a unit of its own)"""
    import legal as LG; from front import Unsupported
    for k in list(N):
        x = N.get(k); g = getattr(x, "g", 1) if x is not None and x.op == "esub" else 1
        if not isinstance(g, int) or g < 2: continue
        K = np.asarray(x.P["kernel"]).reshape(-1)
        same = len(set(K[:x.o].tolist())) == 1 == len(set(K[x.o:].tolist())); w_ = want.get(k + ':heads', HEADS); n_ = (w_ if g % w_ == 0 else 1) if same else g; m_ = g // n_   # n_ parts of m_ heads
        if n_ == 1: continue
        rd = lambda a: [y for y in N.values() if a in y.inp]; one = lambda a, op: next((y for y in rd(a) if y.op == op), None); q, m = N[x.inp[0]], N[x.inp[1]]; s = one(k, "rsum"); p = s and one(s.name, "smul"); v = p and one(p.name, "mmv")
        ch = [q, m, x, s, p, v]
        if None in ch or q.op != "mmq" or m.op != "rmax" or v.inp[0] != p.name or [len(rd(y.name)) for y in ch[:5]] != [2, 1, 2, 1, 1] or any(getattr(y, "g", g) != g for y in ch): raise Unsupported(f"layer {k}: heads with different factors in this surrounding")
        src = [N[a] for a in (*q.inp, v.inp[1])]
        ex = [0, src[1].o - q.c, 0]   # the second input of the first product carries one more channel per head: the sum for the zero point
        if ex[1] not in (0, g) or any(y.op != "conv" or y.k != 1 or y.s != 1 or y.groups != 1 or len(y.inp) != 1 or (y.o - e) % (8 * g) for y, e in zip(src, ex)): raise Unsupported(f"layer {k}: heads with different factors, inputs that are no 1x1 convs: {[(y.name, y.op, y.k, y.s, y.groups, y.inp, y.o) for y in src]}")
        def cut(y, h, **z):   # constants: one value per head, or one per channel of the output (difference: of both inputs)
            P = {}
            for a, w in y.P.items():
                w = np.asarray(w)
                if a.endswith("size_splits"): P[a] = np.full_like(w, y.o // n_); continue
                if a not in ("kernel", "kernel_a", "kernel_b", "bias", "bias_q", "zp_x_vals") and not a.startswith("layer_params/"): P[a] = w; continue   # tables and ranges belong to the whole layer
                if y is x and a == "kernel": w = np.concatenate([w.reshape(-1)[i * y.o + h * (y.o // n_):i * y.o + (h + 1) * (y.o // n_)] for i in (0, 1)])
                elif w.ndim and w.shape[-1] == g and y.o != g and w.size == g: w = w.reshape(-1)[h * m_:(h + 1) * m_]
                elif w.ndim and w.size == y.o and y.o >= g: w = w.reshape(-1)[h * (y.o // n_):(h + 1) * (y.o // n_)]
                elif w.ndim > 1 and w.shape[-1] == g and y.o == g and a == "kernel": w = w[..., h * m_:(h + 1) * m_]
                P[a] = w
            return LG.clone(y, name=f"{y.name}__h{h}", c=y.c // n_, o=y.o // n_, cs=[c // n_ for c in y.cs], g=m_, groups=1, P=P, **z)
        new = []; one1 = ONEQK and m_ == 1 and q.c // g % 8 == 0 and q.op == "mmq"
        for h in range(n_):
            ix = [range(h * (y.o // n_), (h + 1) * (y.o // n_)) for y in src]   # the correction channel stands behind the channels of its head
            I = [LG.clone(y, name=f"{y.name}__{x.name}_h{h}", o=len(i), P=dict(y.P, kernel=np.asarray(y.P["kernel"])[..., i], bias=np.asarray(y.P["bias"]).reshape(-1)[i])) for y, i in zip(src, ix)]; n = lambda y: f"{y.name}__h{h}"
            if one1:   # one query and one key layer for all heads; every head reads its channels out of them (RULES 259)
                if h == 0:
                    f_ = src[1].o // g; w_ = (f_ + 7) // 8 * 8; K_, b_ = np.asarray(src[1].P["kernel"]), np.asarray(src[1].P["bias"]).reshape(-1); k2 = np.zeros((*K_.shape[:-1], w_ * g), K_.dtype); b2 = np.zeros(w_ * g, b_.dtype)
                    for i in range(g): k2[..., i * w_:i * w_ + f_] = K_[..., i * f_:(i + 1) * f_]; b2[i * w_:i * w_ + f_] = b_[i * f_:(i + 1) * f_]
                    whole_ = [LG.clone(src[0], name=f"{src[0].name}__{x.name}_q"), LG.clone(src[1], name=f"{src[1].name}__{x.name}_k", o=w_ * g, P=dict(src[1].P, kernel=k2, bias=b2))]; new += whole_
                y = cut(q, h, inp=[z.name for z in whole_]); y.c0 = {0: h * m_ * (q.c // g), 1: h * w_}
                new += [I[2], y, cut(m, h, inp=[n(q)]), cut(x, h, inp=[n(q), n(m)]), cut(s, h, inp=[n(x)]), cut(p, h, inp=[n(s) if a == s.name else n(x) for a in p.inp]), cut(v, h, inp=[n(p), I[2].name])]; continue
            new += [*I, cut(q, h, inp=[I[0].name, I[1].name]), cut(m, h, inp=[n(q)]), cut(x, h, inp=[n(q), n(m)]), cut(s, h, inp=[n(x)]), cut(p, h, inp=[n(s) if a == s.name else n(x) for a in p.inp]), cut(v, h, inp=[n(p), I[2].name])]
        new += LG.chain(LG.own(v, op="concat", bits="a8_w8_a8", inp=[f"{v.name}__h{h}" for h in range(n_)], cs=[v.o // n_] * n_, c=v.o // n_, h=v.ho, w=v.wo, g=None, P={}, prm={}, qp={}, groups=1))
        dead = {y.name for y in ch} | {y.name for y in src if all(r in ch for r in rd(y.name))}; L = list(N.items()); at = [a for a, _ in L].index(v.name); L[at:at + 1] = [(y.name, y) for y in new]; N.clear(); N.update((a, y) for a, y in L if a not in dead or y in new)
def heads(N, want={}):
    """second input of attention x value: a conv 1 x 1 in front writes its output pixel by pixel (attribute tr = heads); more than one reader, or weights that need several subclusters: convs of their own per head"""
    import legal as LG; from front import Unsupported
    perhead(N, want)
    for k in list(N):
        x = N[k]
        if x.op not in OPS or getattr(x, "pad8", False): continue
        if x.c * x.h * x.w == 0 or (x.op == "mmv" and x.c != x.h * x.w * x.g) or (x.op == "mmq" and x.o != x.h * x.w * x.g): raise Unsupported(f"layer {k}: product of maps with other token counts")
        x.pad8 = True
        if x.op == "mmq": continue
        y = N[x.inp[1]]
        if y.op != "conv" or y.k != 1 or y.s != 1 or y.groups != 1 or len(y.inp) != 1 or y.bits != "a8_w8_a8" or y.o % (8 * x.g): raise Unsupported(f"layer {k}: the value map does not come from a plain 1x1 conv with whole groups of 8 channels per head")
        z = LG.clone(y, name=y.name + "__t"); one = any(True for _ in LG.LY.variants(LG.clone(z, tr=x.g))); q = [LG.clone(z, tr=x.g)] if one else [LG.clone(a, tr=1) if a.op == "conv" else a for a in LG.split(z, x.g)]
        x.inp = [x.inp[0], q[-1].name]; L = list(N.items()); at = [a for a, _ in L].index(k); L[at:at] = [(a.name, a) for a in q]; N.clear(); N.update(L)
def layer(q, probe):
    """L_ of a stock layer. The grid = height and width of the map behind the reshape that follows"""
    import num; from front import L_
    h_ = q["hn"]; s = h_["input_shapes"]; T, c = s[0][2], s[0][3]; o = h_["output_shapes"][0][3]; e = next(z["hn"] for z in probe if z["name"] == "conv5"); h, w = e["input_shapes"][0][1:3]; g = int(h_["params"].get("groups") or 1)
    return L_(name=q["name"], op="mmq" if h_["params"].get("transpose_matmul_input") else "mmv", g=g, k=1, s=1, h=h, w=w, c=c, ho=h, wo=w, o=o, pad8=False, P=num.loadpar(f"{D_}/{q['probe']}/q.har").get(q["name"], {}))
if __name__ == "__main__":
    import sys; a_ = sys.argv[1:]
    if a_[0] == "law":   # store() against the stock samples, step by step (loops written out)
        def steps(t, behind, first=None):
            o = []; t = [*t]; lead = lambda z: z if z[0] == "r" else lead(z[2][0])
            for i, z in enumerate(t):
                b = lead(t[i + 1]) if i + 1 < len(t) else behind; v = first if i == 0 else None
                if z[0] == "r": o.append(z if v is None else ("r", z[1], v[2]))
                else: o += steps(z[2], b, v) + steps(z[2], b, b) * (z[1] - 1)
            return o
        bad = [k for k, t in TAIL.items() for n in [(IR, JR, IS, JS)[2 * (k[1] < 8) + (k[0] > 1)]()] if [steps(z, b) for z, b in zip(t, (n, H))] != [steps(z, b) for z, b in zip(store(*k), (n, H))]]
        print("stock samples", len(TAIL), "different", bad); sys.exit(len(bad))
    sys.argv = sys.argv[:1]; import lds, obs, lfit, lp as LPM, collections; lds.D = D_ = obs.D; C = collections.Counter(); show = 5
    by = collections.defaultdict(list); [by[q["probe"]].append(q) for q in lds.rows(a_[1] if len(a_) > 1 else ".*") if q["hn"] and "PROG" in q]
    MM = [(q, layer(q, by[p])) for p, l in by.items() for q in l if q["hn"]["type"] == "matmul" and any(z["name"] == "conv5" for z in l) and q["name"] in ("matmul1", "matmul2")]
    if a_[0] == "learn":
        N = {}; js = lambda t: [js(z) if isinstance(z, tuple) else z for z in t]
        for q, x in MM:
            if x.op != "mmq" or q["nsc"] != 1: continue
            V = up(x.w, 8); f = x.c // x.g; t = LPM.tree(q["PROG"], q["L"][0xcc]); row = next(z for z in t if z[0] == "l" and z[1] == x.h and any(y == r(0x40000, 0, 0x80000) for y in z[2]))[2] if x.h > 1 else None
            if row is None: continue
            i = row.index(r(0x40000, 0, 0x80000)); j = max(k for k in range(i) if row[k] in (M, r(0x18000))); end = row[j + 1:i]
            c1 = next(z[2] for z in row if z[0] == "l" and M in z[2] and H in z[2]) if x.h > 2 else row
            u = [k for k, z in enumerate(c1) if z == H][-1]; b = list(c1[u + 1:]); 
            if x.h <= 2: b = b[:next(k for k, z in enumerate(b) if z[0] == "r" and z[1] == 2) + 1]
            s = next(k for k, z in enumerate(b) if z[0] == "r" and z[1] == 2); b = b[:s]; n = lambda t: sum(1 if z[0] == "r" else z[1] * n(z[2]) for z in t)
            while n(b) > 8 * V: b.pop()
            if n(b) != 8 * V: print("cell not cut", q["probe"], x, n(b)); continue
            v = json.dumps([js(b), js(end)]); N.setdefault((V, x.w - 8 * (V - 1)), collections.defaultdict(list))[v].append(q["probe"] + f"/f{f}")
        for k in sorted(N): print(k, "forms", len(N[k]), [z[:4] for z in N[k].values()])
        json.dump({f"{a} {b}": json.loads(max(v, key=lambda z: len(v[z]))) for (a, b), v in N.items()}, open(FILE, "w")); sys.exit()
    for q, x in MM:
        if q["nsc"] != 1: C[x.op, "more subclusters", q["nsc"]] += 1; continue
        try: t = se.TREE[x.op](x)
        except KeyError as e: C[x.op, "refused", str(e)] += 1; continue
        s = LPM.tree(q["PROG"], q["L"][0xcc]); ok = t == s; C[x.op, "program", ok] += 1; u = se.units(x); bd = [n for n in ("IA", "APU", "SC") if [list(z) for z in u[n]] != [list(z or []) for z in q[n]]]; C[x.op, "units", not bd] += 1; L = q["L"]
        i, j = (9, 33); A = dict(S=L[0x8000][33], n=L[0x8000][9] // max(1, L[0x8000][33]) + 1); X = dict(S=L[0xa000][35], n=L[0xa000][11] // max(1, L[0xa000][35]) + 1); fs = L[0xd000][37]; S2 = L[0xd000][30 if x.op == "mmq" else 29]; W = dict(S=S2, n=x.h * (L[0xd000][13] // fs + 1) if fs else 0)
        w_ = se.tables(x, [A, W], [X]); bad = [(hex(a), i, m, v) for a in {*w_, *L} - {0xcc} for i, (m, v) in enumerate(zip(w_.get(a) or [0] * 65, L.get(a) or [0] * 65)) if m != v and not (a == 0 and i in (5, 6, 25, 39, 40))]; C[x.op, "words", not bad] += 1
        if (bad or bd or not ok) and show: show -= 1; print(q["probe"], x, "g", x.g, "program", ok, bad[:9], bd)
    for z in sorted(C.items(), key=str): print(*z)
