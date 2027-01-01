"""onnxop.py: ONNX operations without a layer type of their own, written with few cheap steps; every step moves bytes or keeps the exact sums, so the result is the same integer.
crop    slice along the height (any rows, also every n-th), width (whole words) and channels, repeated rows: copy program of stock files with other row lists
strip   mean / sum over one axis of the image: average pool with Kh x Kw != square (se.kpool)
sum     mean, sum or difference of channels with factors per channel or 8 -> 16 bit: 1x1 conv (behind a join of the two inputs)
resize  nearest neighbour with any factor for the rows and 1, 2, 4, 8.. for the columns: resizes by 2, repeated rows, left-out rows"""
import os, numpy as np, se, norm16, kgeo
from se import up, r, lp, Z, HEAD
END = r(0x40000, 0, 0x80000); J8 = lp(8, r(0x1000, 0, 0x40000))
def front(x, I, O):
    """called for every layer before the checks of front.py: gives it an operation of this file. True = done"""
    p = x.prm; ax = list(p.get("reduce_axes", []) or []); pm = x.qp.get("precision_mode", "a8_w8_a8")
    if __import__("mv").front(x, p): return True
    if x.op == "slice": x.op = "crop"; x.k = x.kw = x.s = x.sw = 1; x.sl = [list(p.get(a + "_slice") or [0, n, 1]) for a, n in (("height", x.h), ("width", x.w), ("features", x.c))]; return True
    if x.op == "resize" and p.get("method") == "nearest_neighbor" and x.o == x.c and x.ho % x.h == 0 and x.wo % x.w == 0 and (x.h, x.w) != (1, 1): x.fac = (x.ho // x.h, x.wo // x.w); x.op = "crop" if x.fac != (2, 2) else x.op; return x.op == "crop"
    if x.op in ("avgpool", "reduce_sum") and pm in ("a8_w8", "a8_w8_a8") and (x.o == x.c) and [x.ho, x.wo] in ([1, x.w], [x.h, 1]) and x.h * x.w > 1 and (x.op == "avgpool" and p.get("padding") == "VALID" or x.op == "reduce_sum" and len(ax) <= 2): x.op = "kpool"; x.k = x.s = x.h // x.ho; x.kw = x.sw = x.w // x.wo; return True
    if x.op in ("avgpool", "reduce_sum") and pm in ("a16_w16", "a16_w16_a16", "a8_w8_a16") and x.o == x.c and x.h * x.w > 1 and (x.op == "avgpool" and p.get("padding") == "VALID" or x.op == "reduce_sum" and len(ax) <= 2):
        if [x.ho, x.wo] == [x.h, 1] and x.w > 1: x.op = "rowsum"; x.k = x.kw = x.s = x.sw = 1; return True
        if [x.ho, x.wo] == [1, x.w] and pm != "a8_w8_a16": x.op = "kpool"; x.k = x.s = x.h; x.kw = x.sw = 1; return True
        if x.ho == 1 and pm == "a8_w8_a16": x.op = "widesum"; x.k = x.kw = x.s = x.sw = 1; return True
    if x.op == "reduce_sum" and [x.ho, x.wo] == [1, 1] and x.o == x.c and pm in ("a8_w8", "a8_w8_a8"): x.op = "gap"; x.k = x.kw = x.s = x.sw = 1; return True
    f = p.get("input_repeats") or [[1, 1, 1]] * 2
    if x.op == "ew_sub" and I[0] == I[1] == O[0] and all(list(z) == [1, 1, 1] for z in f) and pm in ("a8_w8", "a8_w8_a8", "a8_w8_a16"):
        k = np.asarray(x.P["kernel"]).reshape(-1)
        if pm == "a8_w8_a16" or len(set(k[:x.o].tolist())) > 1 or len(set(k[x.o:].tolist())) > 1: x.op = "subc"; x.k = x.kw = x.s = x.sw = 1; return True
    if x.op in ("reduce_mean", "reduce_sum") and ax == [3] and pm == "a8_w8_a16" and int(p.get("height_groups") or 1) == 1: x.op = "sumc"; x.g = int(p.get("groups") or 1); x.k = x.kw = x.s = x.sw = 1; return True
def rewrite(x, clone, N, legal):
    if x.op == "subc":
        K = np.asarray(x.P["kernel"]).reshape(-1).astype(int); n = x.o; k = np.zeros((1, 1, 2 * n, n), int); i = np.arange(n); k[0, 0, i, i] = K[:n]; k[0, 0, n + i, i] = K[n:]   # the factors of the second input are stored with their sign
        a = [x.inp[0], x.inp[1]]; q = []; m = up(n, 8) * 8
        if n % 8: q = [legal.select(legal.clone(N[a[0]], o=n), x.name + "__p", list(range(n)) + [None] * (m - n))]; a[0] = q[0].name; z = np.zeros((1, 1, m + n, n), int); z[0, 0, i, i] = k[0, 0, i, i]; z[0, 0, m + i, i] = k[0, 0, n + i, i]; k = z
        c = clone(x, name=x.name + "__j", op="concat", inp=a, cs=[m if n % 8 else n, n], c=m if n % 8 else n, o=k.shape[2], P={}, prm={}, qp={}, bits="a8_w8_a8"); return q + [c, clone(x, op="conv", inp=[c.name], cs=[c.o], c=c.o, P=dict(x.P, kernel=k.astype(np.int8)), groups=1)]
    if x.op == "widesum":
        # sum of 8-bit rows with a 16-bit result. The values go on as 16-bit numbers times 2^a, then the 16-bit sum. The 8-bit unit adds in 16 bits and wraps at 32768; factor 2^16 / 2^a makes the 32-bit sum wrap at the same value
        # result: 8 -> 16 bit k x m / 2^(shift + e + 6), 16 -> 16 bit k x m / 2^(e + 14)
        o = "output_stage/"; w = o + "piecewise/"; P = x.P; g = lambda k, d=0: int(np.asarray(P.get(k, d)).reshape(-1)[0]); sh = g(o + "mult_shift"); K = np.asarray(P["kernel"]).astype(np.int64) << 16; b = np.asarray(P.get("bias", 0)).astype(np.int64) * g("bias_factor"); u = np.array
        a = next((a for a in range(8) if np.abs(K >> sh + a).max() < 32768), 8); d = 1 << sh + a; E = np.asarray(P[w + "slopes_e"]) + 8
        if a > 7 or np.any(K % d) or np.any(b) or E.max() > 15: raise legal.LY.Unsupported(f"layer {x.name}: sum of 8-bit rows with a 16-bit result: factor, shift or bias")
        q = {k: v for k, v in P.items() if w not in k and not k.startswith("layer_params/output")}; c = min(a, 5); one = np.zeros((1, 1, x.c, x.c), np.int8); one[0, 0, range(x.c), range(x.c)] = 2 << c   # the unit has no shift 0
        q.update({"kernel": one, "zp_kernel": u([0]), "bias": np.zeros(x.c, int), "bias_q": np.zeros(x.c, int), "bias_factor": u([0]), o + "mult_shift": u([1]), w + "x_points": u([-2147483647, 2147483647]), w + "offsets": np.zeros(3, int), w + "slopes_m": u([512] * 3), w + "slopes_e": u([3 - a + c] * 3), w + "size_splits": u([x.c]), "zero_point_out": u([0])})
        y = clone(x, name=x.name + "__w", op="conv", ho=x.h, wo=x.w, groups=1, P=q, prm={}, qp={}); r_ = (x.ho, x.wo) != (1, 1)
        return [y, clone(x, op="kpool" if r_ else "gap", inp=[y.name], bits="a16_w16_a16", k=x.h if r_ else 1, s=x.h if r_ else 1, P=dict(P, **{"kernel": (K // d).astype(np.int16), o + "mult_shift": u([0]), w + "slopes_e": E, w + "x_points": u([-2147483647, 2147483647])}))]
    if x.op == "sumc":
        K = np.asarray(x.P["kernel"]).reshape(x.c // x.g, x.g); q = x.c // x.g; k = np.zeros((1, 1, x.c, x.g), K.dtype)
        for i in range(x.g): k[0, 0, i * q:i * q + q, i] = K[:, i]
        return [clone(x, op="conv", P=dict(x.P, kernel=k), g=None, groups=1)]
    if x.op == "conv" and x.c < (4 if x.bits.startswith("a16") else 8) and not (os.environ.get("OWN_PAD8", "0") != "1" and x.bits == "a8_w8_a8" and x.k == x.kw == 3 and x.c >= 3) and not (x.bits == "a16_w16_a16" and x.k == 3 and x.c > 2) and x.groups == 1 and len(x.inp) == 1 and not getattr(x, "c8", 0) and not hasattr(x, "c0") and x.inp[0] in N and N[x.inp[0]].op != "input_layer" and not se.pack(N[x.inp[0]]):   # every map is stored in groups of 8 channels: the missing ones are read with factor 0
        K = np.asarray(x.P["kernel"]); z = int(np.asarray(x.P.get("zp_kernel", 0)).reshape(-1)[0])
        C = 4 if x.bits.startswith("a16") else 8   # 16 bit: the layer in front writes groups of 4; channels 5 to 8 would be the next row while it is written, and the two passes over the input (sum, products) see different values (1 to 50 % of the frames wrong, RULES 102)
        k = np.full((*K.shape[:2], C, x.o), z, K.dtype); k = K if getattr(x, "gr", 0) else np.concatenate([K, k[:, :, x.c:]], 2);  return [clone(x, c=C, cs=[C], c8=x.c, P=dict(x.P, kernel=k))]
    odd = x.op in ("conv", "dw") and getattr(x, "geo", None) and x.s != x.sw
    if not odd and (x.op != "crop" or hasattr(x, "rows")): return None
    e = se.ln(x); no = lambda t: legal.LY.Unsupported(f"layer {x.name} ({x.prm.get('method') or 'slice'}): {t}")
    crop = lambda s, name, rows, h=None, w0=0, w=None, c0=0, o=None, rep=1: clone(x, name=name, full=name if name != x.name else x.full, op="crop", inp=[s.name], cs=[s.o], c=s.o, h=s.ho, w=s.wo, ho=len(rows) * rep, wo=w or s.wo, o=o or s.o, rows=rows, rep=rep, w0=w0, ch0=c0, wait=min(rows), P={}, prm={}, sl=None, fac=None)
    if odd: return strides(x, clone, crop, legal)
    s = N[x.inp[0]]; s = clone(s, ho=x.h, wo=x.w)
    if getattr(x, "fac", None):
        a, b = x.fac; q = []; n = 1
        if b & b - 1: raise no(f"columns times {b}: only powers of two")
        while n < b: n *= 2; y = clone(x, name=f"{x.name}__r{n}", op="resize", inp=[s.name], cs=[s.o], c=s.o, h=s.ho, w=s.wo, ho=2 * s.ho, wo=2 * s.wo, fac=None, prm={}, P={}); q.append(y); s = y   # copies of one pixel
        if a == b: q[-1].name = x.name; return q
        if a < b and b % a == 0: return q + [crop(s, x.name, list(range(0, s.ho, b // a)))]
        if b > 1 and a % b: s = crop(s, x.name + "__s", list(range(0, s.ho, b))); q.append(s); n = 1
        return q + [crop(s, x.name, list(range(s.ho)), rep=a // n)]
    H, W, F = x.sl; rows = list(range(*H)); cols = list(range(*W)); ch = list(range(*F)) if x.groups == 1 else [i * (x.c // x.groups) + j for i in range(x.groups) for j in range(*F)]
    if len(rows) != x.ho or len(cols) != x.wo or len(ch) != x.o or W[2] & W[2] - 1: raise no(f"rows {H}, columns {W}, channels {F}")
    q = []; run_ = ch == list(range(ch[0], ch[0] + len(ch))); d = cols[0] % e; one = rows == list(range(x.h)) and len(cols) == x.w; n = W[2].bit_length() - 1; last = lambda q: (q[:-1] + [clone(q[-1], name=x.name, full=x.full, orig=x.orig, out=x.out)])
    if not run_ or one and not d and ch[0] % e:
        y = legal.select(s, x.name + "__c", ch); q.append(y); s = y
        if one: return last(q)
        ch = list(range(len(ch)))
    w = cols[-1] + 1 - cols[0]; y = crop(s, x.name + "__a", rows, w0=cols[0] // e, w=d + w, c0=ch[0], o=len(ch)); q.append(y); m = 1 if e == 4 else 3
    while d: t = min(d, m); d -= t; y = shift(y, t, f"{x.name}__b{d}", clone, legal); q.append(y)   # the rest of the way
    if y.wo != w: y = crop(y, x.name + "__e", list(range(y.ho)), w=w); q.append(y)
    return last(q + thin(y, 1, n, x, clone, crop) if n else q)
def shift(a, t, name, clone, legal):
    """map moved t columns to the left: depthwise kernel with a single 1, t columns right of its centre"""
    y = kgeo.pick(clone(a, name=name, geo=None), a, 1, clone, True)[0]; k = 2 * t + 1; K = np.asarray(y.P["kernel"]); q = np.zeros((k, k, a.o, 1), K.dtype); q[t, 2 * t] = K[1, 1]
    return clone(y, k=k, kw=k, s=1, sw=1, ho=a.ho, wo=a.wo, P=dict(y.P, kernel=q))
def thin(a, s, n, x, clone, crop):
    """every s-th row and 2^n-th column of a: rows left out, then every row 2^n times and n times every second pixel of every second row"""
    q = [crop(a, x.name + "__t", list(range(0, a.ho, s)), rep=1 if s > 1 or not n else 2 ** n)]
    if s > 1 and n: q.append(crop(q[-1], x.name + "__u", list(range(q[-1].ho)), rep=2 ** n))
    return q + (kgeo.pick(clone(x, name=x.name, o=a.o, geo=None), q[-1], n, clone, False) if n else [])
def strides(x, clone, crop, legal):
    """conv with different strides for rows and columns: stride 1 and then only the wanted pixels"""
    n = x.sw.bit_length() - 1; P, d = x.geo; E = (d[0] * (x.k - 1), d[1] * (x.kw - 1))
    if x.sw != 1 << n or -(-x.h // x.s) != x.ho or -(-x.w // x.sw) != x.wo or P[0] > E[0] or P[2] > E[1]: raise legal.LY.Unsupported(f"layer {x.name}: stride {x.s}x{x.sw}")
    y = clone(x, name=x.name + "__y", s=1, sw=1, ho=x.h, wo=x.w, geo=((P[0], E[0] - P[0], P[2], E[1] - P[2]), d)); y.geo = y.geo if (x.k, x.kw) != (1, 1) else None; q = thin(y, x.s, n, x, clone, crop); return [y] + q[:-1] + [clone(q[-1], name=x.name, full=x.full, orig=x.orig, out=x.out)]
def chan(x): return x.o if se.ln(x) == 8 else up(x.o, 4) * 4   # channels written: a row is not longer than that (layers.stride)
def crop_(x):
    """row lists as stock files write them: the rows of the first group start with 0xa0, all others without"""
    n = up(x.wo, se.ln(x)) * chan(x); body = (Z, r(s=2), Z, Z, *lp(n - 1, r(0x8040, 0x90000800, 0x8832)), r(0x8240, 0x90800800, 0x8c32), r(0x200, 0x800000, 0x420)); a, b = r(0, 0, 0xa0, 4), r(s=4)
    if x.rep > 1: return (*HEAD, *lp(x.h, *lp(x.rep, a, *body, Z, *J8, Z), Z, END), Z)
    u = set(x.rows); G = []
    for i in range(x.h):
        if G and G[-1][0] == (i in u): G[-1][1] += 1
        else: G.append([i in u, 1])
    row = lambda f, h: (h, *body, END, Z, *J8, Z) if f else (h, Z, Z, END)
    if len(G) > 6 and x.rows[0] == 0:   # every n-th row
        d = x.rows[1]
        if x.rows != list(range(0, x.h, d)): raise KeyError("rows without a regular step")
        f, m = divmod(x.h, d); t = [row(True, a), row(False, a)]; g = lambda k: (*t[0], *(lp(k - 1, *t[1]) if k > 1 else ())); return (*HEAD, *lp(f, *g(d)), *(g(m) if m else ()), Z)
    if len(G) > 6: raise KeyError("rows with a step that do not start at the first one")
    return (*HEAD, *(z for i, (f, k) in enumerate(G) for z in lp(k, *row(f, a if i == 0 else b))), Z)
def rowsum(x):
    """every row for itself: the sum over all columns of a channel, results with 16 bit (stock form of a mean / sum over the width); 8 or 4 channels one after the other, their sums leave one per word"""
    q = 4 if x.bits[:3] == "a16" else 8; W, m, G = up(x.w, q), x.w - q * (up(x.w, q) - 1), up(x.o, q); A, A0, B = r(0x8000, 0x90000800, 0x880a), r(0x8000, 0x90000800, 0x881a), r(0, 0x90000020 + 2 * (q == 4), 0x800a)
    if x.o % q: raise KeyError("sum of a row: channels in whole groups only")
    strip = lambda a, n: (B,) if n == 1 else (*lp(n - 1, a), B)
    if W == 1 and m == 1: raise KeyError("sum of one pixel")
    row = strip(A0, m) if W == 1 else (*lp(q - 1, A0), *lp(W - 2, B, *lp(q - 1, A)), B, *strip(A, m)); C = r(0, 0, 0x800000); H = r(0x200, 0x10800000, 0x421); g = r(0, 0x10000000, 1)
    t = lp(G, *lp(4, C, *row), *lp(3, g), H) + (H,) if q == 4 else lp(G, *lp(8, C, *row), *lp(7, g, H), r(0x200, 0x10000000, 0x400), H) + (r(0x200, 0x10000000),)
    return (Z, *lp(x.h, *lp(16, Z), Z, r(0, 0, 0xa0, 4), Z, r(s=2), Z, Z, *t, Z, C, r(0, 0, 0x80000), Z, *lp(8, r(0x1000, 0, 0x40000)), Z, Z), Z)
def rowtab(x, I, O):
    q = 4 if x.bits[:3] == "a16" else 8; K = 0x1010001; H = [0] * 50; H[0] = H[1] = H[5] = 1; H[9:17] = H[29:37] = [K] * 8; H[37] = 2; T = [0] * 65; T[3], T[59], T[62] = 2, 3871, 0xff800; t = lambda n, k: [k.get(i, 0) for i in range(n)]; W = up(x.w, q); b, d = I[0], O[0]; e = 60 if q == 4 else 28
    return {0: H, 0xcc: [0] * 20, 0x120: T, 0x8000: t(44, {1: 4095, 2: W - 1, 3: W * (x.o - 1), 4: b["S"] * (b["n"] - 1), 15: 2, 16: 2, 26: 1, 27: W, 28: b["S"]}), 0xb000: t(44, {1: 4095}), 0xd000: t(39, {1: 4095}), 0xe000: t(42, {1: 4095, 2: e, 3: e, 26: 4, 27: 4, 39: 4094, 40: 4093, 41: 1}),
            0xa000: t(44, {1: 4095, 2: x.o - 1, 9: d["S"] * (d["n"] - 1), 26: 1, 33: d["S"]} if q == 4 else {1: 4095, 2: 1, 3: x.o - 1, 9: d["S"] * (d["n"] - 1), 15: 2, 26: 1, 27: 1, 33: d["S"]})}
def tables(x, I, O):
    if x.op == "rowsum": return rowtab(x, I, O)
    if x.op != "crop": return _tab(x, I, O)
    from layers import B; import copy; e = se.ln(x); y = copy.copy(x); y.op = "copy"; y.w = x.wo; y.o = x.o; o = _tab(y, I, O); W, V, C = up(x.w, e), up(x.wo, e), chan(x); t = o[0x8000]; o[0xa000][2] = V * C - 1
    t[0] = x.ch0 * W + x.w0; t[2] = V - 1; t[3] = W * (C - 1); t[15] = t[16] = 2; t[26] = 1; t[27] = W; return o
def units(x):
    if x.op == "rowsum":
        import num; P = x.P; k = np.unique(np.asarray(P["kernel"])); w = x.bits[:3] == "a16"; sh = int(np.asarray(P["output_stage/mult_shift"]).reshape(-1)[0])
        if len(k) != 1 or np.any(np.asarray(P.get("bias", 0))) or w and k[0] < 0: raise KeyError("sum of a row with a zero point or different factors")
        return dict(IA=[[4 * w, 0, 0, 0, 0, 0]], APU=[num.lane(P, 10, True) if w else num.lane(P, 8)], SC=[[0x2b001 if w else 0x2f000 | (sh - 1) << 2, int(k[0]) & 0xffff, 0, 0, 0, 0, 0]], WT=[None])
    if x.op != "crop": return _uni(x)
    import copy; y = copy.copy(x); y.op = "copy"; return _uni(y)
_tab, _uni = se.tables, se.units; se.OPS += ("crop", "rowsum"); se.TREE.update(crop=crop_, rowsum=rowsum); se.tables = tables; se.units = units
