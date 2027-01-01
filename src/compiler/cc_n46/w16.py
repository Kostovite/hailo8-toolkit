"""w16.py: conv / depthwise conv of any kernel size, dilation 1 or 2, stride 1 or 2 with 16-bit data = two movers + a 1x1 conv.
wpix: rows of x (channel-major words of 4 pixels) -> rows with zero padding on all sides, pixel-major words of 4 channels.   word(pixel, ch) = pixel * C / 4 + ch / 4
wwin: rows of that -> for every output pixel the kh x kw x c values under the kernel as channels ch * kh * kw + row * kw + column, normal layout.
Both change the order inside blocks of 4 x 4 values (4 pixels, 4 channels). A layer may take only some channels of its input (ch0)."""
import collections, numpy as np
from front import Unsupported
r = lambda h, *w: ("r", h, w); DOT = r(0, 0, 0, 0); lpn = lambda n, x: () if n == 0 else x if n == 1 else (("l", n, x),)
TOP = 16383   # a loop turns at most 2^14 - 1 times (stock splits above; the encoder would write a wrong number without a word)
def words(n, d, e):
    """n times the word d; above TOP as stock: m equal blocks (m = smallest divisor of n), every block ends with the last-word form e; n prime: the blocks of n - 1 and one more e"""
    if n <= TOP: return lpn(n, (d,))
    m = next((m for m in range(2, int(n ** .5) + 1) if n % m == 0), 0)
    while m and (n // m > TOP or n % m): m += 1
    return lpn(m, lpn(n // m - 1, (d,)) + (e,)) if m else words(n - 1, d, e) + (e,)
START = (DOT, ("l", 16, (DOT,))); ROW = r(4, 0, 0, 0); NEW = r(2, 0, 0, 0); IN = r(0, 0x108000, 0x80000800, 0x8810); OUT = r(0, 0x108000, 0x80000800, 0x8800); WAIT = lpn(8, (r(0, 0x1000, 0, 0x40000),))
up = lambda a, b: -(-a // b)
SKIP = r(0, 0x200, 0x10800000, 0x421)
def cells(W, q, w):
    """pixels of one row: W * q blocks of 4 pixels x 4 channels. Missing columns (width w not a multiple of 4): the counters step without a write (SKIP); pixels are written in the order 0 2 1 3. As stock, widths 1 .. 5 and 13 .. 16 (RULES 102)"""
    T = r(0, 0, 0, 0x200000); full = (T,) + lpn(3, (IN,)) + lpn(4, (OUT,)); n = w % 4
    if not n: return lpn(W * q, full) + (SKIP, T)
    last = (SKIP if W > 1 else T,) + lpn(3, (IN,)) + {3: lpn(3, (OUT,)) + (SKIP,), 2: lpn(2, (OUT, SKIP)), 1: (OUT,) + lpn(3, (SKIP,))}[n]; a = (W - 1) * q
    if q == 1: return lpn(a, full) + last + (r(0, 0x200, 0, 1), T)   # one group of 4 channels: the last strip is no loop, so nothing special in front of it
    return (lpn(a - 1, full) + (SKIP,) + full[1:] if a else ()) + lpn(q, last) + (r(0, 0x200, 0, 1), T)
def tree1(h, w, c, pt, pb, pl):
    W = up(w, 4)
    Z = r(0, 0, 0x80000a00, 0x8012); side = lpn(pl * c // 4, (Z,)) + (r(0, 0x1200, 0x800000, 0x408),) if pl else (); wr = (w + 2 * pl) * c // 4
    pad = (NEW, DOT, DOT) + lpn(wr, (Z,)) + (r(0, 0xe00, 0x800000, 0x408),) + WAIT + (DOT,)
    row = (ROW, DOT, NEW, DOT, DOT) + side * 2 + cells(W, c // 4, w) + (r(0, 0x40000, 0, 0x80000), DOT) + WAIT + (DOT,)
    return START + (r(0, 0, 0, 0xa0), r(4, 0xc00, 0, 0), DOT) + lpn(pt, pad) + lpn(h, row) + lpn(pb, pad) + (DOT, r(0, 0xc00, 0, 0))
def ring(b): return {9: (b["n"] - 1) * b["S"], 33: b["S"]}
COM = lambda O, a, b: {0: {0: 1, 1: 1, 2: 4, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xde811}, 0xd000: {1: 0xfff, 2: 3, 26: 1}, 0xe000: {1: 0xfff}, 0x8000: a, 0xa000: b}
def tables1(w, c, pl, I, O):
    W = up(w, 4); p = pl * c // 4; J = p + w * c // 4; wr = (w + 2 * pl) * c // 4
    return COM(O, {1: 0xfff, 2: W * (c - 1), 3: W - 1, 15: 2, 16: 2, 26: W, 27: 1, 28: W * c, **ring(I[0])},
               {1: 0xfff, 2: c // 2, 3: c // 4, 4: c // 4 - 1, 5: (W - 1) * c, 7: p, 8: wr - 1, 10: max(p - 1, 0), 11: J, 15: 2, 16: 2, 17: 2, 18: 2, 23: 2, 26: c // 2, 27: c // 4, 28: 1, 29: c, 30: wr, 31: p, 32: 1, 34: 1, 35: J, 39: 0xc3f, 40: 0xf40, 43: 1, **ring(O[0])})
def tree2(ho, V, kh, kw, dh, c, s, wo=0, rest=0):
    G = r(0, 0x40000, 0, 0); F = r(0, 0x200, 0x10800000, 0x421); E = (kh - 1) * dh + 1
    n = wo % 4; ALL = lpn(3, (IN,)) + lpn(4, (OUT,)); PART = {1: lpn(3, (IN,)), 2: (IN,) + lpn(2, (OUT,)), 3: lpn(2, (IN,)) + (OUT,)}.get(n, ()) + lpn(4, (r(0, 0x108000, 0, 0),))   # last strip with n columns: no reads behind the end of the row (it is being written then: a race, RULES 102)
    strip = lambda f, last=False: lpn(kh, lpn(kw * c // 4, (f,) + (PART if n and last else ALL)) + (F,) * max(dh - 1, 1) + ((G,) if dh > 1 else ())) + lpn(kh * dh, (G,)) + (r(0, 0x44000, 0, 0),); N = r(0, 0x20000, 0, 0)
    row = (NEW, DOT) + strip(DOT, V == 1) + (lpn(V - 1, strip(N)) if not n else (lpn(V - 2, strip(N)) + strip(N, True) if V > 1 else ())) + (N,) + WAIT + (DOT,)
    return START + lpn(E, (r(4, 0, 0, 0xa0), DOT, DOT, r(0, 0, 0, 0x80000))) + row + lpn(ho - 1, lpn(s, (ROW, DOT, DOT, r(0, 0x40000, 0, 0x80000))) + row) + lpn(E, (DOT,)) + (G,) + ((DOT, ROW, DOT, DOT, r(0, 0x40000, 0, 0x80000)) * rest + (DOT,) if rest else ())   # rest = rows below the last window: taken and given back unread
def tables2(V, kh, kw, dw, C, c, s, I, O):
    q = C // 4; U = kh * kw * V
    return COM(O, {1: 0xfff, 2: 3 * q * s, 3: (kw - 1) * q * dw, 4: c // 4 - 1, 5: (V - 1) * 4 * q * s, 15: 2, 16: 2, 26: q * s, 27: q * dw, 28: 1, 29: 4 * q * s, **ring(I[0])},
               {1: 0xfff, 2: 2 * U, 3: U, 4: (kw - 1) * V, 5: 4 * U * (c // 4 - 1), 6: (kh - 1) * kw * V, 7: V - 1, 15: 2, 16: 2, 17: 2, 18: 2, 19: 2, 26: 2 * U, 27: U, 28: V, 29: 4 * U, 30: kw * V, 31: 1, **ring(O[0])})
def ready(x, I, O):
    import kcol
    if any(b["p"] for b in I + O): raise KeyError("16-bit window movers: full rows")
    if x.op == "wpix": m = x.m; t = tree1(x.h, x.w, m["c"], m["pt"], m["pb"], m["pl"]); T = tables1(x.w, m["c"], m["pl"], I, O)
    else: m = x.m; V = up(x.wo, 4); t = tree2(x.ho, V, m["kh"], m["kw"], m["dh"], m["c"], m["s"], m.get("wo", 0), m.get("rest", 0)); T = tables2(V, m["kh"], m["kw"], m["dw"], m["C"], m["c"], m.get("sw", m["s"]), I, O)
    if any(v > 0x1ffff or v < 0 for q in T.values() for v in q.values() if v != 0xff800 and v != 0xde811): raise KeyError("16-bit window movers: table range")
    L = kcol.lists(T); del L[0xb000]; return t, L
def fields(x):
    """aligner, scaling and constants of a mover"""
    import num
    return dict(IA=[[4, 0, x.m.get("zp", 0), 0, 0, 0]], APU=[[10] + num.IDENT[1:]], SC=[[0x3b005, 0x20 if x.op == "wpix" else 0] + [0] * 5], WT=[b"".join(bytes(2 * (3 - i)) + b"\x20\0" + bytes(2 * i) for i in range(4))])
def native(x):
    """7x7 stride 2: one layer (c72.py), as stock; the movers stay for other padding"""
    import num
    return x.op == "conv" and (x.k, x.kw, x.s, x.sw) == (7, 7, 2, 2) and x.groups == 1 and len(x.inp) == 1 and (x.ho, x.wo) == (up(x.h, 2), up(x.w, 2)) and __import__("os").environ.get("OWN_C72", "1") == "1"
def wide(x): return x.op in ("conv", "dw") and not (getattr(x, "g", None) or {}).get("re") and x.k > 3 and x.bits == "a16_w16_a16" and not native(x)
def odd(x): return x.op in ("conv", "dw") and x.bits == "a16_w16_a16" and len(x.inp) == 1 and bool(getattr(x, "geo", None)) and (max(x.s, x.sw) > 1 and (x.s != x.sw or x.s not in (1, 2, 4, 8) or x.k == x.kw == x.s and not any(x.geo[0])) or x.s == x.sw == 1 and max(x.geo[0]) > 3 and x.k > 1 and x.geo[1][0] == x.geo[1][1] <= 2)   # the window mover reads single pixels at any address: every stride (RULES 103.174)
FORMS = [(16, 16), (16, 32), (32, 32), (32, 64), (64, 64)]   # channels per 1x1 conv, per window mover: slower and slower, fewer and fewer layers
def groups(L, cap=int(__import__("os").environ.get("W16_CAP", 104))):
    """form of every wide depthwise layer: the first is fastest; a cluster runs at most 16 layers, so with many of them the cheapest ones take a later form"""
    D = {k: x for k, x in L.items() if wide(x) and (x.op == "dw" or x.groups == x.c)}; g = {k: int(__import__("os").environ.get("W16_FORM", 0)) for k in D}; rest = sum(x.op not in ("input_layer", "output_layer") for k, x in L.items() if k not in D)
    n = lambda k, i: up(D[k].c, 4 * FORMS[i][1]) + up(D[k].c, FORMS[i][1]) + 2 * up(D[k].c, FORMS[i][0]) - 1
    cost = lambda k, i: D[k].ho * up(D[k].wo, 4) * D[k].k * D[k].kw * max(FORMS[i][0] * (FORMS[i][0] // 16 + 1), 2 * FORMS[i][1])
    while rest + sum(n(k, g[k]) for k in D) > cap:
        q = [(cost(k, i), k, i) for k in D for i in range(g[k] + 1, len(FORMS)) if n(k, i) < n(k, g[k])]
        if not q: break
        _, k, i = min(q); g[k] = i
    return {k: FORMS[i] for k, i in g.items()}
def rewrite(x, clone, CW=16, MW=16, pads=None, d=(1, 1), pw=0, readers=1):
    """conv / dw with 16-bit data and any kernel -> movers and 1x1 convs"""
    P = x.P; z = lambda k: int(np.asarray(P.get(k, 0)).reshape(-1)[0]); s = x.s; bad = lambda m: Unsupported(f"layer {x.name}: {x.op} {x.k}x{x.kw} stride {s} with 16-bit data: {m}")
    if x.bits != "a16_w16_a16" or len(x.inp) > 1: raise bad(f"precision {x.bits}, {len(x.inp)} inputs")
    c8 = getattr(x, "c8", None)
    if c8 and x.op == "conv" and x.groups == 1:   # input padded with factor 0 up to 8 channels (onnxop.py): a 16-bit row holds multiples of 4, the first mover reads the true channels
        P = dict(P, kernel=np.asarray(P["kernel"])[:, :, :up(c8, 4) * 4]); x = clone(x, c=up(c8, 4) * 4, cs=[up(c8, 4) * 4], P=P); del x.c8
    c0 = x.c
    if x.c % 4 and (x.groups if x.op == "conv" else x.c) in (1, x.c):   # whole groups of 4: the layer in front writes them, the extra channels get factor 0
        K = np.asarray(P["kernel"]); C4 = up(x.c, 4) * 4; dw = x.op == "dw" or x.groups > 1; K = K.reshape(x.k, x.kw, x.c, -1); k2 = np.full((x.k, x.kw, C4, K.shape[3]), z("zp_kernel"), K.dtype); k2[:, :, :x.c] = K
        P = dict(P, kernel=k2); x = clone(x, c=C4, cs=[C4], P=P, **(dict(groups=C4) if dw and x.op == "conv" else {})); c8 = c8 or c0
    sw = x.sw
    if x.op == "conv" and x.groups not in (1, x.c) and x.c % x.groups == x.o % x.groups == 0:   # groups: a full kernel, the other groups with factor 0
        G_, K_ = x.groups, np.asarray(P["kernel"]); K_ = K_.reshape(x.k, x.kw, x.c // x.groups, x.o); k2 = np.full((x.k, x.kw, x.c, x.o), z("zp_kernel"), K_.dtype); a_, b_ = x.c // G_, x.o // G_
        for t in range(G_): k2[:, :, t * a_:t * a_ + a_, t * b_:t * b_ + b_] = K_[:, :, :, t * b_:t * b_ + b_]
        P = dict(P, kernel=k2); x = clone(x, groups=1, P=P)
    if d[0] != d[1] or d[0] > 2: raise bad(f"stride {s}x{sw}, dilation {d}")
    E = [(x.k - 1) * d[0] + 1, (x.kw - 1) * d[1] + 1]; K = np.asarray(P["kernel"]); g = x.groups if x.op == "conv" else x.c
    pads = pads or (x.k // 2, x.k // 2, x.kw // 2, x.kw // 2); pt, _, pl, _ = pads; pb = (x.ho - 1) * s + E[0] - x.h - pt; pr = (x.wo - 1) * sw + E[1] - x.w - pl
    if pb < 0 and s in (1, 2) and s == sw: raise bad("rows that no output reads")
    rest = max(-pb, 0); pb = max(pb, 0); xl = max(pr, 0) - pl; xl = max(xl, 0); pl += xl   # the first mover puts the same number of columns on both sides: windows then start xl pixels later
    zp = z("zero_point_in")   # value of a missing pixel (stock: third word of the aligner of both movers, same programs)
    if "padding_const_value" in P and z("padding_const_value") != zp and max(pt, pb, pl): raise bad("padding with another value than the zero point")
    if x.k < 2 and max(s, sw) < 3 and s == sw: raise bad("one kernel row")
    if x.c % 4 or g not in (1, x.c): raise bad(f"{x.c} channels, {g} groups")
    out = []; lv = []; V = up(x.w, 4); base = dict(P={}, prm={}, qp={}, groups=1, geo=None, g=None, sd=None, m=None, bits="a16_w16_a16", k=1, kw=1, s=1, sw=1)
    while g != 1 and MW > 4 and up(2 * V * x.k * x.kw * MW, 4096) > 22: MW //= 2   # depthwise on very wide maps: two rows of windows of 16 channels pass the reach of the output unit (7x7 from 255, 5x5 from 512 columns): bundles of 8 or 4 (RULES 102)
    CW = min(CW, MW)
    CP = 4 * MW   # at most 4 readers of one mover
    if g == 1:
        CP = CW = MW = x.c; W4 = up(x.wo, 4); KK = x.k * x.kw * x.c
        fit = lambda v: up(2 * v * KK, 4096) <= 22   # two rows of windows behind one output unit
        p = next((p for p in range(max(pw, int(__import__("os").environ.get("W16_P", 1))), 17) if fit(up(W4, p))), 0)   # pieces along the width (stock cuts too: RULES 100); four readers of one mover
        if not p: raise bad("a row of windows needs more than 16 pieces")
        if 1 < p < 5: p = next((q for q in range(p, 5) if up(2 * up(W4, q) * KK, 4096) <= 10), 4)   # short buffers: two of 13 blocks plus the weights of their readers had no legal placement
        if p > 1:
            import legal
            wr = (x.w + 2 * pl) * x.c // 4; A = clone(x, name=f"{x.name}__p0", op="wpix", ho=x.h + pt + pb, wo=4, o=wr, **{**base, "m": dict(zp=zp, c=x.c, pt=pt, pb=pb, pl=pl, x0=0, need=c8 or x.c)}); out = [A]; q = []
            n = KK; k = K.reshape(x.k, x.kw, x.c, x.o).transpose(2, 0, 1, 3).reshape(1, 1, n, x.o); a = up(W4, p)
            if p > 1:   # the pieces are glued: every one starts on a block border, so the width of a piece decides the size of the whole (32 columns of strips: pieces of 11 = 32 blocks, pieces of 8 = 8)
                import glue
                def size(v):
                    n_ = up(W4, v); lay = lambda V_, d_, m_: V_ * glue.layout("w", list(range(d_, V_, d_)), up(x.o, 4) * 4, 6, 0, 0, glue.space(m_, 4) or glue.space(m_, 1) or 99)["s"] / 4096
                    if n_ > 16: return 99
                    try: return lay(W4, v, n_) if n_ < 7 else max(lay(4 * v, v, 4), lay(W4, 4 * v, up(n_, 4)))   # more than 6 pieces: groups of 4 (legal.groups)
                    except glue.No: return 99
                if size(a) > 10: a = min(range(a, 0, -1), key=size)   # the widest of the smallest
            for i, v0 in enumerate(range(0, W4, a)):
                if i and i % 4 == 0: A = clone(A, name=f"{x.name}__p{i // 4}"); out.append(A)   # four readers of one mover: the next pieces read a copy of it (made from the same source)
                v = min(a, W4 - v0); B = clone(x, name=f"{x.name}__p0w{i}", op="wwin", inp=[A.name], cs=[wr], h=A.ho, w=4, c=wr, o=n, **{**base, "m": dict(zp=zp, kh=x.k, kw=x.kw, dh=d[0], dw=d[1], C=x.c, c=x.c, s=s, sw=sw, rest=rest, x0=v0 * x.c * sw + xl * x.c // 4, wo=x.wo if v0 + v == W4 else 0)}); B.wo = 4 * v
                y = clone(x, name=f"{x.name}__p0o{i}", inp=[B.name], cs=[n], c=n, o=x.o, h=x.ho, w=4 * v, wo=4 * v, **{**base, "op": "conv", "P": dict(P, kernel=k)}); out += [B, y]; q.append(y)
            for y in out:
                if y.op != "wpix": y.__dict__.pop("c0", None)
            for y in q: y.__dict__.pop("c0", None)
            return out + (legal.groups(x, q, readers > 4) if len(q) > 6 or readers > 4 else [legal.glued(x, q, "w")])   # a shared buffer has at most 6 pieces and 4 readers; behind the copy of groups() is a normal one
    for i, a in enumerate(range(0, x.c, CP)):
        C = min(CP, x.c - a); wr = (x.w + 2 * pl) * C // 4; A = clone(x, name=f"{x.name}__p{i}", op="wpix", ho=x.h + pt + pb, wo=4, o=wr, **{**base, "m": dict(zp=zp, c=C, pt=pt, pb=pb, pl=pl, x0=a * V, need=c8 or x.c)}); out.append(A)
        for j, b in enumerate(range(0, C, MW)):
            c = min(MW, C - b); kk = x.k * x.kw; B = clone(x, name=f"{x.name}__p{i}w{j}", op="wwin", inp=[A.name], cs=[wr], h=A.ho, w=4, c=wr, o=kk * c, **{**base, "m": dict(zp=zp, kh=x.k, kw=x.kw, dh=d[0], dw=d[1], C=C, c=c, s=s, sw=sw, rest=rest, x0=b // 4 + xl * C // 4, wo=x.wo)}); out.append(B)
            for e, f in enumerate(range(0, c, CW)):   # every 1x1 conv reads only its channels of the window
                cc = min(CW, c - f); n = kk * cc; lo = a + b + f
                if g == 1: k = K.reshape(x.k, x.kw, x.c, x.o).transpose(2, 0, 1, 3).reshape(1, 1, n, x.o); bz = P["bias"]; o = x.o
                else:
                    o = min(cc, c0 - lo); k = np.full((n, cc), z("zp_kernel"), K.dtype); q = K.reshape(kk, x.c); i_ = np.arange(kk)
                    for t in range(cc): k[t * kk + i_, t] = q[:, lo + t]
                    k = k[:, :o].reshape(1, 1, n, o); bz = np.asarray(P["bias"]).reshape(-1); bz = bz[lo:lo + o] if bz.size > 1 else bz
                y = clone(x, name=f"{x.name}__p{i}o{j}{'abcd'[e]}", inp=[B.name], cs=[B.o], c=n, o=o, h=x.ho, w=x.wo, **{**base, "op": "conv", "P": dict(P, kernel=k, bias=bz), "m": dict(x0=f * kk * up(x.wo, 4), need=B.o)}); y.prm = x.prm; y.qp = x.qp; out.append(y); lv.append(y)
    for y in out:   # only the first mover reads the tensor in front, so only it starts at the piece's first channel; the copies behind it read their own buffers (256 channels, dilation 2 / 3, RULES 102)
        if y.op != "wpix": y.__dict__.pop("c0", None)
    if len(lv) == 1: lv[0].name = x.name; return out
    Q = []; c = lv[0].o; prev = lv[0]; at = {y.name: j for j, y in enumerate(lv)}   # every join right behind the piece it adds: few wires between clusters
    for y in out:
        Q.append(y)
        if at.get(y.name, 0) > 0: j = at[y.name]; prev = clone(x, name=x.name if j == len(lv) - 1 else f"{x.name}__c{j}", op="concat", inp=[prev.name, y.name], cs=[c, y.o], c=c, o=c + y.o, h=x.ho, w=x.wo, **base); c += y.o; Q.append(prev)
    return Q
