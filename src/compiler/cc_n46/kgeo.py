"""kgeo.py: exact rewrites of convs with any kernel size, padding, dilation and stride 1, 2, 4, 8 into layers the writers know.
An output pixel i reads the taps i * s - top + d * j. The same sums come from a kernel with an odd size and the same padding on all sides (missing taps are zero weights) at stride 1; a depthwise 3x3 layer of stride 2 that copies its
centre keeps the pixels 0, 2, 4 .., so stride 2^n = stride 1 + n of these. Kernels the generator (kcol.py) has programs for keep their size and dilation."""
import os; LW = int(os.environ.get('OWN_LW', 5))   # 32 KB blocks of row-lane weights
import os, numpy as np, kcol
from front import Unsupported
def fill(K, nh, nw, at, d, z):
    """kernel K (rows, columns, ..) with its taps at (at + d * j) in a kernel of nh x nw"""
    o = np.full((nh, nw, *K.shape[2:]), z, K.dtype); o[at[0]:at[0] + d[0] * (K.shape[0] - 1) + 1:d[0], at[1]:at[1] + d[1] * (K.shape[1] - 1) + 1:d[1]] = K; return o
def pick(x, a, n, clone, last):
    """n depthwise layers that keep every second pixel of layer a; the last one has the name of x"""
    pw = "output_stage/piecewise/"; one = lambda v: np.array([v]); wide = x.bits.endswith("a16"); out = []
    K = np.zeros((3, 3, x.o, 1), np.int8); K[1, 1] = 64
    P = {"kernel": K, "bias": np.zeros(x.o, int), "output_stage/mult_shift": one(1), "zero_point_in": one(0), "padding_const_value": one(0), "bias_feed_repeat": one(1), pw + "x_points": np.array([-32767, 32767]), pw + "slopes_m": np.array([512] * 3), pw + "slopes_e": np.array([4] * 3), pw + "offsets": np.zeros(3, int)}
    if wide: from legal import SEL16 as S; P.update({"kernel": K.astype(int) // 64 * S[0], "zp_kernel": one(0), "bias_factor": one(1), "output_stage/mult_shift": one(0), pw + "x_points": np.array([-2147483647, 0, 2147483647]), pw + "slopes_m": np.array([S[1]] * 4), pw + "slopes_e": np.array([S[2]] * 4), pw + "offsets": np.zeros(4, int)})
    for i in range(n):
        h, w = -(-a.ho // 2), -(-a.wo // 2); b = clone(x, name=x.name if last and i == n - 1 else f"{x.name}__v{i}", op="dw", k=3, kw=3, s=2, sw=2, pad="SAME", c=x.o, cs=[x.o], h=a.ho, w=a.wo, ho=h, wo=w, inp=[a.name], P=P, groups=x.o, geo=None, g=None, m=None, bits="a16_w16_a16" if wide else "a8_w8_a8", keep=True, **({} if wide else dict(geo0=((1, 2 * (h - 1) + 2 - a.ho, 1, 2 * (w - 1) + 2 - a.wo), (1, 1))))); out.append(b); a = b
    return out
def native(x, pads, d):
    """geometry when the generator has a program for it at stride 1"""
    g = kcol.geom(x.k, x.kw, *d, *pads)
    every = os.environ.get("OWN_WCOL") == "all" or getattr(x, "calc", 0); q = None if every else native_(x, g, d); big = max(max(pads), g["dh"] * (x.k - 1) + 1 >> 1, g["dw"] * (x.kw - 1) + 1 >> 1) > 3
    if q is None and x.op == "conv" and x.bits in ("a8_w8_a8", "a16_w16_a16") and int(getattr(x, "groups", 1) or 1) == 1 and len(x.inp) == 1 and (big or every): return dict(g, re=1)   # no learned program: calculated (wcol.py)
    return q
def native_(x, g, d):
    if x.op != "conv" or kcol.conf(g) not in kcol.books() or x.bits not in ("a8_w8_a8", "a8_w8_a16") or len(x.inp) > 1: return None
    if d[1] > 1 and x.w > 8 and 0 < x.w % 8 < d[1]: return None   # no right stock program to learn from at these widths
    return g
def folded(x, clone):
    """conv with stride 4 or 8 -> 2 x 2 pixels folded into channels (s2d, exact, channel 4 c + 2 dy + dx) + the same conv with half the stride. A tap at distance o from the output pixel is channel o mod 2 of the
    folded pixel floor(o / 2). As many products as before; the stride-2 picture that was calculated and thrown away (4 x the pixels, bursts of 16 rows, a port) is gone (RULES 252). None = keep the old way"""
    if x.op != "conv" or x.bits != "a8_w8_a8" or len(x.inp) > 1 or int(getattr(x, "groups", 1) or 1) != 1 or x.h % 2 or x.w % 2 or x.s != x.sw or getattr(x, "sd", None): return None
    p, d = x.geo; K = np.asarray(x.P["kernel"]).reshape(x.k, x.kw, -1, x.o); c = K.shape[2]; z = int(np.asarray(x.P.get("zp_kernel", 0)).reshape(-1)[0]); r = [i * d[0] - p[0] for i in range(x.k)]; t = [i * d[1] - p[2] for i in range(x.kw)]
    m = max(abs(v // 2) for v in (*r, *t)); s = x.s // 2; H, V = x.h // 2, x.w // 2
    if m > 3 or c != x.c or ((H - 1) // s + 1, (V - 1) // s + 1) != (x.ho, x.wo): return None
    k = 2 * m + 1; Q = np.full((k, k, 4 * c, x.o), z, K.dtype)
    for i, a in enumerate(r):
        for j, b in enumerate(t): Q[a // 2 + m, b // 2 + m, 2 * (a % 2) + b % 2::4] = K[i, j]
    y = clone(x, name=x.name + "__q", op="s2d", k=1, kw=1, s=1, sw=1, ho=H, wo=V, o=4 * c, P={}, prm={}, qp={}, geo=None, geo0=None, g=None, act=None)
    return [y, clone(x, k=k, kw=k, s=s, sw=s, h=H, w=V, c=4 * c, cs=[4 * c], inp=[y.name], P=dict(x.P, kernel=Q), geo=((m,) * 4, (1, 1)), geo0=None, g=None)]
def rewrite(x, clone):
    """conv / dw with x.geo = (pads (top, bottom, left, right), dilation) -> layers without it"""
    far = max(max(x.geo[0][2 * i], x.geo[1][i] * (k - 1) - x.geo[0][2 * i]) for i, k in ((0, x.k), (1, x.kw)))   # half size of the kernel with equal padding
    odd = ((-(-x.h // x.s), -(-x.w // x.s)) != (x.ho, x.wo) or far > 3) and native(x, *x.geo) is None   # output size not input / stride, or padding that would widen the kernel above 7: no learned program, calculated
    if (os.environ.get("OWN_WCOL") == "all" or getattr(x, "calc", 0) or odd) and x.s == x.sw in (1, 2) and x.op in ("conv", "dw") and len(x.inp) == 1 and (x.bits == "a8_w8_a8" or x.bits == "a8_w8_a16" or x.bits == "a16_w16_a16" and (x.s == 1 and x.op == "conv" or x.op == "dw" and getattr(x, "lane", 0) and os.environ.get("OWN_LANE16", "1") != "0")) and (x.op == "dw" or int(getattr(x, "groups", 1) or 1) == 1):   # one calculated layer (wcol.py)
        import wcol; g = dict(kcol.geom(x.k, x.kw, *x.geo[1], *x.geo[0]), re=1)
        if (getattr(x, "lane", 0) or os.environ.get("OWN_LANES") == "all") and wcol.canlane(x):   # 8 (4) output rows of one channel at once
            if x.bits == "a16_w16_a16":
                for L in (4, 2):
                    kh = wcol.laneheight(x.k, g["dh"], L, x.s)
                    if x.ho % L == 0 and x.ho >= 2 * L and 2 * 4 * x.c * (kh * x.kw + 2) <= 0x4000 - 64:   # a weight memory filled to the last byte gives wrong values (hard_dw5_16: 64 channels x 256 bytes wrong, 56 exact; RULES 310)
                        return [clone(x, op="conv", gr=4, groups=1, P=wcol.lanekernel(x, g["dh"], 0, L), g=dict(g, kh=kh, dh=1, rl=L, sl=0, zpr=1), geo=None)]
            else:
                for L in (8, 4):   # 8 rows at once if their weights fit into the 16 KB, else 4: twice the steps, but bigger pieces (one reader takes at most 6 pieces)
                    kh = wcol.laneheight(x.k, g["dh"], L, x.s)
                    if x.ho % L == 0 and x.ho >= 2 * L and (x.kw - 1) * g["dw"] < 8 * x.s and (x.c * (kh * x.kw * 8 + 128) <= 0x4000 - 64 or LW and x.c * 128 <= 0x4000 - 128 and x.c * (kh * x.kw * 8 + 128) <= 0x4000 + LW * 0x8000): return [clone(x, op="conv", gr=8, groups=1, P=wcol.lanekernel(x, g["dh"], 1, L), g=dict(g, kh=kh, dh=1, rl=L, sl=1), geo=None)]
        if getattr(x, "glide", 0) and x.op == "conv":
            if (x.kw - 1) * g["dw"] >= 8 * x.s: raise Unsupported(f"layer {x.name}: kernel too wide for the gliding window")
            return [clone(x, P=wcol.glidekernel(x), g=dict(g, sl=1), geo=None)]
        if getattr(x, "lane", 0): raise Unsupported(f"layer {x.name}: no row lanes (height, width of the kernel, or weights beyond 16 KB)")
        return [clone(x, g=g, geo=None) if x.op == "conv" else clone(x, op="conv", gr=8, groups=1, P=dict(x.P, kernel=wcol.diag(x)), g=g, geo=None)]
    pads, d = x.geo; s = x.s; n = {1: 0, 2: 1, 4: 2, 8: 3}.get(s); E = (d[0] * (x.k - 1) + 1, d[1] * (x.kw - 1) + 1)
    if n is None or x.sw != s: raise Unsupported(f"layer {x.name}: stride {s}x{x.sw}")
    if n in (2, 3) and os.environ.get("OWN_FOLD", "1") != "0" and (q_ := folded(x, clone)): return q_
    full = (x.h + pads[0] + pads[1] - E[0] + 1, x.w + pads[2] + pads[3] - E[1] + 1); P = x.P; K = np.asarray(P["kernel"]); K = K.reshape(x.k, x.kw, -1, x.o) if x.op == "conv" else K.reshape(x.k, x.kw, x.c, -1); z = int(np.asarray(P.get("zp_kernel", 0)).reshape(-1)[0])
    q = [max(pads[2 * i], E[i] - 1 - pads[2 * i]) for i in (0, 1)]; same = -(-x.h // s) == x.ho and -(-x.w // s) == x.wo   # half size of the kernel with equal padding
    g = native(x, pads, d)
    if g and q == [1, 1] and d == (1, 1) and same and not g.get("re"): g = None   # 3x3 with one pixel of padding: the plain libraries
    if g and (n == 0 or -(-full[0] // s) == x.ho and -(-full[1] // s) == x.wo):
        a = clone(x, name=x.name if n == 0 else x.name + "__h", s=1, sw=1, ho=full[0], wo=full[1], g=g, geo=None, geo1=x.geo if n == 0 else None)   # geo1: the window as it was, the planner may still choose the gliding form (RULES 251)
        return [a] + (pick(x, a, n, clone, True) if n else [])
    if (not same or max(q) > 3) and x.op == "dw" and x.bits == "a16_w16_a16" and len(x.inp) == 1:   # 16-bit depthwise with another output size or a padding that would widen it above 7: a plain conv with a diagonal kernel (every other weight = the zero point), RULES 135
        D = np.full((x.k, x.kw, x.c, x.o), z, K.dtype); D[:, :, np.arange(x.c), np.arange(x.c)] = K.reshape(x.k, x.kw, x.c)
        return rewrite(clone(x, op="conv", groups=1, calc=1, P=dict(P, kernel=D)), clone)
    if (not same or max(q) > 3) and n and x.op in ("conv", "dw") and (-(-full[0] // s), -(-full[1] // s)) == (x.ho, x.wo) and min(full) > 0:   # other output size, or a kernel beyond 7x7, with a stride the calculated layer has not (4, 8; 16 bit from 2): the whole picture at stride 1, then every second pixel n times.  Pixel (i, j) of the result is pixel (s i, s j) of the stride-1 picture, for every kernel, padding and dilation
        q = rewrite(clone(x, name=x.name + "__h", s=1, sw=1, ho=full[0], wo=full[1]), clone); return q + pick(x, q[-1], n, clone, True)
    if not same: raise Unsupported(f"layer {x.name}: kernel {x.k}x{x.kw}, padding {pads}, dilation {d}, stride {s}: no program")
    m = max(q) if x.op == "dw" or q[0] != q[1] and kcol.conf(kcol.geom(2 * q[0] + 1, 2 * q[1] + 1, 1, 1, q[0], q[0], q[1], q[1])) not in kcol.books() else None; q = [m, m] if m is not None else q
    if max(q) > 3: raise Unsupported(f"layer {x.name}: kernel {x.k}x{x.kw}, padding {pads}, dilation {d}: larger than 7x7")
    nh, nw = 2 * q[0] + 1, 2 * q[1] + 1; K = fill(K, nh, nw, (q[0] - pads[0], q[1] - pads[2]), d, z); P = dict(P, kernel=K); kw = dict(P=P, k=nh, kw=nw, geo=None, pad="SAME")   # the padding is now equal on all sides: with the old word (VALID) cr1.py starts the window one pixel late (RULES 321)
    first = 2 if n and (nh == nw == 3 or x.bits == "a16_w16_a16") else 1; a = clone(x, name=x.name if first == s else x.name + "__h", s=first, sw=first, ho=-(-x.h // first), wo=-(-x.w // first), g=kcol.geom(nh, nw, 1, 1, q[0], q[0], q[1], q[1]) if x.op == "conv" and first == 1 and (nh, nw) not in ((1, 1), (3, 3)) else None, **kw)
    return [a] + (pick(x, a, n - (first == 2), clone, True) if n - (first == 2) else [])
def widths(x, p, clone, select, src):
    """large / dilated conv -> p pieces along the image width: copy of the strips a piece needs (1x1), the conv on it, copy of the strips that are right (1x1), joins of two. For kernels whose partial sums of full rows do not fit, and for speed"""
    from sdrow import strips
    V = -(-x.w // 8); m = -(-max(x.g["pl"], x.g["pr"]) // 8); out = []; lv = []; v0 = n = 0
    if x.w != x.wo or p > V or len(x.inp) > 1: raise Unsupported(f"layer {x.name}: no split along the width")
    def crop(a, name, lo, hi):   # strips lo .. hi - 1 of layer a
        c = select(a, name, range(a.o)); f = -(-a.wo // 8); w = min(hi * 8, a.wo) - lo * 8; c.w = c.wo = w
        if (lo, hi) != (0, f): c.sd = dict(x0=lo, v0=lo, WF=f, sp=0 if lo == 0 else 2 if hi == f else 1)
        return c
    for i, v in enumerate(strips(V, p)):
        lo, hi = max(v0 - m, 0), min(v0 + v + m, V); a = crop(src, f"{x.name}__u{i}", lo, hi); b = clone(x, name=f"{x.name}__y{i}", inp=[a.name], w=a.wo, wo=a.wo, sd=None); c = crop(b, f"{x.name}__z{i}", v0 - lo, v0 - lo + v); out += [a, b, c]; lv.append(c); v0 += v
    while len(lv) > 1:
        nx = []
        for j in range(0, len(lv) - 1, 2):
            a, b = lv[j:j + 2]; y = clone(x, name=x.name if len(lv) == 2 else f"{x.name}__j{n}", op="concatw", k=1, kw=1, s=1, sw=1, inp=[a.name, b.name], cs=[x.o, x.o], c=x.o, h=x.ho, w=a.wo, wo=a.wo + b.wo, sd=dict(Wb=-(-b.wo // 8)), P={}, g=None); n += 1; nx.append(y); out.append(y)
        lv = nx + lv[len(lv) // 2 * 2:]
    return out
def deconv(x, clone):
    """transposed conv of stride 2 -> conv with 4 x o outputs (one per output phase) + depth to space. Output pixel 2 i + a reads kernel row a + p - 2 e of input row i + e, p = (k - 2) / 2"""
    if x.s != 2 or x.sw != 2 or x.k != x.kw or x.k not in (2, 3, 4) or int(getattr(x, "groups", 1) or 1) != 1 or x.bits != "a8_w8_a8" or [x.ho, x.wo] != [2 * x.h, 2 * x.w]: raise Unsupported(f"layer {x.name}: transposed conv {x.k}x{x.kw} stride {x.s}")
    P = x.P; z = lambda k: int(np.asarray(P.get(k, 0)).reshape(-1)[0])
    K = np.asarray(P["kernel"]); n = K.shape[0]   # 3x3 is held as 4x4 with a first row and column of zeros
    if K.shape != (n, n, x.c, x.o) or n not in (2, 4): raise Unsupported(f"layer {x.name}: transposed conv kernel of shape {K.shape}")
    p = (n - 2) // 2; m = n // 2 - 1; o = np.full((2 * m + 1, 2 * m + 1, x.c, x.o, 4), z("zp_kernel"), K.dtype); at = lambda a, e: a + p - 2 * e
    for a in (0, 1):
        for b in (0, 1):
            for i in range(-m, m + 1):
                for j in range(-m, m + 1):
                    if 0 <= at(a, i) < n and 0 <= at(b, j) < n: o[i + m, j + m, :, :, 2 * a + b] = K[at(a, i), at(b, j)]
    B = np.asarray(P["conv_bias"]).reshape(-1); B = np.tile(B, 4 * x.o // B.size).reshape(4, x.o)[::-1 if p % 2 else 1].T.reshape(-1) if B.size != 1 else np.repeat(B, 4 * x.o)   # held per kernel phase (parity of the kernel row, column), wanted per output phase
    c = clone(x, name=x.name + "__d", op="conv", k=2 * m + 1, kw=2 * m + 1, s=1, sw=1, ho=x.h, wo=x.w, o=4 * x.o, P=dict(P, kernel=o.reshape(2 * m + 1, 2 * m + 1, x.c, -1), bias=B), geo=None)
    return [c, clone(x, op="d2s", k=1, kw=1, s=1, sw=1, inp=[c.name], cs=[c.o], c=c.o, P={}, prm={}, geo=None)]
