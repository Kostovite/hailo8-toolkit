"""att.py: own writers for the layers of transformers, 8 bit, full rows. s2d / d2s = space to depth / depth to space with blocks of 2 x 2 (channel order c, dy, dx). Programs and table words are formulas of the shape.
Importing this module adds the layers to the registry of se.py.    python att.py test [REGEX] : programs, words and units of every stock layer against the formulas"""
import numpy as np, se
from se import up, r, lp, Z, HEAD, even
OPS = ("s2d", "d2s"); J8 = lp(8, r(0x1000, 0, 0x40000)); ROW = r(s=4); END = r(0x40000, 0, 0x80000)
def s2d(x):
    """one output row = two input rows, channel after channel; two input strips (8 pixels each) are sorted into even and odd columns = one output strip of two channels"""
    W, V = up(x.w, 8), up(x.wo, 8); C, D, E, F, G = r(0x8000, 0x2000, 0x800), r(0x8000, 0x2026, 0x800), r(0x40000000, 0x80000026, 0x8032), r(0x40000200, 0x90800020, 0x843a), r(0x8200, 0x10802000, 0xc28)
    K = r(0, 0x26); st = (E, F, G, D)
    c = (Z, C, D, *lp(V - 1, *st), E, F) if W % 2 == 0 else (Z, C, K, E, F) if V == 1 else (Z, C, D, *lp(V - 2, *st), E, F, G, K, E, F)   # odd: the last pair has no second strip
    if W % 2 == 0 and V * x.c - 1 < 16384: body = (Z, C, D, *lp(V * x.c - 1, *st), E, F)   # the next channel follows like the next strip: 4 steps per pair of strips without a pause (RULES 307)
    elif W % 2 and x.c > 1: one = (K, E, F) if V == 1 else (D, *lp(V - 2, *st), E, F, G, K, E, F); body = (Z, C, *lp(x.c - 1, *one, G), *one)
    else: body = lp(x.c, *c)
    return (*HEAD, *lp(x.ho, r(0, 0, 0xa0, 2), Z, *lp(2, ROW, Z, *body, r(0x200, 0x10800000, 0x428), END), Z, *J8, Z), Z)
def d2s(x):
    """one input row = two output rows; the strips of two channels are zipped into two output strips"""
    V, Vo = up(x.w, 8), up(x.wo, 8); B, C, D, E, F, G = r(0x8000, 0x2000, 0x800), r(0, 0x2020, 0x800), r(0, 0x20, 0, 2), r(0x8000, 0x80000024, 0x8032), r(0x200, 0x90800026, 0x843a), r(0x8200, 0x10802000, 0xc28)
    c = (Z, B, C, D, *lp(V - 1, E, F, G, C, D), E, *(() if Vo % 2 else (F,))); half = (*lp(x.o, *c), r(0x200, 0x10800000, 0x428), *J8, Z)
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 4), Z, *half, *half, Z, END), Z)
def stride(x): return up(x.wo, 8) * 8 if x.o < 8 else even(up(x.wo, 8) * x.o)   # below 8 channels a reader takes the whole group of 8: with 7 the eighth was the next row while it is written (RULES 102)
def tables(x, I, O):
    K = 0x1010001; o = {0: [0] * 50, 0xcc: [0] * 20, 0x120: [0] * 65, 0x8000: [0] * 44, 0xa000: [0] * 44, 0xd000: [0] * 39, 0xe000: [0] * 42}; H = o[0]; H[0] = H[1] = H[4] = H[5] = 1; H[9:17] = H[29:37] = [K] * 8; H[37] = I[0]["n"]; o[0x120][3] = 2; o[0x120][59] = 3871; o[0x120][62] = 0xff800
    n, S, m, X = I[0]["n"], I[0]["S"], O[0]["n"], O[0]["S"]; A, B, D = o[0x8000], o[0xa000], o[0xd000]; D[1] = o[0xe000][1] = 4095; p = lambda t, k: [t.__setitem__(i, v) for i, v in k.items()]
    zig = lambda V, c, n, S: {1: 4095, 2: V, 3: V - 1, 4: 4 * V * (c - 1), 5: 2 * V, 9: S * (n - 1), 15: 2, 16: 2, 17: 2, 26: V, 27: 1, 28: 4 * V, 29: 2 * V, 33: S}   # the four pixels of a block are channels 4 c + 2 dy + dx: loops dx, strip, c, dy
    if x.op == "s2d": W = up(x.w, 8); o[0xb000] = [0, 4095] + [0] * 42; p(A, {1: 4095, 2: W - 1, 3: W * (x.c - 1), 9: S * (n - 1), 15: 2, 26: 1, 27: W, 33: S}); p(B, zig(up(x.wo, 8), x.c, m, X))
    else: p(A, zig(up(x.w, 8), x.o, n, S)); p(B, {1: 4095, 2: up(x.wo, 8) * x.o - 1, 9: X * (m - 1), 26: 1, 33: X}); D[2] = D[26] = 1
    return o
def units(x):
    import num; return dict(IA=[[int(x.op == "d2s"), 0, 0, 0, 0, 0]], APU=[num.IDENT], SC=[[0x28004, 8, 0, 0, 0, 0, 0]], WT=[None])
_t, _u = se.tables, se.units
if "s2d" not in se.OPS:
    se.OPS += OPS; se.TREE.update(s2d=s2d, d2s=d2s); se.tables = lambda x, I, O: tables(x, I, O) if x.op in OPS else _t(x, I, O); se.units = lambda x: units(x) if x.op in OPS else _u(x)
# ---- exact rewrites
def order(ty, b, c):
    """channel j of the layer = channel order[j] of the chain of 2 x 2 steps. ty = name of the channel order in the HAR"""
    from front import Unsupported
    n = b.bit_length() - 1; bit = lambda dy, dx: sum((2 * (dy >> i & 1) + (dx >> i & 1)) << 2 * (n - 1 - i) for i in range(n))   # first step takes the lowest bit of the position
    if ty in ("classic_crd", "serial", "crd"): return [ch * b * b + bit(dy, dx) for ch in range(c) for dy in range(b) for dx in range(b)]
    if ty in ("classic_dcr", "dcr"): return [ch * b * b + bit(dy, dx) for dy in range(b) for dx in range(b) for ch in range(c)]
    raise Unsupported(f"channel order {ty}")
def steps(x):
    """space to depth with block 2^n -> n steps of 2 x 2 + a copy layer that sorts the channels (folded into the next conv by fold)"""
    import legal as LG; b = x.prm["block_sizes"][0]; q = []; a, h, w, c = x.inp[0], x.h, x.w, x.c; bits = LG.LY.B and "a8_w8_a8"; f = order(x.prm.get("space_to_depth_type"), b, x.c); same = f == list(range(len(f)))
    while b > 1: last = b == 2 and same; y = LG.clone(x, name=x.name if last else f"{x.name}__q{b}", op="s2d", k=1, kw=1, s=1, sw=1, h=h, w=w, c=c, cs=[c], ho=h // 2, wo=w // 2, o=4 * c, inp=[a], bits=bits, P={}, prm={}, qp={}); q.append(y); a, h, w, c, b = y.name, h // 2, w // 2, 4 * c, b // 2
    if not same: q.append(LG.clone(LG.select(q[-1], x.name, f), full=x.full, orig=x.orig, out=x.out, perm=f))
    return q
def unsteps(x, N):
    """depth to space 2 x 2 with any channel order"""
    import legal as LG; f = order(x.prm.get("depth_to_space_type"), 2, x.o); y = LG.clone(x, op="d2s", k=1, kw=1, s=1, sw=1, P={}, prm={}, qp={})
    if f == list(range(x.c)): return [y]
    inv = [0] * x.c
    for j, i in enumerate(f): inv[i] = j
    s_ = LG.select(N[x.inp[0]], x.name + "__i0", inv); y.inp = [s_.name]; return [s_, y]
def fold(N):
    """a copy layer that only sorts channels, read by plain convs only -> the convs take their weights in the other order"""
    for k in list(N):
        x = N[k]; f = getattr(x, "perm", None)
        if not f or x.op != "conv" or x.o != len(f): continue
        use = [y for y in N.values() if k in y.inp]
        if not use or not all(y.op == "conv" and y.groups == 1 and y.inp[0] == k and k not in y.inp[1:] for y in use): continue
        for y in use:
            K = np.asarray(y.P["kernel"]); K = K.reshape(y.k, y.kw, -1, K.shape[-1]); Q = np.empty_like(K); Q[:, :, f] = K; y.P = dict(y.P, kernel=Q); y.inp = [x.inp[0], *y.inp[1:]]
        del N[k]
def table(x):
    """table function behind a layer that has none of its own -> 1x1 conv with the factor on the diagonal and the same table: every product factor * input / 2^shift is a whole number, so nothing is rounded"""
    import legal as LG; from front import Unsupported; P = x.P; k = np.broadcast_to(np.asarray(P["kernel"]).reshape(-1), (x.o,)).astype(int); sh = se.i0(P["output_stage/mult_shift"])
    if x.bits not in ("a8_w8_a8", "a8_w8_a16") or x.op != "normalization" and np.any(k % (1 << sh)) or np.abs(k).max() > 127: raise Unsupported(f"layer {x.name}: table function with factor {k[:2]} >> {sh}")
    K = np.zeros((1, 1, x.o, x.o), np.int8); K[0, 0, range(x.o), range(x.o)] = k; b = np.broadcast_to(np.asarray(P.get("bias", 0)).reshape(-1), (x.o,)); one = np.array([1]); z = np.array([0])
    p = b.astype(int) * se.i0(P.get("bias_factor", 1)); d = 1 << sh; a, m = p // d, p % d; b = (a + ((2 * m > d) | (2 * m == d) & (a % 2 == 1))) * se.i0(P.get("bias_feed_repeat", 1))   # a conv writer takes factor = 2^shift for granted; other factors (input zero point) go into the bias
    if np.abs(b).max() > 32767: raise Unsupported(f"layer {x.name}: table function with bias {b[:2]}")
    return LG.clone(x, op="conv", k=1, kw=1, s=1, sw=1, groups=1, prm={}, P=dict(P, kernel=K, bias=b, bias_factor=np.array([d]), zero_point_in=P.get("zero_point_in", z), padding_const_value=z, bias_feed_repeat=one))
if __name__ == "__main__":
    import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; import lds, obs, lfit, lp as LPM, enc, collections; from front import L_
    lds.D = obs.D; C = collections.Counter(); T = dict(space_to_depth="s2d", depth_to_space="d2s"); show = 3
    for q in lds.rows(A[1] if len(A) > 1 else ".*"):
        h_ = q["hn"]
        if not h_ or h_["type"] not in T: continue
        h, w, c = h_["input_shapes"][0][1:]; ho, wo, o = h_["output_shapes"][0][1:]; x = L_(name=q["name"], op=T[h_["type"]], k=1, s=1, h=h, w=w, c=c, ho=ho, wo=wo, o=o, P={}); I, O = lfit.bufs(q); I[0]["S"] = q["L"][0x8000][33]; O[0]["S"] = q["L"][0xa000][33]
        t = se.TREE[x.op](x); ok = t == LPM.tree(q["PROG"], q["L"][0xcc]); w_ = se.tables(x, I, O); bad = [(hex(a), i, u, v) for a in {*w_, *q["L"]} - {0xcc} for i, (u, v) in enumerate(zip(w_.get(a) or [0] * 65, q["L"].get(a) or [0] * 65)) if u != v and not (a == 0 and (i == 25 or 38 <= i < 49)) and not (a == 0x8000 and i == 0)]
        u = se.units(x); bd = [n for n in ("IA", "APU", "SC") if [list(z) for z in u[n]] != [list(z or []) for z in q[n]]]; b = enc.encode(t); C[x.op, "program", ok] += 1; C[x.op, "words", not bad] += 1; C[x.op, "units", not bd] += 1; C[x.op, "encoder", LPM.tree(b[0], (b[1] + [0] * 20)[:20]) == t] += 1; C[x.op, "row step = formula", O[0]["n"] < 2 or O[0]["f"] == "row" or O[0]["S"] == stride(x)] += 1
        if (bad or bd or not ok) and show: show -= 1; print(q["probe"], x, I, O, ok, bad[:8], bd)
    for z in sorted(C.items(), key=str): print(*z)
