"""secut.py: channel pieces for two cases (exact: every channel of these layers depends on its own channel only)
1. squeeze-excite, y = d * sigmoid(fc(pool(d))): d waits for a whole frame. One buffer cannot be longer than 32 blocks (17-bit word address) and is hard to place above about 20. The depthwise layer, the first pool, the last fc, the broadcast and the product are cut into the same channel groups; every group has its own buffer.
2. depthwise conv with 16-bit data is written as a dense conv: weights = channels x channels, so groups of at most W16 channels (640 channels: 10 x fewer weights), together with the layer 16 -> 8 bit behind it."""
import os, collections, numpy as np
LIM = int(os.environ.get("SECUT", 480 << 10)); W16 = int(os.environ.get("DWCUT16", 64))
up = lambda a, b: -(-a // b); ONE = ("dw", "activation", "avgpool", "bcast", "ew_mult")
def pieces(x, a, clone, src=None):
    """x -> layers over a output channels each. src: names of the pieces that feed them, input by input (None = the whole tensor, read from channel c0 on)"""
    out = []
    for i, c0 in enumerate(range(0, x.o, a)):
        c1 = min(x.o, c0 + a); n = c1 - c0; P = dict(x.P); q = dict(name=f"{x.name}__k{i}", o=n)
        if x.op in ("conv", "fc"): P["kernel"] = np.asarray(P["kernel"])[..., c0:c1]
        elif x.op in ("dw", "avgpool") and np.asarray(P["kernel"]).size == x.k * x.kw * x.c: P["kernel"] = np.asarray(P["kernel"]).reshape(x.k, x.kw, x.c, -1)[:, :, c0:c1]
        if x.op in ("conv", "fc", "dw", "avgpool") and "bias" in P and np.asarray(P["bias"]).size > 1: P["bias"] = np.asarray(P["bias"]).reshape(-1)[c0:c1]
        if x.op in ONE:
            q.update(c=n, cs=[n] * len(x.inp), inp=[s[i] if s else b for s, b in zip(src, x.inp)])
            if not src[0]: q["c0"] = {0: c0}
        out.append(clone(x, P=P, **q))
    return out
def run(T, legal, forms={}):
    """forms: a 16-bit depthwise layer that gets row lanes (RULES 293) stays whole: one layer controller for any number of channels instead of one per 64 (RULES 338)"""
    clone, want = legal.clone, collections.OrderedDict(); R = collections.defaultdict(list); [R[a].append(k) for k, x in T.items() for a in x.inp]; done = {}
    if not legal.GLUE: return plain(T, legal, R)
    def put(k, q, keep=True):
        """layer k is replaced by its pieces; the name k = the glued tensor, for all other readers"""
        x = T[k]; want[k] = q + ([legal.glued(x, q, "c")] if keep else []); done[k] = [y.name for y in q]; return done[k]
    def front_(d, a):   # conv in front: at most 4 readers per piece
        s = T[d.inp[0]]; r = R[s.name]
        if len(r) == 1 and s.op == "conv" and s.groups == 1 and up(d.c, a) > 4 and s.name not in done: put(s.name, pieces(s, 4 * a, clone))
    for k, x in T.items():
        if x.op == "dw" and x.bits == "a16_w16_a16" and x.k in (1, 3) and x.c > W16 and not getattr(x, "keep", False) and x.c % 8 == 0 and not str(forms.get(k, "")).startswith(("lane", "whole!")):
            r = R[k]; y = T[r[0]] if len(r) == 1 else None; a = W16
            z = [T[q] for q in R[y.name]] if y is not None and y.op == "activation" else []; m = next((q for q in z if big(q, T, R)), None); a = min(a, width(m)) if m is not None else a
            front_(x, a); n = put(k, pieces(x, a, clone, [None]), keep=not z)
            if z: put(y.name, pieces(y, a, clone, [n]))
    for k, x in T.items():
        if not big(x, T, R): continue
        d, b = T[x.inp[0]], T[x.inp[1]]; f = T[b.inp[0]]; a = width(x)
        if d.name in done: a = T_a(want[d.name])
        elif d.op == "dw": front_(d, a); put(d.name, pieces(d, a, clone, [None]))
        else: continue
        n = done[d.name]; put(f.name, pieces(f, a, clone), keep=False); put(b.name, pieces(b, a, clone, [done[f.name]]), keep=False); put(k, pieces(x, a, clone, [n, done[b.name]]))
        for z in R[d.name]:
            if T[z].op == "avgpool" and z not in done: put(z, pieces(T[z], a, clone, [n]))
    if not want: return T
    return collections.OrderedDict((y.name, y) for k, x in T.items() for y in want.get(k, [x]))
def plain(T, legal, R):
    """without glued tensors: 16-bit depthwise layers only. The 1x1 conv in front in pieces of 4 groups (one buffer each, at most 4 readers), every group reads its channels out of it, 16 -> 8 bit per group, joins behind it"""
    clone = legal.clone; want = {}; join = lambda x, q: legal.chain(clone(x, op="concat", bits=legal.wide(x), k=1, kw=1, s=1, sw=1, inp=[y.name for y in q], cs=[y.o for y in q], c=q[0].o, h=x.ho, w=x.wo, P={}, prm={}, qp={}, act=None, groups=1, geo=None))
    for k, x in T.items():
        if x.op != "dw" or x.bits != "a16_w16_a16" or x.k not in (1, 3) or x.c <= 2 * W16 or x.c % 8 or getattr(x, "keep", False) or getattr(x, "geo", None): continue
        s = T[x.inp[0]]; a = W16
        if s.op != "conv" or s.groups != 1 or R[s.name] != [k] or s.name in want or getattr(s, "geo", None): continue
        f = pieces(s, 4 * a, clone); q = pieces(x, a, clone, [None]); y = T[R[k][0]] if len(R[k]) == 1 else None
        for i, z in enumerate(q): z.inp = [f[i // 4].name]; z.c0 = {0: i % 4 * a}
        want[s.name] = f
        if y is not None and y.op == "activation" and y.bits.startswith("a16"): p = pieces(y, a, clone, [[z.name for z in q]]); want[k] = q; want[y.name] = p + join(y, p)
        else: want[k] = q + join(x, q)
    return collections.OrderedDict((y.name, y) for k, x in T.items() for y in want.get(k, [x])) if want else T
T_a = lambda q: q[0].o
def width(x): return max(8, 1 << max(3, (LIM // (x.h * x.w)).bit_length() - 1))   # channels per piece: a power of two, otherwise the pieces of a glued tensor waste blocks
def big(x, T, R):
    if x.op != "ew_mult" or x.bits != "a8_w8_a8" or len(x.inp) != 2 or x.c % 8 or x.h * x.w * x.c <= LIM: return False
    b = T[x.inp[1]]
    if b.op != "bcast" or R[b.name] != [x.name]: return False
    f = T[b.inp[0]]; return f.op in ("fc", "conv") and R[f.name] == [b.name] and f.bits == "a8_w8_a8" and f.groups == 1 and T[x.inp[0]].op in ("dw", "activation")
