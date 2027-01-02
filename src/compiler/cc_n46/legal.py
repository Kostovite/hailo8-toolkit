"""legal.py: exact rewrites of the layer list before mapping: concat of 3+ inputs -> chain of two-input concats; conv whose weights need more than 8 subclusters -> pieces by output channels + concat.
Integer results are the same by construction (a concat moves bytes, an output channel of a conv depends only on its own kernel and bias)."""
import cols16
import os, re, sys, collections, copy, numpy as np
import wcol, layers as LY, se, att, kcol, kgeo, w16, mm, secut, norm16, onnxop
def clone(x, **k): y = copy.copy(x); y.__dict__ = dict(x.__dict__, **k); return y
def own(src, **k):
    """new layer with the size and precision of src but without notes that belong to src alone: c8 = channels before padding, c0 = first channel read (a copy of a padded conv was checked against 3 channels, RULES 100)"""
    y = clone(src, **k); [y.__dict__.pop(a, None) for a in ("c8", "c0", "keep", "ex")]; return y
def wide(x): return "a16_w16_a16" if x.bits.endswith("a16") else "a8_w8_a8"   # precision of a layer that only moves the output of x
def chain(x):
    """concat with n > 2 inputs -> list of concats; the last one keeps the name"""
    if len(x.inp) <= 2: return [x]
    out = []; a, c = x.inp[0], x.cs[0]
    for j in range(1, len(x.inp)):
        last = j == len(x.inp) - 1; n = x.name if last else f"{x.name}__c{j}"; o = c + x.cs[j]
        out.append(own(x, name=n, inp=[a, x.inp[j]], cs=[c, x.cs[j]], c=c, o=o)); a, c = n, o
    return out
def chainr(x):
    """concat with n > 2 inputs -> the last two are joined first: early inputs wait each in a small buffer of its own, not as one large piece (dense blocks, RULES 100); the last join keeps the name"""
    if len(x.inp) <= 2: return [x]
    out = []; a, c = x.inp[-1], x.cs[-1]
    for j in range(len(x.inp) - 2, -1, -1): n = x.name if j == 0 else f"{x.name}__r{j}"; out.append(own(x, name=n, inp=[x.inp[j], a], cs=[x.cs[j], c], c=x.cs[j], o=x.cs[j] + c)); a, c = n, x.cs[j] + c
    return out
def exof(x, a, b): e = getattr(x, "ex", None); return dict(ex=dict(e, at=e["at"] + a, n=b - a)) if e else {}   # outputs a .. b - 1 meet their own channels of the second input
def split(x, parts):
    """conv -> parts by output channels (multiples of 8) + chain of concats"""
    if getattr(x, "gr", 0): return [x]   # calculated depthwise (wcol.py): a piece would read the first channels again
    if GLUE and parts > 1 and x.op != "fc":
        O8 = -(-x.o // 8); a = -(-O8 // parts) * 8; out = []
        for i, o0 in enumerate(range(0, x.o, a)): o1 = min(x.o, o0 + a); out.append(clone(x, name=f"{x.name}__s{i}", o=o1 - o0, P=dict(x.P, kernel=np.asarray(x.P["kernel"])[..., o0:o1], bias=np.asarray(x.P["bias"]).reshape(-1)[o0:o1]), **exof(x, o0, o1)))
        return out + [glued(x, out, "c")] if len(out) > 1 else [clone(x)]
    O8 = -(-x.o // 8); q = [O8 // parts + (i < O8 % parts) for i in range(parts)]; out = []; at = 0
    for i, g in enumerate(q):
        o0, o1 = at * 8, min(x.o, (at + g) * 8); at += g; K = np.asarray(x.P["kernel"])[..., o0:o1]; b = np.asarray(x.P["bias"]).reshape(-1)[o0:o1]
        out.append(clone(x, name=f"{x.name}__s{i}", o=o1 - o0, P=dict(x.P, kernel=K, bias=b), **exof(x, o0, o1)))
    return out + chain(own(x, op="concat", sd=None, bits=wide(x), k=1, kw=1, s=1, sw=1, inp=[y.name for y in out], cs=[y.o for y in out], c=out[0].o, h=x.ho, w=x.wo, g=None, m=None))
def glued(x, q, axis): return own(x, op="glue", axis=axis, sd=None, bits=wide(x), k=1, kw=1, s=1, sw=1, inp=[y.name for y in q], cs=[y.o for y in q], c=x.o, h=x.ho, w=x.wo, P={}, prm={}, qp={}, groups=1, g=None, m=None, geo=None)
ALIGN = os.environ.get("OWN_ALIGN", "1") == "1"; GLUE = os.environ.get("OWN_GLUE", "1") == "1"; NOGLUE = set()   # tensors that get joining layers after all (owncc.compile)
def splitw(x, p, one=False):
    """conv -> p pieces along the image width (whole strips of 8 columns, larger pieces first) + joins of two; every piece reads full rows of the same source from strip x0 on"""
    if getattr(x, "sd", None): raise LY.Unsupported(f"layer {x.name}: is a piece along the width already")   # cut a second time it forgot its place in the row: wrong data in silence (conv89 of yolo26n, 29 December)
    s16 = plain3(x) and x.bits == "a16_w16_a16" and x.op == "conv" and x.k == 3 and x.s in (1, 2) and x.groups == 1 and len(x.inp) == 1 and GLUE and p <= -(-x.wo // 4); e = 4 if s16 else 8   # 16-bit 3x3: strips of 4 columns (RULES 101)
    if x.op in ("conv", "dw"): LY.B.use(x.bits)   # the name of the library file depends on the precision in force: a 16-bit layer before this one made it look for a file that does not exist
    import kcol; big = GLUE and kcol.cuttable(x) and p <= x.wo // 8   # 5x5, 7x7 with a learned program (RULES 251)
    if not big and (x.op not in ("conv", "dw") or x.k not in (1, 3) or x.op == "conv" and x.groups != 1 or not os.path.exists(LY.lib2.path(x.op, x.k, x.s, 2 + (len(x.inp) > 1))) or x.bits != "a8_w8_a8" or p > -(-x.wo // 8)) and not s16: raise LY.Unsupported(f"layer {x.name}: no split along the width")
    from sdrow import strips
    V = strips(-(-x.wo // e), p); out = []; v0 = 0
    if s16:   # every piece of a shared buffer starts on a block border: a strip width with a small power of 2 in it costs one block per unit (7 units: 28 blocks for 4 strips, 8 units: 4)
        n = -(-x.wo // e); a = V[0]
        while a < n and min(n, (GRP + 1) * a) * 4096 // (a & -a) > 12 * 4096: a += 1
        V = [a]
    if GLUE:
        a = V[0]; n = -(-x.wo // e)
        if not s16 and p > 1 and ALIGN and x.name not in NOGLUE:   # every piece of a shared buffer starts on a 4 KB block: with an odd number of strips per piece EVERY strip fills a block of its own (7 strips: 7 blocks, 8 strips: 1; RULES 103.212). Up to a fifth wider pieces for that
            a = min((q for q in range(a, min(n - 1, a * 6 // 5) + 1)), key=lambda q: (q // (q & -q), q))
        V = [min(a, n - i) for i in range(0, n, a)]; p = len(V)
        if x.name in NOGLUE and x.op == "conv" and x.k == 3 and x.s == 2 and max(V) == 3 and n >= 6 and not s16:   # RULES 305: an edge piece of 3 strips has only slow programs at stride 2 (50,171 steps, a middle piece 36,471): 2 strips at both edges. Joining layers take pieces of any width
            m = n - 4; q = -(-m // 3); V = [2] + sorted((m // q + (i < m % q) for i in range(q)), reverse=True) + [2]; p = len(V)
    for i, v in enumerate(V): out.append(clone(x, name=f"{x.name}__w{i}", w=min(v * e * x.s, x.w - v0 * e * x.s), wo=min(v * e, x.wo - v0 * e), sd=dict(x0=max(v0 * x.s - (x.k > 1), 0), v0=v0, WF=-(-x.w // e), sp=0 if i == 0 else 2 if i == p - 1 else 1))); v0 += v
    if one and not s16:   # 8 bit: real joining layers along the width, so that a concat (or any other reader that wants one normal buffer) can follow a layer in width pieces
        if not (GLUE and x.op == "conv" and x.bits == "a8_w8_a8" and len(out) > 1): raise LY.Unsupported(f"layer {x.name}: no width pieces with a join")
        J = joinw(glued(x, out, "w"), out); [setattr(y, "real", 1) for y in J]; return out + J
    if s16 and (one or len(out) > GRP + 1): return out + groups(x, out, one)
    if GLUE: return out + [glued(x, out, "w")]
    return out + joinw(x, out)
def splitcj(x, p):
    """16-bit conv -> p pieces by output channels, one shared buffer, one exact copy: any number of readers sees a normal buffer. One set of weights in all; pieces along the width carry the whole set each (256 -> 256 channels: 40 L3 blocks per piece)"""
    if x.op == "conv" and x.bits == "a8_w8_a8" and x.groups == 1 and len(x.inp) == 1 and not getattr(x, "gr", 0):   # 8 bit: real joining layers (bytes are moved, nothing is calculated): the readers see one normal buffer and may be 4 pieces themselves
        q = split(x, p)
        if q[-1].op != "glue": raise LY.Unsupported(f"layer {x.name}: no channel pieces with a join")
        J = chain(clone(q[-1], op="concat", axis=None, cs=[y.o for y in q[:-1]], c=q[0].o)); [setattr(y, "real", 1) for y in J]; return q[:-1] + J
    if not (GLUE and x.op == "conv" and x.bits == "a16_w16_a16" and x.groups == 1 and len(x.inp) == 1 and x.o % 8 == 0): raise LY.Unsupported(f"layer {x.name}: no channel pieces with a copy")
    q = split(x, p)
    if q[-1].op != "glue": raise LY.Unsupported(f"layer {x.name}: no channel pieces with a copy")
    g = glued(clone(x, name=f"{x.name}__yy", full=f"{x.name}__yy"), q[:-1], "c"); c = mover(g, x.name)
    if not fits(c): raise LY.Unsupported(f"layer {x.name}: copy of {x.o} channels does not fit")
    return q[:-1] + [g, c]
GRP = 4; LOOSE = [int(os.environ.get("OWN_LOOSE", 0))]   # 1 = 16-bit strips are collected in threes, also when five would fit one collector: five must all stand in its cluster, of three only one (RULES 360)
def groups(x, q, one=False):
    """many pieces along the width: a reader takes at most 6 pieces of a shared buffer, so groups of 4 share one each, an exact copy layer reads a group (stock: concat_w layers of 4 inputs), the copies share the last one"""
    out = []; cp = []; big = len(q) > GRP and (LOOSE[0] or x.c * x.k ** 2 * x.o * 2 > 16 * 0x8000); GR = 3 if big else GRP   # 5 pieces or more must stand in the cluster of their reader: no room when each has 16 blocks of weights; of 3 pieces only one must
    if one and len(q) <= GRP + 1 and not big: cp = list(q); q = []
    for j in range(0, len(q), GR):
        z = q[j:j + GR]; t = clone(x, name=f"{x.name}__y{j // GR}", full=f"{x.name}__y{j // GR}", wo=sum(y.wo for y in z)); g = glued(t, z, "w")
        if len(z) == 1: cp.append(z[0]); continue
        c = mover(g, f"{x.name}__z{j // GR}"); out += [g, c]; cp.append(c)
    if not one: return out + [glued(x, cp, "w")]
    g = glued(clone(x, name=f"{x.name}__yy", full=f"{x.name}__yy"), cp, "w"); c = mover(g, x.name)   # as stock's _sdc: the readers see one normal buffer
    if not fits(c): raise LY.Unsupported(f"layer {x.name}: copy of {x.o} channels does not fit")
    return out + [g, c]
def unglue(g, N):
    """layers that join the pieces for readers that need one buffer"""
    q = [N[a] for a in g.inp]
    if g.axis == "w" and wide(g) != "a8_w8_a8":   # no 16-bit join along the width: the shared buffer stays, an exact copy layer reads it
        if len(q) > GRP:   # 5 pieces or more must stand in the cluster of their reader, where more than 6 find no place: joined in two stages (RULES 311)
            try: return groups(g, q, one=True)
            except LY.Unsupported: pass
        a = clone(g, name=g.name + "__b"); return [a, mover(a, g.name)]
    return joinw(g, q) if g.axis == "w" else chain(clone(g, op="concat", cs=[y.o for y in q], c=q[0].o))
def joined(N):
    """concat -> glued tensor when every reader is a layer that can read the pieces and every input is written by one layer (or is itself glued along the channels)"""
    for x in list(N.values()):
        if x.op != "concat" or x.name not in N or x.name in NOGLUE or getattr(x, "real", 0): continue
        use = [y for y in N.values() if x.name in y.inp]; e = 4 if x.bits.endswith("a16") else 8
        if not use or not all(plain(y) for y in use) or e == 4 and any(len(use) + sum(a in y.inp and y is not x for y in N.values()) > FAN for a in x.inp): continue   # more than 4 readers (strips): a real layer, its later readers get copies
        q = [];
        for a in x.inp: q += N[a].inp if N[a].op == "glue" else [a]
        if any(N[a].op == "glue" and N[a].axis != "c" or N[a].op == "input_layer" for a in [*x.inp, *q]) or any(N[a].o % e for a in q[:-1]) or len(set(q)) < len(q) or len(q) > 7 or not all(plain(N[a]) or N[a].op in ("concat", "concatw") for a in q) or any(y.op in mm.OPS and y.inp[1] in q for y in N.values()): continue
        N[x.name] = glued(x, [N[a] for a in q], "c")
        for a in x.inp:
            if N[a].op == "glue" and not any(a in y.inp for y in N.values()): del N[a]
GR = ("conv", "dw", "maxpool", "ew_add", "resize", "activation", "avgpool", "copy")   # layers that read glued tensors
def plain(y): return y.op in GR and not getattr(y, "g", None) and not getattr(y, "m", None) and not getattr(y, "tr", 0)   # own writers of other kernels and shapes: joining layers
def readers(N):
    """every glued tensor whose readers cannot all read the pieces gets joining layers again"""
    for g in [y for y in N.values() if y.op == "glue"]:
        use = [y for y in N.values() if g.name in y.inp]
        if (g.name not in NOGLUE or g.name.endswith("__b")) and all(plain(y) for y in use): continue
        L = list(N.items()); at = [a for a, _ in L].index(g.name); L[at:at + 1] = [(y.name, y) for y in unglue(g, N)]; N.clear(); N.update(L)
def joinw(x, q):
    if wide(x) != "a8_w8_a8": raise LY.Unsupported(f"layer {x.name}: 16-bit pieces along the width need a shared buffer")
    out = []; lv = list(q); n = 0
    while len(lv) > 1:
        nx = []
        for j in range(0, len(lv) - 1, 2):
            a, b = lv[j:j + 2]; last = len(lv) == 2; y = clone(x, name=x.name if last else f"{x.name}__j{n}", op="concatw", k=1, kw=1, s=1, sw=1, inp=[a.name, b.name], cs=[x.o, x.o], c=x.o, h=x.ho, w=a.wo, wo=a.wo + b.wo, sd=dict(Wb=-(-b.wo // 8)), P={}, bits="a8_w8_a8", groups=1); n += 1; nx.append(y); out.append(y)
        lv = nx + lv[len(lv) // 2 * 2:]
    return out
SEL16 = [16384, 512, 9]   # weight, slope, exponent field of an exact 16-bit copy (sel16.py measures it on the chip)
def select(src, name, idx):
    """1x1 conv that copies channels idx of layer src unchanged: 64 * x, shift 1, slope 512, exponent field 4 -> exactly x (measured on the chip, sel.py; other exponents give 2x, 4x ..)"""
    K = np.zeros((1, 1, src.o, len(idx)), np.int8); K[0, 0, [i for i in idx if i is not None], [j for j, i in enumerate(idx) if i is not None]] = 64; one = lambda v: np.array([v]); pw = "output_stage/piecewise/"
    P = {"kernel": K, "bias": np.zeros(len(idx), int), "output_stage/mult_shift": one(1), "zero_point_in": one(0), "padding_const_value": one(0), "bias_feed_repeat": one(1), pw + "x_points": np.array([-32767, 32767]), pw + "slopes_m": np.array([512] * 3), pw + "slopes_e": np.array([4] * 3), pw + "offsets": np.zeros(3, int)}
    wide = src.bits.endswith("a16")
    if wide: P.update({"kernel": K.astype(int) // 64 * SEL16[0], "zp_kernel": one(0), "bias_factor": one(1), "output_stage/mult_shift": one(0), pw + "x_points": np.array([-2147483647, 0, 2147483647]), pw + "slopes_m": np.array([SEL16[1]] * 4), pw + "slopes_e": np.array([SEL16[2]] * 4), pw + "offsets": np.zeros(4, int)})
    return own(src, name=name, full=name, op="conv", k=1, kw=1, s=1, sw=1, h=src.ho, w=src.wo, c=src.o, o=len(idx), inp=[src.name], cs=[src.o], P=P, prm={}, qp={}, sd=None, groups=1, bits="a16_w16_a16" if wide else "a8_w8_a8", g=None, m=None, geo=None)
def mover(x, name):
    """exact copy of layer or glued tensor x: 16 bit = the mover (mover.py, one word per cycle), else a 1x1 conv"""
    if not x.bits.endswith("a16") or os.environ.get("OWN_MOVER", "1") == "0" or -(-x.wo // 4) * x.o > 65535: return select(x, name, range(x.o))
    return own(x, name=name, full=name, op="copy", k=1, kw=1, s=1, sw=1, h=x.ho, w=x.wo, c=x.o, inp=[x.name], cs=[x.o], P={}, prm={}, qp={}, sd=None, groups=1, bits="a16_w16_a16", g=None, m=None, geo=None, act=None)
def links(y): return y.inp[:1] if getattr(y, 'twin', 0) else y.inp   # buffers of its own: a layer of halves() has one
def halves(x, name):
    """exact 8-bit copy at the speed of the memory (8 bytes per step, one unit, no weights): a joining layer that reads the two channel halves of the same tensor. A 1x1 conv multiplies channels x channels only to move bytes: 5 times slower at 160 channels"""
    n = x.o // 16 * 8; y = own(x, name=name, full=name, op="concat", k=1, kw=1, s=1, sw=1, h=x.ho, w=x.wo, c=n, inp=[x.name, x.name], cs=[n, x.o - n], P={}, prm={}, qp={}, sd=None, groups=1, bits="a8_w8_a8", g=None, m=None, geo=None, act=None)
    y.c0 = {0: 0, 1: n}; y.real = 1; y.twin = True; return y
def fits(y): return any(True for _ in LY.variants(y))
def fused(x, parts, N):
    """conv with a second input -> parts; every part gets its channels of the second input from a select layer"""
    q = split(x, parts); out = []; at = 0
    if GLUE and parts > 1:   # every piece reads its channels of the second input straight out of the whole tensor
        for y in q[:-1]: y.cs = [x.cs[0], y.o]; y.c0 = {1: at}; at += y.o
        return q
    for i, y in enumerate(q):
        if i < parts: s_ = select(N[x.inp[1]], f"{x.name}__i{i}", range(at, at + y.o)); at += y.o; y.inp = [x.inp[0], s_.name]; y.cs = [x.cs[0], y.o]; out.append(s_)
        out.append(y)
    return out
def grouped(x, g, N):
    ci, co = x.c // g, x.o // g; out = []; pc = []
    K = np.asarray(x.P["kernel"]); full = K.size == x.k * x.kw * x.c * x.o
    if not full and K.size != x.k * x.kw * ci * x.o: raise LY.Unsupported(f"layer {x.name}: grouped kernel of shape {K.shape}")
    K = K.reshape(x.k, x.kw, -1, x.o); part = [K[:, :, i * ci:i * ci + ci, i * co:i * co + co] if full else K[..., i * co:i * co + co] for i in range(g)]
    if full and sum(np.count_nonzero(p) for p in part) != np.count_nonzero(K): raise LY.Unsupported(f"layer {x.name}: grouped kernel with weights outside its groups")
    for i in range(g):
        s_ = select(N[x.inp[0]], f"{x.name}__i{i}", range(i * ci, i * ci + ci)); y = clone(x, name=f"{x.name}__g{i}", c=ci, cs=[ci], o=co, inp=[s_.name], groups=1, P=dict(x.P, kernel=part[i], bias=np.asarray(x.P["bias"]).reshape(-1)[i * co:i * co + co])); out += [s_, y]; pc.append(y)
    return out + chain(own(x, op="concat", sd=None, bits=wide(x), k=1, kw=1, s=1, sw=1, inp=[y.name for y in pc], cs=[co] * g, c=co, groups=1, h=x.ho, w=x.wo))
def dense(x, g):
    """grouped conv (g = channels: depthwise) as one conv whose weights outside the groups are zero: same sums"""
    ci, co = x.c // g, x.o // g; K = np.asarray(x.P["kernel"]); z = np.full((x.k, x.kw, x.c, x.o), int(np.asarray(x.P.get("zp_kernel", 0)).reshape(-1)[0]), K.dtype)
    if K.size == z.size: K = K.reshape(z.shape); part = [K[:, :, i * ci:i * ci + ci, i * co:i * co + co] for i in range(g)]
    elif K.size * g == z.size: K = K.reshape(x.k, x.kw, ci, x.o) if x.op == "conv" else K.reshape(x.k, x.kw, 1, x.o); part = [K[..., i * co:i * co + co] for i in range(g)]
    else: raise LY.Unsupported(f"layer {x.name}: grouped kernel of shape {K.shape}")
    for i, p in enumerate(part): z[:, :, i * ci:i * ci + ci, i * co:i * co + co] = p
    y = clone(x, op="conv", groups=1, P=dict(x.P, kernel=z)); q = x.k // 2
    if x.op == "dw" and x.k == 3 and x.bits == "a16_w16_a16" and len(x.inp) == 1: y.dw0 = x   # the planner may still cut it into groups of channels (RULES 268)
    if x.k > 3 and x.s == 1 and x.k % 2: y.g = kcol.geom(x.k, x.kw, 1, 1, q, q, q, q)
    return y
def plain3(x):
    """not a calculated window (wcol.py): its k is the number of taps, not the reach; the 16-bit rules for 3x3 (strips, window movers) would drop the dilation (chip: wrong, RULES 103.81)"""
    return not (getattr(x, "g", None) or {}).get("re")
def reach(x):
    """conv / depthwise at stride 1 with equal padding whose kernel reaches over the map on both sides: taps further away than the map is long never meet a pixel. They are cut off; what is left goes into the smallest kernel
    shape there is a program for (zero taps around it). 3x3 on a map of one pixel = 1x1, 7x7 on two rows = 3x7. None = nothing to do"""
    if x.op not in ("conv", "dw") or len(x.inp) != 1 or x.k % 2 == 0 or x.kw % 2 == 0 or getattr(x, "sd", None) or x.op == "conv" and x.groups != 1: return None
    if (x.ho, x.wo) != (x.h, x.w) or not (x.s == x.sw == 1 or (x.h, x.w) == (1, 1)) or getattr(x, "geo", None): return None
    g = getattr(x, "g", None)
    if g and g != kcol.geom(x.k, x.kw, 1, 1, x.k // 2, x.k // 2, x.kw // 2, x.kw // 2): return None
    a, b = min(x.k // 2, x.h - 1), min(x.kw // 2, x.w - 1)
    if x.op == "conv" and x.k == x.kw == 3 and x.h > 1 and x.w == 1 and x.bits == "a8_w8_a8" and np.any(x.P.get("padding_const_value", x.P.get("zero_point_in", 0))): return None   # the plain 3x3 program is right for every padding value (stock: same loop tree with 0 and 128)
    if not (x.h == 1 and x.k > 1 or x.w == 1 and x.kw > 1 or x.k > 3 and x.h < x.k // 2 or x.k > 3 and x.w < x.kw // 2 + 1 and x.bits == "a8_w8_a8"): return None   # the map is long enough for the ordinary programs
    if x.op == "dw": m = max(a, b); q = [(m, m)] if m < x.k // 2 else []
    elif x.bits == "a16_w16_a16": m = max(a, b); q = [(m, m)] if m < x.k // 2 else []
    else: q = [(0, 0)] + [(1, 1)] * (x.h > 1 and x.w > 1) + sorted({(c[0] // 2, c[1] // 2) for c in kcol.books() if c != "any" and c[2:4] == (1, 1) and c[4:] == (c[0] // 2,) * 2 + (c[1] // 2,) * 2}, key=lambda z: (2 * z[0] + 1) * (2 * z[1] + 1))
    q = next(((i, j) for i, j in q if i >= a and j >= b and (i <= x.h or i < 2)), None)
    if q is None or q == (x.k // 2, x.kw // 2): return None
    K = np.asarray(x.P["kernel"]); K = K.reshape(x.k, x.kw, -1, x.o) if x.op == "conv" else K.reshape(x.k, x.kw, x.c, -1); z = int(np.asarray(x.P.get("zp_kernel", 0)).reshape(-1)[0]); n = np.full((2 * q[0] + 1, 2 * q[1] + 1, *K.shape[2:]), z, K.dtype); ch, cw = x.k // 2, x.kw // 2
    n[q[0] - a:q[0] + a + 1, q[1] - b:q[1] + b + 1] = K[ch - a:ch + a + 1, cw - b:cw + b + 1]
    P = dict(x.P, kernel=n); pad = int(np.asarray(x.P.get("padding_const_value", x.P.get("zero_point_in", 0))).reshape(-1)[0])
    if pad:   # the chip adds up the raw pixels, a missing pixel counts as the padding value: a tap that is cut off leaves a constant behind (every product rounded alone, half to even)
        c = K.astype(int) - z; c[ch - a:ch + a + 1, cw - b:cw + b + 1] = 0; d = 1 << int(np.asarray(x.P["output_stage/mult_shift"]).reshape(-1)[0]); v = c * pad; e, m = v // d, v % d
        v = (e + ((2 * m > d) | (2 * m == d) & (e % 2 == 1))).sum((0, 1)); v = v.sum(0) if x.op == "conv" else v.reshape(-1)[:x.o]; B = np.asarray(x.P.get("bias", 0)).reshape(-1).astype(int); f = 1
        if x.bits == "a16_w16_a16":
            f = int(np.asarray(x.P.get("bias_factor", 1)).reshape(-1)[0])
            if np.any(v % max(f, 1)): return None   # the bias of a 16-bit layer has steps of its factor
        B = B + v // max(f, 1); B = (B + 32768) % 65536 - 32768 if f == 1 and x.bits != "a16_w16_a16" else B
        if np.abs(B).max() > 32767: return None
        P["bias"] = B
    y = clone(x, k=2 * q[0] + 1, kw=2 * q[1] + 1, s=1, sw=1, P=P); y.g = None if q[0] == q[1] <= 1 or x.op == "dw" or x.bits == "a16_w16_a16" else kcol.geom(y.k, y.kw, 1, 1, q[0], q[0], q[1], q[1])
    return dense(y, y.c) if y.op == "dw" and y.k == 1 else y
def cat(name, src, a, ca, b, cb): return own(src, name=name, full=name, op="concat", bits=wide(src), k=1, kw=1, s=1, sw=1, h=src.ho, w=src.wo, inp=[a, b], cs=[ca, cb], c=ca, o=ca + cb, P={}, prm={}, qp={}, groups=1, g=None, m=None, geo=None)
def alone(P):
    """numbers of a conv that has no second input any more: with feed_repeat left in, the program keeps the steps that feed the second input and the first word of the input buffer is stale after every wrap (RULES 99)"""
    return {k: v for k, v in P.items() if not k.startswith("elementwise_addition/")}
def unfuse(x, N):
    """conv with a second input -> one conv over concat(second input repeated, first input): the second input gets its factor as a weight at the kernel centre, once per feed repeat (every product is rounded alone, so f * 4 is not one weight).
    add of two inputs -> 1x1 conv over concat(a, b) with the two scales on two diagonals"""
    # an input zero point is only the padding value of the first input; the second input meets the kernel centre alone, never the padding
    a, b = N[x.inp[0]], N[x.inp[1]]; K = np.asarray(x.P["kernel"]); g = lambda q, d: int(np.asarray(x.P.get("elementwise_addition/" + q, d)).reshape(-1)[0])
    if x.op == "ew_add":
        p = 0 if x.bits == "a8_w8_a8" else -a.o % 8; f = [select(a, x.name + "__p", list(range(a.o)) + [None] * p)] if p else []; a = f[0] if p else a   # the 16-bit join needs full groups of 8 in its first input: filled up with zero channels (8 bit: cat8.py joins any channel counts)
        c = cat(x.name + "__a", a, a.name, a.o, b.name, b.o); E = np.broadcast_to(K.reshape(2, -1), (2, x.o)); Z = np.zeros((1, 1, a.o + b.o, x.o), int); i = np.arange(x.o); Z[0, 0, i, i] = E[0]; Z[0, 0, a.o + i, i] = E[1]; P = dict(alone(x.P), kernel=Z)
        P["bias"] = np.broadcast_to(np.asarray(x.P.get("bias", 0)).reshape(-1), (x.o,)); return f + [c, clone(x, op="conv", inp=[c.name], cs=[c.o], c=c.o, P=P)]
    if x.s != 1 or b.o % 8 or x.k % 2 == 0: raise LY.Unsupported(f"layer {x.name}: second input of a stride {x.s} conv with {b.o} channels")
    r, f = g("feed_repeat", 1), g("input_factor", 1); out = []; q, n, at = b.name, b.o, (getattr(x, "c0", None) or {}).get(1, 0)   # at: first channel of the second input that belongs to this piece
    if not 1 <= r <= 8 or abs(f) > 127: raise LY.Unsupported(f"layer {x.name}: factor {f} x {r} of the second input")
    if r > 1: c = select(b, x.name + "__r", list(range(at, at + x.o)) * r if x.o % 8 == 0 else list(range(b.o)) * r); n = c.o // r; at = 0 if x.o % 8 == 0 else at; out.append(c); q = c.name   # one copy with repeated channels; a concat that reads one buffer twice hangs on the chip
    c = cat(x.name + "__a", b, q, r * n, a.name, a.o); out.append(c); Z = np.zeros((x.k, x.kw, c.o, x.o), int); i = np.arange(x.o); Z[:, :, r * n:] = K.reshape(x.k, x.kw, a.o, x.o)
    for j in range(r): Z[x.k // 2, x.kw // 2, j * n + at + i, i] = f
    return out + [clone(x, inp=[c.name], cs=[c.o], c=c.o, P=dict(alone(x.P), kernel=Z), c0={})]
def skipjoin(x, N):
    """conv with a second input -> join(first, second) + one conv whose window glides over the first and, behind the centre row of the kernel, meets the channels of the second input once with up to kw copies of its factor (slide8.py, exact)"""
    a, b = N[x.inp[0]], N[x.inp[1]]; g = lambda q, d: int(np.asarray(x.P.get("elementwise_addition/" + q, d)).reshape(-1)[0]); r, f = g("feed_repeat", 1), g("input_factor", 1); ge = getattr(x, "geo", None) or getattr(x, "geo0", None) or ((x.k // 2,) * 4, (1, 1))   # front.py names only windows that are not plain
    if x.bits != "a8_w8_a8" or x.s != 1 or x.sw != 1 or x.k not in (3, 5, 7) or x.k != x.kw or x.groups != 1 or ge is None or a.o % 8 or b.o % 8 or b.o != x.o or not 1 <= r <= 8 or abs(f) > 127 or getattr(x, "c0", None): raise LY.Unsupported(f"layer {x.name}: second input not for the gliding window")
    if any(2 * q != d * (x.k - 1) for q, d in zip(ge[0], (ge[1][0], ge[1][0], ge[1][1], ge[1][1]))): raise LY.Unsupported(f"layer {x.name}: window not centred")
    c = cat(x.name + "__a", a, a.name, a.o, b.name, b.o); return [c, clone(x, inp=[c.name], cs=[c.o], c=a.o, P=alone(x.P), geo=None, geo0=ge, ex=dict(C=a.o, at=0, n=x.o, r=r, f=f, p=-(-r // x.kw)))]
def align(x, N):
    """two-input concat whose first input has no multiple of 8 channels -> fill it up with zero channels, take them out behind the concat"""
    a = N[x.inp[0]]; p = -a.o % 8; s_ = select(a, x.name + "__p", list(range(a.o)) + [None] * p); c = cat(x.name + "__a", a, s_.name, s_.o, x.inp[1], x.cs[1]); c.tohost = False
    return [s_, c, clone(select(c, x.name, list(range(a.o)) + list(range(a.o + p, c.o))), full=x.full, orig=x.orig, out=x.out)]
def part(x, a, b):
    """numbers of channels a .. b - 1 of a depthwise or pool layer"""
    P = x.P
    if x.op == "ew_add": K, B = np.asarray(P["kernel"]), np.asarray(P.get("bias", 0)); return dict(P, **({"kernel": K.reshape(2, -1)[:, a:b]} if K.size == 2 * x.o else {}), **({"bias": B.reshape(-1)[a:b]} if B.size > 1 else {}))
    if x.op not in ("dw", "avgpool", "activation") or "kernel" not in P: return P
    K, B = np.asarray(P["kernel"]), np.asarray(P.get("bias", 0)); return dict(P, **({"kernel": K.reshape(x.k, x.kw, x.c, -1)[:, :, a:b]} if K.size == x.k * x.kw * x.c else {}), **({"bias": B.reshape(-1)[a:b]} if B.size > 1 else {}))
CHAN = ("d2s", "s2d", "mpost", "mred", "esub") if os.environ.get("OWN_CHANCUT", "1") != "0" else ()   # every output channel is calculated alone (RULES 264)
def part_(x, z): return x.op == "mred" and 1 < z < x.o and x.o % z == 0 and getattr(x, "rg", 1) == 1   # 16-bit product whose first factor has one channel for several outputs (group norm): cut by whole groups of outputs
def chancut(x):
    """may the layer be cut by channels: all inputs have the channels of the output (d2s: 4 per output) or one channel for all"""
    r = 4 if x.op == "d2s" else 1; g = getattr(x, "g", None)
    if x.op == "s2d": return "s2d" in CHAN and x.c > 8 and x.c % 8 == 0 and x.cs == [x.c] and x.o == 4 * x.c   # 4 outputs per input (RULES 307)
    return x.op in CHAN and x.o > 8 and x.o % 8 == 0 and all(c in (r * x.o, 1) or part_(x, c) for c in x.cs) and any(c == r * x.o for c in x.cs) and (x.op in ("d2s", "mpost") or g in (None, 1) or any(part_(x, c) for c in x.cs))
def cutchan(x, p):
    if x.op == "s2d":
        a = -(-(x.c // 8) // p) * 8; b = (getattr(x, "c0", None) or {}).get(0, 0); out = [clone(x, name=f"{x.name}__g{i}", c=min(x.c, c + a) - c, o=4 * (min(x.c, c + a) - c), cs=[min(x.c, c + a) - c], c0={0: b + c}) for i, c in enumerate(range(0, x.c, a))]
        return out + [glued(x, out, "c")] if len(out) > 1 else [clone(x)]
    r = 4 if x.op == "d2s" else 1; u = max([8] + [x.o // z for z in x.cs if part_(x, z)]); a = -(-(x.o // u) // p) * u; out = []; old = getattr(x, "c0", None) or {}
    for i, c in enumerate(range(0, x.o, a)):
        e = min(x.o, c + a); cs = [r * (e - c) if z == r * x.o else z * (e - c) // x.o if part_(x, z) else z for z in x.cs]; kw = {"rp": (e - c) // cs[0]} if x.op == "mred" else {}
        out.append(clone(x, name=f"{x.name}__g{i}", c=r * (e - c), o=e - c, cs=cs, c0={j: old.get(j, 0) + (r * c if z == r * x.o else z * c // x.o if part_(x, z) else 0) for j, z in enumerate(x.cs)}, **kw))
    return out + [glued(x, out, "c")] if len(out) > 1 else [clone(x)]
def cutdw(x, p, N):
    if chancut(x): return cutchan(x, p)
    """depthwise (or pool) layer -> p layers over groups of channels"""
    O8 = -(-x.c // 8); q = [O8 // p + (i < O8 % p) for i in range(p)]; at = 0; out = []; pc = []
    if GLUE:   # every piece reads its channels straight out of the whole tensor
        a = -(-O8 // p) * 8 if p <= O8 else -(-x.c // p)   # row lanes work on one channel at a time: groups smaller than a word of 8 channels
        for i, c0 in enumerate(range(0, x.c, a)):
            c1 = min(x.c, c0 + a); P = part(x, c0, c1); out.append(clone(x, name=f"{x.name}__g{i}", c=c1 - c0, o=c1 - c0, cs=[c1 - c0] * len(x.inp), c0={j: c0 + (getattr(x, "c0", None) or {}).get(j, 0) for j in range(len(x.inp))}, P=P))
        return out + [glued(x, out, "c")] if len(out) > 1 else [clone(x)]
    if len(x.inp) > 1: raise LY.Unsupported(f"layer {x.name}: channel pieces of a layer with {len(x.inp)} inputs")   # the second input was dropped here in silence (stock nets with attention: the whole block vanished, 29 December)
    for i, g in enumerate(q):
        a, b = 8 * at, min(x.c, 8 * (at + g)); at += g; s_ = select(N[x.inp[0]], f"{x.name}__i{i}", range(a, b)); P = part(x, a, b)
        y = clone(x, name=f"{x.name}__g{i}", c=b - a, o=b - a, cs=[b - a], inp=[s_.name], P=P); out += [s_, y]; pc.append(y)
    return out + chain(own(x, op="concat", sd=None, bits=wide(x), k=1, kw=1, s=1, sw=1, inp=[y.name for y in pc], cs=[y.o for y in pc], c=pc[0].o, h=x.ho, w=x.wo, g=None, m=None))
def cutglide(x, p):
    """conv -> p pieces of its output channels, each calculated with the window gliding over up to 9 strips (slide8.py)"""
    ge = getattr(x, "geo", None) or getattr(x, "geo0", None); q = []
    if not wcol.canglide(x) or ge is None: raise LY.Unsupported(f"layer {x.name}: no gliding window")
    for y in split(x, p) if p > 1 else [clone(x)]: q += kgeo.rewrite(clone(y, glide=1, calc=1, geo=ge, geo0=None), clone) if y.op == "conv" else [y]
    return q
def cutglidew(x, p):
    """conv -> p pieces along the width (whole strips), each calculated with the gliding window; one shared buffer, strips side by side"""
    from sdrow import strips
    ge = getattr(x, "geo", None) or getattr(x, "geo0", None); n = -(-x.wo // 8); out = []
    if not GLUE or not wcol.canglide(x) or ge is None or not 1 < p <= n or max(ge[0][2:]) > 7: raise LY.Unsupported(f"layer {x.name}: no gliding window along the width")
    a = strips(n, p)[0]; a = min((q for q in range(a, min(n - 1, a * 6 // 5) + 1)), key=lambda q: (q // (q & -q), q)) if ALIGN and x.name not in NOGLUE else a   # as in splitw: a piece starts on a 4 KB block
    for i, v0 in enumerate(range(0, n, a)):
        v = min(a, n - v0); y = clone(x, name=f"{x.name}__w{i}", w=min(v * 8 * x.s, x.w - v0 * 8 * x.s), wo=min(v * 8, x.wo - v0 * 8), sd=dict(x0=max(v0 * x.s - 1, 0), v0=v0, WF=-(-x.w // 8), wF=x.w, woF=x.wo, sp=0 if v0 == 0 else 2 if v0 + a >= n else 1))
        out += kgeo.rewrite(clone(y, glide=1, calc=1, geo=ge, geo0=None), clone)
    return out + [glued(x, out, "w")]
def grid(x, n, b):
    """8-bit conv -> n pieces of its outputs, each cut along the width as well (b = "w2j" or "gw2j"), one joining layer per piece, then one shared buffer by channels: a piece that only has fewer outputs still reads the whole input (RULES 357)"""
    if not GLUE or x.op != "conv" or not (x.bits == "a8_w8_a8" or x.bits == "a16_w16_a16" and b[0] == "w" and plain3(x)) or len(x.inp) != 1 or "__" in x.name: raise LY.Unsupported(f"layer {x.name}: no pieces by channels and width")
    q = split(x, n); out = []
    for y in q[:-1]: out += gridw(y, b)
    return out + q[-1:]
def gridw(y, b):
    if b[0] == "w": return splitw(y, int(b[1:-1]), True)
    p = cutglidew(y, int(b[2:-1])); J = joinw(p[-1], p[:-1]); [setattr(z, "real", 1) for z in J]; return p[:-1] + J
def cutdn(x, p):
    """change of precision 16 -> 8 bit -> p pieces along the width; a unit writes one result per step, the pieces write side by side (RULES 255)"""
    from sdrow import strips
    n = -(-x.wo // 8); out = []
    if not GLUE or x.op != "activation" or x.bits != "a16_w16_a8" or getattr(x, "sd", None) or x.w != x.wo or not 1 < p <= n: raise LY.Unsupported(f"layer {x.name}: no pieces along the width")
    a = strips(n, p)[0]; a = min((q for q in range(a, min(n - 1, a * 6 // 5) + 1)), key=lambda q: (q // (q & -q), q)) if ALIGN and x.name not in NOGLUE else a
    for i, v0 in enumerate(range(0, n, a)): v = min(a, n - v0); w = min(v * 8, x.wo - v0 * 8); out.append(clone(x, name=f"{x.name}__w{i}", w=w, wo=w, sd=dict(x0=2 * v0, v0=v0, WF=-(-x.w // 4), wF=x.w, woF=x.wo, xe=2 * (v0 + v))))
    return out + [glued(x, out, "w")]
def cutcalcw(x, p):
    """conv -> p pieces along the width, each with the calculated window (wcol.py); for layers that wait for their results to be written: a unit writes one result per step, and with 8 outputs there is one unit (RULES 255)"""
    from sdrow import strips
    ge = getattr(x, "geo", None) or getattr(x, "geo0", None); U = 4 if x.bits == "a16_w16_a16" else 8; e = 4 if wide(x) != "a8_w8_a8" else 8; n = -(-x.wo // U); out = []
    if not GLUE or not wcol.cancalcw(x) or not 1 < p <= n: raise LY.Unsupported(f"layer {x.name}: no calculated window along the width")
    a = strips(n, p)[0]; a = min((q for q in range(a, min(n - 1, a * 6 // 5) + 1)), key=lambda q: (q // (q & -q), q)) if ALIGN and x.name not in NOGLUE else a
    for i, v0 in enumerate(range(0, n, a)):
        v = min(a, n - v0); y = clone(x, name=f"{x.name}__w{i}", w=min(v * U, x.wo - v0 * U) * x.s, wo=min(v * U, x.wo - v0 * U), sd=dict(x0=max(v0 * x.s - 1, 0), v0=v0, WF=-(-x.w // U), wF=x.w, woF=x.wo, xe=(v0 + v) * x.s + 1, sp=0 if v0 == 0 else 2 if v0 + a >= n else 1))
        out += kgeo.rewrite(clone(y, calc=1, geo=ge, geo0=None), clone)
    return out + [glued(x, out, "w")]
def cutlane(x, p, N):
    """depthwise layer -> p pieces of its channels, each written with row lanes"""
    if not wcol.canlane(x): raise LY.Unsupported(f"layer {x.name}: no row lanes")
    q = []
    for y in cutdw(x, p, N) if p > 1 else [clone(x)]:
        if y.op != "dw": q.append(y); continue
        ge = getattr(y, "geo", None) or getattr(y, "geo0", None)
        if ge is None:
            ph = max((y.ho - 1) * y.s + y.k - y.h, 0); pw = max((y.wo - 1) * y.sw + y.kw - y.w, 0)
            pads = (ph - ph // 2, ph // 2, pw - pw // 2, pw // 2) if y.pad == "SAME" else (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2) if str(y.pad).startswith("SAME") else (0, 0, 0, 0)
            if (ph or pw) and not any(pads): raise LY.Unsupported(f"layer {x.name}: a window that needs padding, but none is given")
            ge = (pads, (1, 1))
        q += kgeo.rewrite(clone(y, lane=1, calc=1, geo=ge, geo0=None), clone)
    return q
CALC = ("conv", "dw", "fc", "matmul", "ew_add", "ew_mult", "ew_sub", "reduce_max", "reduce_sum", "maxpool", "avgpool", "gap", "mmq", "mmv", "esub", "rmax", "rsum", "smul")
def lost(net, N):
    """every layer that calculates and that an output depends on must still be there after the rewriting, under its name or as pieces (name__..)"""
    L = {x.name: x for x in net.L.values()}; live = set(); st = [k for k, x in L.items() if x.op == "output_layer"]
    while st:
        k = st.pop()
        if k in live or k not in L: continue
        live.add(k); st += L[k].inp
    have = {k.split("__")[0] for k in N}; gone = [k for k in L if k in live and L[k].op in CALC and k.split("__")[0] not in have]
    if gone: raise RuntimeError(f"internal: layers lost while rewriting: {gone[:6]}")
def ways(x):
    """other exact forms of a layer the library cannot write, cheapest first (values for want)"""
    if x.op == "conv" and len(x.inp) == 2: return ["unfuse"]
    if x.op == "conv" and x.o > 8: return [p for p in (2, 3, 4, 6, 8, 12, 16) if p <= -(-x.o // 8)]
    if x.op == "ew_add": return ([f"cut{p}" for p in (2, 3, 4, 6, 8) if x.o <= 1024 * p] if x.bits == "a8_w8_a8" and x.o > 1024 and GLUE else []) + ["unfuse"]   # the bias store holds 1,024 values (RULES 103.115)
    if x.op == "dw": return (["dense"] if x.c <= 64 and (x.k in (1, 3) or x.s == 1) else []) + [f"cut{p}" for p in (2, 4, 8) if p <= -(-x.c // 8)]
    if x.op == "maxpool": return [f"cut{p}" for p in (2, 4) if p <= -(-x.c // 8)]
    if x.op == "concat" and len(x.inp) == 2 and (x.cs[0] % 8 and x.bits != "a8_w8_a8" or getattr(x, "tohost", False) and x.o % 8): return ["align"]
    return []
def poolbias(x):
    """the bias of an average pool (8 bit x factor, added bias_feed_repeat times, every product rounded alone) as the one 16-bit bias of a depthwise layer"""
    g = lambda k, d: np.asarray(x.P.get(k, d)).reshape(-1); n, f, sh = int(g("bias_feed_repeat", 1)[0]), int(g("bias_factor", 1)[0]), int(g("output_stage/mult_shift", 0)[0]); b = np.broadcast_to(g("bias", 0), (x.o,)).astype(int)
    return b if not np.any(b) else (n * np.round(b * f / 2 ** sh)).astype(int)
def pool2(x):
    """2x2 average pool -> depthwise 3x3 stride 2 whose first row and column are zero (one pixel of padding in front)"""
    k = np.asarray(x.P["kernel"]).reshape(2, 2, x.o, 1); K = np.zeros((3, 3, x.o, 1), k.dtype); K[1:, 1:] = k; P = dict(x.P, kernel=K); P["bias"] = poolbias(x); P["bias_feed_repeat"] = np.array([1]); P.setdefault("padding_const_value", np.array([0]))
    return clone(x, op="dw", k=3, kw=3, P=P)
def odd(x, name, src, h, w):
    """depthwise 3x3 stride 2 with one weight in the corner: pixels 1, 3, 5 .. of layer src (h x w)"""
    pw = "output_stage/piecewise/"; one = lambda v: np.array([v]); K = np.zeros((3, 3, x.o, 1), np.int8); K[2, 2] = 64
    P = {"kernel": K, "bias": np.zeros(x.o, int), "output_stage/mult_shift": one(1), "zero_point_in": one(0), "padding_const_value": one(0), "bias_feed_repeat": one(1), pw + "x_points": np.array([-32767, 32767]), pw + "slopes_m": np.array([512] * 3), pw + "slopes_e": np.array([4] * 3), pw + "offsets": np.zeros(3, int)}
    return clone(x, name=name, op="dw", k=3, kw=3, s=2, sw=2, h=h, w=w, ho=-(-h // 2), wo=-(-w // 2), inp=[src], P=P)
def poolk(x):
    """average pool -> depthwise layers: odd kernel with SAME padding directly; 4x4 stride 4 = 5x5 stride 2 whose last row and column are zero (sums over the rows 2j - 2 .. 2j + 1), then the results with odd j"""
    k = np.asarray(x.P["kernel"]).reshape(-1); P = dict(x.P); P["bias"] = poolbias(x); P["bias_feed_repeat"] = np.array([1]); P.setdefault("padding_const_value", np.array([0]))
    if len(set(k.tolist())) != 1: raise LY.Unsupported(f"layer {x.name}: average pool with different kernel values")
    if x.k == 4: K = np.zeros((5, 5, x.o, 1), np.int8); K[:4, :4] = k[0]; a = clone(x, name=x.name + "__h", op="dw", k=5, kw=5, s=2, sw=2, ho=x.h // 2, wo=x.w // 2, P=dict(P, kernel=K)); return [a, odd(x, x.name, a.name, x.h // 2, x.w // 2)]
    return [clone(x, op="dw", P=dict(P, kernel=np.full((x.k, x.k, x.o, 1), k[0], np.int8)))]
def step2(x):
    """large depthwise layer with stride 2 -> the same with stride 1 + a depthwise 3x3 stride 2 that keeps its centre pixel (same padding rule: both take the pixels 0, 2, 4 ..)"""
    pw = "output_stage/piecewise/"; one = lambda v: np.array([v]); K = np.zeros((3, 3, x.o, 1), np.int8); K[1, 1] = 64
    P = {"kernel": K, "bias": np.zeros(x.o, int), "output_stage/mult_shift": one(1), "zero_point_in": one(0), "padding_const_value": one(0), "bias_feed_repeat": one(1), pw + "x_points": np.array([-32767, 32767]), pw + "slopes_m": np.array([512] * 3), pw + "slopes_e": np.array([4] * 3), pw + "offsets": np.zeros(3, int)}
    a = clone(x, name=x.name + "__h", s=1, sw=1, ho=x.h, wo=x.w); return [a, clone(x, k=3, kw=3, c=x.o, h=x.h, w=x.w, inp=[a.name], cs=[x.o], P=P)]
def one2(x):
    """16-bit conv 1x1 with stride 2 (no writer) -> 3x3 with stride 2 whose only weights are in the centre: same pixels 0, 2, 4 .., same sums (zero of the weights = zp_kernel)"""
    k = np.asarray(x.P["kernel"]); z = np.asarray(x.P.get("zp_kernel", 0)).reshape(-1); K = np.empty((3, 3, *k.shape[2:]), k.dtype); K[:] = z[0] if len(z) == 1 else z; K[1, 1] = k[0, 0]
    return clone(x, k=3, kw=3, pad="SAME", P=dict(x.P, kernel=K, padding_const_value=np.asarray(x.P.get("zero_point_in", 0)).reshape(-1)[:1]))
def copydw(x, name):
    """depthwise 3x3 whose only weight is the centre: copies every channel unchanged (same numbers as step2)"""
    pw = "output_stage/piecewise/"; one = lambda v: np.array([v]); K = np.zeros((3, 3, x.o, 1), np.int8); K[1, 1] = 64
    P = {"kernel": K, "bias": np.zeros(x.o, int), "output_stage/mult_shift": one(1), "zero_point_in": one(0), "padding_const_value": one(0), "bias_feed_repeat": one(1), pw + "x_points": np.array([-32767, 32767]), pw + "slopes_m": np.array([512] * 3), pw + "slopes_e": np.array([4] * 3), pw + "offsets": np.zeros(3, int)}
    return clone(select(x, name, range(1)), op="dw", k=3, kw=3, c=x.o, o=x.o, cs=[x.o], P=P, groups=x.o, pad="SAME")
FAN = int(os.environ.get("FAN", 4))   # most outputs of one layer seen in stock files; 5 gave wrong data on the chip
TREE = os.environ.get("OWN_TREE", "1") == "1"
TWIN = False   # big.py: joins and adds with too many readers are computed twice (few steps) before a copy layer (channels x channels weights) is tried
LEAF = {}   # layer -> most readers of one copy (owncc.refine; RULES 305)
RELAY = {}; PARK = {}
def parks(net, N):
    """want["A>K:park"] = rows: tensor A waits for its reader K in the memory of the PC. It leaves through an output port and comes back through an input port of the same load; the runtime links the two with a ring of that many rows (RULES 332). For branches longer than relays can hold; costs 2 x the tensor on the link"""
    ins = list(net.inputs); outs = list(net.outputs)
    for e, rows in PARK.items():
        a, k = e.split(">"); x = N.get(a); use = [y for y in N.values() if y.name.split("__")[0] == k and a in y.inp]; w = 4 if x is not None and x.bits.endswith("a16") else 8
        if x is None or not use or x.op in ("input_layer", "glue") or x.o % w or -(-x.wo // w) * 8 * x.o % 512 or any(N[q].op == "output_layer" and a in N[q].inp for q in N): raise LY.Unsupported(f"layer {a}: cannot wait in the PC for {k} (rows of a multiple of 512 bytes only)")
        b = f"{a}__back{len(ins)}"; o = f"{a}__mem"; c = dict(h=x.ho, w=x.wo, c=x.o, ho=x.ho, wo=x.wo, o=x.o, k=1, kw=1, s=1, sw=1, out=[], P={}, act=None, pad=None, qp={}, prm={}, groups=1, bits=x.bits)
        if o in N: raise LY.Unsupported(f"layer {a}: waits in the PC once only")
        y = type(x)(name=b, full=f"{x.full}__back", op="input_layer", inp=[], cs=[], orig=x.orig, ctx=True, raw=False, pk=False, park=a, rows=rows, **c); z = type(x)(name=o, full=o, op="output_layer", inp=[a], cs=[x.o], orig=o, mem=True, park=b, rows=rows, **c)
        for q in use: q.inp = [b if v == a else v for v in q.inp]
        L = [(b, y), *N.items(), (o, z)]; N.clear(); N.update(L); ins.append(b); outs.append(o)
    if PARK: net.hosts = (len(net.inputs), len(net.outputs)); net.inputs = ins; net.outputs = outs
    return N
def relays(N):
    """want["A>K:relay"] = n: n exact copies one after the other between tensor A and its reader K. The short branch of a long skip connection stores the rows the long branch is behind; one output unit reaches 22 blocks, every copy adds as many (RULES 326)"""
    for e, n in RELAY.items():
        a, k = e.split(">"); x = N.get(a); use = [(y, i) for y in N.values() if y.name.split("__")[0] == k for i, q in enumerate(links(y)) if q == a]
        w = x is not None and wide(x) != "a8_w8_a8"
        if x is None or not use or not w and (x.o % 8 or x.o < 16) or x.op in ("input_layer", "glue"): raise LY.Unsupported(f"layer {a}: no relay to {k}")
        new = []; src = x
        for j in range(n): c = (mover if w else halves)(src, f"{a}__r{j}_{k}"); c.relay = (j, n); new.append(c); src = c
        for y, i in use: y.inp = [src.name if q == a else q for q in y.inp]
        L = list(N.items()); at = 1 + [b for b, _ in L].index(a); L[at:at] = [(c.name, c) for c in new]; N.clear(); N.update(L)
    return N
def fanout(N, want={}):
    """layer with more than FAN consumers: the later ones read a copy"""
    read = None   # readers per tensor; counted again only after a change
    for k in list(N):
        x = N[k]; j = 0
        if x.op in ("input_layer", "output_layer", "glue"): continue
        if read is None: read = collections.Counter(a for y in N.values() for a in links(y))
        lf = LEAF.get(k, FAN)
        if read[x.name] <= lf: continue
        use = [(y, i) for y in N.values() for i, a in enumerate(links(y)) if a == x.name]; read = None
        if TREE and FAN == 4 and wide(x) == "a8_w8_a8" and x.o % 8 == 0 and x.o >= 16 and not any(q.startswith(k + "__f") for q in want) and len(use) <= 64:
            # a tree of copies (RULES 305): buffers in front of copies have copies as their only readers. A copy needs 2 rows, so each row gets a memory block of its own and writer and reader never meet. In a chain (below) every link waits stores + fetches
            n = -(-len(use) // lf); leaf = [halves(x, f"{k}__f{i}") for i in range(n)]; top = leaf; new = list(leaf)
            for i, (y, q) in enumerate(use): c = leaf[i * n // len(use)]; y.inp = [c.name if t == q else v for t, v in enumerate(y.inp)]
            j = n
            while len(top) > FAN:
                m = -(-len(top) // FAN); up_ = [halves(x, f"{k}__f{j + i}") for i in range(m)]; j += m
                for i, c in enumerate(top): p = up_[i * m // len(top)]; c.inp = [p.name] * 2
                top = up_; new = up_ + new
            L = list(N.items()); at = 1 + [a for a, _ in L].index(x.name); L[at:at] = [(c.name, c) for c in new]; N.clear(); N.update(L); continue
        while len(use) > FAN:
            if TWIN and x.op in ("concat", "concatw", "ew_add") and all(N[a].op == "input_layer" or sum(a in y.inp for y in N.values()) < FAN for a in x.inp):
                s_ = clone(x, name=f"{k}__f{j}", full=f"{k}__f{j}"); j += 1; use = use[FAN:]
                for y, i in use: y.inp = [s_.name if n == i else a for n, a in enumerate(y.inp)]
                L = list(N.items()); at = 1 + [a for a, _ in L].index(x.name); L[at:at] = [(s_.name, s_)]; N.clear(); N.update(L); x = s_; continue
            h_ = wide(x) == "a8_w8_a8" and x.o % 8 == 0 and x.o >= 16 and FAN > 2; s_ = halves(x, f"{k}__f{j}") if h_ and k + f"__f{j}" not in want else mover(x, f"{k}__f{j}"); s_ = (onnxop.rewrite(s_, clone, N, sys.modules[__name__]) or [s_])[0] if s_.op == "conv" and x.o < 8 else s_; j += 1; q = [s_]; p = want.get(s_.name, 0)
            if (not fits(s_) or p) and wide(x) == "a8_w8_a8" and x.o > 64 and fits(copydw(x, s_.name)): s_ = copydw(x, s_.name); q = [s_]; p = 1   # many channels: depthwise copy, one reader and few weights instead of channels x channels weights in pieces
            if p and p != 1: q = split(s_, max(p if isinstance(p, int) else 2, -(-x.o // 64)))   # pieces of at most 64 outputs
            elif not p and not fits(s_): p = next((p for p in range(2, 17) if all(fits(y) for y in split(s_, p)[:p])), 0); q = split(s_, p) if p else q
            np_ = sum(a == x.name for y in q for a in set(y.inp))   # every piece of the copy is a reader of x too
            if np_ >= FAN:   # the pieces take all places: no reader of x would be left over and the copy had the same readers again (was an endless loop at np_ == FAN)
                full = lambda a: sum(a in y.inp for y in N.values()) >= FAN and N[a].op != "input_layer"
                if any(full(a) for a in x.inp): raise LY.Unsupported(f"layer {k}: {len(use)} readers of {x.o} channels")
                s_ = clone(x, name=s_.name, full=s_.name); q = [s_]; np_ = 0   # the layer itself a second time, from the same inputs
            rest = use[FAN - np_:]; use = rest
            for y, i in rest: y.inp = [s_.name if n == i else a for n, a in enumerate(y.inp)]
            L = list(N.items()); at = 1 + [a for a, _ in L].index(x.name); L[at:at] = [(y.name, y) for y in q]; N.clear(); N.update(L); x = s_
    return N
def cutgap(x, p):
    """global average pool -> p pieces by input channels (multiples of 8) that read the same map + joins of packed maps"""
    G = -(-x.o // 8); q = [G // p + (i < G % p) for i in range(p)]; out = []; at = 0
    for i, g in enumerate(q): c = min(x.o, (at + g) * 8) - at * 8; out.append(clone(x, name=f"{x.name}__g{i}", c=c, o=c, sd=dict(c0=at * 8))); at += g
    return out + chain(clone(x, op="concat", sd=None, k=1, kw=1, s=1, sw=1, inp=[y.name for y in out], cs=[y.o for y in out], c=out[0].o, h=x.ho, w=x.wo, P={}))
def spread(x):
    """broadcast of a packed map: the layer parks the map in the 1,024 places beside its program = 128 words = 512 channels at 16 bit, 1,024 at 8 bit (more wrap round: every channel got the value 512 further on, RULES 103.177): larger ones in pieces by channels + joins"""
    cap = 128 * se.ln(x)
    if x.c <= cap: return [x]
    q = [clone(x, name=f"{x.name}__b{i}", full=f"{x.name}__b{i}", c=min(cap, x.c - a), o=min(cap, x.c - a), cs=[min(cap, x.c - a)], sd=dict(c0=a)) for i, a in enumerate(range(0, x.c, cap))]
    return q + chain(own(x, op="concat", sd=None, inp=[y.name for y in q], cs=[y.o for y in q], c=q[0].o, h=x.ho, w=x.wo))
def packed(N):
    """1 x 1 maps: average pools and fully connected layers write 8 channels per word (packed), all others one channel per word. fc behind an unpacked map = 1x1 conv, 1x1 conv behind a packed map = fc, other readers of a packed map get it through a broadcast to 1 x 1"""
    for k in list(N):
        x = N[k]
        if not x.inp: continue
        if x.op == "glue" and any(se.pack(N[a]) for a in x.inp):   # pieces of a packed map: joined by layers
            L = list(N.items()); at = [z for z, _ in L].index(k); L[at:at + 1] = [(y.name, clone(y, op="pcat")) for y in unglue(x, N)]; N.clear(); N.update(L); continue
        pk = [se.pack(N[a]) for a in x.inp]
        if x.op == "fc" and not pk[0]: x.op = "conv"; x.P = dict(x.P, kernel=np.asarray(x.P["kernel"]).reshape(1, 1, x.c, x.o)); x.k = x.kw = x.s = x.sw = 1
        elif x.op == "conv" and x.k == 1 and len(x.inp) == 1 and pk[0] and x.groups == 1 and x.bits == N[x.inp[0]].bits and x.bits in ("a8_w8_a8", "a16_w16_a16"): x.op = "fc"
        elif x.op == "concat" and all(pk) and x.cs[0] % 8 == 0 and x.bits in ("a8_w8_a8", "a16_w16_a16"): x.op = "pcat"
        if x.op == "fc" and se.fcbytes(x) > se.fcmax(x):   # too many weights for one subcluster: pieces by outputs
            p = next((p for p in range(2, -(-x.o // 8) + 1) if se.fcbytes(clone(x, o=8 * -(-(-(-x.o // 8)) // p))) <= se.fcmax(x)), 0)
            if not p: raise LY.Unsupported(f"layer {k}: {x.c} inputs do not fit into one subcluster")
            q = split(x, p); L = list(N.items()); at = [z for z, _ in L].index(k); L[at:at + 1] = [(y.name, clone(y, op="pcat") if y.op == "concat" else y) for y in q]; N.clear(); N.update(L)
            continue
        if x.op == "pcat" or getattr(x, "mem", False): continue   # mem: goes to the next context as it is (mc.shp)
        if x.op == "bcast" and pk[0] and x.c > 128 * se.ln(x): q = spread(x); L = list(N.items()); at = [z for z, _ in L].index(k); L[at:at + 1] = [(y.name, y) for y in q]; N.clear(); N.update(L); continue
        if x.op == "bcast" and not pk[0]: raise LY.Unsupported(f"layer {k}: broadcast of a 1 x 1 map that is not packed")
        elif x.op not in se.OPS or x.op in ("gap", "ew_mult", "mred"):
            for j, a in enumerate(x.inp):
                if not pk[j]: continue
                u = a + "__u"
                if u not in N: L = list(N.items()); at = 1 + [z for z, _ in L].index(a); L[at:at] = [(y.name, y) for y in spread(clone(N[a], name=u, full=u, op="bcast", inp=[a], h=1, w=1, ho=1, wo=1, c=N[a].o, cs=[N[a].o], P={}, prm={}, qp={}))]; N.clear(); N.update(L)
                x.inp = [u if i == j else z for i, z in enumerate(x.inp)]
    return N
def shuffle(x, g): return [i * (x.c // g) + j for j in range(x.c // g) for i in range(g)] 
def joins(want): return {k[:-5] for k in want if k.endswith(":join")}   # tensors the plan gave joining layers
def direct(N):
    """pieces of a 16-bit product feed the pieces of the layer behind it one to one. A product holds 32-bit partial values, 4 words per group: a joining layer copies a quarter of them (chip: wrong, RULES 264)"""
    for x in list(N.values()):
        if x.op != "mpost" or N[x.inp[0]].op not in ("glue", "concat"): continue
        P = [N[a] for a in N[x.inp[0]].inp]
        if not any(p.op == "mred" for p in P): continue
        at, c = 0, (getattr(x, "c0", None) or {}).get(0, 0)
        for p in P:
            if at == c and p.o == x.o: x.inp = [p.name]; x.cs = [p.o]; x.c0 = {}; break
            at += p.o
        else: raise LY.Unsupported(f"layer {x.name}: the pieces of a 16-bit product and of the layer behind it differ")
def run(net, want={}):
    """want = {layer name: number of pieces, or one of ways()} (asked for by the mapper)"""
    NOGLUE.update(joins(want)); LOOSE[0] = int(want.get("*:loose", os.environ.get("OWN_LOOSE", 0))); LEAF.clear(); LEAF.update({k[:-5]: int(v) for k, v in want.items() if k.endswith(":leaf")}); RELAY.clear(); RELAY.update({k[:-6]: int(v) for k, v in want.items() if k.endswith(":relay")}); PARK.clear(); PARK.update({k[:-5]: int(v) for k, v in want.items() if k.endswith(":park")}); want = {k: v for k, v in want.items() if not k.endswith((":join", ":leaf", ":relay", ":park"))}
    want = {**want, **{k[:-3]: v for k, v in want.items() if k.endswith("__m") and re.fullmatch(r"cut\d+", str(v))}}   # product and the layer behind it: the same pieces (direct)
    T_ = collections.OrderedDict((x.name, clone(x)) for x in net.L.values()); mm.grid(T_)   # tokens stay on their map
    for k in [k for k, x in T_.items() if x.op == "space_to_depth"]:   # before anything is split: the channel order goes into the weights behind
        q = att.steps(T_[k]); L = list(T_.items()); at = [a for a, _ in L].index(k); L[at:at + 1] = [(y.name, y) for y in q]; T_ = collections.OrderedDict(L)
    for k in net.outputs:   # the host reads full groups of 8 channels: a join that is an output of the net is padded (cat8.py writes the true channels only)
        for y in [net.L[k].name] + list(net.L[k].inp if net.L[k].op == "output_layer" else []):
            if y in T_ and T_[y].op == "concat": T_[y].tohost = True
    if LY.add16.ON: LY.add16.fuse(T_, clone)
    att.fold(T_); T_ = secut.run(T_, sys.modules[__name__], want)
    N = collections.OrderedDict(); todo = collections.deque(T_.values()); keep = set()
    G16 = w16.groups(T_)
    while todo:
        x = todo.popleft()
        if x.op == "concat" and len(x.inp) > 2: todo.extendleft(reversed((chainr if want.get(x.name) == "right" and not any(c % 8 for c in x.cs[:-1]) else chain)(x))); continue   # before any wish: the last join of the chain keeps the name
        if x.op == "deconv": todo.extendleft(reversed(kgeo.deconv(x, clone))); continue
        x = reach(x) or x
        if x.op == "avgpool" and isinstance(want.get(x.name), str) and want[x.name] != "native" and x.inp:   # the planner judges the depthwise form, its wish is for that form: rewritten first ("lane" was dropped in silence, "dense" made a conv 2x2 that no writer knows: 359,726 instead of 72,000 steps; RULES 306)
            if x.k == x.s == 2 and x.h % 2 == 0 and x.w % 2 == 0: x = clone(pool2(x), pad="SAME")   # the zero row and column stand in front; without this the lanes padded nothing: wrong data
            elif x.bits == "a8_w8_a8" and x.k in (3, 5, 7) and x.s in (1, 2) and str(x.pad).startswith("SAME"): x = poolk(x)[0]
        if x.op == "conv" and len(x.inp) == 2 and str(want.get(x.name, "")).startswith("skip"):
            w = want[x.name]; want = {**{a: b for a, b in want.items() if a != x.name}, **({x.name: w[5:]} if w[4:5] == "+" else {})}; todo.extendleft(reversed(skipjoin(x, N))); continue
        if getattr(x, "ex", None) and not getattr(x, "g", None) and not getattr(x, "glide", 0) and x.name not in want: N[x.name] = x; continue   # the planner has not chosen its form yet
        if x.op in ("dw", "conv") and want.get(x.name) in ("whole", "whole!"): N[x.name] = x; continue   # the planner has not chosen its form yet
        if re.fullmatch(r"gw?\d+", os.environ.get("OWN_GLIDE", "")) and wcol.canglide(x) and x.name not in want and "__" not in x.name and (getattr(x, "geo", None) or getattr(x, "geo0", None)) and -(-x.wo // 8) >= int(os.environ["OWN_GLIDE"].strip("gw")): want = {**want, x.name: os.environ["OWN_GLIDE"]}   # tests
        if x.op == "conv" and re.fullmatch(r"s\d+\+g?w\d+j", str(want.get(x.name, ""))) and ("+gw" in want[x.name] or not getattr(x, "geo", None)): a, b = want[x.name].split("+"); want = {z: v for z, v in want.items() if z != x.name}; todo.extendleft(reversed(grid(x, int(a[1:]), b))); continue   # the gliding window before the window is rewritten, plain strips after it
        if x.op == "conv" and re.fullmatch(r"gw?\d+", str(want.get(x.name, ""))): q = cutglidew(x, int(want[x.name][2:])) if want[x.name][1] == "w" else cutglide(x, int(want[x.name][1:])); want = {a: b for a, b in want.items() if a != x.name}; todo.extendleft(reversed(q)); continue
        if x.op == "dw" and re.fullmatch(r"k\d+", str(want.get(x.name, ""))) and x.k == 3 and x.bits != "a8_w8_a8" and len(x.inp) == 1: x = dense(x, x.c)   # the form was chosen for the conv this layer becomes further down (dws_t_mix: crash)
        if x.op == "conv" and re.fullmatch(r"k\d+", str(want.get(x.name, ""))) or x.op == "activation" and re.fullmatch(r"k\d+", str(want.get(x.name, ""))): q = (cutdn if x.op == "activation" else cutcalcw)(x, int(want[x.name][1:])); want = {a: b for a, b in want.items() if a != x.name}; todo.extendleft(reversed(q)); continue
        if x.op == "dw" and str(want.get(x.name, "")).startswith("lane"): q = cutlane(x, int(want[x.name][4:]), N); want = {a: b for a, b in want.items() if a != x.name}; todo.extendleft(reversed(q)); continue   # before any detour
        if cols16.ON and cols16.can(x) and cols16.cut(x): src = N[x.inp[0]]; todo.extendleft(reversed(cols16.rewrite(x, src, clone, mover, glued))); continue
        if os.environ.get("OWN_GLIDE") == "all" and wcol.canglide(x) and (getattr(x, "geo", None) or getattr(x, "geo0", None)): x = clone(x, glide=1, calc=1, geo=getattr(x, "geo", None) or x.geo0, geo0=None)
        if (want.get(x.name + ":calc") or os.environ.get("OWN_LANES") == "all" and wcol.canlane(x) and not str(want.get(x.name, "")).startswith("lane")) and (getattr(x, "geo", None) or getattr(x, "geo0", None)): x = clone(x, calc=1, geo=getattr(x, "geo", None) or x.geo0, geo0=None)   # this window calculated (wcol.py), not rebuilt from movers + 1x1 convs or a learned program
        if x.op not in ("conv", "dw") and (getattr(x, "geo", None) or getattr(x, "geo0", None)): x = clone(x, geo=None, geo0=None)   # a join made from a cut layer has no window of its own
        if x.op == "omove": import mv; todo.extendleft(reversed(mv.rewrite(x, clone))); continue
        if w16.odd(x): pd, d_ = x.geo; todo.extendleft(reversed(w16.rewrite(clone(x, geo=None), clone, *G16.get(x.name, (16, 16)), pads=(pd[0], pd[1], pd[2], pd[3]), d=d_))); continue
        if getattr(x, "geo", None) and x.s == x.sw: todo.extendleft(reversed(kgeo.rewrite(x, clone))); continue
        q_ = norm16.rewrite(x, clone) or onnxop.rewrite(x, clone, {**T_, **{y.name: y for y in todo}, **N}, sys.modules[__name__])
        if q_: todo.extendleft(reversed(q_)); continue
        if w16.wide(x): todo.extendleft(reversed(w16.rewrite(x, clone, *G16.get(x.name, (16, 16)), readers=sum(x.name in y.inp for y in (*todo, *N.values()))))); continue
        if x.op == "conv" and x.k == x.kw == 1 and x.s == x.sw == 2 and x.groups == 1 and x.bits == "a16_w16_a16" and len(x.inp) == 1: x = one2(x)
        if want.get(x.name + ":win"):   # 16-bit 3x3 through window movers: pieces along the width, each a 1x1 conv (the plain form computes one strip after the other)
            w = want[x.name + ":win"]; want = {a: b for a, b in want.items() if a != x.name + ":win"}   # own key: the last 1x1 conv keeps the name of the layer and may have a wish too
            if plain3(x) and x.op == "conv" and x.k == x.kw == 3 and x.groups == 1 and x.bits == "a16_w16_a16" and len(x.inp) == 1: todo.extendleft(reversed(w16.rewrite(x, clone, pw=int(w)))); continue
        k = x.name; w = want.get(k, 1) if x.inp and want.get(k) != "right" else 1   # the input of a context has the name of a layer of another one
        if x.op == "dw" and len(x.inp) == 2 and x.k % 2 and x.s == 1 and x.bits == "a8_w8_a8":   # stock files fold an add into a depthwise layer; there is no program for it: written as a conv with zeros outside the diagonal, the second input is one more weight per channel at the kernel centre (exact)
            todo.extendleft(reversed(unfuse(dense(x, x.c), N))); want = {b: c for b, c in want.items() if b != k or not str(c).startswith(("cut", "dense"))}; continue
        if isinstance(w, str) and w.startswith("unfuse") and not (x.op in ("conv", "ew_add") and len(x.inp) == 2): w = 1   # already rewritten (piece of a net that went through run before)
        if isinstance(w, str) and re.match(r"cut\d|dense", w) and x.op in ("glue", "concat", "concatw", "pcat"): w = 1   # the same for channel pieces: the join of a net that went through run before has the name of the layer (cut2 of an add in a net with several contexts: crash)
        if isinstance(w, str) and re.fullmatch(r"[wc]\d+j?", w) and x.op not in ("conv", "dw"): w = 1   # the same: here the name belongs to the join of the pieces or to the input of a later context
        if isinstance(w, str) and re.fullmatch(r"w\d+j?|c\d+j", w) and x.op == "dw" and x.k == 3 and x.bits == "a16_w16_a16" and len(x.inp) == 1 and not getattr(x, "keep", False): x = dense(x, x.c)   # 16-bit depthwise is written as a conv (below): the strips of a conv need that form now
        if isinstance(w, str) and w.startswith("lane"):   # depthwise with 8 rows per step, in pieces of the channels (slide8.py)
            want = {a: b for a, b in want.items() if a != k}
            if x.op == "dw": todo.extendleft(reversed(cutlane(x, int(w[4:]), N))); continue
            w = 1
        if isinstance(w, str) and re.fullmatch(r"s\d+\+g?w\d+j", w): want = {a: b for a, b in want.items() if a != k}; w = 1   # the join of a net that went through run before
        if isinstance(w, str) and "+" in w:   # two steps: "dense+w2", "cut4+dense", "unfuse+3"
            a, b = w.split("+"); b = int(b) if b.isdigit() else b
            if a == "dense": q = [dense(x, x.c)]; want = {**want, k: b}
            elif a == "skip": q = skipjoin(x, N); want = {**want, k: b}
            elif a[:3] == "cut": q = cutdw(x, int(a[3:]), N); want = {**{z: v for z, v in want.items() if z != k}, **{y.name: b for y in q if y.op == x.op}}
            else: q = unfuse(x, N); want = {**want, k: b}
            todo.extendleft(reversed(q)); continue
        if isinstance(w, str) and re.fullmatch(r"w\d+j?", w) and __import__("kcol").cuttable(x): q = splitw(x, int(w[1:].rstrip("j")), w[-1] == "j"); want = {a: b for a, b in want.items() if a != k}; todo.extendleft(reversed(q)); continue   # no copies around the pieces (RULES 251)
        if getattr(x, "g", None) and x.op == "conv" and (isinstance(w, str) and w[0] == "w" or not fits(split(x, -(-x.o // 8))[0] if x.o > 8 else x)):
            q = int(w[1:]) if isinstance(w, str) and w[0] == "w" else next((p for p in range(2, min(17, -(-x.w // 8) + 1)) if (lambda y: fits(split(y, -(-y.o // 8))[0] if y.o > 8 else y))(kgeo.widths(x, p, clone, select, N[x.inp[0]])[4])), 0) if x.w == x.wo and len(x.inp) == 1 else 0
            if q: want = {a: b for a, b in want.items() if a != k}; todo.extendleft(reversed(kgeo.widths(x, q, clone, select, N[x.inp[0]]))); continue
        if isinstance(w, str) and re.fullmatch(r"c\d+j", w): q = splitcj(x, int(w[1:-1])); want = {a: b for a, b in want.items() if a != k}; todo.extendleft(reversed(q)); continue
        if isinstance(w, str) and w[0] == "w" and w != "whole": q = splitw(x, int(w[1:].rstrip("j")), w[-1] == "j"); want = {a: b for a, b in want.items() if a != k}; todo.extendleft(reversed(q)); continue
        if x.op == "gap" and isinstance(w, str): todo.extendleft(reversed(cutgap(x, int(w[3:])))); want = {a: b for a, b in want.items() if a != k}; continue
        if x.op == "ew_mult" and x.bits == "a16_w16_a16": N[k + "__m"] = clone(x, name=k + "__m", op="mred"); x = clone(x, op="mpost", inp=[k + "__m"], cs=[x.o])   # 16 bit: two layers, as in stock files
        if x.op == "avgpool" and x.k == x.s and x.kw == x.sw == x.k and x.bits == "a8_w8_a8" and x.h % x.k == 0 and x.w % x.k == 0 and not np.any(poolbias(x)) and (x.k not in (2, 4) or w == "native"): x = clone(x, op="kpool"); w = 1 if w == "native" else w   # native form, any K
        lk, Wk = (63, -(-x.wo // 4)) if x.bits == "a16_w16_a16" else (255, -(-x.wo // 8))   # partial sums of a row kept beside the program
        if x.op == "kpool" and 8 * Wk > lk: raise LY.Unsupported(f"layer {k}: average over the rows of a map {x.wo} pixels wide at {'16' if lk == 63 else '8'} bit: the sums of a row do not fit")
        if x.op == "kpool" and (isinstance(w, str) or x.o * Wk > lk): p = max(int(w[3:]) if isinstance(w, str) else 1, next(p for p in range(1, 999) if -(-(-(-x.o // 8)) // p) * 8 * Wk <= lk)); todo.extendleft(reversed(cutgap(x, p))); want = {a: b for a, b in want.items() if a != k}; continue
        if isinstance(w, str) and w != "whole":
            np_ = max(-(-x.o // 64), int(w[6:] or 1)) if w.startswith("unfuse") else 1
            if np_ > 1 and x.op == "conv":   # smaller pieces: the repeated second input costs outputs x outputs weights
                q = fused(x, np_, N); want = {**{a: b for a, b in want.items() if a != k}, **{y.name: "unfuse" for y in q if y.op == "conv" and len(y.inp) == 2}}; todo.extendleft(reversed(q)); continue
            q = unfuse(x, N) if w.startswith("unfuse") else align(x, N) if w == "align" else [dense(x, x.c)] if w == "dense" else cutdw(x, int(w[3:]), N); want = {a: b for a, b in want.items() if a != k}
            todo.extendleft(reversed(q)); continue
        if x.op == "space_to_depth": todo.extendleft(reversed(att.steps(x))); continue
        if x.op == "depth_to_space": q = att.unsteps(x, N); [N.__setitem__(y.name, y) for y in q]; continue
        if x.op == "normalization" or x.op == "activation" and (x.act not in (None, "linear") or x.bits == "a8_w8_a8"): todo.appendleft(att.table(x)); continue   # linear 8 -> 8 bit = a change of scale and zero point (value path of attention in stock files)
        if x.op == "maxpool" and x.s == 1 and x.k == x.kw and x.k > 3 and x.k % 2:   # the maximum of maxima: (k - 1) / 2 poolings 3x3 in a row = one k x k (zero outside the map = the smallest value)
            m = (x.k - 1) // 2; nm = [f"{k}__p{i}" for i in range(m - 1)] + [k]; todo.extendleft(reversed([clone(x, name=nm[i], k=3, kw=3, inp=[nm[i - 1]] if i else x.inp) for i in range(m)])); continue
        if x.op == "avgpool" and x.k == x.s == 2 and x.h % 2 == 0 and x.w % 2 == 0: x = pool2(x)
        if x.op == "avgpool" and x.bits == "a8_w8_a8" and (x.k in (3, 5, 7) and x.s in (1, 2) and str(x.pad).startswith("SAME") or x.k == x.s == 4 and x.h % 4 == 0 and x.w % 4 == 0 and w != "native"): todo.extendleft(reversed(poolk(x))); continue
        if x.op == "dw" and x.k > 5 and x.s == 2 and x.bits == "a8_w8_a8": todo.extendleft(reversed(step2(x))); continue
        if x.op == "dw" and x.bits != "a8_w8_a8" and getattr(x, "keep", False) and x.c > 16: todo.extendleft(reversed([y for y in cutdw(clone(x, keep=False), -(-x.c // 16), N)])); continue
        if x.op == "dw" and x.bits != "a8_w8_a8" and x.k in (1, 3): x = dense(x, x.c)
        if x.op == "conv" and x.groups > 1 and len(x.inp) == 1:
            y = dense(x, x.groups); x = y if fits(y) else x
        q = [x]
        if x.op == "fc" and w > 1 and w <= -(-x.o // 8): q = split(x, w)
        elif x.op == "conv" and len(x.inp) == 1 and x.o > 8 and x.groups == 1:
            p = w
            while p <= min(64, -(-x.o // 8)) and not all(any(True for _ in LY.variants(y)) for y in (split(x, p)[:p] if p > 1 else [x])): p += 1
            if 1 < p <= min(64, -(-x.o // 8)): q = split(x, p)
        elif x.op == "conv" and len(x.inp) == 2 and x.o > 8 and (w > 1 or not fits(x)):
            p = next((p for p in range(max(2, w), min(64, -(-x.o // 8)) + 1) if all(fits(y) for y in split(x, p)[:p])), 0)
            if p: q = fused(x, p, N)
        elif x.op == "conv" and x.groups > 1: q = grouped(x, x.groups, N)
        elif x.op == "feature_shuffle" and x.groups > 1: q = [clone(select(N[x.inp[0]], x.name, shuffle(x, x.groups)), full=x.full, orig=x.orig, out=x.out)]
        for i, y in enumerate(q):
            if y is not x and isinstance(want.get(y.name), str): todo.extendleft(reversed(q[i:])); break
            N[y.name] = y
    seen = {}; ren = {}   # concats of the same two tensors are made once (dense blocks: every concat repeats the chain of the one before)
    for k in list(N):
        x = N[k]; x.inp = [ren.get(a, a) for a in x.inp]
        if x.op != "concat": continue
        q = (tuple(x.inp), x.bits)
        if q in seen and k not in keep: ren[k] = seen[q]; del N[k]
        elif q in seen and seen[q] not in keep and "__c" in seen[q]: pass
        else: seen[q] = k
    for k in list(N):   # the same tensor twice into one layer hangs on the chip: the second one is a copy
        x = N[k]
        if len(x.inp) == 2 and x.inp[0] == x.inp[1]:
            s_ = select(N[x.inp[0]], k + "__d", range(N[x.inp[0]].o)); x.inp = [x.inp[0], s_.name]; L = list(N.items()); at = [a for a, _ in L].index(k); L[at:at] = [(s_.name, s_)]; N = collections.OrderedDict(L)
    direct(N)
    mm.heads(N, want); att.fold(N); packed(N)
    while True:   # layers nobody reads (their readers were replaced)
        used = {a for y in N.values() for a in y.inp}; dead = [k for k, y in N.items() if k not in used and y.op != "output_layer"]
        if not dead: break
        for k in dead: del N[k]
    lost(net, N)
    for k, y in N.items():   # channel counts must still agree after all rewriting
        if y.op in ("concat", "concatw", "glue", "pcat", "bcast"):   # made by cloning a conv: its notes about the channels it reads are not about this layer (cases 231, 452, 515)
            for f in ("c8", "c0"): y.__dict__.pop(f, None)
        have = [N[a].o for a in y.inp]; need = [y.m["need"]] if getattr(y, "m", None) and "need" in y.m else list(y.cs) if y.op in ("concat", "concatw", "ew_add") or len(y.inp) > 1 else [y.c]
        if y.op in ("gap", "kpool", "bcast") and getattr(y, "sd", None): need = have   # a piece reads some channels of the map (cutgap)
        if hasattr(y, "c8"): need = [y.c8]   # onnxop.py: padded with factor 0
        for j, c in getattr(y, "c0", {}).items():   # a piece never reads behind the last channel of its input
            if c and j < len(have) and c + y.cs[j] > max(have[j], LY.up(have[j], 8)): raise LY.Unsupported(f"layer {k}: reads channels {c} .. {c + y.cs[j] - 1} of {have[j]}")
        if hasattr(y, "c0"): have = [y.cs[j] if j in y.c0 else h for j, h in enumerate(have)]
        if getattr(y, "ex", None) and y.op == "conv": need = [have[0]] if have[0] >= y.ex["C"] + y.ex["at"] + y.o else [y.ex["C"] + y.ex["at"] + y.o]   # reads the join of both inputs, every piece its own channels of the second
        if y.op not in ("input_layer", "output_layer") and have != need: raise LY.Unsupported(f"layer {k}: inputs have {have} channels, expected {need}")
    GLUE and joined(N); readers(N); parks(net, N); relays(N); net.L = fanout(N, want); n = collections.Counter(a for y in net.L.values() for a in links(y) if net.L[a].op not in ("input_layer", "glue"))
    if n and max(n.values()) > FAN: raise LY.Unsupported(f"layer {max(n, key=n.get)}: {max(n.values())} readers, at most {FAN}")
    return net
