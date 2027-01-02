"""plan.py: form of every layer for a wanted speed, chosen over a table of all legal forms instead of a greedy search.
 forms(layer) -> table [(want, pieces, axis, ...)] with the steps of the slowest piece for every number of subclusters (steps of the real program, layers.cost)
 plan(net, T)  -> wants so that every layer needs at most T steps, least units, and the pieces of neighbouring layers can be wired (beam search over the layers in order)
 fast(har, out) -> compiles the fastest plan that can be placed.   python plan.py IN.har OUT.hef"""
import copy, fastmemo; import wcol, sys, os, json, time, math, collections, re, multiprocessing as mp; ARGV = list(sys.argv)
import owncc, front, legal, layers as LY, glue, part; from front import Unsupported
up = lambda a, b: -(-a // b); cols = owncc.cols
LCU, SCU, MEM = int(os.environ.get("OWN_LCU", 124)), 500, 940
def buf(S, n=8, host=False):
    if up(n * S, 4096) > 22: n = max(2, 22 * 4096 // S)   # very wide rows (windows of a 16-bit 5x5 / 7x7): the real buffers hold 2 or 3 rows, 8 are out of reach
    return dict(n=n, p=False, f="cons", b=up(n * S, 4096), u=S, S=S, host=host, need=n)
SRC = {}   # id(list of layers) -> layers that write the shared buffer, for strips in groups (legal.groups)
class Form:
    """w = value for want, p = list of pieces (layers), axis, opt[i] = [(steps, nsc)] per piece, extra layers (joins) if the readers need one buffer"""
    def __init__(s, w, p, axis, opt): s.w, s.p, s.axis, s.opt = w, p, axis, opt; s.src = SRC.get(id(p), p); s.m = (sum("x0" in (getattr(y, "sd", None) or {}) for y in p) or sum("__s" in y.name for y in p) or sum(y.op == "gap" for y in p)) if s.src is not p else len(p); s.n = len(s.src); e = cols(p[0]); z = [up(y.wo, e) if axis == "w" else owncc.chn(y, e) for y in s.src]; s.off = [sum(z[:i]) for i in range(len(z) + 1)]; s.best = max(o[-1][0] for o in opt)
    def w3(s, T):
        """32 KB blocks of the 16-bit weights that do not fit into the subclusters, per piece"""
        r = []
        for y, o in zip(s.p, s.opt):
            n = next((n for c, n in o if c <= T), 1); b = y.c * y.k ** 2 * up(y.o, 4) * 4 * 2 if y.op == "conv" and y.bits == "a16_w16_a16" and y.groups == 1 else 0; r.append(n * max(0, up(up(b, n) - 16256, 0x8000)) if b > n * 0x4000 else 0)
        return r
    def sc(s, T): return sum(next((n for c, n in o if c <= T), 99) for o in s.opt)
def pieces(x, w):
    """the layers form w turns x into (without the glue layer) and its axis"""
    if w == 1: return [x], None
    if isinstance(w, str) and "+" in w:
        a, b = w.split("+")
        if re.fullmatch(r"s\d+", a):   # outputs and width (RULES 357): the reader sees the joined pieces
            q = legal.grid(x, int(a[1:]), b); g = q[-1]; M = {y.name: y for y in q}; p = [y for y in q if re.search(r"__s\d+__w\d+$", y.name)]; GL.update({y.name: y for y in q if y.op == "glue"}); SRC[id(p)] = [M[z] for z in g.inp]; KEEP.append(p); return p, "c"
        if a == "dense": return pieces(legal.dense(x, x.c), int(b) if b.isdigit() else b)
        if a[:3] == "cut" and b[0] == "w" and b[-1] == "j":   # 16-bit depthwise: groups of channels, each in strips with one shared buffer (RULES 268)
            p, e = [], []
            for y in pieces(x.dw0, a)[0]: q, _ = pieces(legal.dense(y, y.c), b); p += q; e += SRC[id(q)]
            SRC[id(p)] = e; KEEP.append(p); return p, "c"
        q, ax = pieces(x, a); return [legal.dense(y, y.c) for y in q], ax
    if w == "dense": return [legal.dense(x, x.c)], None
    q = (legal.cutdn if x.op == "activation" else legal.cutcalcw)(x, int(w[1:])) if isinstance(w, str) and re.fullmatch(r"k\d+", w) else (legal.cutglidew(x, int(w[2:])) if w[1] == "w" else legal.cutglide(x, int(w[1:]))) if isinstance(w, str) and re.fullmatch(r"gw?\d+", w) else legal.cutlane(x, int(w[4:]), {}) if isinstance(w, str) and w.startswith("lane") else legal.splitw(x, int(w[1:].rstrip("j")), w[-1] == "j") if isinstance(w, str) and w[0] == "w" else legal.splitcj(x, int(w[1:-1])) if isinstance(w, str) and re.fullmatch(r"c\d+j", w) else legal.cutgap(x, int(w[3:])) if x.op == "gap" else legal.cutdw(x, int(w[3:]), {}) if isinstance(w, str) else legal.fused(x, w, {}) if len(x.inp) > 1 else legal.split(x, w)
    if q[-1].op != "glue" and isinstance(w, str) and w[-1] == "j": p = [y for y in q if y.op != "glue"]; SRC[id(p)] = [q[-1]]; KEEP.append(p); GL.update({y.name: y for y in q if y.op == "glue" or x.bits == "a8_w8_a8"}); return p, None
    if x.op == "gap": SRC[id(q)] = [q[-1]]; KEEP.append(q); GL.update({y.name: y for y in q}); return q, None   # pieces of a global pool + the joins of their small results
    if q[-1].op != "glue": return q, None
    p = [y for y in q if y.op != "glue"]
    if any("__z" in y.name for y in p): r = {y.name: y for y in p}; SRC[id(p)] = [r[a] for a in q[-1].inp]; KEEP.append(p); GL.update({y.name: y for y in q[:-1] if y.op == "glue"})
    return p, q[-1].axis
DWG = os.environ.get("OWN_DWG", "1") != "0"; KEEP = []; GL = {}; LANES = os.environ.get("OWN_LANES", "1") != "0"; GLIDE = os.environ.get("OWN_GLIDE", "1") != "0"
class Table:
    def __init__(s, net): s.net = net; s.F = {}; s.C = {}
    def opts(s, y):
        """[(steps, subclusters)] of one piece, fewer steps with more subclusters"""
        I = []
        for j, a in enumerate(y.inp):
            z = s.net.L.get(a) or GL[a]; h = z.op == "input_layer"; e = 8 if h else cols(z); W = up(z.wo, e); S = W * z.o if h else W * up(z.o, e) * e; S += S % 2 if h else 0; I.append(dict(buf(S, wcol.reach(y) + 3 if wcol.lanes(y) else 8, host=h), u=S if owncc.coff(y, j) is None else W * up(y.cs[j], e) * e))
        key = (y.op, y.k, y.s, y.h, y.w, y.c, y.ho, y.wo, y.o, y.bits, wcol.lanes(y), wcol.slid(y), repr(getattr(y, "ex", None)), repr(sorted((getattr(y, "sd", None) or {}).items())), tuple((b["S"], b["u"], b["host"]) for b in I), y.name.split("__")[0])
        if key not in s.C: s.C[key] = fastmemo.forms(y, I, lambda: s.opts_(y, I))
        return s.C[key]
    def opts_(s, y, I):
        best = {}
        for cy, n, v in sorted(LY.variants(y), key=lambda z: (z[1], z[0])):
            if any(q <= cy for m, q in best.items() if m <= n): continue
            for rows in (16,) if wcol.lanes(y) else (8, 3, 2) if y.op == "wwin" else (2 * y.m["k"],) if y.op == "wmov" else (8,):
                try: c, w = LY.cost(y, I, [buf(LY.stride(y, False, n, v), rows)], n, v)
                except Exception as e: c, w = None, repr(e)
                if not w: break
            if not w and not any(q <= c for m, q in best.items() if m <= n): best[n] = c
        return [(best[n], n) for n in sorted(best)]
    def join(s, x, f):
        """(steps of the slowest layer, number of layers) of the layers that write the pieces of form f into one buffer"""
        if not hasattr(f, "j"):
            try: z = [s.net.L, {y.name: y for y in (*f.p, *f.src)}]; M = {**z[0], **z[1]}; q = legal.unglue(legal.glued(x, f.src, f.axis), M); M.update({y.name: y for y in q}); old = s.net.L; s.net.L = M; q = [y for y in q if y.op != "glue"]; o = [s.opts(y) for y in q]; s.net.L = old; f.j = (max(a[-1][0] for a in o), len(q)) if all(o) else (1 << 40, 0)
            except (Unsupported, KeyError, AssertionError): f.j = 1 << 40, 0
        return f.j
    def forms(s, k):
        if k in s.F: return s.F[k]
        x = s.net.L[k]; W = up(x.wo, cols(x)); O = up(x.o, 8); w8 = [p for p in range(2, min(W, 16) + 1) if up(W, p) < up(W, p - 1)]; s8 = [p for p in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16) if p <= O and up(O, p) < up(O, p - 1)]; R = [1]
        if x.op == "conv": R += [f"w{p}" for p in w8] + s8 + ([f"w{p}j" for p in w8 if p <= 6 or x.bits == "a16_w16_a16" and p < 16] if x.bits == "a16_w16_a16" and x.k == 3 and legal.plain3(x) or x.bits == "a8_w8_a8" and (any(y.op == "concat" and k in y.inp for y in s.net.L.values()) or sum(k in y.inp for y in s.net.L.values()) >= 3) else []) + [f"c{p}j" for p in s8 if p <= (6 if x.bits == "a16_w16_a16" else 8) and (x.bits == "a16_w16_a16" or len(x.inp) == 1)]
        gx = legal.clone(x, g=None, geo0=x.geo1) if getattr(x, "geo1", None) else x   # a window with a learned program (5x5, 7x7): the gliding forms start from the layer before that choice
        if x.op == "conv" and GLIDE and wcol.canglide(gx) and (getattr(gx, "geo", None) or getattr(gx, "geo0", None)): R += [f"g{p}" for p in [1] + s8] + [f"gw{p}" for p in w8]   # calculated, window gliding over the strips (slide8.py)
        if x.op == "conv" and CALCW and (x.o <= 32 or x.bits == "a8_w8_a16") and wcol.cancalcw(x): R += [f"k{p}" for p in (2, 3, 4, 8) if p <= up(x.wo, 4 if x.bits == "a16_w16_a16" else 8)]   # few outputs = few units = waiting for the results to be written: pieces along the width (RULES 255)
        if x.op == "conv" and (x.bits == "a8_w8_a8" or x.bits == "a16_w16_a16" and x.k == 3 and legal.plain3(x)) and len(x.inp) == 1 and x.k > 1 and "__" not in k and os.environ.get("OWN_GRID", "1") != "0": R += [f"s{n}+{g}{p}j" for n in (2, 3, 4, 6, 8) if n <= O for p in (2, 3, 4) if p <= min(W, 6) and n * p <= 16 for g in (("w", "gw") if x.bits == "a8_w8_a8" else ("w",))]   # by outputs AND along the width (RULES 357)
        if getattr(x, "ex", None): R = [z for z in R if str(z)[0] == "g"]   # second input behind the centre of the window: only the gliding forms
        if DWG and getattr(x, "dw0", None) is not None and x.dw0.c == x.c == x.o and "__" not in k: R += [f"cut{p}+w{q}j" for p in s8 if x.c % (8 * p) == 0 and up(O, p) <= 4 for q in w8]
        if x.op == "dw":
            R += [f"cut{p}" for p in s8] + ([f"lane{p}" for p in [1] + s8 + [p for p in (4, 6, 8, 12, 16) if O < p <= 2 * O and x.c % p == 0 and x.bits == "a8_w8_a8"]] if LANES and (wcol.canlane(x) or x.op == "dw" and k in WIDE) else [])
            if x.k == 3 and x.bits == "a8_w8_a8": R += [f"w{p}" for p in w8] + ["dense"] * (x.c <= 128) + [f"dense+w{p}" for p in w8 if x.c <= 128] + [f"cut{p}+dense" for p in s8]
        elif x.op == "gap": R += [f"cut{p}" for p in s8 if p <= 8]
        elif x.op == "activation" and (x.o >= 16 or CALCW): R += [f"cut{p}" for p in s8 if p <= 8 and x.o % 8 == 0]; R += [f"k{p}" for p in (2, 3, 4, 8) if p <= up(x.wo, 8) and x.bits == "a16_w16_a8"] if CALCW else []   # change of precision: one controller works 2.25 steps per pixel (16 -> 8 bit), the channels do not depend on each other
        elif x.op in ("maxpool", "avgpool") or x.op == "resize" and x.c == x.o: R += [f"cut{p}" for p in s8]
        elif x.op == "ew_add" and x.bits == "a8_w8_a8" and x.o > (15 if ADDCUT else 1024): R += [f"cut{p}" for p in s8 if x.o <= 1024 * p and (p <= 4 or x.o > 1024)]   # an add of pieces + pieces has more than 7 inputs: cut like its sources, every part reads its own (RULES 255)
        elif legal.chancut(x): R += [f"cut{p}" for p in s8 if p <= 8]   # d2s, 16-bit multiply, subtract: one unit wide, the slowest layers of hard_convT_8 and hard_layernorm_8 (RULES 264)
        F = []
        for w in R:
            try: p, ax = pieces(gx if str(w)[0] == "g" else x, w); o = [s.opts(y) for y in p]
            except (Unsupported, KeyError, AssertionError): continue
            if all(o): F.append(Form(w, p, ax, o))
        if x.op == "conv" and x.k == 3 and x.s == 2 and x.bits == "a8_w8_a8" and k not in legal.NOGLUE:   # with joining layers the edge pieces are 2 strips wide (legal.splitw, RULES 305): other pieces, other steps
            s.E = getattr(s, "E", {}); legal.NOGLUE.add(k)
            try:
                for f in F:
                    if re.fullmatch(r"w\d+", str(f.w)):
                        try: p, ax = pieces(x, f.w); o = [s.opts(y) for y in p]
                        except (Unsupported, KeyError, AssertionError): continue
                        if all(o) and [y.wo for y in p] != [y.wo for y in f.p]: s.E[k, f.w] = Form(f.w, p, ax, o)
            finally: legal.NOGLUE.discard(k)
        s.F[k] = F; return F
def need(src, f, i, j):
    """pieces of form src which piece i of form f reads on input j"""
    y = f.p[i]; n = src.n
    if n == 1: return [0]
    sd = getattr(y, "sd", None) or {}; a, b = 0, 1 << 30
    if src.axis == "c" and owncc.coff(y, j) is not None: a = owncc.coff(y, j); b = a + y.cs[j]
    elif src.axis == "w" and "x0" in sd: a = sd["x0"] if j == 0 else sd["v0"]; b = (sd.get("xe") or sd["v0"] * y.s + up(y.w, cols(y)) + (y.k > 1)) if j == 0 else a + up(y.wo, cols(y))
    return [q for q in range(n) if src.off[q] < b and src.off[q + 1] > a]
def one(f):
    """form f as its readers see it behind joining layers: one buffer"""
    if not f.axis: return f
    if not hasattr(f, "one"): f.one = copy.copy(f); f.one.n, f.one.axis, f.one.off = 1, None, [0, f.off[-1]]
    return f.one
BEST = [1 << 60]   # fastest plan of the starting points tried so far (bound for the next ones)
TRIM = os.environ.get('OWN_TRIM', '1') != '0'
JOINX = set()   # tensors whose reader could not reach all their pieces: they may get joining layers too (RULES 258)
JOINS = os.environ.get("OWN_JOINS", "1") != "0"; CALCW = os.environ.get("OWN_CALCW", "1") != "0"; ADDCUT = os.environ.get("OWN_ADDCUT", "1") != "0"
def joined(f):
    if not hasattr(f, "jo"): one(f); f.jo = copy.copy(f); f.jo.joined = 1
    return f.jo
def plan(tab, T, beam=60, base={}):
    """{layer: want} or Unsupported with the layer that stops it"""
    N = tab.net.L; K = [k for k, x in N.items() if x.op not in ("input_layer", "output_layer")]; last = {}
    for i, k in enumerate(K):
        for a in N[k].inp: last[a] = i
    B = [(0., {}, {}, (0, 0, 0))]; far = None   # cost, form of every layer, readers per piece, units
    for i, k in enumerate(K):
        x = N[k]
        if x.op == "glue":   # pieces made by legal.run itself: they stay whole
            q = [N[a] for a in x.inp]; f = Form(1, q, x.axis, [[(0, 0)]] * len(q)); f.n = len(q)
            B = [(c0, {**sel, k: f}, rd, u) for c0, sel, rd, u in B if all(sel[a].n == 1 for a in x.inp)]
            if not B: raise Unsupported(f"{k}: a piece of a joined tensor is split")
            continue
        F = [f for f in tab.forms(k) if f.best <= T]; F = [f for f in F if not (f.axis and f.n > 4 and sum(f.w3(T)) > 100)] or F   # 5 pieces or more stand in the cluster of their reader
        if JOINS and x.op in ("conv", "dw") and k not in legal.NOGLUE and (k in JOINX or sum(k in y.inp for y in N.values()) > 1 or any(k in y.inp and y.op in ('concat', 'glue') for y in N.values())): F = F + [joined(getattr(tab, "E", {}).get((k, f.w), f)) for f in F if f.axis]   # several readers: pieces with joining layers behind them are one more choice
        if not F: raise Unsupported(f"{k}: fastest form has {min((f.best for f in tab.forms(k)), default=None)} steps")
        E = []; why = collections.Counter()
        for c0, sel, rd, u in B:
            for f in F:
                r = dict(rd); ok = True; blk = 0; join = 0; fan = 0; nin = [0] * f.m
                for j, a in enumerate(x.inp):
                    if N[a].op == "input_layer": blk += f.m * 2; [nin.__setitem__(q, nin[q] + 1) for q in range(f.m)]; fan += max(0, up(f.m - 4, 3)) if f.m > 4 else 0; continue
                    s = one(sel[a]) if a in legal.NOGLUE or getattr(sel[a], 'joined', 0) else sel[a]; e = cols(N[a]); unit = up(N[a].o, 8) * 8 if s.axis == "w" else up(N[a].wo, e); rows = (x.k + x.s + 2 if x.k > 1 else 3)
                    if x.op in ("concat",) and s.axis == "w": ok = False; why["concat of width pieces"] += 1; break
                    cnt = list(r.get(a, (0,) * s.n))
                    for q in range(f.m):
                        z = need(s, f, q, j); nin[q] += len(z)
                        for m in z: cnt[m] += 1; blk += max(1, up((s.off[m + 1] - s.off[m]) * unit * rows, 4096))
                    r[a] = tuple(cnt)
                    if max(cnt) > 4 and (e == 4 and (s.n == 1 or N[a].op == "glue") or e == 8 and s.n == 1 and N[a].op != "glue"): fan += up(max(cnt) - 4, 3) + (N[a].op == "glue"); r[a] = (4,) * s.n; continue   # legal.fanout: later readers get copies
                    if max(cnt) > 4: ok = False; why["fan"] += 1; break
                for a in x.inp if ok else ():   # pieces side by side for several readers: reach of the APUs
                    if N[a].op != "input_layer" and sel[a].axis and a not in legal.NOGLUE and not getattr(sel[a], 'joined', 0):
                        U = r.get(("U", a), ()) + tuple(tuple(need(sel[a], f, q, x.inp.index(a))) for q in range(f.m)); pp = max(map(len, U)); sh = max(sum(i in u and len(u) == pp for u in U) for i in range(sel[a].n)); r["U", a] = tuple(sorted(U))   # the copies for ALL reading layers come from the same output unit (as in owncc.glay), not only those of this layer
                        if pp > 1 and (pp > 4 and sh > 1 or not glue.space(pp, sh)): ok = False; why["reach"] += 1
                if ok and max(nin) > 7: ok = False; why["inputs"] += 1
                if not ok: continue
                jl = 0
                if f.axis and (k in legal.NOGLUE or getattr(f, 'joined', 0) or any(N[y].op not in legal.GR for y in N if k in N[y].inp)):   # joining layers in front of a reader that needs one buffer
                    jc, jl = tab.join(x, f)
                    if jc > T: why["output"] += 1; continue
                v = (u[0] + len(f.p) + jl + fan, u[1] + f.sc(T) + jl + fan, u[2] + blk + 2 * jl + 4 * fan + sum(f.w3(T)))
                if v[0] > LCU or v[1] > SCU or v[2] > MEM: why["units"] += 1; continue
                E.append((v[0] / LCU + v[1] / SCU + v[2] / MEM, {**sel, k: f}, r, v))
        if not E: raise Unsupported(f"{k}: {dict(why)}")
        best = {}; live = [a for a in K[:i + 1] if last.get(a, -1) > i]
        for z in sorted(E, key=lambda z: z[0]):
            q = tuple((z[1][a].w, getattr(z[1][a], 'joined', 0), z[2].get(a), z[2].get(("U", a))) for a in live)
            if q not in best: best[q] = z
        B = sorted(best.values(), key=lambda z: z[0])[:beam]
    return {**{k: f.w for k, f in B[0][1].items() if f.w != 1 and N[k].op != "glue"}, **{k + ":join": 1 for k, f in B[0][1].items() if getattr(f, "joined", 0)}}, B[0][3]
def lift(tab, w):
    """wishes for pieces legal.run made itself (X__s0, X__s1 ..) -> one wish for the layer X: a wish for such a piece is never read"""
    r = {}
    for k, v in w.items():
        m = re.fullmatch(r"(.+)__s\d+", k); n = sum(bool(re.fullmatch(re.escape(m[1]) + r"__s\d+", z)) for z in tab.net.L) if m else 0
        if m and m[1] not in w and isinstance(v, int): r[m[1]] = max(r.get(m[1], 0), n * v)
        else: r[k] = v
    return r
NOROOM = re.compile(r"glued tensor ([\w/.]+): (?:more than 22 blocks|\d+ readers of \d+ pieces)")
def toolong(c, e):
    """glued tensors of c that need more than 22 blocks, or more copies than the output units reach"""
    q = set(NOROOM.findall(str(e)))
    for g in getattr(c, "glue", {}):
        try: c.glay(g, {})
        except Unsupported as x: q |= set(NOROOM.findall(str(x)))
        except (KeyError, AttributeError, IndexError): pass
    return q
def search1(net, log=lambda *a: None, step=1.05, base={}):
    keep = set(legal.NOGLUE)
    try:
        for _ in range(40):
            r = search2(net, log, step, base)
            if r is not None: return r
        return []
    finally: legal.NOGLUE.clear(); legal.NOGLUE.update(keep)
def search2(net, log=lambda *a: None, step=1.05, base={}):
    """[(steps of the slowest layer after the real allocation, subclusters, budget, wants)] fastest first"""
    tab = Table(legal.run(front.L_(**net.__dict__), base)); K = [k for k, x in tab.net.L.items() if x.op not in ("input_layer", "output_layer", "glue")]
    lo = [min((f.best for f in tab.forms(k)), default=None) for k in K]; hi = [next((f.best for f in tab.forms(k) if f.w == 1), 0) for k in K]
    if None in lo: raise Unsupported("no form of layer " + K[lo.index(None)])
    T = max(lo); R = {}; seen = set(); stop = last_ = None; same = 0
    if TRIM and T >= 1.25 * BEST[0]: raise Unsupported(f"cannot beat the best plan: {T} steps at least")   # no form of the slowest layer is fast enough
    T = max(T, FLOOR[0])
    while 1:
        if TRIM and (T > 2 * BEST[0] or len(R) >= 10 and T > 2 * min(R)[0]): break   # slower targets only give more plans to fall back to
        try:
            c = None; keep = set(legal.NOGLUE); w, u = plan(tab, T); w = {**base, **{k: f"skip+{v}" if base.get(k) == "skip" else v for k, v in lift(tab, w).items()}, **{a + ":join": 1 for a in sorted(legal.NOGLUE)}}; key = json.dumps(w, sort_keys=True)
            if key not in seen:
                seen.add(key); c = owncc.C(net, want=w)
                if c.why: raise Unsupported("; ".join(c.why))
                m = c.modes()
                for b in (400, u[1] + 24, u[1]):
                    v = c.alloc(m, b); n = sum(z[0] for z in v.values()); r = (c.bottleneck[1], n)
                    if r not in R: R[r] = (*r, b, w); log("plan", round(T), *r, c.bottleneck[0], w)
            legal.NOGLUE.clear(); legal.NOGLUE.update(keep)
        except (Unsupported, KeyError) as e:
            legal.NOGLUE.clear(); legal.NOGLUE.update(keep)
            log("no", round(T), str(e)[:100]); stop = str(e); mx = re.match(r"(\S+): \{.*'(reach|fan|inputs)'", stop)
            if mx and mx[1] in tab.net.L and os.environ.get("OWN_JOINX", "1") != "0":
                nw = {a for a in tab.net.L[mx[1]].inp if a in tab.net.L and tab.net.L[a].op in ("conv", "dw")} - JOINX - legal.NOGLUE
                if nw: JOINX.update(nw); log("joining layers allowed behind", sorted(nw)); continue   # the same target again
            q = q = toolong(c, e) - legal.NOGLUE if NOROOM.search(str(e)) else ()
            m_ = re.match(r"['\"]?(\S+): a piece of a joined tensor is split", str(e))   # a joined tensor inside a joined tensor: the outer one gets a joining layer, before every plan was given up
            if m_: q = {m_[1]} - legal.NOGLUE
            if q and len(legal.NOGLUE) < 40: legal.NOGLUE.update(q); log("joining layers for", sorted(q)); return None   # these tensors get joining layers, as owncc.fit does; look again
        mg = re.match(r"(\S+): \{.*'(reach|fan|inputs)'", stop or "") if not R else None
        same = same + 1 if mg and mg[1] == last_ else 0; last_ = mg and mg[1]
        if mg and (same >= 4 or T >= max(hi + lo)) and mg[1] in tab.net.L:   # a tensor that is in pieces from the start (weights of one layer do not fit into 64 units) with more readers than its blocks serve: no target helps, a joining layer does
            q = {a for a in tab.net.L[mg[1]].inp if a in tab.net.L and tab.net.L[a].op == "glue"} - legal.NOGLUE
            if q and len(legal.NOGLUE) < 40: legal.NOGLUE.update(q); log("joining layers behind pieces", sorted(q)); return None
        top = max(hi + lo) * (1 if R else 6)   # no plan yet: go on; a slower target needs fewer units, readers and reach (res_m_8, dws_m_mix, det_m_16: no plan before)
        if T >= top: break
        T = min(T * (step if T < max(hi + lo) else max(step, 1.1)), top)
    m_ = re.match(r"(\S+): \{.*'(reach|fan|inputs)'", stop or "")
    if not R and m_ and m_[1] in tab.net.L:   # row-lane layers come in many pieces (16 KB of weights each); a reader takes at most 6: joining layers behind them
        q = {a for a in tab.net.L[m_[1]].inp if base.get(a) in ("whole", "whole!")} - legal.NOGLUE
        if q and len(legal.NOGLUE) < 40: legal.NOGLUE.update(q); log("joining layers behind", sorted(q)); return None
    return sorted(R.values(), key=lambda z: (z[0], z[1]))
def _acall(b): return _A(b)
FLOOR = [0]   # no faster targets than this (fast: every plan of the first list was refused)
WIDE = set()   # 16-bit depthwise layers of more than 64 channels that stay whole until the planner has chosen the number of their row-lane pieces (RULES 338)
FREE16 = [True, False]   # [may 16-bit depthwise layers stay whole for the row lanes, was there one]
def search(net, log=lambda *a: None, step=1.05):
    """search_ with and without row lanes for 16-bit depthwise layers: the lanes leave no room for pieces along the width, which can be four times faster (dws_t_mix 311,817 / 73,154 steps, RULES 311)"""
    FREE16[:] = [True, False]; S = search_(net, log, step)
    if not FREE16[1]: return S
    log("again, 16-bit depthwise layers in pieces"); FREE16[0] = False
    try: S2 = search_(net, log, step)
    except (Unsupported, KeyError, AssertionError, IndexError) as e: log("no second list:", str(e)[:100]); S2 = []
    finally: FREE16[0] = True
    seen = set(); return [z for z in sorted([*S, *S2], key=lambda z: (z[0], z[1])) if not ((k := json.dumps(z[3], sort_keys=True)) in seen or seen.add(k))]
def relay(net, pre, T=0):
    """{"A>K:relay": n, "A:join": 1}: skip connections whose short branch has to store more than one output unit reaches (22 blocks): 1.5 x the rows the long branch is behind (owncc.lag) (RULES 326)"""
    import types, legal
    try: n = legal.run(front.L_(**net.__dict__), {k: v for k, v in pre.items()}); q = types.SimpleNamespace(net=n); owncc.C.lag(q)
    except (Unsupported, KeyError, AssertionError, IndexError, ValueError, AttributeError): return {}
    o = {}; P_ = []
    for e, d in q.extra.items():
        if len(e) != 2: continue
        k = e[0]; x = n.L[n.L[k].inp[e[1]]]; a = x.name
        if "__" in a or a not in net.L or k.split("__")[0] not in net.L or x.op in ("input_layer", "glue"): continue
        w = 4 if x.bits[-3:] == "a16" else 8; b = up(int(4 + 1.5 * d) * up(x.wo, w) * up(x.o, 8 // w) * (8 // w), 4096)
        if b > 21 and (b > 84 or w == 4):   # too long for copies on the chip, or 16 bit: wait in the PC (RULES 332)
            if x.o % w == 0 and up(x.wo, w) * 8 * x.o % 512 == 0: P_.append((up(int(3 + 1.1 * d) * up(x.wo, w) * up(x.o, 8 // w) * (8 // w), 4096), x.ho * up(x.wo, w) * 8 * x.o, f"{a}>{k.split('__')[0]}", math.ceil(1.5 * d) + 4)); o[a + ":join"] = 1
            continue
        if w == 4 or x.o % 8 or x.o < 16: continue
        if 21 < b <= 84: o[f"{a}>{k.split('__')[0]}:relay"] = up(b, 21) - 1; o[a + ":join"] = 1   # a copy reads one normal buffer
    use = 0; P_.sort()   # both directions of the link share 3.9 GB/s (RULES 333) at 400 MHz: while it would be slower than the plan, the smallest waits stay on the chip, up to half of its 1,024 blocks
    while P_ and 2 * sum(z[1] for z in P_) * 400 / 3900 > T and use + P_[0][0] <= 500: b, _, e, _ = P_.pop(0); use += b; o[e + ":relay"] = up(b, 10)   # short rings: two of them have to lie within the reach of one unit (22 blocks)
    for _, _, e, n in P_: o[e + ":park"] = n
    return o
def lanes(net):
    """{layer: "laneP"}: 16-bit depthwise layers of more than 64 channels in row lanes, in as few pieces as the weight memory allows; written as a dense conv they take one layer controller per 64 channels (RULES 338)"""
    o = {}
    for k, x in net.L.items():
        if x.op != "dw" or x.bits != "a16_w16_a16" or x.c <= 64 or x.c % 8: continue
        for p in (1, 2, 3, 4, 6, 8):
            try: legal.cutlane(x, p, net.L); o[k] = f"lane{p}"; break
            except (Unsupported, KeyError, AssertionError, IndexError, ValueError): pass
    return o
def search_(net, log=lambda *a: None, step=1.05):
    """search1, then again with the slowest 16-bit 3x3 convs in window form ("k:win" = pieces along the width; the plain form works through one strip after the other, which more units do not help)"""
    R = {}; err = None; pre = {}; JOINX.clear(); BEST[0] = 1 << 60
    try:   # layers the library cannot write as they are (an 8 -> 16 bit add of 112 columns): the exact rewrites the plain form finds
        keep = set(legal.NOGLUE)
        for _ in range(9):
            c = None
            try: c = owncc.C(net); c.modes(); break
            except Unsupported as e:
                q = toolong(c, e) - legal.NOGLUE
                if not q: raise
                legal.NOGLUE.update(q)
        pre = {k: v for k, v in c.want.items() if isinstance(v, str)}
        if LANES:   # a depthwise layer the row lanes can write stays whole: no forced rewrite, no detour through helper layers; the planner chooses its form
            tb = Table(net); free = {k for k, x in net.L.items() if x.op == "dw" and wcol.canlane(x) and (getattr(x, "geo", None) or FREE16[0] and x.bits == "a16_w16_a16" or any(z.split("__")[0] == k for z in pre)) and tb.forms(k)}
            FREE16[1] |= any(net.L[k].bits == "a16_w16_a16" for k in free)
            pre = {**{k: v for k, v in pre.items() if k.split("__")[0] not in free}, **{k: "whole" for k in free}}
        try:   # a conv whose weights do not fit into one layer is cut by outputs before the planner sees it, so that it was never offered the faster cut by outputs AND width (largek_l_8 conv9: 1,697,448 / 947,656 steps, RULES 361)
            t_ = Table(legal.run(front.L_(**net.__dict__), pre)); u_ = Table(net); pre.update({k: "whole" for k, x in net.L.items() if x.op == "conv" and x.k > 1 and x.bits == "a8_w8_a8" and len(x.inp) == 1 and k not in pre and k + "__s0" in t_.net.L and not any(f.w == 1 for f in u_.forms(k)) and min((f.best for f in u_.forms(k)), default=1 << 40) <= 1.1 * max(min((f.best for f in t_.forms(y)), default=1 << 40) for y in t_.net.L if y.startswith(k + "__s"))})
        except (Unsupported, KeyError, AssertionError, IndexError) as e: log("large convs:", str(e)[:100])
        if pre: log("rewrites", pre)
    except (Unsupported, KeyError, AssertionError) as e: log("plain form:", str(e)[:100])
    finally: legal.NOGLUE.clear(); legal.NOGLUE.update(keep)
    try:   # conv 3x3 + second input whose weights do not fit into the units (256 -> 256 channels): no form at all, the second input becomes part of the first one (exact, legal.unfuse)
        tb = Table(legal.run(front.L_(**net.__dict__), pre)); no = {re.sub(r"__s\d+$", "", k) for k, x in tb.net.L.items() if x.op == "conv" and len(x.inp) == 2 and x.k == 3 and not tb.forms(k)}
        no = {k for k in no if k in net.L and k not in pre}
        old_ = {re.sub(r"__s\d+$", "", k) for k, v in pre.items() if v == "unfuse"} & set(net.L)   # the plain form had to take them apart
        for k in sorted(no | old_):   # pieces along the width first: a strip less per piece, then the native second input can be written (RULES 258)
            if os.environ.get("OWN_FULLSTRIP", "1") == "0": break
            z_ = []
            for p in range(2, min(6, up(net.L[k].wo, 8)) + 1):
                try: tb = Table(legal.run(front.L_(**net.__dict__), {**{a_: v for a_, v in pre.items() if a_.split("__")[0] != k}, k: f"w{p}"})); b_ = [min((f.best for f in tb.forms(y)), default=1 << 40) for y, x in tb.net.L.items() if y.startswith(k + "__") and x.op == "conv"]; z_.append((max(b_, default=1 << 40), p))
                except (Unsupported, KeyError, AssertionError, IndexError): pass
            if z_ and min(z_)[0] < 1 << 40: pre = {a_: v for a_, v in pre.items() if a_.split("__")[0] != k}; pre[k] = f"w{min(z_)[1]}"; log("second input in width pieces", k, min(z_)); no = no - {k}
        if no: legal.run(front.L_(**net.__dict__), {**pre, **{k: "unfuse" for k in no}}); pre.update({k: "unfuse" for k in no}); log("second input taken apart", sorted(no))
    except (Unsupported, KeyError, AssertionError, IndexError) as e: log("unfuse:", str(e)[:100])
    RL = relay(net, pre, min(R)[0] if R else 0) if os.environ.get("OWN_RELAY", "1") != "0" else {}   # long skip connections get copies on the way, with and without
    PRE.clear(); PRE.update({**pre, **RL})
    if HOOK[0] and mp.current_process().name == "MainProcess": h_, HOOK[0] = HOOK[0], None; BEST[0] = min(BEST[0], h_())
    if RL: log("relays", sorted(RL))
    def add(base):
        nonlocal err
        base = {**{k: v for k, v in pre.items() if k.split("__")[0] not in base or base[k.split("__")[0]] != "skip"}, **base}
        try: q = search1(net, log, step, base)
        except (Unsupported, KeyError, AssertionError) as e: err = err or e; log("no seed", base, str(e)[:100]); return
        for z in q: R.setdefault(z[:2], z)
        BEST[0] = min([BEST[0]] + [z[0] for z in q]); return q
    def addall(L):
        """independent starting points side by side (processes); the same result as one after the other, but for the bound BEST"""
        nonlocal err
        jobs = min(len(L), int(os.environ.get("OWN_JOBS", 4)))
        if jobs < 2 or not TRIM or mp.current_process().daemon: return [add(b) for b in L]
        global _A
        def one_(b):
            nonlocal err
            err = None; out = []; o = []; R.clear(); log_ = lambda *a: o.append(a); nonlocal log; log = log_; q = add(b); return q, o, err and str(err)[:300]
        _A = one_
        import crew; Z = list(crew.run(_acall, L, jobs))   # not Pool (RULES 279)
        for q, o, e in Z:
            for a in o: log(*a)
            err = err or (Unsupported(e) if e else None)
            for z in q or (): R.setdefault(z[:2], z); BEST[0] = min(BEST[0], z[0])
        return [z[0] for z in Z]
    if GLIDE and os.environ.get("OWN_SKIPJOIN", "1") != "0":   # conv with a second input: native, or one gliding window over the join of both (legal.skipjoin); every layer whose fastest form gets faster
        best = lambda T_, k: max((min((f.best for f in T_.forms(y)), default=1 << 40) for y, z in T_.net.L.items() if (y == k or y.startswith(k + "__")) and z.op not in ("input_layer", "output_layer", "glue")), default=1 << 40); SK = {}
        for k in [k for k, x in net.L.items() if x.op == "conv" and len(x.inp) == 2 and x.k >= 3]:
            try: b = best(Table(legal.run(front.L_(**net.__dict__), {k: "skip"})), k)
            except (Unsupported, KeyError, AssertionError, IndexError) as e: log("no skip form", k, str(e)[:90]); continue
            try: a = best(Table(legal.run(front.L_(**net.__dict__), {z: v for z, v in pre.items() if z.split("__")[0] == k})), k)
            except (Unsupported, KeyError, AssertionError, IndexError): a = 1 << 40
            log("second input of", k, "native", a, "joined", b)
            if b < a: SK[k] = "skip"
        if SK: add(SK)
    else: SK = {}
    add({})   # softmax over several heads: every part of the heads with units of its own (mm.perhead); no more parts than make the net faster
    HL = []
    for n in (2, 4, 8, 16):
        H = {k + ":heads": n for k, x in net.L.items() if x.op == "esub" and isinstance(getattr(x, "g", 1), int) and getattr(x, "g", 1) % n == 0}
        if H: HL += [{**b, **H} for b in ([SK, {}] if SK else [{}])]
    if HL: old = min(R, default=(1 << 40,))[0]; addall(HL[::-1]); log("heads in parts", old, "->", min(R, default=(0,))[0])
    if RL:   # judged by the slowest layer alone a plan without relays looks just as good, but its short branch runs empty (unet_m_8: 1,217,000 steps instead of 620,498): relays go into every plan when the net allows them
        old = dict(R); R.clear(); BEST[0] = 1 << 60; pre.update(RL); H = {k: v for k, v in old[min(old)][3].items() if k.endswith(":heads")} if old else {}
        for b in ([SK, {}] if SK else [{}]): add({**b, **H})
        if not R: R.update(old); [pre.pop(k) for k in RL]; log("no plan with relays")
    WIDE.clear(); LN = lanes(net) if os.environ.get("OWN_LANES", "1") != "0" else {}
    if LN:   # fewer layer controllers leave room for faster forms of the other layers (dws_m_mix: 115 -> 62 of 124)
        old, pre_ = dict(R), dict(pre); R.clear(); BEST[0] = 1 << 60; pre = {**{k: v for k, v in pre.items() if k.split("__")[0] not in LN}, **{k: "whole!" for k in LN}}; WIDE.update(LN)
        addall([SK, {}] if SK else [{}]); log("depthwise layers in row lanes", LN, min(old, default=(0,))[0], "->", min(R, default=(0,))[0])
        if not R or old and min(old)[0] <= min(R)[0]: pre = pre_; WIDE.clear()
        R.update({k: v for k, v in old.items() if k not in R})
    if R and os.environ.get("OWN_HEAVYJOIN", "1") == "1":   # streams heavier than one port (a word in 2 steps) with several readers: with joining layers from the start. Glued plans look cheaper and then find no place (res_t_8, RULES 305)
        HB = {k: v for k, v in R[min(R)][3].items() if k.endswith(":heads")}   # with the division of the softmax that made the best plan so far: without it every plan with joining layers looked slower than that one and was dropped (hyb_s_8, RULES 327)
        T0 = min(R)[0]; H_ = [k for k, x in net.L.items() if x.op == "conv" and x.bits == "a8_w8_a8" and 2 * x.ho * up(x.wo, 8) * up(x.o, 8) * 8 > T0 * 1.005]; rd_ = lambda k: [y for y in net.L.values() if k in y.inp]
        J1 = {k + ":join": 1 for k in H_ if len(rd_(k)) > 1}; J2 = {**J1, **{k + ":join": 1 for k in H_ if any(y.op == "conv" and y.s == 2 for y in rd_(k))}}   # pieces of a stride-2 reader lie across the pieces of its writer
        J3 = {k + ":join": 1 for k, x in net.L.items() if x.op == "conv" and x.bits == "a8_w8_a8" and any(y.op == "conv" for y in rd_(k))} if H_ else {}   # behind every cut layer, as in Hailo's own file of hyb_s_8 (RULES 319)
        for J_ in [J1] * bool(J1) + [J2] * (J2 != J1) + [J3] * (J3 not in (J1, J2, {})): log("joining layers behind heavy streams", sorted(J_)); [add({**b, **h, **J_}) for h in ([HB] if HB else [{}]) for b in ([SK, {}] if SK else [{}])]
    CA = [k for k, x in net.L.items() if wcol.can(x)] if os.environ.get("OWN_WCOL") is None else []
    if CA:   # 16-bit windows calculated as one layer (wcol.py): all of them, and only those whose detour is slower at one unit per layer
        def low(b, k):
            try: L = Table(legal.run(front.L_(**net.__dict__), {**pre, **b}))
            except (Unsupported, KeyError, AssertionError, IndexError): return 1 << 40
            return max((min((f.best for f in L.forms(y)), default=1 << 40) for y, z in L.net.L.items() if (y == k or y.startswith(k + "__")) and z.op not in ("input_layer", "output_layer", "glue")), default=1 << 40)
        A = {k + ":calc": 1 for k in CA}; add(A); B = {k + ":calc": 1 for k in CA if low({k + ":calc": 1}, k) < low({}, k)} if len(CA) > 1 else {}
        if B and B != A: add(B)
    tab = Table(legal.run(front.L_(**net.__dict__), pre)); lo = lambda k: max((next((f.best for f in tab.forms(y) if f.w == 1), 1 << 40) for y, z in tab.net.L.items() if (y == k or y.startswith(k + "__")) and z.op not in ("input_layer", "output_layer", "glue")), default=0)
    D = sorted(((lo(k), k) for k, x in net.L.items() if x.op == "conv" and legal.plain3(x) and x.k == x.kw == 3 and x.groups == 1 and x.bits == "a16_w16_a16" and len(x.inp) == 1 and x.w % 4 == x.wo % 4 == 0), reverse=True)
    ok = []
    for c, k in D:   # layers the window form cannot write (zero point under padding, widths): left out one by one, not the whole set
        try: legal.run(front.L_(**net.__dict__), {k + ":win": 1}); ok.append((c, k))
        except (Unsupported, KeyError, AssertionError, IndexError) as e: log("no window", k, str(e)[:100])
    D = ok; base = {}; done = set()
    for _ in range(6):   # every layer that holds the net back at the speed reached so far, the best cut of them, again
        now = min(R)[0] if R else 1 << 40; new = [k for c, k in D if k + ":win" not in base and (c >= now * .95 or not R)]
        if not new: break
        best = None; NEXT = {}
        for b in [{**base, **{k + ":win": p for k in new}} for p in (1, 2, 4)] + [{**{k: p for k in base}, **{k + ":win": p for k in new}} for p in (1, 2, 4) if base]:
            key = json.dumps(b, sort_keys=True)
            if key in done: continue
            done.add(key); q = NEXT[key] if key in NEXT else add(b)
            if q and (not best or q[0][:2] < best[0]): best = q[0][:2], b
        if not best or best[0][0] >= now: break
        base = best[1]
    if not R and err: raise err
    return sorted(((*z[:3], {} if z[3] == pre else z[3]) for z in R.values()), key=lambda z: (z[0], z[1]))
def _one(a):
    n, cy, sc, b, w, tmp = a; C, net = _G
    deep_ = isinstance(b, tuple) and b[1] == 'deep'
    if deep_: b = b[0]
    if isinstance(b, tuple): b, os.environ['OWN_SEED'] = b   # the same plan, divided into clusters from another start (climb)
    else: os.environ.pop('OWN_SEED', None)
    for _ in range(4):
        try: c = C(net, want=w); c.tries = 0 if deep_ else int(os.environ.get("OWN_LEARN", 12)); i = c.compile(tmp, budget=b, plan=False, strict=True); i["want_"] = w; return n, i, None   # a refused cluster names its smallest impossible group; the layers are divided again without it (RULES 103.245)
        except (Unsupported, KeyError, RuntimeError, AssertionError, ValueError) as e:
            more = {k + ":join": 1 for z in re.findall(r"piece (\S+) has \d+ readers \(at most 4\)", str(e)) for k in [z.split("__")[0]] if k in net.L and k + ":join" not in w}   # more readers than a memory block serves: a joining layer behind exactly this tensor, as stock has behind every cut layer (RULES 311)
            if "no division into clusters" in str(e): more = {k + ":join": 1 for k, x in net.L.items() if x.op in ("concat", "concatw") and k + ":join" not in w}   # pieces that are read together have to sit in one cluster: joining layers behind the other joined tensors separate them (unet_m_8, RULES 335)
            if "no division into clusters" in str(e): more.update({k: "w12j" for k, v in w.items() if (m_ := re.fullmatch(r"w(\d+)j", str(v))) and int(m_[1]) > 12 and k in net.L and net.L[k].bits.endswith("a16")})   # 16-bit strips are collected in fours and the collectors share one cluster: with 16 strips it needs 9 inputs or more of 8, with 12 all of them stand inside (dense_m_16, RULES 339)
            if not more or os.environ.get("OWN_AUTOJOIN", "1") == "0": return n, None, str(e)[:140] or repr(e)[:140]
            w = {**w, **more}
    return n, None, "still too many readers"
_G = None
def spread(I, n):
    """n of the plans I, evenly over them"""
    return sorted({I[round((j + .5) * len(I) / n - .5)] for j in range(n)}) if len(I) > n else list(I)
def rounds(S, build, tries=24, width=4, log=lambda *a: None, now=1 << 60):
    """S = plans, fastest first: [(steps, subclusters, budget, want)]. The fastest ones first, then with growing steps until one can be placed, then twice the plans between that one and the next faster refused one.
    build([(j, *S[j])]) yields (j, steps or None, text); only plans faster than `now` are tried -> number of the best one, [refused]"""
    if any(not w for *_, w in S): i = next(i for i, z in enumerate(S) if not z[3]); q = [z for z in S[i + 1:] if any(k.endswith(":calc") for k in z[3])]; S = S[:i] + (S[i:i + 1] + q if q else [])   # from the plain form on nothing is gained
    S = [z for z in S if z[0] < now * .98]; best = None; done = {}; step = 1.; fine = wide = 0; L = []; easy = set()
    while S and len(done) < tries:
        if best is None:
            c = S[max(done)][0] * step if done else 0; I = []
            for j in range(max(done, default=-1) + 1, len(S)):
                if S[j][0] >= c and len(I) < width: I.append(j); c = S[j][0] * step
            if len(I) == width and (e_ := next((j for j in range(I[-1] + 1, len(S)) if S[j][0] >= 1.5 * S[I[0]][0]), None)): I = [e_, *I[:-1]]; easy.add(e_)   # first in the row (results come in this order); one of them is an easy plan: a good file early, then the plans between (RULES 319)
            if not I and len(S) - 1 not in done: I = [len(S) - 1]
            step = step * 1.04 if step > 1 else 1.04
        else:
            lo = max((j for j in done if done[j] is None and S[j][0] < best[0] and j not in easy), default=-1); I = spread([j for j in range(lo + 1, len(S)) if j not in done and S[j][0] < best[0] * .98], width); fine += 1
            if fine > 4 or not I:   # a refused plan says little about a faster one of another form: the skipped faster ones too (hard_gelu_16: 525,242 refused, 411,492 can be placed with a longer search; RULES 349)
                I = spread([j for j in range(len(S)) if j not in done and S[j][0] < best[0] * .98], width); wide += 1
                if wide > int(os.environ.get("OWN_WIDETRY", 4)): break
        if not I: break
        g = build([(j, *S[j]) for j in I])
        for j, cy, e in g:
            done[j] = cy; log("placed" if cy else "placing", *S[j][:2], cy or e)
            if cy is None: L.append((S[j][0], e[:120])); continue
            if not best or cy < best[0]: best = cy, j
            if all(S[z][0] >= best[0] * .98 for z in I if z not in done): break
        g.close()
    return (best and best[1]), L
CLIMB = int(os.environ.get("OWN_CLIMB", 8))
def climb(net, budget, D, build, log=lambda *a: None):
    """The planner counts the steps of the layers, the finished file also knows the waiting at memory blocks. All layers that are the slowest in the file get a faster form, together (one alone gains nothing beside an equal one); repeated while it helps (RULES 308)"""
    def table(w): t = Table(legal.run(front.L_(**net.__dict__), {a: v for a, v in w.items() if a.endswith(":skip") or v in ("skip", "unfuse")})); return t
    tab = None; tried = set(); n = 1000
    for _ in range(CLIMB):
        i = D["i"]; T = i["bottleneck"][1]; w = i["want"]; tab = tab or table(w); new = []
        for q in (.9, .78, .66):
            v = dict(w)
            for k in dict.fromkeys(z.split("__")[0] for z in [*i.get("slow", ()), str(i["bottleneck"][0]).split(" ")[0]]):
                if k not in tab.net.L or k + ":join" in w or k + ":heads" in w: continue
                F = [f for f in tab.forms(k) if f.best <= q * T and f.w != w.get(k, 1)]
                if F: v[k] = min(F, key=lambda f: (f.sc(q * T), f.n, f.best)).w
            if v != w and (z := json.dumps(v, sort_keys=True)) not in tried: tried.add(z); new.append(v)
        new = [(budget, v) for v in new]; m = re.fullmatch(r"(.+?)__f\d+ \(stores\)", str(i["bottleneck"][0]))
        if m and m[1] + ":join" in w and (r := m[1]) + ":leaf" not in w:   # a copy of a joined tensor with too many readers: fewer readers per copy; the division of more copies is a matter of luck, so several starts
            new += [((budget, str(q)), {**w, r + ":leaf": 2}) for q in (1, 2, 3) if (r, q) not in tried]; tried |= {(r, q) for q in (1, 2, 3)}
        elif str(i["bottleneck"][0]).endswith("(wire)"): new += [((budget, str(q)), dict(w)) for q in (4, 5, 6) if ("wire", q) not in tried]; tried |= {("wire", q) for q in (4, 5, 6)}   # a port too few: the same layers divided differently
        if not new: break
        log("climb from", T, i["bottleneck"][0], [{k: a for k, a in v.items() if w.get(k) != a} for _, v in new]); g = build([(n + j, T, 0, b, v) for j, (b, v) in enumerate(new)]); n += len(new)
        for j, cy, e in g: log("climb", cy or e)
        if D["i"]["bottleneck"][1] > T * .997: break
PRE = {}   # the exact rewrites search_ found necessary for this net: every plan needs them
def bred(net, J, T, base):
    """the thriftiest plan of at most T steps when exactly the layers J get a joining layer behind their pieces -> (steps, units, want), or None"""
    keep = set(legal.NOGLUE)
    try:
        legal.NOGLUE.clear(); legal.NOGLUE.update(J); tab = Table(legal.run(front.L_(**net.__dict__), base)); lo = max(min((f.best for f in tab.forms(k)), default=1 << 40) for k, x in tab.net.L.items() if x.op not in ("input_layer", "output_layer", "glue"))
        T = max(T, lo); err = None
        for _ in range(24):
            try: w, u = plan(tab, T); break
            except (Unsupported, KeyError) as e: err = e; T *= 1.05
        else: return None
        w = {**base, **{k: f"skip+{v}" if base.get(k) == "skip" else v for k, v in lift(tab, w).items()}, **{k + ":join": 1 for k in J}}; return round(T), u[1], w
    except (Unsupported, KeyError, AssertionError, IndexError, ValueError, AttributeError, TypeError): return None
    finally: legal.NOGLUE.clear(); legal.NOGLUE.update(keep)
def evolve(net, D, build, top, log=lambda *a: None):
    """Pieces that are read together have to share a cluster: a plan without joining layers needs the fewest units, but hangs together so much that it finds no place (plain_m_8: 114 forbidden groups). With a joining layer behind every cut
    layer (Hailo's way) the clusters are nearly independent. Which layers get one is a search of its own: generation 0 = all, at several speeds; then the best ones with a few joins removed or added, other targets, other divisions (RULES 359).
    It comes before the list of plans: its first file takes seconds, and the list then holds only what can still be faster"""
    import random; rnd = random.Random(1); A = [k for k, x in net.L.items() if x.op in ("conv", "dw")]; gens = int(os.environ.get("OWN_EVO", 10)); jobs = max(2, int(os.environ.get("OWN_JOBS", 4)))
    if len(A) < 2 or not gens: return
    wide16 = any(net.L[k].bits == "a16_w16_a16" for k in A); all_ = frozenset(A); base = {**PRE, **({"*:loose": 1} if wide16 else {})}; z0 = bred(net, all_, 0, base)
    if not z0: log("evolve: no plan with joining layers"); return
    T0 = z0[0]; log("evolve: fastest plan with a join behind every cut layer", z0[:2]); seen = set(); n = 5000; pop = []; idle = 0; no = []
    for g in range(gens):
        X = []; best = pop[0][0] if pop else None
        for i in range(8 * jobs):
            if len(X) == jobs: break
            J = all_; sd = 1; b_ = base
            if not pop: T = T0 * 1.1 ** (g * jobs + i)   # slower and slower until the first one finds a place
            else:
                lo_ = max(T0, .6 * best); T = rnd.uniform(lo_, .97 * best) if g % 2 else lo_ + (.97 * best - lo_) * rnd.choice((.5, .7, .85, 1)); sd = rnd.choice((1, 1, 2, 3, 4)); J = set(rnd.choice(pop[:3])[1])
                J.symmetric_difference_update(rnd.sample(A, min(len(A), rnd.choice((0, 1, 1, 2, 3))))); J = frozenset(J)
                if wide16 and rnd.random() < .2: b_ = dict(PRE)
            if T >= min(top[0], best or 1 << 60) * .985 and (pop or top[0] < 1 << 59): continue
            z = bred(net, J, T, b_)
            if not z or z[0] >= top[0] * .985: continue
            b = z[1] + (rnd.choice((8, 24, 48)) if pop else 8); key = json.dumps([z[2], b // 16, sd], sort_keys=True)
            if key in seen: continue
            seen.add(key); X.append((z, b if sd == 1 else (b, str(sd)), J))
        if not X: break
        old = top[0]; M = {n + j: x for j, x in enumerate(X)}; n += len(X)
        for j, cy, e in build([(j, x[0][0], x[0][1], x[1], x[0][2]) for j, x in M.items()]):
            z, _, J = M[j]; log("evolve", g, z[:2], f"{len(J)} joins", cy or e)
            if cy: pop.append((cy, J)); pop.sort(key=lambda z: z[0])
        idle = 0 if top[0] < old * .995 else idle + 1
        if pop and idle >= 3: break
HOOK = [None]   # called by search_ as soon as it knows the exact rewrites of the net
def fast(net, out, log=lambda *a: None, C=None):
    """compiles the fastest plan that can be placed (four at a time, OWN_JOBS processes); None if no plan is faster than the plain form (or the net has layers the planner cannot judge)"""
    global _G
    C = C or owncc.C; net = front.load(net) if isinstance(net, str) else net; t = time.time()
    def simple(): return C(net, log=lambda *a: None).compile(out, plan=False)
    late = bool(relay(net, {})) and os.environ.get("OWN_RELAY", "1") != "0"   # a wait longer than one unit reaches: the plain form would try for a long time to hold it in one ring (unet_l_8: more than 25 minutes); only when no plan works
    try:
        if late: raise RuntimeError("long waits, plans first")
        i0 = simple(); log("first file, plain form:", i0["bottleneck"]); plain = i0
    except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError, RuntimeError) as e: log("no plain form:", repr(e)[:120]); plain = None
    _G = C, net; jobs = max(1, int(os.environ.get("OWN_JOBS", 4))); D = {}; top = [1 << 60]
    def build(A):
        A = [(*z, f"{out}.plan{z[0]}") for z in A]; import crew; P = crew.run(_one, A, min(jobs, len(A)))
        try:
            for j, i, e in P:
                if i:
                    cy = i["bottleneck"][1]   # with joining layers it can be slower than planned
                    if cy < top[0]: top[0] = cy; D["i"] = dict(i, want=i.pop("want_", None) or next(z for z in A if z[0] == j)[4]); os.replace(f"{out}.plan{j}", out)
                yield j, i and cy, e
        finally:
            P.close()
            for z in A:
                if os.path.exists(z[-1]): os.remove(z[-1])
    if plain: b_ = plain["bottleneck"]; top[0] = b_[1] if isinstance(b_[1], int) else sum(z[1] for z in b_)   # several loads run one after the other
    def first():
        try: evolve(net, D, build, top, log)
        except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError) as e: log("no evolution:", repr(e)[:160])
        return top[0] if "i" in D else 1 << 60
    HOOK[0] = first
    try: S = search(net, log)
    except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError) as e:
        log("no plan:", repr(e)[:160])
        if "i" in D: return dict(D["i"], search=round(time.time() - t, 1), refused=[], t_all=round(time.time() - t, 1))
        if not late: return None
        try: return simple()
        except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError, RuntimeError) as e: log("no plain form:", repr(e)[:120]); return None
    finally: HOOK[0] = None
    ts = round(time.time() - t, 1)
    if plain: pass   # a working file is there from the first seconds on; only faster ones replace it (RULES 319)
    best, L = rounds(S, build, log=log, now=top[0] if "i" in D else 1 << 60); more = 0
    while best is None and "i" not in D and S and more < 3:   # the list ends at twice the fastest plan; when none of it finds a place the next slower ones are still far faster than the plain form (det_m_8: refused up to 1,294,644 steps, plain form 9,978,854; RULES 341)
        more += 1; FLOOR[0] = max(z[0] for z in S) * 1.12
        if FLOOR[0] >= top[0] * .98: break
        log("nothing placed, slower plans from", round(FLOOR[0]))
        try: S = [z for z in search(net, log) if z[0] >= FLOOR[0] * .9]
        except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError) as e: log("no slower plan:", repr(e)[:160]); break
        finally: FLOOR[0] = 0
        b_, l_ = rounds(S, build, log=log, now=top[0]); best = b_; L += l_
    if best is not None and "i" in D and (n_ := int(os.environ.get("OWN_DEEP", 8))):   # the fastest plans were given up after 12 divisions into clusters; the thriftiest of them get every division (hard_gelu_16: 411,492 steps after the 10th to 12th refusal, 715 -> about 1,000 FPS; RULES 350)
        P = [j for j, z in enumerate(S) if z[0] < top[0] * .97 and not any(y[1] <= z[1] and y[0] <= z[0] and (y[0], y[1]) != (z[0], z[1]) for y in S)]; P = [j for i, j in enumerate(P) if S[j][:2] not in [S[q][:2] for q in P[:i]]]
        I = spread(P, n_)[::-1]   # the easiest first: each one that is placed rules the slower ones out
        if I: log("every division for", [S[j][:2] for j in I])
        for j, cy, e in build([(j, *S[j][:2], (S[j][2], "deep"), S[j][3]) for j in I]) if I else ():
            log("deep placed" if cy else "deep", *S[j][:2], cy or e)
            if cy and cy <= top[0]: best = j
    if best is None and "i" in D and S: best = 0
    if late and "i" not in D:
        try: plain = simple()
        except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError, RuntimeError) as e: log("no plain form:", repr(e)[:120])
    if best is None or "i" not in D: return dict(plain, search=ts, refused=L, t_all=round(time.time() - t, 1)) if plain else None
    try: climb(net, S[best][2], D, build, log)
    except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError) as e: log("no climb:", repr(e)[:160])
    return dict(D["i"], search=ts, refused=L, t_all=round(time.time() - t, 1))
if __name__ == "__main__" and len(ARGV) > 2: print(json.dumps({k: v for k, v in (fast(ARGV[1], ARGV[2], lambda *a: print(*a, file=sys.stderr)) or {}).items() if k != "var"})); sys.exit()
if __name__ == "__main__":
    A = ARGV[1:]; net = front.load(A[0] if A[0].endswith(".har") else f"../bench/har/{A[0]}.har"); t = time.time(); L = legal.run(front.L_(**net.__dict__), {}); tab = Table(L)
    for k, x in L.L.items():
        if x.op not in ("input_layer", "output_layer"): F = tab.forms(k); print(x, "|", "  ".join(f"{f.w}:{f.best}/{sum(o[-1][1] for o in f.opt)}" for f in F))
    print(round(time.time() - t, 1), "s")
    for T in (20000, 25000, 30000, 36000, 45000, 60000, 80000, 120000, 200000):
        try: print(T, *plan(tab, T))
        except Unsupported as e: print(T, e)
