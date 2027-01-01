"""big.py: nets the ordinary way of owncc.compile refuses for lack of room (called by it): slow convolutions in more pieces, then ONE context when it fits, else a balanced cut into contexts.
Plans for several targets T (steps of the slowest layer) are made side by side, the cheapest is built, then the next one when a placement fails; contexts are built side by side and a finished one is kept when a later one gets shorter.
time per frame = sum over contexts of slowest layer / 400 MHz + (contexts x switch + weights) / batch.   env: OWN_JOBS processes (4), OWN_T one target, OWN_CTX=n at least n contexts (tests)"""
import itertools, os, re, time, math, copy, multiprocessing as mp, collections
import owncc, front, legal, mc, mchef, mcut, asm, part, layers as LY; from front import Unsupported, L_
ROOM = re.compile(r"does not fit|do not fit|no legal placement|not found in time|too much memory|no free lane|more than 16 streams|crash|over 48|readers|no context can hold|free block")
JOBS = int(os.environ.get("OWN_JOBS", 4)); FIX = float(os.environ.get("OWN_T", 0)); CTX = int(os.environ.get("OWN_CTX", 0)); BATCH = 8; MAXB = 3   # 3 weight blocks per subcluster: more cannot be placed next to a second heavy layer
SLACK = int(os.environ.get("OWN_SLACK", 15))   # controllers per cluster a mixed plan may use: with all 16 taken the placement of a cluster with glued pieces mostly fails
CT = lambda n: n if n < 5 else 2 * n - 1   # controllers of n pieces: 5 and more mostly need joining layers
G = {}
def whole(P):
    """places where a large map has to wait as a whole for a number made from all its pixels (squeeze-excite, layer / group norm): the map waits in the memory between two contexts. -> positions in the layer order"""
    L = P.net.L; at = {k: i for i, k in enumerate(P.K)}; o = []; n = 0; size = lambda a: L[a].ho * L[a].wo * L[a].o * (2 if L[a].bits.endswith("a16") else 1)
    for k in P.K:
        if L[k].op != "bcast" or L[k].ho * L[k].wo == 1: continue
        b = max((size(a) for y in L.values() if k in y.inp for a in y.inp if a != k), default=0)
        if b > FRAME or n + b > ROOMY: o.append(at[k]); n = 0
        else: n += b
    return o
FRAME, ROOMY = int(os.environ.get("OWN_FRAME", 500000)), int(os.environ.get("OWN_ROOMY", 600000))   # bytes: one waiting map, all waiting maps of a context
class Plan(mcut.Plan):
    mix = False   # True: the net is cut into contexts unsplit; pieces are made, and glued, inside each context (tensors that cannot be glued get joining layers one by one). Joins cost layer controllers, and those run out first (16 per cluster; yolo26n: 125 of 128 used with 200 of 512 units)
    T = 9e18; slow = None; lazy = {}   # lazy: layers that cannot get faster -> their steps; they relax the target of their own context only
    def lim(s, i, j): return max([s.T] + [v for k, v in s.lazy.items() if any(a.split('__')[0] == k for a in s.K[i:j])])
    def __init__(s, *a, **k): super().__init__(*a, **k); s.known = {}; s.must = whole(s)
    def fit(s, i, j):
        """as mcut.Plan.look, but the rewrites a layer needed in one piece are kept for the next ones (each costs a whole mode search)"""
        if (i, j) in s.memo: return s.memo[i, j]
        if any(i < c < j for c in s.must): return "does not fit: a whole frame would wait here for its mean"
        if s.mix:
            legal.GLUE = True; legal.NOGLUE.clear(); legal.NOGLUE.update(s.nog); owncc.QUICK = 1
            try:
                for _ in range(40):
                    s.memo.pop((i, j), None); r = s.fit_(i, j); q = owncc.tojoin(s.last, r) - legal.NOGLUE if isinstance(r, str) and s.last is not None and not r.startswith("does not fit") else ()
                    if not q: break
                    legal.NOGLUE.update(q)
                    if "22 blocks" in r or "readers (at" in r: s.nog |= q   # the same in every context that holds this tensor
                return r
            finally: legal.GLUE = False; legal.NOGLUE.clear(); owncc.QUICK = 0
        return s.fit_(i, j)
    def fit_(s, i, j):
        c = s.last = None
        try:
            n = s.sub(i, j); (I, O), = mc.streams([n]); n.mc = dict(ins=I, outs=O); w = {k: v for k, v in {**s.known, **s.want}.items() if k.split("__")[0] in {z.split("__")[0] for z in n.L}} if s.mix else {**s.known, **s.want}; c = s.last = owncc.C(n, want=w); c.net.mc = n.mc
            # more than 4 readers of a piece: the build joins that tensor again and its copies run over the whole picture (normalization1: 1.27 M steps nobody had planned, RULES 103.213)
            if s.mix and c.why: raise Unsupported("; ".join(c.why))
            m = c.modes(); r = "does not fit into 8 clusters"; last = None
            B_ = mcut.BUD
            if s.mix and not c.clusters(c.alloc(m, B_[-1]), m, dict(part.CAP, SC=52, M=104, L=SLACK)): B_ = ()   # the smallest form does not fit: no larger one does
            for b in B_:
                v = c.alloc(m, b)
                if v == last: continue
                last = v; bott = c.bottleneck
                if c.clusters(v, m, dict(part.CAP, SC=52, M=104, **({"L": SLACK} if s.mix else {}))): r = (bott[1], b, bott[0]); break
        except (Unsupported, KeyError, ValueError) as e: r = str(e)[:160]
        if c and not isinstance(r, str): s.known.update({k: v for k, v in c.want.items() if k not in s.want})
        s.memo[i, j] = r; return r
    def look(s, i, j):
        r = s.fit(i, j)
        t = s.lim(i, j)
        if isinstance(r, str) or r[0] <= t: return r
        if j == next((e for e in s.ends() if e > i), i + 1): s.slow = r[2], r[0], t   # the shortest piece that may end
        return f"{r[2]} needs {r[0]} steps"
    def strict(s):
        """cut where a context takes in a layer that cannot get faster only when it starts there: the contexts before it stay fast"""
        cut = [0]; z = s.lazy
        while cut[-1] < len(s.K):
            s.lazy = {}
            try: j = s.far(cut[-1])
            finally: s.lazy = z
            if j == cut[-1]: j = s.far(j)
            if j == cut[-1]: raise Unsupported(f"no context can hold layer {s.K[j]}")
            cut.append(j)
        return cut
COST = {}; cost_ = LY.cost
def cost(x, I, O, n, v):
    """LY.cost, remembered over all pieces and plans of one net (numbers only: the contents are always written from the layer itself)"""
    f = lambda b: tuple(b.items()); o = lambda z: tuple(z.items()) if isinstance(z, dict) else z
    try: k = (x.name, x.op, x.bits, x.c, x.o, x.h, x.w, x.ho, x.wo, x.k, x.s, len(x.inp), tuple(x.cs), o(getattr(x, "sd", None)), o(getattr(x, "c0", None)), n, v, tuple(map(f, I)), tuple(map(f, O))); hash(k); k = LY.digest(k); r = COST.get(k)
    except TypeError: return cost_(x, I, O, n, v)
    if r is None: r = COST[k] = cost_(x, I, O, n, v)
    return r
def least(x):
    try: return min((v[0] for v in LY.variants(x)), default=0)
    except (Unsupported, KeyError, ValueError): return 0
def canw(x): return x.op == "conv" and x.k in (1, 3) and x.kw == x.k and x.groups == 1 and x.bits == "a8_w8_a8" and -(-x.wo // 8) > 1 and (LY.B.use(x.bits) or os.path.exists)(LY.lib2.path(x.op, x.k, x.s, 2 + (len(x.inp) > 1)))
def allout(x): return x.ho * -(-x.wo // 8) * x.c * x.k ** 2 if x.bits == "a8_w8_a8" else 0   # steps left when every output is computed at the same time: only pieces along the width get below
def balance(P, cut):
    """move a cut past the slowest layer of its neighbour (before the slowest one of the left context, behind the slowest one of the right context) while the calculated time of a frame gets shorter: a slow layer is free next to a slower one.
    The greedy cut only fills the contexts one after the other (dense_l_mix: 447 ms instead of 340)"""
    now = P.cost(cut, BATCH); E = P.ends()
    for _ in range(16):
        new = None
        for i in range(1, len(cut) - 1):
            a, c, b = cut[i - 1:i + 2]; l, r = P.look(a, c), P.look(c, b)
            if isinstance(l, str) or isinstance(r, str): return cut
            at = lambda n, u, v: [p for p in range(u, v) if P.K[p].split("__")[0] == n.split("__")[0]]
            z = at(l[2], a, c), at(r[2], c, b); J = ([max((e for e in E if a < e <= z[0][0]), default=None)] if z[0] else []) + ([min((e for e in E if z[1][-1] < e < b), default=None)] if z[1] else [])
            for j in J:
                if j is None or j == c: continue
                q = cut[:i] + [j] + cut[i + 1:]; t = P.cost(q, BATCH)
                if t < .995 * now: now, new = t, q
        if new is None: return cut
        cut = new
    return cut
class Shape:
    """pieces of every slow layer: w along the width, s groups of outputs in each"""
    def __init__(s, base, lo, T):
        s.base = base; s.lo = lo; s.p = {}; s.un = set(); s.now = set(); s.right = set(); s.most = {}; s.only = set(); s.hist = collections.defaultdict(list)   # now: no pieces along the width; hist: (steps, shape) seen
        for k, v in lo.items():
            x = base[k]; w = min(-(-x.wo // 8), 16, math.ceil(1.35 * allout(x) / T)) if canw(x) and 1.35 * allout(x) > T else 1; n = min(16, -(-x.o // 8), math.ceil(1.3 * v / w / T))
            if w > 1 or n > 1: s.p[k] = [w, max(n, 1)]
    def more(s, k, have, need, known):
        """one step finer; False = this layer cannot get faster"""
        k = k.split("__")[0]
        if k not in s.lo: return False
        x = s.base[k]; w, n = s.p.get(k, [1, 1]); f = max(1.05, have / need); H = s.hist[k]; old = min((h for h, (a, b) in H if a == w), default=None); H.append((have, (w, n)))
        if str(known.get(k, "")).startswith("unfuse"): s.un.add(k); n = max(n, int(known[k][6:] or 1))
        n2 = n if k in s.only and w > 1 else min(16, -(-x.o // 8), max(n + 1, math.ceil(n * f))); w2 = min(-(-x.wo // 8), 16, s.most.get(k, 16), max(w + 1, math.ceil(w * f))); full = old is not None and have > .96 * old   # more groups of outputs did not help
        if canw(x) and k not in s.un and k not in s.now and w2 > w and (full or allout(x) / w * 1.35 > need or n2 <= n): s.p[k] = [w2, 1 if k in s.only else s.best(k)[1]]
        elif n2 > n and not full: s.p[k] = [w, n2]
        else: s.p[k] = list(s.best(k)); s.lo = {a: b for a, b in s.lo.items() if a != k}; return False
        return True
    def best(s, k):
        """the coarsest shape seen that is as fast as any other"""
        H = s.hist[k]; m = min(h for h, _ in H); return min((z for h, z in H if h <= 1.04 * m), key=lambda z: z[0] * z[1])
    def drop(s, text):
        """a refused layer with pieces along the width: 8 outputs per piece, then two halves (no inner piece), then without them. True = something changed"""
        for k in re.findall(r"layer (\w+?)(?:__c\d+)? \(concat ", text) if "too much memory" in text else ():
            if k in s.base and k not in s.right: s.right.add(k); return True   # join from the end: small pieces wait
        for k in re.findall(r"layer (\w+?)__w\d", text) + re.findall(r"layer (\w+): no split along the width", text):
            w, n = s.p.get(k, [1, 1]); m = -(-s.base[k].o // 8)
            q = [z for _, z in s.hist[k] if z[0] > 1 and z[1] == 1]
            if w > 1 and n > 1 and q and k not in s.only: s.only.add(k); s.p[k] = [w, 1]; return True   # width pieces alone worked before: only the cut into channels is refused (few outputs: it gains nothing)
            if w > 1 and m <= 8 and (n < m or w > 2): s.most[k] = w if n < m else 2; s.p[k] = [s.most[k], m]; return True
            if w > 1: s.now.add(k); H = [h for h in s.hist[k] if h[1][0] == 1]; s.hist[k] = H; s.p[k] = list(s.best(k)) if H else [1, s.p[k][1]]; return True
        return False
    def want(s):
        W = {k: "right" for k in s.right}
        for k, (w, n) in s.p.items():
            if w > 1: W[k] = f"w{w}"; W.update({f"{k}__w{i}": n for i in range(w) if n > 1})
            elif k in s.un: W[k] = f"unfuse{n}"
            elif s.base[k].op in ("dw", "resize"): W.update({k: f"cut{n}"} if n > 1 else {})   # depthwise: groups of channels
            else: W[k] = n
        return W
def fresh(): return copy.deepcopy(G["net"]) if G.get("deep") else L_(**G["net"].__dict__)
def cutnet(want, mix):
    """the net as it is cut into contexts"""
    if not mix: return Plan(fresh(), dict(want), lambda *a: None)
    legal.GLUE = False; P = Plan(fresh(), {}, lambda *a: None); P.want = dict(want); P.mix = True; P.nog = set(); return P
def table():
    """forms of every layer of the uncut net with their steps (plan.Table), made once for all targets"""
    PL = owncc.planner(); legal.GLUE = True; legal.NOGLUE.clear()
    try:
        tab = PL.Table(front.L_(**G["cutnet"].__dict__)); K = [k for k, x in tab.net.L.items() if x.op not in ("input_layer", "output_layer")]; ch = [K[i::JOBS * 2] for i in range(JOBS * 2)]
        G["tab"] = {k: v for r in pool(rows, [(tab, c) for c in ch]) for k, v in r}
    finally: legal.GLUE = False
def rows(a):
    tab, K = a; legal.GLUE = True; r = []
    for k in K:
        try: F = [(f.w, f.best, len(f.p), [tuple(o) for o in f.opt]) for f in tab.forms(k)]
        except (Unsupported, KeyError, AssertionError, ValueError, IndexError): F = []
        r.append((k, F))
    return r
def base_(n):
    while n not in G["tab"] and "__" in n: n = n.rsplit("__", 1)[0]
    return n if n in G["tab"] else None
def readers(net, k, W):
    """most readers one piece of layer k gets with the forms W (pieces along the width only)"""
    x = net.L[k]; f = W.get(k, 1)
    if not (isinstance(f, str) and re.fullmatch(r"w\d+", f)): return 0
    try: A = [(y.sd["v0"], y.sd["v0"] + -(-y.wo // 8)) for y in legal.splitw(x, int(f[1:])) if "__w" in y.name]
    except Exception: return 0
    C = [0] * len(A)
    for y in net.L.values():
        for a in y.inp:
            if a != k: continue
            g = W.get(y.name, 1); R = [(0, 1 << 30)]
            if isinstance(g, str) and re.fullmatch(r"w\d+", g):
                try: R = [(z.sd["x0"], z.sd["v0"] * z.s + -(-z.w // 8) + (z.k > 1)) for z in legal.splitw(y, int(g[1:])) if "__w" in z.name]
                except Exception: pass
            elif g != 1 and y.op != "output_layer": R = R * (int(re.sub(r"\D", "", str(g)) or 1))
            for lo, hi in R:
                for i, (u, v) in enumerate(A): C[i] += lo < v and hi > u
    return max(C, default=0)
def even(P, cut, Z, slack=1.06):
    """same number of contexts, but every one with about the same number of controllers: a full context (more than ~110 of 128) with glued pieces mostly has no placement (yolo26n: 94 / 114 / 35 stuck for 20 minutes)"""
    n = len(P.K); m = len(cut) - 1; w = [0] * (n + 1)
    for i, k in enumerate(P.K): b = base_(k); w[i + 1] = w[i] + (CT(Z[b][2]) if b in Z else 1)
    E = P.ends(); now = P.cost(cut, BATCH); load = lambda c: max(w[b] - w[a] for a, b in zip(c, c[1:])); best = (load(cut), now, cut); tot = w[n] / m
    near = [sorted((e for e in E if e < n), key=lambda e: abs(w[e] - tot * (i + 1)))[:14] for i in range(m - 1)]
    C = sorted({(0, *c, n) for c in itertools.product(*near) if all(a < b for a, b in zip((0, *c), (*c, n)))}, key=lambda c: (load(c) // 4, sum(max(P.traffic(j)[0] - 6e5, 0) for j in c[1:-1])))
    for c in C[:24]:
        if load(c) >= best[0]: continue
        q = P.cost(list(c), BATCH)
        if q <= now * slack: best = (load(c), q, list(c)); break
    return best[2]
def mixed(T):
    """target T: every layer gets the form with the fewest pieces (= controllers) that is fast enough, then the fewest units; a form that is refused in its context is crossed out and the next one taken"""
    t = time.time(); tab = G["tab"]; ban = set(); tight = {}; lazy = {}; want = {}; tag = f"T {T / 1e6:.2f}M mixed"; keep = []; nog = set(); refused = collections.Counter(); act = {}; force = {}   # act: steps a form really needs in its context; force: best form once every faster one was tried there
    def choose():
        W = {}; Z = {}
        for k, F in tab.items():
            F = [f for f in F if (k, f[0]) not in ban]
            if k in force and (k, force[k][0]) not in ban:
                z = Z[k] = force[k]
                if z[0] != 1: W[k] = z[0]
                continue
            if not F: continue
            q = T * tight.get(k, 1); ok = [f for f in F if f[1] <= q]
            if ok: z = min(ok, key=lambda f: (CT(f[2]), sum(next((n for c, n in o if c <= q), 99) for o in f[3])))
            else: z = min(F, key=lambda f: (f[1] * (1 + .01 * f[2]))); lazy[k] = max(lazy.get(k, 0), z[1])
            Z[k] = z
            if z[0] != 1: W[k] = z[0]
        legal.GLUE = True   # sizes of the pieces as they will be glued
        try:
            for _ in range(3):
                ch = False
                for k in list(W):
                    if k in nog or k not in tab or readers(G["cutnet"], k, W) <= 4: continue
                    for f in sorted((f for f in tab[k] if (k, f[0]) not in ban and f[1] <= T * tight.get(k, 1) and isinstance(f[0], str) and re.fullmatch(r"w\d+", f[0]) and f[0] != W[k]), key=lambda f: CT(f[2])):
                        if readers(G["cutnet"], k, {**W, k: f[0]}) <= 4: W[k] = f[0]; Z[k] = f; ch = True; break
                if not ch: break
        finally: legal.GLUE = False
        return W, Z
    try:
        for _ in range(60):
            want, Z = choose(); P = cutnet(want, True); P.T = T * 1.02; P.lazy = dict(lazy); P.slow = None; P.nog = nog; n = len(P.K); e = None
            [P.fit(i, min(n, i + 12)) for i in range(0, n, 12) if n > 12]
            try: cut = P.greedy(); cut = balance(P, cut) if len(cut) > 2 else cut; break
            except Unsupported as x: e = str(x)
            if P.slow:   # slower in its context than in the table (rings, readers)
                k = base_(P.slow[0])
                if k is None or any(k not in Z for _ in (0,)): raise Unsupported(e)
                act[k, Z[k][0]] = P.slow[1]; f = [z for z in tab[k] if (k, z[0]) not in ban and (k, z[0]) not in act and z[1] < .97 * Z[k][1]]
                if f and refused[k] < 8 and k not in force: refused[k] += 1; tight[k] = min(tight.get(k, 1), .97 * Z[k][1] / T)
                else:   # conv2 of yolo26n: 5, 7 and 10 pieces are fast in the table but cannot be glued for 2 readers (1.27 M steps); 4 pieces (0.35 M) were passed over (RULES 103.213)
                    real = lambda z: act.get((k, z[0]), z[1]); z = min((z for z in tab[k] if (k, z[0]) not in ban), key=lambda z: (real(z), CT(z[2]))); force[k] = z; lazy[k] = real(z)
                continue
            q = {base_(z) for z in re.findall(r"[\w/.]+", e.split("first allowed end:")[-1])} - {None}; q = {k for k in q if k in Z and (k, Z[k][0]) not in ban and len([f for f in tab[k] if (k, f[0]) not in ban]) > 1}
            if not q: raise Unsupported(e)
            k = max(sorted(q), key=lambda k: (Z[k][0] != 1, Z[k][2])); ban.add((k, Z[k][0]))
        else: raise Unsupported("forms do not settle")
        if len(cut) > 2 and lazy:
            try: cut = min(cut, P.strict(), key=lambda q: P.cost(q, BATCH))
            except Unsupported: pass
        if len(cut) > 2: cut = even(P, cut, Z)
        c = P.cost(cut, BATCH); return c, T, 2, cut, want, f"{tag}: {len(cut) - 1} contexts, {c * 1e6:.0f} us, {sum(CT(z[2]) for z in Z.values())} controllers + joins {len(nog)}, slowest {[P.look(a, b)[2] for a, b in zip(cut, cut[1:])]}, crossed out {len(ban)}, {time.time() - t:.0f} s"
    except (Unsupported, KeyError, ValueError) as e: return 1e18, T, 2, None, want, f"{tag}: {str(e)[:190]}, crossed out {sorted(map(str, ban))[:6]}, {time.time() - t:.0f} s"
def plan(a):
    if a[1] == 2 and "tab" in G: return mixed(a[0])
    """one target, one way of joining pieces -> (cost, T, glue, cut, want, text)"""
    T, on = a; mix = on == 2; on = False if mix else on; t = time.time(); legal.GLUE = on; legal.NOGLUE.clear(); lo = G["lo"]; base = G["base"]; tag = f"T {T / 1e6:.2f}M {'glued' if on else 'mixed' if mix else 'joined'}"
    sh = Shape(base, lo, T); want = sh.want(); lazy = {}; known = {}; pace = None; keep = []
    try:
        for _ in range(80):
            P = cutnet(want, mix); P.T = T; P.lazy = lazy; P.slow = None; n = len(P.K); P.known = {k: v for k, v in known.items() if k.split("__")[0] not in want}
            if not on: [P.fit(i, min(n, i + 12)) for i in range(0, n, 12) if n > 12]; known = P.known   # short pieces first: they find the needed rewrites in seconds, the whole net takes minutes
            r = P.look(0, n) if CTX < 2 else ""
            if not isinstance(r, str): cut = [0, n]; break
            m = re.match(r"(\S+) needs (\d+) steps", r) if on else None
            if on and not m and sh.drop(r): want = sh.want(); continue
            if on and not m: raise Unsupported(r)   # glued tensors: one context only
            if on: P.slow = m[1], int(m[2]), P.lim(0, n)
            else:
                try:
                    cut = P.greedy(); cut = balance(P, cut) if len(cut) > 2 else cut; keep.append((P.cost(cut, BATCH), cut, P, want))
                    # a join that kept a context short for lack of buffer: also plan it from the end (small pieces wait), the faster plan is taken
                    if len(cut) > 2 and any([sh.drop(z) for z in sorted({z for z in P.memo.values() if isinstance(z, str) and "too much memory" in z and re.search(r"layer (\w+?)(?:__c\d+)? \(concat ", z)})]): want = sh.want(); continue
                    break
                except Unsupported as e:
                    if not P.slow and sh.drop(str(e)): want = sh.want(); continue
                    if not P.slow and keep: break
                    if not P.slow: raise
            if sh.more(*P.slow, known): want = sh.want()
            else: z = P.slow[0].split('__')[0]; lazy[z] = max(lazy.get(z, 0), P.slow[1]); pace = P.slow[0]; want = sh.want()
        else:
            if not keep: raise Unsupported("splits do not settle")
        if keep: _, cut, P, want = min(keep, key=lambda z: z[0])
        if not on and len(cut) > 2: cut = balance(P, cut)
        w = sum(getattr(x.P.get("kernel"), "size", 0) for x in P.net.L.values() if x.op in ("conv", "dw") and getattr(x, "P", None))
        if not on and lazy:
            try: cut = min(cut, P.strict(), key=lambda q: P.cost(q, BATCH))
            except Unsupported: pass
        c = P.cost(cut, BATCH) + (w * mcut.WBYTE / BATCH if len(cut) > 2 else 0); return c, T, 2 if mix else on, cut, want, f"{tag}: {len(cut) - 1} contexts, {c * 1e6:.0f} us, split {len(sh.p)} most {max(sh.p.values(), default=0)}, slowest {[P.look(a, b)[2] for a, b in zip(cut, cut[1:])]}, pace {pace}, {time.time() - t:.0f} s"
    except (Unsupported, KeyError, ValueError) as e: return 1e18, T, on, None, want, f"{tag}: {str(e)[:150]}, {time.time() - t:.0f} s"
def one(a):
    """contents of one context (own process): the plain form, then faster ones"""
    n, want, on = a; legal.GLUE = bool(on); legal.NOGLUE.clear(); asm.SINGLE = 0; r = None, None, None, "?", []
    try: c = owncc.C(n, want=want, log=G.get("log")); c.net.mc = n.mc; c.tries = 40; K, ne = c.compile(None); r = K, ne, c.info, None, getattr(c, "l4_portals", [])
    except (Unsupported, ValueError) as e: r = None, None, None, str(e)[:300], []
    return better(n, r) if os.environ.get("OWN_CPLAN", "1") == "1" else r
def better(n, r):
    """the planner of single contexts (plan.py: pieces of every kind of layer) for one context. An almost empty chip was left with one slow depthwise layer before (invres_m_8: 11 of 512 subclusters, 24 FPS)"""
    now = r[2]["bottleneck"][1] if r[0] is not None else 1 << 60
    if now < 20000: return r   # 0.05 ms per frame
    PL = owncc.planner(); legal.GLUE = True; legal.NOGLUE.clear(); log = G.get("log") or (lambda *a: None); D = {}; t = time.time(); tag = next(iter(n.L))
    try: S = PL.search(n)
    except (Unsupported, KeyError, AssertionError, AttributeError, TypeError, ValueError, IndexError) as e: log(f"context at {tag}: no plan {e!r}"[:200]); return r
    def build(A):
        for j, cy, sc, b, w in A:
            try: legal.GLUE = True; legal.NOGLUE.clear(); c = owncc.C(n, want=w); c.net.mc = n.mc; K, ne = c.compile(None, budget=b, plan=False, strict=True)
            except (Unsupported, KeyError, RuntimeError, AssertionError, ValueError) as e: yield j, None, str(e)[:140] or repr(e)[:140]; continue
            cy = c.info["bottleneck"][1]
            if cy < D.get("cy", now): D.update(cy=cy, r=(K, ne, c.info, None, getattr(c, "l4_portals", [])))
            yield j, cy, None
    best, L = PL.rounds(S, build, tries=12, now=now); log(f"context at {tag}: {now} -> {D.get('cy')} steps, best plan {S[0][:2] if S else None}, {len(L)} refused {L[-1:]}, {time.time() - t:.0f} s"); return D.get("r", r)
def pool(f, A):
    if len(A) == 1 or JOBS < 2: return [f(a) for a in A]
    import crew; return list(crew.run(f, A, min(JOBS, len(A))))   # not Pool: it waits for ever when a helper is killed (RULES 279)
class Kept:
    """stands in for owncc.C in mc.build: hands out the finished contexts (recompiling if L4 engines overlap across contexts, RULES 298)"""
    def __init__(s, n, want=None): s.net = n; s.n = n; s.want = want or {}; s.l4_used_engs = set()
    def compile(s, *a, **k):
        K, ne, s.info, _, lp = s.n.done
        engs = {p["eng"] for p in lp}
        if engs and (engs & s.l4_used_engs):
            c = owncc.C(s.n, want=s.want, log=G.get("log")); c.net.mc = s.n.mc; c.l4_used_engs = set(s.l4_used_engs); c.tries = 40
            K, ne = c.compile(None); s.info = c.info; s.l4_portals = getattr(c, "l4_portals", []); return K, ne
        s.l4_portals = lp; return K, ne
class Later(Exception): pass   # the plan got slower than the next one: (cost, cut)
def several(P, cut, on, out, log, have, limit=1e18):
    for _ in range(12):
        if cut[-1] < len(P.K): raise Unsupported(f"internal: cut {cut} for {len(P.K)} layers, {P.net.name}, round {_}")
        P.want = {**P.known, **P.want}; nets = mc.cut(P.net, {k: next(i for i, b in enumerate(cut[1:]) if a < b) for a, k in enumerate(P.K)}); S = mc.streams(nets); todo = []
        for i, (n, (I, O)) in enumerate(zip(nets, S)):
            n.mc = dict(ins=I, outs=O); n.key = cut[i], cut[i + 1], repr(sorted(I.items())), repr(sorted(O.items()))
            if n.key not in have: todo.append(n)
        w = lambda n: {k: v for k, v in P.want.items() if k.split("__")[0] in {z.split("__")[0] for z in n.L}}
        for n, r in zip(todo, pool(one, [(n, w(n), on) for n in todo])): have[n.key] = r
        bad = next((i for i, n in enumerate(nets) if have[n.key][0] is None), None)
        if bad is None:
            for n in nets: n.done = have[n.key]
            return mc.build(P.net, nets, out, P.want, mk=Kept), cut
        a, b = cut[bad], cut[bad + 1]; why = have[nets[bad].key][3]; log(f"context {bad} [{a}, {b}): {why[:120]}")
        if b - a < 2: raise Unsupported(f"context {bad}: {why}")
        P.memo[a, b] = why; n = a + max(1, (b - a) * 5 // 6)
        while n > a + 1 and isinstance(P.look(a, n), str): n -= 1   # e.g. an end between many parallel pieces: too many streams
        cut = cut[:bad + 1] + [n]
        while cut[-1] < len(P.K):
            j = P.far(cut[-1])
            if j == cut[-1]: raise Unsupported(f"no context can hold layer {P.K[j]}: {P.look(j, j + 1)}")
            cut.append(j)
        c = P.cost(cut, BATCH)
        if c > limit: raise Later(c, cut)
    raise Unsupported(f"no cut could be placed ({why})")
def compile(net, out, why, log=lambda *a: None):
    t = time.time(); keep = legal.GLUE, LY.MAXB, asm.SINGLE; legal.TWIN = True; LY.MAXB = min(LY.MAXB, MAXB); G.clear(); G["net"] = net; G["log"] = log; COST.clear(); LY.cost = cost
    try:
        legal.GLUE = False; G["cutnet"] = mcut.Plan(fresh(), log=lambda *a: None).net; b = G["cutnet"].L; ops = [x for x in b.values() if x.op not in ("input_layer", "output_layer")]
        G["base"] = b; G["lo"] = {k: least(x) for k, x in b.items() if (x.op == "conv" and x.groups == 1 or (x.op == "dw" or x.op == "resize" and x.c == x.o) and len(x.inp) == 1) and (x.o > 8 or canw(x)) and "__" not in k}; top = max([1e6, *map(least, ops)]) * 1.5
        Ts = [FIX] if FIX else [top / 1.4 ** i for i in range(9) if top / 1.4 ** i > 1.2e5]; table(); log(f"table of {len(G['tab'])} layers, {time.time() - t:.0f} s"); R = pool(plan, [(T, 2) for T in Ts] + [(T, True) for T in Ts[::2] if CTX < 2] + [(T, False) for T in Ts[1::3]]); [log(r[5]) for r in R]
        R = sorted((r for r in R if r[3]), key=lambda r: r[0]); tp = round(time.time() - t, 1); err = Unsupported(f"{why}; no cut into contexts either"); seen = set(); R = [(*r, {}) for r in R[:8]]
        while R:
            R.sort(key=lambda r: r[0]); c, T, on, cut, want, text, have = R.pop(0)
            if (z := (on, tuple(cut), repr(sorted(want.items())))) in seen: continue
            seen.add(z); log("build", text); legal.GLUE = bool(on); legal.NOGLUE.clear(); P = cutnet(want, on == 2); P.T = max(T * 1.01, max(P.look(a, b)[0] if not isinstance(P.look(a, b), str) else 0 for a, b in zip(cut, cut[1:]))) if len(cut) > 2 else 9e18
            try:
                if cut[-1] != len(P.K): raise Unsupported(f"internal: the cut was made for {cut[-1]} layers, the net has {len(P.K)}")
                if len(cut) == 2:
                    n = fresh(); q = owncc.C(n, want=dict(want), log=log); q.tries = 60; asm.SINGLE = keep[2]; i = q.compile(out); i.update(contexts=1, est=round(1 / c, 1))
                else:
                    asm.SINGLE = 0; I, cut = several(P, cut, on, out, log, have, 1.03 * R[0][0] if R else 1e18); c = max(c, P.cost(cut, BATCH)); i = dict(layers=sum(z["layers"] for z in I), clusters=[z["clusters"] for z in I], sc=[z["sc"] for z in I], bottleneck=[z["bottleneck"] for z in I], contexts=len(cut) - 1, cut=[P.K[a] for a in cut[1:-1]], est=round(1 / c, 1))
                i.update(T=round(T), glued=on, t_plan=tp, t_big=round(time.time() - t, 1), first=why[:120]); return i
            except Later as e: R.append((*e.args[:1], T, on, e.args[1], want, text + " (cut again)", have)); log(f"later: {len(e.args[1]) - 1} contexts, {e.args[0] * 1e6:.0f} us")
            except (Unsupported, ValueError) as e: err = e; log("refused", str(e)[:150])
        raise Unsupported(str(err))
    finally: legal.TWIN = False; legal.GLUE, LY.MAXB, asm.SINGLE = keep; G.clear(); COST.clear(); LY.cost = cost_
