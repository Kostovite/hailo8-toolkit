"""kcol.py: conv programs in weight order col for any kernel height / width / dilation / padding at stride 1 (one output group per round, full rows in and out).
One pass per kernel row fed in: pre = rows of padding above (partial sums start, no input), warm = rows without an output yet, main = ho rows, flush = rows of padding below.
Every pass = head + V strips x R rounds of one cell + tail; a cell depends only on the class of its pass, of its strip, of the last strip's width and of the number of channels.
 kcol.py check : cut every stock program of the data set into these parts, put them together again, compare"""
import sys, os, collections; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lay")); import lp
JW = (8, 0, 0); DOT = ("r", 0, (0, 0, 0)); isj = lambda x: x[0] == "r" and x[2] == JW
class No(Exception): pass
def has(x): return isj(x) or x[0] == "l" and any(map(has, x[2]))
def fl(t):
    o = []
    for x in t: o += fl(x[2]) * x[1] if x[0] == "l" and has(x) else [x]
    return o
def segs(t):
    o = [[]]
    for x in fl(t): o[-1].append(x); isj(x) and o.append([])
    return [tuple(z) for z in o]
def runs(L):
    o = []
    for x in L:
        if o and o[-1][0] == x: o[-1][1] += 1
        else: o.append([x, 1])
    return sum((x if k == 1 else (("l", k, x),) for x, k in o), ())
lpn = lambda n, x: x if n == 1 else (("l", n, x),)
def passes(g):
    """classes of the passes in order; g = dict(kh, dh, pt, pb, h, ho)"""
    ext = (g["kh"] - 1) * g["dh"]; warm = ext - g["pt"]; main = g["h"] - warm
    if main < 0: return ["p"] * g["pt"] + ["w"] * g["h"] + ["e"] * -main + ["f"] * (g["pb"] + main)   # map lower than the reach below: h rows are read, the missing ones are empty passes without output (stock; a wait too many hangs until the next frame pushes, RULES 102)
    return ["p"] * g["pt"] + ["w"] * warm + ["m"] * main + ["f"] * g["pb"]
def sc(v, V):
    """strip classes: o only one, a first, b first of two, i inner, y last but one, z last"""
    return "o" if V == 1 else "z" if v == V - 1 else "b" if V == 2 else "a" if v == 0 else "y" if v == V - 2 else "i"
rc = lambda r, g: int(r == g["R"] - 1 and g["n"] > 1 and g["pf"])   # last round with fewer output groups than subclusters
def parts(g, t):
    """{part: nodes} for a stock tree; parts: start, (cell, pass class, strip class), (head, class), (tail, class)"""
    V, R = g["V"], g["R"]; P = passes(g); n = V * R; S = segs(t); D = {}
    if len(S) != len(P) * n + 1: raise No(f"cells {len(S) - 1} for {len(P)} x {n}")
    def put(k, x):
        if D.setdefault(k, x) != x: raise No("not the same everywhere: " + str(k[0]))
    f4 = lambda s: next((i for i, x in enumerate(s) if x[0] == "r" and x[1] & 4), None)
    D["end"] = S[-1]; prev = "start"
    for i, p in enumerate(P):
        X = S[i * n:(i + 1) * n]
        if p in "wm":
            j = f4(X[0])
            if j is None: raise No("no head")
            put(("tail", prev), X[0][:j]); put(("head", p), X[0][j:j + 2]); X[0] = X[0][j + 2:]
        else:
            if n > 1: j = len(X[0]) - len(X[1])
            elif (z := next((i for i, y in enumerate(X[0]) if y[0] == "l" and y[1] == g["kh"] - 1 and (y[2][0] == ("r", 0, (0x14, 0, 0)) if p == "p" else y[2][:2] == (DOT, ("r", 0, (0, 0x20000880, 0x8002))))), None)) is not None: j = z   # one strip, one round: the first words of the cell itself
            elif i + 1 < len(P) and P[i + 1] == p: a, b = X[0], S[i + 1]; j = len(a) - next((k for k in range(min(len(a), len(b)), -1, -1) if a[len(a) - k:] == b[len(b) - k:]), 0); j = min(j if i and prev != p else j, len(a) - 1)
            else: j = len(D["tail", "m"]) if ("tail", "m") in D else 0
            put(("tail", prev), X[0][:j]); X[0] = X[0][j:]
        prev = p
        for v in range(V):
            for r in range(R):
                x = X[v * R + r]
                if p in "wm" and v and not r:
                    if x[:1] != (DOT,): raise No("strip lead")
                    x = x[1:]
                put(("cell", p, sc(v, V), rc(r, g)), x)
    e = D.pop("end"); D["end"] = e[-2:]; put(("tail", prev), e[:-2]); return D
def empty(k, t):
    """pass of a missing row in front of the first output = the pass with an output (f) without its store, without the hand-over of the row"""
    if k[0] == "tail":
        i = next((i for i, x in enumerate(t) if x[0] == "l" and x[2] == (("r", 0, (0x1400, 0, 0x40000)),)), None)
        if i is None: raise KeyError("empty pass: unknown row end")
        return t[:i - 1]
    s = next((i for i, x in enumerate(t) if x[0] == "r" and x[1] == 2 and x[2] == (0, 0, 0x20)), None); j = None if s is None else next((j for j in range(s, len(t)) if t[j][0] == "l" and t[j][2][0] == ("r", 0, (14, 0, 0))), None)
    if j is None or t[s - 1] != DOT and t[s - 1][2] != (DOT,): raise KeyError("empty pass: unknown store")
    N = ("r", 0, (0, 0, 0x20)); return (*t[:s], N, t[s - 1], N, *t[j:])
def cuttable(x):
    """may this layer be cut along the width (RULES 251)"""
    g = getattr(x, "g", None) or {}
    return mine(x) and x.bits == "a8_w8_a8" and len(x.inp) == 1 and x.s == x.sw == 1 and x.wo == x.w and x.w % 8 == 0 and g["pt"] and g["pl"] == g["pr"] == (g["kw"] - 1) * g["dw"] // 2 and 0 < g["pl"] <= 8
def outwait(c, a):
    """the wait for a free output row stands only in the strip at the left edge of the picture, just before its first write. A piece that starts elsewhere needs it too: without it the piece never waits and writes over rows that a slower reader has not read (largek_l_8, RULES 277)"""
    st = lambda x: x[2][2] >> 10 & 1 if x[0] == "r" else any(map(st, x[2]))
    w = [i for i, x in enumerate(a) if x[0] == "r" and x[1] & 2]
    if not w: return c   # another round of the same strip: no wait there
    if any(x[0] == "r" and x[1] & 2 for x in c): return c
    i = w[0]; k = [j for j in range(len(c) - 1) if c[j] == ("r", 0, a[i][2]) and c[j + 1:j + 2] and st(c[j + 1])]
    if len(w) != 1 or len(k) != 1: raise KeyError(f"piece without left edge: no place for the wait for a free output row ({len(w)}, {len(k)})")
    return c[:k[0]] + (("r", a[i][1], a[i][2]),) + c[k[0] + 1:]
def strips(g, get, p):
    """cells of one row of a piece along the width, RULES 251: output strip v reads the strips v - 1, v, v + 1 of the full row; only the true edges of the picture shift zeros in.
    The step to the next strip is not in the cell: it is the word BEHIND the strip loop (first word of the next cell), executed in the delay slot. Pieces that do not start at strip 0 make one step more, their row end one less"""
    n = g["V"]; f, l = g["cut"]; cell = lambda s: [get(("cell", p, s, rc(r, g))) for r in range(g["R"])]
    step = lambda q: [(z[0],) + c[1:] for c, z in zip(q, cell("z"))]   # lead of the last cell: its first loop holds the step
    first = lambda q: q if f else [outwait(c, e) for c, e in zip(q, cell("a"))]
    if n == 1: return [cell("a") if f else first(cell("z" if l else "i"))]
    mid = first(cell("i"))   # the wait in every middle strip (stock does so in the last rows; it does not use a row up): the strips stay equal and in ONE loop, which holds the step to the next strip
    o = [cell("a") if f else mid] + [mid] * (n - 2); q = cell("z") if l else cell("i")
    return o + [q if f and n == 2 else step(q)]
def compose(g, get):
    V, R = g["V"], g["R"]; P = passes(g); rows = []; mem = {}
    def row(p):
        S = [[get(("cell", p, sc(v, V), rc(r, g))) for r in range(R)] for v in range(V)] if not g.get("cut") or p in "pfe" else strips(g, get, p); t = get(("tail", p))
        if p in "pfe": return runs([(c,) if False else c for l in S for c in l]) + t if g.get("o16") or len({c for l in S for c in l}) == 1 else runs([runs(l) for l in S]) + t
        B = [runs(l) for l in S]; return get(("head", p)) + runs([b + (DOT,) for b in B[:-1]]) + B[-1] + t
    for p in P: mem[p] = mem.get(p) or row(p)
    return get(("tail", "start")) + runs([mem[p] for p in P]) + get("end")
# ---- phrase book
def tpl(t, c): return tuple(x if x[0] == "r" else ("l", c.append(x[1]) or len(c), tpl(x[2], c)) for x in t)
def nest(t):
    """for every loop: does it hold another loop"""
    return sum(([any(y[0] == "l" for y in x[2])] + nest(x[2]) for x in t if x[0] == "l"), [])
def fill(t, n): return tuple(x if x[0] == "r" else ("l", n[x[1] - 1], fill(x[2], n)) for x in t)
def cut1(t): return sum((x if x[0] == "R" else (x,) if x[0] == "r" else cut1(x[2]) if x[1] == 1 else (("l", x[1], cut1(x[2])),) for x in t), ())
conf = lambda g: (g["kh"], g["kw"], g["dh"], g["dw"], g["pt"], g["pb"], g["pl"], g["pr"])
def mac(x): return x[2][0] >> 21 & 1 if x[0] == "r" else any(map(mac, x[2]))
def cut3(x):
    """cell of a row pass -> lead (partial sums of the strip before), kernel, end (last multiplication, store)"""
    i = max(j for j, y in enumerate(x) if mac(y)); return x[:1], x[1:i - 1], x[i - 1:]
def keys(g, k):
    """a part as pieces and what each piece depends on"""
    if g.get("cut"): g = dict(g, V=1 if k[0] == "tail" and (g["V"] == 1 or not g["cut"][0]) else 8)   # a piece uses the parts of a wide row
    if k[0] == "tail" and k[1] in "wm" and g["V"] == 1 and g["pt"]: return [(*k, "one")]   # maps of one strip: other row end (RULES 100)
    if k[0] != "cell": return [k]
    _, p, s, q = k; V = g["V"]; N = (g["O8"] % g["n"] if q else g["n"], g["n"] if q else 0) if p in "mf" else (0, 0)
    if p in "pf": return [("edge", p, *N)]
    v = 3 if s in "yz" and V < 4 else 4 if s in "yz" else 0; w8 = g["w"] % 8 if s in "obyz" else 0; s1 = "z" if s == "z" and V == 2 else s; v = 2 if s1 == "z" and V == 2 else v
    return [("lead", s, v, w8 if s == "y" else 0), ("kern", s, w8, min(g["c"], 4)), ("store", p, s, min(g["c"], 4), w8 if g["c"] < 4 else 0, *N)]
def pieces(g, k, x): return [x] if k[0] != "cell" or k[1] in "pf" else cut3(x)
def exact(g, z): return (*z, "w8", g["w"] % 8, min(g["c"], 5)) if not isinstance(z, str) and z[0] in ("store", "kern") and z[2 if z[0] == "store" else 1] in "obyz" else None   # 4 channels are folded in another way than 5 and more (kernels 7 wide)
def learn(L):
    """L = [(g, parts)] of one kernel -> {key: (template, counts)}; a count is a constant or channels - 1; a key with two answers is left out"""
    S = collections.defaultdict(lambda: collections.defaultdict(set))
    for g, D in L:
        for k, y in D.items():
            for z, x in zip(keys(g, k), pieces(g, k, y)):
                c = []; t = tpl(x, c); S[z][t].add((g["c"], tuple(c)))
                if exact(g, z): S[exact(g, z)][t].add((g["c"], tuple(c)))   # the store of a last strip can depend on its width with many channels too
    B = {}; bad = []
    for k, m in S.items():
        if len(m) > 1: bad.append(("template", k, [len(v) for v in m.values()])); continue
        (t, v), = m.items(); o = []
        for i in range(len(next(iter(v))[1])):
            q = {(c, n[i]) for c, n in v}; f = [("c", -1)] if all(n == c - 1 for c, n in q) else []; f += [("k", n) for n in {n for _, n in q}] if len({n for _, n in q}) == 1 else []
            if len(f) > 1: f = f[:1] if nest(t)[i] or f[1][1] >= 7 else f[1:]   # the loop that holds loops runs over the channels; no kernel up to 7 has a loop of 7
            o.append(f)
        if any(not f for f in o): bad.append(("count", k)); continue
        B[k] = (t, o)
    # a count seen with one channel number only: the loop whose body is a full kernel (it holds loops itself) runs over the channels
    return B, bad
def alias(g, z):
    """piece that has the same words (seen equal in all 260 pairs of the books; a partial last strip changes the strip before it only when it is narrower than the reach to the right)."""
    k, *q = z; w = lambda v: v == 0 or v >= g["pr"]
    if k == "kern" and w(q[1]): return {"y": (k, "y", 0, q[2]), "b": (k, "a", 0, q[2])}.get(q[0])
    if k == "lead" and q[0] == "b": return (k, "a", 0, 0)
    if k == "lead" and q[0] == "y" and w(q[2]): return (k, "y", 4, 0)
    if k == "store" and q[1] == "b" and not q[5]: return (k, q[0], "a", *q[2:])
def waits(t):
    """for every loop, in the order of the counts: is its body one idle step"""
    return sum(([len(x[2]) == 1 and x[2][0][0] == "r" and not any(x[2][0][2])] + waits(x[2]) for x in t if x[0] != "r"), [])
def ending(n, k):
    """write of the results and reload of k rows of partial sums: every unit has its own slot of 7 waits + 1 write, also a unit without channels in the last round (all stock forms, lab/rules/RULES 38)"""
    return (("l", 8, (DOT,)), F8) * (n == 1) + (lpn(n, (("l", 7, (DOT,)), F8)) + (N8,)) * (n > 1) + lpn(k, tuple(("r", 0, w) for w in ((14, 0, 0), (0, 0, 0x120), (8, 0, 0x120)))) + (("r", 0, JW),)
def get(B, g):
    def f(k): return sum(map(f1, keys(g, k)), ())
    A = books().get("any", {}) if B.get("lib", True) else {}
    def f1(z):
        if not isinstance(z, str) and z[:2] == ("store", "m") and max(z[5:7]) > 1:   # n units: the piece of one unit with another ending
            try: x = f1((*z[:5], 1, 0))
            except KeyError: x = ()
            e = ending(1, g["kh"] - 1)
            if x and x[-len(e):] == e: return x[:-len(e)] + ending(max(z[5:7]), g["kh"] - 1)
        if z[:2] == ("edge", "f") and max(z[2:4]) > 1:
            x = f1(("edge", "f", 1, 0)); e = ending(1, g["kh"] - 1)
            if x[-len(e):] == e: return x[:-len(e)] + ending(max(z[2:4]), g["kh"] - 1)
        u = exact(g, z); q = B.get(u) if u else None
        if q is None and u and g["dh"] == g["dw"] == 1 and (g["pt"], g["pl"]) == (g["kh"] // 2, g["kw"] // 2) and u[-2]: raise KeyError(f"last strip never seen: {u}")   # a piece of another width or channel class writes a wrong last column (chip: 7x7 at widths 9, 17, 25, 33)
        q = B.get(z) if q is None else q
        if q is None and z[0] == "store" and z[1] == "m" and z[3] == 4 and z in A and (b := B.get(("store", "m", z[2], 4, 0, 1, 0))):   # stores of more subclusters: the last multiplication as in the form with one, the rest is the same for all kernels
            return b[0][:2] + val(z, A[z])[2:]
        if q is None and z[:3] == ("store", "m", "o") and (y := (*z[:2], "a", *z[3:])) in A and (b := B.get(("store", "m", "o", 4, 0, 1, 0))): return b[0][:2] + val(y, A[y])[2:]   # one strip, several units
        if q is None and z[0] == "edge": q = A.get(z)
        if q is None and not isinstance(z, str) and (u := alias(g, z)) not in (None, z): return f1(u)
        if q is None: raise KeyError(f"program part never seen: {z}")
        return val(z, q)
    def val(z, q):
        n = []
        if z[0] == "store": q = (q[0], [[("k", 7)] if w and f == [("c", -1)] else f for f, w in zip(q[1], waits(q[0]))])   # a wait before a write is 7 steps (8 lanes); two phrases seen only with 8 channels were learned as channels - 1 (wrong on the chip with 16, RULES 102)
        for f in q[1]:
            v = {x[1] if x[0] == "k" else g["kh"] - 1 + x[1] if x[0] == "h" else g["c"] - 1 for x in f}
            if len(v) > 1: raise KeyError("ambiguous counter")
            n.append(v.pop())
        if min(n + [1]) < 1: raise KeyError("counter range")
        return cut1(fill(q[0], n))
    return f
F8 = ("r", 0, (0x200, 0x10800000, 0x429)); N8 = ("r", 0, (0x2c0, 0x10800000, 0x429))
def wide16(t, half):
    """store of 8-bit results -> store of 16-bit results (24 stock pairs 5x5 / 7x7, RULES 100): every value is shifted out alone, every unit gives two blocks of 4 columns; half = the last strip has only the first of them"""
    H = ("r", 0, (0x200, 0x10000000, 0 if half else 0x400)); o = []; i = 0; t = list(t)
    one = lambda i: i + 1 < len(t) and t[i][0] == "l" and t[i][2] == (DOT,) and t[i + 1] == F8
    while i < len(t):
        x = t[i]
        if one(i): o += [("l", x[1], (DOT, F8)), H]; i += 2; continue   # one unit, or the only unit of a last round
        if x[0] == "l" and len(x[2]) == 2 and x[2][0][0] == "l" and x[2][0][2] == (DOT,) and x[2][1] == F8:
            if i + 1 >= len(t) or t[i + 1] != N8: raise KeyError("16-bit store: unknown form")
            o += [("l", x[1], (("l", x[2][0][1], (DOT, F8)), H, N8)), H]; i += 2; continue
        o.append(x); o += [H] if x == N8 else []; i += 1
    return tuple(o)
def padval(t, kh, m, sync=""):
    """pass of a missing row when a missing pixel is not 0 (stock pairs with input zero point 0 / 128, lab/rules/padvchk.py): the book has the short form that skips the multiplications; here every group of partial sums gets padding
    value x kernel row, m = kernel width x channels steps for each of the kh rows"""
    r = lambda j, *w: ("r", j, w); A, D_, I_ = r(0, 8, 0x80000000, 0x220), r(0, 8, 0, 0x220), r(0, 0, 0x20000880, 0x8002); M = r(0, 0x200000, 0x20000000, 0x8000); E, F = (0x200000, 0, 0x8020), r(0, 0x200000, 0x80000000, 0x8020); t = list(t)
    i = next((i for i, x in enumerate(t) if x[0] == "l" and x[1] == kh - 1 and x[2][1:] == (I_, A, D_)), None)
    if i is None or t[i + 1] != DOT or t[i + 2][0] != "r" or t[i + 2][2] != (0, 0, 0x20): raise KeyError("padding row: unknown form")
    TAIL = t[i + 3:]
    q = (t[i][2][0], r(0, 0, 0xa00, 0), M) + ((A, D_, DOT, ("l", 2, (M,)), D_) if kh == 3 else (("l", kh - 2, (A, D_, DOT, M)), D_, D_))
    e = ("r", 0, E); q += lpn(m - 1, (DOT, e) + lpn(kh - 2, (F,))) + (e,) if m > (kh + 1) // 2 else (DOT,) + (lpn(m - 1, (e, ("l", kh - 1, (F,)))) if m > 1 else ())   # few steps: the loop turn starts one word later
    q += (("r", t[i + 2][1], E),)
    if "h" in sync: q = tuple(r(0, 0, 0x1e00, 0) if x == r(0, 0, 0xa00, 0) else x for x in q)
    head = t[:i]; j = next((j for j, x in enumerate(head) if x[2] == (0, 0x20000880, 0x808002)), None)
    if "b" in sync and j is not None: head = head[:j] + [r(0, 0, 0x1100, 0)] + head[j:]
    return (*head, *q, *TAIL)
def gen(B, g):
    f1 = get(B, g); f0 = lambda k: empty(k, f1((k[0], "f", *k[2:]))) if k[0] != "head" and k[1:2] == ("e",) else f1(k); f = (lambda k: padval(f0(k), g["kh"], g["kw"] * g["c"], os.environ.get("PADSYNC", "") if g["n"] > 1 else "") if k[0] == "cell" and k[1] in "pfe" else f0(k)) if g.get("pz") else f0
    if not g.get("o16"): return compose(g, f)
    return compose(g, lambda k: wide16(f(k), k[2] in "oz" and up4(g["wo"]) % 2 == 1) if k[0] == "cell" and k[1] in "mf" else f(k))
up4 = lambda n: -(-n // 4)
# ---- tables
def tables(g, I, O):
    """configuration tables; g = geometry with n subclusters and R rounds, I / O = input / output buffer descriptions {n: rows in the ring, S: distance of two rows}"""
    z = lambda n, **k: [k.get(f"_{i}", 0) for i in range(n)]; k1 = g["kh"] - 1; S = min(g["W"], g["V"]); R, W, V, c, n = g["R"], g["W"], g["V"], g["c"], g["n"]; ring = lambda b: (b["n"] - 1) * b["S"]; i, o = I[0], O[0]; one = 0x1010001
    top = (0x4000 - -(-(128 * R + 8 * R * c * g["kh"] * g["kw"]) // 64) * 64) // 16
    T = {0: {0: 1, 1: 1, 2: 2048 - 16 * R * (k1 * g["dh"] * S + 1), 3: n - 1, 4: n - 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff, 3: c * g["kh"] * g["kw"] * R - 1, 27: 1},
         0x8000: {1: 0xfff, 2: 2, 3: W * (c - 1), 6: S - 1, 9: ring(i), 15: 2, 26: 1, 27: W, 30: 1, 33: i["S"]}, 0xa000: {1: 0xfff, 2: V * (8 * n * R - 1), 4: V - 1, 11: ring(o), 15: 2, 16: 2, 26: V, 27: V * g["o"], 28: 1, 35: o["S"]},
         0xe000: {1: 0xfff, 2: 8 * R - 4, 3: 8 * k1 - 4, 4: 8 * k1 * (R * S - 1), 5: (g["dh"] - 1) * 8 * k1 * R * S, 29: 8 * k1 * R * S if g["dh"] > 1 else 0, 6: top, 16: 2, 26: 4, 27: 4, 28: 8 * k1, 30: top, 39: 0xf91, 40: 0xfee, 41: 1}}
    if g.get("o16"):   # 16-bit results: blocks of 4 columns
        V4 = up4(g["wo"]); u = 8 * n; T[0xa000].update({2: 1, 3: (u - 1) * V4, 4: u * V4 * (R - 1), 5: 2 * (V - 1), 17: 2, 26: 1, 27: V4, 28: u * V4, 29: 2})
    return T
# ---- the compiler side
import os, pickle, functools
BOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/kcol.pkl")
def geom(kh, kw, dh, dw, pt, pb, pl, pr): return dict(kh=kh, kw=kw, dh=dh, dw=dw, pt=pt, pb=pb, pl=pl, pr=pr)
def mine(x): return x.op == "conv" and getattr(x, "g", None) is not None and not x.g.get("re")   # re = written by wcol.py (rows read again)
def pads(x, p, ext):
    """(top, bottom, left, right) of a conv; ext = pads of a separate padding layer in front of it"""
    d = p.get("dilations") or [1, 1, 1, 1]; o = []
    for n, k, s, dl, m in ((x.h, x.k, x.s, d[1], x.ho), (x.w, x.kw, x.sw, d[2], x.wo)):
        if p.get("padding") == "VALID": o += [0, 0]; continue
        t = max((-(-n // s) - 1) * s + (k - 1) * dl + 1 - n, 0); a = t // 2; o += [t - a, a] if p.get("padding") == "SAME" else [a, t - a]
    return [a + b for a, b in zip(o, ext or [0] * 4)]
@functools.lru_cache(1)
def books(): return pickle.load(open(BOOK, "rb"))
part = lambda x, R: 128 * R * (x.g["kh"] - 1) * x.g["dh"] * -(-min(x.w, x.wo) // 8)   # bytes of partial sums in every subcluster
def full(x, n):
    """(rounds, bytes of all weights of one subcluster)"""
    O8 = -(-x.o // 8); R = -(-O8 // n); return R, -(-(128 * R + 8 * R * x.c * x.g["kh"] * x.g["kw"]) // 64) * 64
def room(x, n):
    """None = weights fit; bytes kept in the subcluster (rest in one L3 block); False = not possible"""
    R, b = full(x, n); S = 0x4000 - part(x, R)
    if S < 128 * R + 64 or part(x, R) + 128 * R > 0x4000: return False
    return None if b <= S else S if b - S <= 3 * 0x8000 else False   # three L3 blocks per subcluster are the most seen in stock files
def padv(x): import numpy as np; return int(np.asarray(x.P.get("padding_const_value", x.P.get("zero_point_in", 0))).reshape(-1)[0])
def geo(x, n):
    O8 = -(-x.o // 8); return dict(x.g, same=bool(x.g["pt"]), h=x.h, ho=x.ho, w=x.w, wo=x.wo, W=x.sd["WF"] if getattr(x, "sd", None) else -(-x.w // 8), cut=(x.sd["v0"] == 0, x.sd["v0"] + x.wo // 8 == x.sd["WF"]) if getattr(x, "sd", None) else None, V=-(-x.wo // 8), R=-(-O8 // n), G=1, n=n, c=x.c, o=x.o, O8=O8, pf=O8 % n != 0, o16=x.bits == "a8_w8_a16", pz=bool(padv(x)))
def ready(x, I, O, n, v):
    """(program tree, tables) or KeyError(reason)"""
    if v[0] != "col" or v[1] != 1 or any(b["p"] for b in I + O): raise KeyError("large kernels: one output group per round, full rows in and out")
    if x.bits not in ("a8_w8_a8", "a8_w8_a16") or len(x.inp) > 1 or getattr(x, "sd", None) and not cuttable(x): raise KeyError("large kernels: 8-bit input, one input, whole rows")
    if room(x, n) is False: raise KeyError("weights and partial sums do not fit")
    g = geo(x, n); B = books().get(conf(g))
    if B is None: raise KeyError("no program for kernel {kh}x{kw} dilation {dh}x{dw} padding {pt} {pb} {pl} {pr}".format(**x.g))
    L = lists(tables(g, I, O)); S = room(x, n)
    if S: L[0xe000][6] = L[0xe000][30] = (0x4000 - S) // 16
    return gen(B, g), L
def lists(T):
    """tables as lists; None = filled in by the placement"""
    L = {a: [T.get(a, {}).get(j, 0) for j in range(l)] for a, l in LEN.items()}
    for j in (*range(9, 17), *range(29, 37)): L[0][j] = 0x1010001
    L[0][37:49] = [None] * 12; L[0x8000][0] = None; return L
LEN = {0x8000: 44, 0xa000: 44, 0xb000: 44, 0: 50, 0xcc: 20, 0x120: 65, 0xe000: 42, 0xd000: 39}
def chain(w, H, S):
    """(part kept in the subcluster, L3 blocks: first the 32 KB next to the kept end of the weights; 8-byte words reversed)"""
    import l3; m = len(w) - S; mid = w[H:H + m]; q = []
    while mid: q.append(l3.rev(mid[-0x8000:])); mid = mid[:-0x8000]
    return w[:H] + w[H + m:], q
