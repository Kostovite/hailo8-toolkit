"""canon.py: program library on canonical loop trees (norm.py): one template serves every width / height / depth, peeled and shared loops of the stock programs are gone; own loop encoder.
 canon.py test|show OP:K:S:FUSED ...   hold-out by shape: per-cycle streams of the predicted and the stock program must be the same"""
import sys; ARG = sys.argv[1:]
if __name__ == "__main__": sys.argv = sys.argv[:1]
import lnb as B, mkconv, mylib as ML, simp as SI, norm, lp, collections, pickle, os, hashlib, struct, itertools
from ecc import ecc
CF = "/dev/shm/hailo_swarm/m2/canon2.pkl"
def one(r):
    """loop tree exactly as the compiler wrote it (calls written out). Loop counts are operands of the next word: never fold or open a loop"""
    try: return lp.tree(r["PROG"], r["L"][0xcc])
    except lp.Bad: return None
def canon(L):
    """canonical trees of oracle layers, cached by program"""
    from multiprocessing import Pool
    C = pickle.load(open(CF, "rb")) if os.path.exists(CF) else {}; k = lambda r: hashlib.md5(r["PROG"] + repr(r["L"][0xcc]).encode()).digest(); new = {k(e["r"]): dict(PROG=e["r"]["PROG"], L={0xcc: e["r"]["L"][0xcc]}) for e in L}; new = {a: b for a, b in new.items() if a not in C}
    if new:
        with Pool(8) as p: C.update(zip(new, p.imap(one, new.values(), chunksize=2)))
        t = CF + str(os.getpid()); pickle.dump(C, open(t, "wb")); os.replace(t, CF)
    return [C[k(e["r"])] for e in L]
# ---- counts
PR = [("n",), ("h",), ("ho",), ("W",), ("V",), ("c",), ("C",), ("o",), ("O8",), ("G",), ("R",), ("GR",), ("c1",), ("K8",), ("ce",), ("ev",), ("wr",), ("hW",), ("cW_",), ("kW_",), ("G8",), ("c", "G"), ("c", "R"), ("c", "GR"), ("C", "G"), ("h", "W"), ("ho", "W"), ("ho", "V"), ("h", "V"), ("W", "c"), ("W", "R"), ("W", "GR"), ("h", "c"), ("W", "C"), ("Go",), ("R", "G8"), ("V", "O8"), ("V", "o")]
P2 = [(a, i, b, j) for a in ("h", "ho", "W", "V", "c", "R", "G", "GR", "C", "O8") for b in ("h", "ho", "W", "V", "c", "R", "G", "GR", "C", "O8") if a < b for i in (0, 1, 2) for j in (0, 1, 2) if i or j]
def feat(e):
    X = e["X"]
    if "Wb" in X: X = dict(X, V=X["Wb"])   # join along the width: the second loop runs over the strips of the second input
    z = {f"2*{a}": 2 * X[a] for a in ("h", "ho", "W", "V", "c", "R", "G", "n", "Go") if a in X}
    if "c" in X: z["3*c"] = 3 * X["c"]   # pass over a row of padding: every channel and kernel column once
    if "W" in X and "C" in X: z["(W-1)//2*C"] = (X["W"] - 1) // 2 * X["C"]; z["(W-1)//2*c"] = (X["W"] - 1) // 2 * X.get("c", 0); z["(V-1)//2*C"] = (X["V"] - 1) // 2 * X["C"]
    for a, i, b, j in P2:
        if a in X and b in X: z[f"({a}-{i})*({b}-{j})"] = (X[a] - i) * (X[b] - j)
    for p in PR:
        if all(a in X for a in p):
            v = 1
            for a in p: v *= X[a]
            for d in (1, 2, 4, 8): z["*".join(p) + (f"//{d}" if d > 1 else "")] = v // d
            if len(p) == 1: z["up" + p[0] + "/2"] = -(-v // 2)
    return z
cost = lambda a: a.count("(") * .6 + 0 if a == "c" and 0 else a.count("*") + a.count("//") * (1 if a[-1] != "2" else .7) + a.count("up") + (a in ("cW_", "kW_", "hW", "GR", "G8"))
def fit(F, y):
    """candidate formulas name + k of a counter; constants first when it never moves (a size that is the same in all samples stays a candidate: a constant 127 was the 128 input channels of every sample)"""
    out = [("const", y[0])] if len(set(y)) == 1 else []
    for a in F[0]:
        k = y[0] - F[0][a]
        if -9 <= k <= 6 and all(f[a] + k == v for f, v in zip(F, y)) : out.append((a, k))
    return sorted(out, key=lambda q: (q[0] != "const", cost(q[0]) + abs(q[1]) * .1 + (q[1] > 0) * .3, q))
def ev(q, f): return q[1] if q[0] == "const" else f[q[0]] + q[1]
def inst(t, c):
    """template + counts -> tree; count 0 = loop not there"""
    c = iter(c)
    def f(t): return tuple(x if x[0] == "r" else ("l", next(c), f(x[1])) for x in t)
    return f(t)
def cut1(t):
    """a count of 1 = no loop; 0 = another form of the program"""
    o = ()
    for x in t:
        if x[0] == "r": o += (x,)
        elif x[1] < 1: raise KeyError("counter range")
        else: b = cut1(x[2]); o += b if x[1] == 1 else (("l", x[1], b),)
    return o
def cut0(t): return tuple(x if x[0] == "r" else ("l", x[1], cut0(x[2])) for x in t if x[0] == "r" or x[1] > 0)
KEY = {("conv", 1, 1): ("ip", "op", "N", "Gc", "c5", "W2k", "R2", "br"), ("conv", 3, 1): ("od", "ip", "op", "wr", "G", "R3", "N", "W4", "ho3", "pf", "c5", "pz"), ("conv", 3, 2): ("od", "ip", "op", "wr", "ho2", "G", "R3", "N", "Wc", "ho3", "pf", "c5", "pz"), ("dw", 3, 1): ("od", "ip", "op", "wr", "C3", "cr", "ho3", "W4"), ("dw", 3, 2): ("od", "ip", "op", "wr", "ho2", "C3", "cr", "ho4", "Wc"), ("activation", 1, 1): ("ip", "op", "wh", "W4p", "cr", "Cb"), ("maxpool", 1, 2): ("ip", "op", "ho2", "vr", "V4", "Wo"), ("concat", 1, 1): ("ip", "op", "W2k"), ("ew_add", 1, 1): ("bz", "C3", "ip", "op", "V3")}
KEY.update({(*k, 1): (*v, "fr", "or_") for k, v in list(KEY.items()) if k in (("conv", 1, 1), ("conv", 3, 1))})   # fused with an add: feed repeat of the second input + odd outputs
for k_ in (5, 7): KEY["dw", k_, 1] = ("ip", "op", "wr", "C3", "cr", "ho3", "W4"); KEY["dw", k_, 2] = ("ip", "op", "wr", "ho2", "C3", "cr", "ho4", "Wc")
KEY["concatw", 1, 1] = ("ip", "op", "Wa3", "Wb3"); KEY["resize", 1, 1] = ("ip", "op", "Vo", "C3", "cr")
for b_ in (2, 4): KEY["space_to_depth", b_, b_] = KEY["depth_to_space", b_, b_] = ("ip", "op", "Wo", "W4", "V3", "wr", "vr")   # attention layers
K16 = {("activation", 1, 1): ("ip", "op", "W4p", "cr", "zi")}   # 16-bit compute
keys = lambda op, k, s, fu: keys_(op, k, s, fu) + ((("Wc",) if op == "activation" else ("hv", "V4") if op == "ew_add" else ("hv",)) if (B.LN, B.LO) == (8, 4) else ())   # 8 -> 16 bit: the last tile of 8 pixels may give only half a tile pair of the output
keys_ = lambda op, k, s, fu: KEY[op, k, s] + ("sp",) if fu == 2 else KEY[op, k, s, 1] + ("sp",) if fu == 3 else keysn(op, k, s, fu)
keysn = lambda op, k, s, fu: K16[op, k, s] if B.LN == 4 and (op, k, s) in K16 else KEY[(op, k, s, 1) if op == "conv" and fu else (op, k, s)]
SOFT = ("W4", "ho3", "c5", "R3", "N2", "N", "C3", "V3", "Gc")   # classes of sizes: a neighbour's template is tried when its own class is missing or for checking
def extra(e): e.update(hv=(-(-e["wo"] // 4) % 2) * min(-(-e["wo"] // 8), 4), W4=min(e["W"], 4), W4p=e["W"] if e["W"] < 4 else 4 + e["W"] % 2, R3=min(e["R"], 3), N2=min(e["nsc"], 2), V3=min(e["V"], 3), V4=min(e["V"], 4), c5=min(e["c"], 5), ho3=min(e["ho"], 3), ho4=min(e["ho"], 4))
def fam(op, k, s, fu):
    L = ML.fam(op, k, s, fu % 2) if op == "conv" else SI.fam(op, k, s)
    if op == "conv" and (k, s) == (3, 2): L = [e for e in L if e["od"] == "mid" or e["I"][0]["n"] < 2 or e["r"]["L"][0x8000][27] in (0, e["I"][0]["S"])]   # input stride of the oracle misread
    T = canon(L); [extra(e) for e in L]
    for e, t in zip(L, T): e["tree"] = t; [e.setdefault(f, 0) for f in ML.FL]
    return [e for e in L if e["tree"] is not None]
def bodies(t):
    """(depth, body template) of every loop in the order of the counts"""
    o = []
    def f(t, d):
        for x in t:
            if x[0] == "l": o.append((d, x[1])); f(x[1], d + 1)
    f(t, 0); return o
def flat(b, n=8):
    o = []
    for x in b:
        o += [x] if x[0] == "r" else ["("] + list(flat(x[1], n))
        if len(o) >= n: break
    return tuple(o[:n])
def train(L, op, k, s):
    """templates with counter formulas, class -> template. A counter with several possible formulas takes the one that loops with the same body, then loops of the same depth, have in well known templates"""
    K = keys(op, k, s, L[0].get("fu", 0)); T = collections.defaultdict(list)
    for e in L: t, c = norm.tpl(e["tree"]); T[t].append((e, c))
    M = dict(K=K, tpl={}, map={}); cls = collections.defaultdict(collections.Counter)
    AF = [feat(e) for e in L]; seen = {}; keep = []   # names that are equal in every layer (h = ho at stride 1 ..) count once
    for a in sorted(AF[0], key=cost):
        v = tuple(f[a] for f in AF)
        if v not in seen: seen[v] = a; keep.append(a)
    PB = collections.defaultdict(collections.Counter); PD = collections.defaultdict(collections.Counter); PF = collections.defaultdict(collections.Counter); KC = collections.defaultdict(set)   # constants seen in well known templates
    for t, l in T.items():
        F = [{a: f[a] for a in keep} for f in (feat(e) for e, _ in l)]; Q = [fit(F, [c[j] for _, c in l]) for j in range(len(l[0][1]))]; n = len({(e["h"], e["w"], e["c"], e["o"], e["nsc"]) for e, _ in l}); M["tpl"][t] = dict(q=Q, n=n)
        for q, (d, b) in zip(Q, bodies(t)):
            # a formula scores by how sharply the samples point at it
            q = [x for x in q if cost(x[0]) <= cost(q[-1 if q[0][0] == "const" else 0][0]) + .5] if len(q) > 3 else q
            if n > 3:
                for x in q: PB[b][x if x[0] != "const" else "const"] += 1 / len(q); y = x if x[0] != "const" else "const"; PD[d][y] += 1 / len(q); PF[d, flat(b)][y] += 1 / len(q); y == "const" and KC[d, flat(b)].add(x[1])
        for e, _ in l: cls[tuple(e[f] for f in K)][t] += 1
    for t, v in M["tpl"].items():
        for j, (d, b) in enumerate(bodies(t)):
            q = v["q"][j]
            if v["n"] <= 3 and q and q[0][0] == "const" and (d, flat(b)) in PF and q[0][1] not in KC[d, flat(b)]: q = v["q"][j] = [x for x in q if x[0] != "const"]   # a constant nobody else has is a formula seen once
            if len(q) < 2: continue
            g = lambda x: x if x[0] != "const" else "const"; tot = lambda P: sum(P.values()); P = PB[b] if tot(PB[b]) > 1 else PF[d, flat(b)] if tot(PF[d, flat(b)]) > 1 else None
            if P is None: P = {x: PD[d][g(x)] if x[0] != "const" else max(PD[d][g(y)] for y in q) for x in map(g, q)} if v["n"] <= 3 else PD[d]   # a value seen once with an unknown body: constant and formula stay both open
            z = sorted(((P.get(g(x), 0), x) for x in q), key=lambda z: -z[0]); v["q"][j] = [x for w, x in z if w >= z[0][0] * (.34 if v["n"] > 3 else .08)]
    M["map"] = {k: v for k, v in cls.items()}; return M
RELAX = [dict(W4=4), dict(Wc=lambda e: 8 + e["W"] % 2), dict(ho3=3), dict(R3=3), dict(R2=2), dict(N=3), dict(N=2), dict(W2k=2), dict(V4=4), dict(V3=3), dict(Wc=6), dict(Wc=5), dict(C3=3), dict(c5=5), dict(pf=False), dict(pf=True)]
def lookup(M, k, e):
    """template of the class; a missing size class is served by its larger neighbour (its counters then become 1 or 0)"""
    c = M["map"].get(k)
    if c:
        if len(c) > 1: raise KeyError("class not decided")
        return c.most_common(1)[0][0], ""
    K = M["K"]; hit = {}
    for r in RELAX:
        q = dict(zip(K, k)); ch = {f: (v(e) if callable(v) else v) for f, v in r.items() if f in q}
        if not ch or all(q[f] == v for f, v in ch.items()): continue
        q.update(ch); c = M["map"].get(tuple(q[f] for f in K))
        if c and len(c) == 1: hit.setdefault(c.most_common(1)[0][0], next(iter(ch)))
    if not hit: raise KeyError("program class")
    return hit
def count(M, t, f):
    c = []
    for q in M["tpl"][t]["q"]:
        v = {ev(x, f) for x in q}
        if not v: raise KeyError("counter without formula")
        if len(v) > 1 and M.get("pick"):   # loops over kernel rows, columns or groups: the class fixes them, so they are a constant <= 2 G; the other candidates are channel numbers that fit the few samples by chance (RULES 103.204)
            k = [x[1] for x in q if x[0] == "const" and 1 <= x[1] <= 2 * f["G"] and (len(q) > 0 and (M["tpl"][t]["n"] > 3 or f["G"] < 3))]
            if k: v = {k[0]}
        if len(v) > 1: raise KeyError("ambiguous counter")
        c.append(v.pop())
    if min(c + [0]) < 0: raise KeyError("counter range")
    return inst(t, c)
def predict(M, e, relax=False):
    """tree of the program or KeyError"""
    k = tuple(e[f] for f in M["K"]); f = feat(e); r = lookup(M, k, e); e["via"] = ""
    if isinstance(r, tuple): return cut1(count(M, r[0], f))
    if not relax: raise KeyError("program class")
    T = {}; w = None
    for t, n in r.items():
        try: T.setdefault(norm.norm(cut0(count(M, t, f))), n)
        except KeyError as x: w = x
    if len(T) != 1: raise KeyError("program class: neighbours disagree" if T else "program class")
    t, e["via"] = next(iter(T.items())); return t
def run(a):
    fo, L, K = a; H = lambda e: int(hashlib.md5(repr([e[z] for z in ("h", "w", "c", "o")]).encode()).hexdigest(), 16) % 5; M = train([e for e in L if H(e) != fo], *K); C = collections.Counter(); why = collections.Counter()
    for e in L:
        if H(e) != fo: continue
        try: t = predict(M, e)
        except KeyError as x: C[str(x)] += 1; why[str(x)[1:10], tuple(e[f] for f in M["K"])] += 1; continue
        ok = t == e["tree"]; C[("right" if ok else "WRONG") + (" by neighbour " + e["via"] if e["via"] else "")] += 1
        if not ok: why["WRONG" + e["via"], (e["r"], ) + tuple(e[f] for f in M["K"])] += 1
    return C, why
if __name__ == "__main__":
    from multiprocessing import Pool
    for a in ARG[1:]:
        op, k, s, fu = a.split(":"); K = (op, int(k), int(s)); L = fam(*K, int(fu)); M = train(L, *K); print("==", a, "layers", len(L), "templates", len(M["tpl"]), "classes", len(M["map"]), "ambiguous classes", sum(len(v) > 1 for v in M["map"].values()), "counters without formula", sum(not q for t in M["tpl"].values() for q in t["q"]), "of", sum(len(t["q"]) for t in M["tpl"].values()))
        amb = [(k, sorted(v.values())) for k, v in M["map"].items() if len(v) > 1]; print("  amb", amb[:6])
        for e in L: e["r"] = e["r"]["probe"] + "/" + e["r"]["name"]
        with Pool(5) as p: Z = p.map(run, [(f, L, K) for f in range(5)])
        print("  ", dict(sum((z[0] for z in Z), collections.Counter()))); print("  ", sum((z[1] for z in Z), collections.Counter()).most_common(6))
