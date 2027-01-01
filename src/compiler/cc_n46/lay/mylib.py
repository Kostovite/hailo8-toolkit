"""mylib.py: layer library with a fixed structural key.  python mylib.py OP K S FUSED [folds] ["FILTER"] -> grouped hold-out (by shape) ; python mylib.py show OP K S FUSED
 program = template[key] + counters; words = formula per word, tree of at most 2 flags, leaf = c0 + a*T1 [+ b*T2]"""
import sys, xlib, collections, itertools, hashlib, numpy as np; import keyf; from pcls import data, tmpl, cnts
from keyt import items; import lnb as B
K11 = ("W2k", "Gc", "R2", "ip", "op", "N", "c5"); K33 = ("Wc", "wr", "Gc", "R2", "ip", "op", "od", "N", "ho3", "pz", "pf", "dup")
KEY = {("activation", 1, 1, 0): ("W3", "ip", "op", "wr", "N"), ("maxpool", 2, 2, 0): ("W3", "ip", "op", "wr", "N"), ("ew_add", 1, 1, 1): ("W3", "ip", "op", "wr", "N"), ("concat", 1, 1, 1): ("W3", "ip", "op", "wr", "N"), ("resize", 1, 1, 0): ("W3", "ip", "op", "wr", "up"), ("conv", 1, 1, 0): K11, ("conv", 1, 1, 1): K11 + ("fr",), ("conv", 3, 1, 0): K33 + ("Rm",), ("conv", 3, 1, 1): K33 + ("Rm", "fr"), ("conv", 3, 2, 0): K33 + ("Rm", "ho2")}
FL = ["bz", "no", "odd", "pf", "pz", "fr", "i1p", "i1f", "i11", "br", "ip", "op", "if_", "of_", "i1", "o1", "hs", "Gc", "Rm", "N", "wr", "Wc", "ho2", "od", "Wo", "of2", "anyrow", "or_", "cr", "W1", "in1", "on1", "c4", "V1"]
def prep(L):
    out = []
    for e in L:
        G, R, W, V, O8, OL, c, o, n = e["G"], e["R"], e["W"], e["V"], e["O8"], e["OL"], e["c"], e["o"], e["nsc"]; I, O = e["I"], e["O"]; m = 1 if e["dup"] else n
        e.update(W2k=min(W, 2), W3=min(W, 3), up=e["wo"] / e["w"], R2=min(R, 2), c5=min(c, 5), odd=(e["od"], e["dup"]), pf=OL % (m * G) != 0, wl=(e["w"] - 1) % B.LN * 8 // B.LN // 2, fu=int(len(I) > 1), i1p=I[-1]["p"], i1f=I[-1]["f"], i11=I[-1]["n"] == 1, no=len(O), Go=min(-(-(o - B.LN * G * m * (R - 1)) // B.LN), 9), Gc=min(G, 4), Rm=min(R, 3) - 1, Wo=W % 2, i1=I[0]["n"] == 1, o1=O[0]["n"] == 1, anyrow=any(b["f"] == "row" for b in O), or_=e["o"] % 8, cr=c % 8, W1=min(W, 2), V1=min(V, 2), in1=min(I[0]["n"], 6), on1=min(O[0]["n"], 6), c4=min(c, 9), ho3=min(e["ho"], 3))
        VO = -(-e["wo"] // B.LO); oO = -(-o // B.LO) * B.LO; VN = (1 if e["op"] else VO) * B.LN * m * G * R
        for b in O:
            if b["n"] > 1 and b["f"] == "row" and e.get("r") and (e["r"]["L"][0xa000][35] or e["r"]["L"][0xa000][33]) == VN != 0x1000: b["f"] = "cons"  # as many blocks as rows, but consecutive
            st = (e["r"]["L"][0xa000][35] or e["r"]["L"][0xa000][33]) if e.get("r") and len(O) == 1 else 0  # stride really used by the training layer
            if st and st % 0x1000 == 0 and st > VN and (b["n"] > 1 or b["u"] < st): b["f"] = "row"; b["S"] = st  # rows padded to whole 4 KB blocks
            elif b["n"] > 1 and b["f"] == "cons" or st == VN: b["S"] = VN
        e["of_"] = O[0]["f"]
        e["of2"] = (e["op"], e["of_"], e["o1"])
        X = dict(c=c, C=e["C"], c8=B.LN * e["C"], o=o, O8=O8, o8=B.LN * O8, h=e["h"], w=e["w"], w8=B.LN * W, W=W, wo=e["wo"], V=V, ho=e["ho"], G=G, G8=B.LN * G, OL=OL, R=R, GR=G * R, n=n, U=I[0]["u"], T=I[0]["S"], nr=I[0]["n"], Q=O[0]["u"], X=O[0]["S"], m=O[0]["n"], cG=c * G, cG1=c * (G - 1), cR=c * R, cGR=c * G * R, G81=B.LN * (G - 1), GR8=B.LN * G * R, R1=R - 1, wr=e["wr"], vr=e["vr"],
                 o0=min(B.LN * G * R, o), oN=B.LN * m * G * R, oV=(1 if e["op"] else V) * B.LN * O8, cW=(1 if e["ip"] else W) * c, oR=(1 if e["op"] else V) * B.LN * m * G * R, G8n=B.LN * G * m, oL=o - B.LN * m * G * (R - 1), W2=W // 2, Go=-(-(o - B.LN * G * m * (R - 1)) // B.LN), Go8=B.LN * -(-(o - B.LN * G * m * (R - 1)) // B.LN), H2=e["h"] // 2, C1=c - 1, Vo=(1 if e["op"] else V) * o, no2=2 ** (len(O) + 1) - 2, no=len(O), VO=VO, oO=oO, VN=VN, VN1=VN - (1 if e["op"] else V), V11=V + 1, W21=2 * W + 1, WR1=W * R - 1, WGN=W * B.LN * G * m, WGN1=W * B.LN * G * m - W, WGNR=W * B.LN * G * m * (R - 1))
        if len(I) > 1: X.update(U1=I[1]["u"], n1=I[1]["n"], T1=I[1]["S"], fr=e["fr"], K1=(I[1]["n"] - 1) * I[1]["S"])
        K = list(X); T = dict(X)
        P1 = [k for k in ("c", "W", "V", "G", "R", "GR", "O8", "n", "nr", "m", "U", "T", "Q", "X", "R1", "G8", "W2", "C1", "H2", "cG", "cG1", "V11", "W21", "WR1", "o0", "h", "ho", "w8", "wo", "o8", "c8", "oV") if k in X]
        for i, a in enumerate(P1):
            for b in P1[i:]: T[a + "*" + b] = X[a] * X[b]
        for a in ("U", "T", "Q", "X", "cW", "oV", "oR"): 
            for b, v in (("nr", I[0]["n"]), ("m", O[0]["n"])): T[f"{a}*({b}-1)"] = X[a] * (v - 1)
        for k in ("c", "cG", "cGR", "cR", "o0", "GR"):
            for d in (2, 4, 8, 16, 64): T[f"up({k}/{d})"] = -(-X[k] // d); T[f"dn({k}/{d})"] = X[k] // d
        T.update({f"{a}//{d}": X[a] // d for a, d in CV if a in X}); T["wr1"] = c * G * (R - 1) * e["k"] ** 2; T["wl"] = -(-c * G * R * e["k"] ** 2 // 8) ;
        if e["k"] > 3: T["macs"] = c * G * R * e["k"] ** 2; T["wtop"] = 1024 - -(-(128 * G * R + 8 * G * R * c * e["k"] ** 2) // 64) * 4   # large kernels: kernel words of one frame position, start of the weights in units of 16 bytes
        e["X"] = X; e["T"] = T; out.append(e)
    return out
SC = [1, 2, 4, 8, 16, 32, .5, .25, .125, 256, 65536, -1, -2, -4, -8, -16, -32, 64, 48, -48]
class Words:
    def __init__(s, L):
        s.L = L; s.n = sorted(L[0]["T"], key=lambda k: (k.count("*") + k.count("("), len(k))); s.X = np.array([[e["T"][k] for e in L] for k in s.n], float); u = {}; keep = []
        for i, k in enumerate(s.n):
            t = s.X[i].tobytes()
            if t not in u and np.ptp(s.X[i]) > 0: u[t] = i; keep.append(i)
        s.n = [s.n[i] for i in keep]; s.X = s.X[keep]; s.b = [i for i, k in enumerate(s.n) if k in L[0]["X"] or k in ("U*(nr-1)", "T*(nr-1)", "Q*(m-1)", "X*(m-1)")]; s.shp = np.array([hash((e["h"], e["w"], e["c"], e["o"], e["nsc"])) for e in L]); s.fl = {}
        for f in FL:
            v = [e[f] for e in L]; q = list(dict.fromkeys(v))
            if 1 < len(q) <= 9: s.fl[f] = (np.array([q.index(x) for x in v]), q)
        for a, b in itertools.combinations([f for f in s.fl if f in ("ip", "op", "if_", "of_", "i1", "o1", "hs", "odd", "fr", "i1p", "i1f", "i11", "Rm", "N", "ho2", "no", "anyrow", "W1", "V1")], 2):
            q = [(x, y) for x in s.fl[a][1] for y in s.fl[b][1]]; v = [(e[a], e[b]) for e in L]; q = [x for x in q if x in set(v)]; s.fl[a, b] = (np.array([q.index(x) for x in v]), q)
    def leaf(s, y, ix, two=False):
        """simplest exact formula on the samples ix; candidates come from about 20 samples, then all are checked"""
        v = y[ix]; ns = len(set(s.shp[ix].tolist()))
        if (v == v[0]).all(): return 0 if ns > 2 else 2, ("c", int(v[0]))
        if ns < 3: return None
        j = int(np.argmax(v != v[0])); st = max(1, len(ix) // 20); sub = np.array([0, j] + [i for i in range(1, len(ix), st) if i != j]); X = s.X[:, ix[sub]]; w = v[sub]; full = lambda i: s.X[i, ix]
        d = X[:, 1] - X[:, 0]; a = np.divide(w[1] - w[0], d, out=np.zeros(len(d)), where=d != 0); c = w[0] - a * X[:, 0]; g = np.nonzero(np.isin(a, SC) & (np.abs(c) <= 70000) & (np.abs(a[:, None] * X + c[:, None] - w).max(1) == 0))[0]
        g = [i for i in g if (a[i] * full(i) + c[i] == v).all()]
        if g: i = min(g, key=lambda i: (s.n[i].count("*") * 2 + (a[i] != 1) + (c[i] % 256 != 0) + 2 * (c[i] % 256 not in (0, 1, 2, 3, 4, 8, 252, 254, 255)), i)); return 1, ("t", s.n[i], float(a[i]), float(c[i]))
        if two and ns >= 5:
            for i in s.b:
                for a1 in (1, -1, 2, .5, 4, 8, .25, .125, 256, 65536):
                    r = w - a1 * X[i]; e = np.nonzero(r != r[0])[0]
                    if not len(e): continue
                    j2 = e[0]; d2 = X[:, j2] - X[:, 0]; a2 = np.divide(r[j2] - r[0], d2, out=np.zeros(len(d2)), where=d2 != 0); q = np.nonzero(np.isin(a2, SC))[0]; c2 = r[0] - a2[q] * X[q, 0]; q = q[(np.abs(c2) <= 70000) & (np.abs(a2[q, None] * X[q] + c2[:, None] - r).max(1) == 0)]
                    for z in q:
                        c0 = r[0] - a2[z] * X[z, 0]
                        if (a1 * full(i) + a2[z] * full(z) + c0 == v).all(): return 3, ("2", s.n[i], a1, s.n[z], float(a2[z]), float(c0))
        return None
    def word(s, y):
        y = np.asarray(y, float); al = np.arange(len(y)); r = s.leaf(y, al)
        if r: return ("f", r[1])
        for two in (0, 1):
            best = None
            if two:
                r = s.leaf(y, al, 1)
                if r: return ("f", r[1])
            for f, (code, q) in s.fl.items():
                if two and isinstance(f, tuple): continue
                P = {}; cost = 2 * isinstance(f, tuple)
                for i in range(len(q)):
                    r = s.leaf(y, al[code == i], two)
                    if r is None: break
                    P[q[i]] = r[1]; cost += r[0] + 1
                else:
                    if best is None or cost < best[0]: best = (cost, ("s", f, P))
            if best: return best[1]
        return None
CV = [("ho", 1), ("ho", 2), ("h", 1), ("h", 2), ("c", 1), ("G", 1), ("R", 1), ("GR", 1), ("V", 1), ("W", 1), ("W", 2), ("V", 2), ("O8", 1), ("C", 1), ("cG", 1), ("cR", 1), ("w", 1), ("wo", 1), ("nr", 1), ("m", 1), ("c", 2), ("ho", 4), ("W", 4), ("cW", 1), ("n", 1), ("G", 2), ("Go", 1), ("Go", 2), ("O8", 2), ("R", 2), ("G8", 1), ("Go8", 1), ("o", 1), ("o8", 1)]
def ctr(L, y):
    """loop counter: constant or name // d + k (few shapes are enough; None if nothing fits); ambiguity = number of other candidates kept"""
    ok = [("t", f"{a}//{d}", 1.0, float(k)) for a, d in CV if a in L[0]["X"] for k in [y[0] - L[0]["X"][a] // d] if -6 <= k <= 3 and all(e["X"][a] // d + k == v for e, v in zip(L, y))]
    if len(set(y)) == 1: return ("f", ("c", int(y[0]))), [o for o in ok if len({e["X"][o[1].split("//")[0]] for e in L}) == 1]
    if ok: return ("f", ok[0]), ok[1:]
    for f in ("Go", "Wo", "Rm", "or_", "ho2", "N", "Gc", "V1", "W1", "i1", "o1", "if_", "of_", "cr"):
        q = collections.defaultdict(list); [q[e[f]].append((e, v)) for e, v in zip(L, y)]
        if not 1 < len(q) < 5: continue
        P = {}
        for k, l in q.items():
            r = ctr1([e for e, _ in l], [v for _, v in l]); 
            if r is None: break
            P[k] = r
        else: few = any(P[k][0] == "c" and len({(e["h"], e["w"], e["c"], e["o"]) for e, _ in l}) < 3 for k, l in q.items()); return ("s", f, P), [("c", -1)] if few else []
    return None, []
def ctr1(L, y):
    if len(set(y)) == 1: return ("c", int(y[0]))
    for a, d in CV:
        k = y[0] - L[0]["X"].get(a, 0) // d
        if a in L[0]["X"] and -6 <= k <= 3 and all(e["X"][a] // d + k == v for e, v in zip(L, y)): return ("t", f"{a}//{d}", 1.0, float(k))
def ev(f, e):
    if f is None: raise KeyError("no formula")
    g = f[1]
    if f[0] == "s":
        k = tuple(e[a] for a in f[1]) if isinstance(f[1], tuple) else e[f[1]]
        if k not in f[2]: raise KeyError(f"flag {f[1]}={k} not seen")
        g = f[2][k]
    v = g[1] if g[0] == "c" else g[2] * e["T"][g[1]] + g[3] if g[0] == "t" else g[2] * e["T"][g[1]] + g[4] * e["T"][g[3]] + g[5]
    if v != int(v): raise KeyError(f"{g} not whole")
    return int(v) & 0xffffffff
HOLD = ("s2h", "s2i", "hh")  # probes never used in a fit (chip tests)
def fam(op, k, s, fu, flt="True", hold=False):
    L = [e for e in items(op, k, s, fu) if e["od"] is not None and not e["dup"] and not (fu and k == 3 and e["r"]["L"][0][5] != 2) and not any((o["n"], o["f"]) != (e["O"][0]["n"], e["O"][0]["f"]) for o in e["O"]) and e["r"]["probe"].startswith(HOLD) == hold]; L = [e for e in prep(L) if eval(flt, {"e": e}, e)]; u = {}
    for e in L: u.setdefault((e["r"]["PROG"], repr([e[z] for z in ("h", "w", "c", "o", "nsc", "I", "O")])), e)
    return list(u.values())
key = lambda e, op, k, s: tuple(e[f] for f in KEY[op, k, s, e["fu"]])
def train(L, *K):
    M = dict(K=K, tpl={}); G = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in L: G[tmpl(e["r"]["PROG"])][key(e, *K)].append(e)
    M["map"] = {}; cnt = collections.defaultdict(collections.Counter)
    for t, q in G.items():
        A = [e for l in q.values() for e in l]; C = np.array([cnts(e["r"]["PROG"]) for e in A]); cc = collections.Counter(tuple(e["r"]["L"][0xcc]) for e in A).most_common(1)[0][0]; u = {}
        for j in range(C.shape[1]): u[tuple(C[:, j])] = u.get(tuple(C[:, j])) or ctr(A, C[:, j].tolist())
        M["tpl"][t] = dict(c=[u[tuple(C[:, j])][0] for j in range(C.shape[1])], amb=[u[tuple(C[:, j])][1] for j in range(C.shape[1])], cc=cc, ns=len({(e["h"], e["w"], e["c"], e["o"]) for e in A}))
        for kk, l in q.items(): cnt[kk][t] += len(l)
    M["map"] = {k: v.most_common(1)[0][0] for k, v in cnt.items()}; F = Words(L); M["L"] = {}; u = {}
    for a in sorted({a for e in L for a in e["r"]["L"]} - {0xcc}):
        n = max(len(e["r"]["L"].get(a, [])) for e in L); Y = np.array([(e["r"]["L"].get(a) or [0] * n) for e in L], float); M["L"][a] = []
        for j in range(n):
            if a == 0 and j >= 37 or a in (0x8000, 0x9000) and j == 0: M["L"][a].append("core"); continue
            k_ = Y[:, j].tobytes()
            if k_ not in u: u[k_] = F.word(Y[:, j])
            M["L"][a].append(u[k_])
    M["F"] = F; M["seen"] = {(e["od"], min(e["G"], 9), e["R"]) for e in L}; pool(M, L); return M
def predict(M, e):
    k = key(e, *M["K"])
    if k not in M["map"]: raise KeyError(f"program class")
    if (e["od"], min(e["G"], 9), e["R"]) not in M["seen"]: raise KeyError("order / groups never seen")
    t = M["map"][k]; q = M["tpl"][t]; c = [ev(f, e) for f in q["c"]]
    for v, f, am in zip(c, q["c"], q["amb"]):
        if any(ev(("f", a), e) != v for a in am): raise KeyError("ambiguous counter")
    return t, c, {a: [None if f == "core" else ev(f, e) for f in v] for a, v in M["L"].items()} | {0xcc: list(q["cc"])}
def run(a):
    fo, L, K = a; H = lambda e: int(hashlib.md5(repr([e[z] for z in ("h", "w", "c", "o")]).encode()).hexdigest(), 16) % 5; M = train([e for e in L if H(e) != fo], *K); C = collections.Counter(); why = collections.Counter(); bad = collections.Counter()
    miss = [(hex(a), j) for a, v in M["L"].items() for j, f in enumerate(v) if f is None]
    for e in L:
        if H(e) != fo: continue
        r = e["r"]; kk = key(e, *K)
        if kk not in M["map"]: C["class unseen"] += 1; why[kk] += 1; continue
        t = M["map"][kk]
        if t != tmpl(r["PROG"]): C["template wrong"] += 1; continue
        cw = 0; ww = 0
        try: predict(M, e); sure = "sure "
        except KeyError as x: sure = "refused, "
        for j, (f, y) in enumerate(zip(M["tpl"][t]["c"], cnts(r["PROG"]))):
            try: x = ev(f, e) == y
            except KeyError: x = False
            if not x and sure[0] == "r": cw += 1; continue
            if not x: cw += 1; bad["ctr", len(t), j, M["tpl"][t]["ns"], str(f)[:60], y] += 1
        for a, v in M["L"].items():
            for j, f in enumerate(v):
                if f == "core": continue
                y = (r["L"].get(a) or [0] * len(v))[j]
                try: x = ev(f, e) == y; rr = str(f)[:70]
                except KeyError as z: x = False; rr = str(z)[:70]
                if not x: ww += 1; bad[hex(a), j, rr] += 1
        C[sure + "all right" if not cw and not ww else sure + "counters wrong" if cw and not ww else sure + "words wrong" if not cw else sure + "both wrong"] += 1
    return C, why, bad, miss
def pool(M, L):
    """a counter that is still ambiguous takes the formula of a similar template (same length, >= 85% equal rows) when that one is decided and agrees with the samples here"""
    T = M["tpl"]; S = collections.defaultdict(list); n = 0
    for e in L: S[tmpl(e["r"]["PROG"])].append(e)
    by = collections.defaultdict(list); [by[len(t)].append(t) for t in T]
    for t, q in T.items():
        if not any(q["amb"]): continue
        near = sorted(((sum(a == b for a, b in zip(t, u)) / len(t), T[u]["ns"], u) for u in by[len(t)] if u != t), key=lambda z: (-round(z[0], 2), -z[1])); near = [u for f, _, u in near if f >= .85]; C = [cnts(e["r"]["PROG"]) for e in S[t]]
        for j, am in enumerate(q["amb"]):
            if not am: continue
            for u in near:
                if T[u]["amb"][j] and u is not t: continue
                f = T[u]["c"][j]
                try: ok = f is not None and all(ev(f, e) == c[j] for e, c in zip(S[t], C))
                except KeyError: ok = False
                if ok: q["c"][j] = f; q["amb"][j] = []; n += 1; break
    return n
def slim(M): return {k: v for k, v in M.items() if k != "F"}
MP = xlib.H0 + "/data/lib_{}_{}_{}_{}" + ("" if xlib.BITS[0] == "a8_w8_a8" else "_" + xlib.BITS[0]) + ".pkl"
def save(op, k, s, fu):
    import pickle; M = slim(train(fam(op, k, s, fu), op, k, s)); pickle.dump(M, open(MP.format(op, k, s, fu), "wb")); print("saved", MP.format(op, k, s, fu), "templates", len(M["tpl"]), "classes", len(M["map"]))
if __name__ == "__main__":
    import multiprocessing as mp
    if sys.argv[1] == "save": save(sys.argv[2], *map(int, sys.argv[3:6])); sys.exit()
    op, k, s, fu = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); L = fam(op, k, s, fu, sys.argv[5] if len(sys.argv) > 5 else "True"); print("distinct layers", len(L), "shapes", len({(e["h"], e["w"], e["c"], e["o"]) for e in L}), flush=True)
    for e in L: e["r"] = {a: b for a, b in e["r"].items() if a in ("PROG", "L", "probe", "name")}
    with mp.Pool(5) as p: Z = p.map(run, [(f, L, (op, k, s)) for f in range(5)])
    C, why, bad = (sum((z[i] for z in Z), collections.Counter()) for i in range(3)); print(dict(C)); print("unseen", len(why), why.most_common(5)); print("words without formula", collections.Counter(m for z in Z for m in z[3]).most_common(40)); print("counters", [(x, n) for x, n in bad.most_common() if x[0] == "ctr"][:12]); print("words", [(x, n) for x, n in bad.most_common() if x[0] != "ctr"][:25])
