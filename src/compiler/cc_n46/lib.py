"""lib.py: learned library of layer contents. For a family (op, k, s, fused) every program = template (chosen by a structural key) + loop counters, every table word = formula of the shape; formulas are exact
on all samples or the word is refused.   python lib.py test OP K S [f] [folds]   grouped hold-out: probes in the test fold are never used for the fit"""
import sys, collections, itertools, pickle, os, hashlib, numpy as np
from keyf import *
SC_ = np.array([1, 2, 4, 8, 16, .5, .25, .125, .0625, 256, 65536, -1, -2, -4, -8, -.5, -.25, -.125])
def tvec(d):
    d = {k: v for k, v in d.items() if k != "var"}; T = terms(d); return T
RICH = ["od", "dup", "G<4", "R<3", "W8<4", "w%8", "nsc<2", "I0p", "O0p", "I0f", "anyOrow", "o%8>0", "c<4"]
def dd(d, I, O, r=None, var=None):
    """all numbers of a layer that formulas may use"""
    d = dict(d); v = var; W8 = -(-d["w"] // 8); O8 = -(-d["o"] // 8); d["var"] = v
    if v: od, G, dup = v; m = 1 if dup else d["nsc"]; G = G or 1; d["G"] = G; d["G8"] = 8 * G; d["R"] = -(-O8 // (m * G)); d["cG"] = d["c"] * G; d["o1"] = 8 * G * d["R"]; d["cGR"] = d["c"] * G * d["R"]; d["GR"] = G * d["R"]; d["oN"] = 8 * m * d["GR"]; d["V"] = (1 if O[0]["p"] else -(-d["wo"] // 8)) * d["oN"]; d["X"] = O[0]["S"] if O[0]["S"] == 0x1000 else d["V"]
    else: d["V"] = (1 if O[0]["p"] else -(-d["wo"] // 8)) * d["o"]; d["V"] += d["V"] % 2; d["X"] = O[0]["S"] if O[0]["S"] == 0x1000 else d["V"]
    if r is not None and r["hn"]["type"] == "dw": d["dw"] = 1; d["V"] = (1 if O[0]["p"] else -(-d["wo"] // 8)) * d["o"]; d["V"] += d["V"] % 2; d["X"] = O[0]["S"] if O[0]["S"] == 0x1000 else d["V"]
    if len(I) > 1: d.update(nS1=(I[1]["n"] - 1) * I[1]["S"], U1=I[1]["u"], n1=I[1]["n"], T1=I[1]["S"])
    kk = d["k"] ** 2 if v else 1; d["si"] = 1 if I[0]["p"] else W8; d["so"] = 1 if O[0]["p"] else -(-d["wo"] // 8); d["nS"] = (d["n"] - 1) * d["T"]; d["mX"] = (d["m"] - 1) * d["X"]; d["scO"] = d["so"] * c8(d["o"]); d["mX8"] = (d["m"] - 1) * (0x1000 if O[0]["S"] == 0x1000 else d["scO"]); d["scI"] = d["si"] * d["c"]
    if v: wb = d["o1"] * kk * (1 if d.get("dw") else d["c"]); d["wl"] = d["o1"] + wb // 16; d["wq"] = -(-(16 * d["o1"] + wb) // 64) * 4
    d["siC1"] = d["si"] * (d["c"] - 1); d["soO1"] = d["so"] * (d.get("oN", c8(d["o"])) - 1); d["soN"] = d["V"]
    d["hs"] = [b["h"] for b in O if "h" in b]; return d
class Fit:
    """formulas for many words over the same samples"""
    def __init__(s, D, Q):
        s.D = D; s.Q = Q; T = [tvec({k: v for k, v in d.items() if k != "hs"}) for d in D]; s.names = [n for n in T[0] if all(n in t for t in T)]; s.X = np.array([[t[n] for t in T] for n in s.names], float); s.order = np.argsort([len(n) for n in s.names], kind="stable"); s.names = [s.names[i] for i in s.order]; s.X = s.X[s.order]
        s.feat = [f for f in Q[0] if all(f in q for q in Q)]; s.codes = {}
        for f in s.feat:
            v = [q[f] for q in Q]; u = list(dict.fromkeys(v))
            if 1 < len(u) <= max(2, min(9, len(v) // 3)): s.codes[f] = np.array([u.index(x) for x in v]), u
    def one(s, y, ix):
        """simplest exact formula on samples ix -> (cost, formula) or None"""
        v = y[ix]
        if (v == v[0]).all(): return (0, ("c", int(v[0])))
        X = s.X[:, ix]; j = int(np.argmax(v != v[0])); dx = X[:, j] - X[:, 0]; ok = dx != 0; a = np.where(ok, (v[j] - v[0]) / np.where(ok, dx, 1), 0); ok &= np.isin(a, SC_); c = v[0] - a * X[:, 0]; ok &= np.abs(c) <= 70000
        cand = np.nonzero(ok)[0]
        if not len(cand): return None
        good = cand[(np.abs(a[cand, None] * X[cand] + c[cand, None] - v) < 1e-6).all(1)]
        if not len(good): return None
        g = min(good, key=lambda i: (len(s.names[i]) + (a[i] != 1) + 2 * (abs(c[i]) > 64) + (c[i] != 0), i)); nd = len(set(X[g].tolist())); return (1 if nd > 2 else 3 if len(ix) > 2 else 6, ("t", s.names[g], float(a[g]), float(c[g])))
    def word(s, y):
        y = np.asarray(y, float); r = s.tree(y, np.arange(len(y)), 3); return r and r[1]
    def tree(s, y, ix, dep):
        """decision tree over discrete numbers, one exact formula per leaf -> (cost, node)"""
        r = s.one(y, ix)
        if r and (r[0] <= 1 or dep < 3 and len(ix) < 6): return r[0], ("f", r[1], len(ix))
        best = (r[0] + 2, ("f", r[1], len(ix))) if r else None
        if not dep or len(ix) < 4: return best
        yy = y[ix]; sc = []
        for f, (code, u) in s.codes.items():
            cd = code[ix]; vs = np.unique(cd)
            if len(vs) < 2: continue
            o = [s.one(y, ix[cd == v]) for v in vs]; bad = sum(len(ix[cd == v]) for v, z in zip(vs, o) if z is None); sc.append((bad / len(ix) * 40 + len(vs) + sum(z[0] for z in o if z) + sum((cd == v).sum() < 3 for v in vs), f, cd, vs, o, bad))
        sc.sort(key=lambda z: z[0])
        for _, f, cd, vs, o, bad in sc[:4 if dep > 1 else 1]:
            u = s.codes[f][1]; nd = {}; cost = len(vs)
            for v, z in zip(vs, o):
                k = ix[cd == v]; t = (z[0] + (3 if len(k) < 3 else 0), ("f", z[1], len(k))) if z else s.tree(y, k, dep - 1)
                if t is None: break
                nd[u[v]] = t[1]; cost += t[0]
            else:
                if best is None or cost < best[0]: best = (cost, ("s", f, nd))
        return best
def ev(fm, T, Q):
    if fm is None: raise KeyError("no formula")
    while fm[0] == "s":
        if Q.get(fm[1]) not in fm[2]: raise KeyError(f"{fm[1]}={Q.get(fm[1])} not seen")
        fm = fm[2][Q[fm[1]]]
    g = fm[1]
    if g[0] == "c": return g[1]
    v = g[2] * T[g[1]] + g[3]
    if abs(v - round(v)) > 1e-6 or v < 0 and v < -70000: raise KeyError(f"{g} not whole")
    return int(round(v)) & 0xffffffff
def fields2(p):
    """program -> (template bytes with counters and check bytes blanked, counters)"""
    return tmpl(p), cnts(p)
def stride_out(p): a = p['L'][0xa000]; return a[35] or a[33]
def samples_of(op, k, s, fused):
    out = []; BY = {(r["probe"], r["name"]): r for r in rows(refresh=False)}
    for d, I, O, r in data(op, k, s, fused, False):
        for j, (b, src) in enumerate(zip(I, r["hn"]["input"])):
            p = BY.get((r["probe"], src.split("/")[-1]))
            if p and p["hn"] and p["hn"]["type"] != "input_layer" and b["n"] > 1 and b["f"] == "cons": b["S"] = stride_out(p)
        d["T"] = I[0]["S"]
        v = var_of(r) if op in ("conv", "dw") else None
        if op in ("conv", "dw") and not isinstance(v, tuple): continue
        e = dd(d, I, O, r, v); out.append((e, disc(e, I, O, r), I, O, r))
    return out
def train(S):
    """-> model"""
    M = dict(tpl={}, n=len(S)); Tm = []
    for e, q, I, O, r in S: t, c = fields2(r["PROG"]); Tm.append(t)
    ids = {t: i for i, t in enumerate(dict.fromkeys(Tm))}; X = [(q, ids[t]) for (_, q, *_), t in zip(S, Tm)]
    M["key"], M["amb"] = findkey(X) if len(ids) > 1 else ([], (0, 1)); G = amb(X, M["key"])[2]; M["map"] = {k: v.most_common(1)[0][0] for k, v in G.items()}; rich = [f for f in RICH if all(f in q for q, _ in X)]; M["rich"] = rich; M["rmap"] = {k: dict(v) for k, v in amb(X, rich)[2].items()}
    for t, i in ids.items():
        L = [s for s, a in zip(S, Tm) if a == t]; F = Fit([s[0] for s in L], [s[1] for s in L]); C = np.array([cnts(s[4]["PROG"]) for s in L]); M["tpl"][i] = dict(t=t, shapes=len({tuple(s[0][z] for z in "hwco") for s in L}), c=[F.word(C[:, j]) for j in range(C.shape[1])], n=len(L))
    F = Fit([s[0] for s in S], [s[1] for s in S]); M["L"] = {}
    for a in sorted({a for s in S for a in s[4]["L"]}):
        n = max(len(s[4]["L"].get(a, [])) for s in S); Y = np.array([(s[4]["L"].get(a) or [0] * n) for s in S], float)
        if a in (0x8000, 0x9000) and len(S[0][2]) > 1: Y[:, 0] = 0
        if a == 0x0: M["L"][a] = [F.word(Y[:, j]) if j < 37 else ("hold",) for j in range(n)]
        elif a == 0xcc: M["L"][a] = None
        else: M["L"][a] = [F.word(Y[:, j]) for j in range(n)]
    for i in M["tpl"]:
        L = [tuple(s[4]["L"][0xcc]) for s, a in zip(S, Tm) if ids[a] == i]; M["tpl"][i]["cc"] = collections.Counter(L).most_common()
    return M
def pick(M, q):
    k = tuple(q[f] for f in M["key"]); r = M["rmap"].get(tuple(q[f] for f in M["rich"]))
    if k not in M["map"]: raise KeyError("program class " + str(dict(zip(M["key"], k))) + " not in the library")
    return M["map"][k], bool(r and set(r) == {M["map"][k]})
def predict(M, e, q):
    T = tvec({k: v for k, v in e.items() if k != "hs"}); i, sure = pick(M, q); t = M["tpl"][i]
    if t["shapes"] < 3 and any(f and f[0] == "f" and f[1][0] == "c" and f[1][1] > 1 for f in t["c"]): raise KeyError("program class seen with too few shapes")
    c = [ev(f, T, q) for f in t["c"]]; L = {a: [0 if f == ("hold",) else ev(f, T, q) for f in v] for a, v in M["L"].items() if v}; L[0xcc] = list(t["cc"][0][0]); return t["t"], c, L, sure
if __name__ == "__main__":
    op, k, s = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); fused = "f" in sys.argv[5:]; S = samples_of(op, k, s, fused); u = {}; S = [u.setdefault(repr((e, r["PROG"])), (e, q, I, O, r)) for e, q, I, O, r in S if repr((e, r["PROG"])) not in u]; nf = 5; C = collections.Counter(); bad = collections.Counter(); why = collections.Counter(); ex = {}
    shp = lambda e: tuple(sorted((k, v) for k, v in e.items() if k in "hwco" or k == "nsc")); H = lambda e: int(hashlib.md5(repr(shp(e)).encode()).hexdigest(), 16) % nf
    for fo in range(nf):
        tr = [x for x in S if H(x[0]) != fo]; te = [x for x in S if H(x[0]) == fo]; M = train(tr)
        for e, q, I, O, r in te:
            try: t, c, L, sure = predict(M, e, q)
            except KeyError as x: C["refused"] += 1; why[str(x)[:110]] += 1; continue
            g = "sure " if sure else "guess "; a = t == tmpl(r["PROG"]); b = a and c == cnts(r["PROG"]); w = [(hex(z), j) for z in L if z != 0xcc for j in range(len(L[z])) if not (z == 0 and j >= 37) and not (j == 0 and z in (0x8000, 0x9000) and len(I) > 1) and L[z][j] != r["L"][z][j]]; cc = L[0xcc] == r["L"][0xcc]
            C[g + ("all right" if a and b and not w and cc else "TEMPLATE wrong" if not a else "COUNTER wrong" if not b else "WORD wrong" if w else "label wrong")] += 1; [bad.update([z]) for z in w]
            if a and not b: j = next(j for j, (x, y) in enumerate(zip(c, cnts(r["PROG"]))) if x != y); ex.setdefault((len(t), j), (M["tpl"][pick(M, q)[0]]["c"][j], c[j], cnts(r["PROG"])[j]))
    print(op, k, s, "fused" if fused else "", "distinct", len(S), dict(C)); print("  bad words", bad.most_common(8)); print("  refusals", why.most_common(6)); print("  counters", list(ex.items())[:6])
