"""mkconv.py [test] OP:K:S:FUSED ... : train the library of owncc_layers/mylib.py on all oracle layers and keep it in owncc/data; words that need two levels of flags are fitted here (deep). test = hold-out by shape"""
import sys, os, pickle; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "lay")); import mylib as ML, numpy as np, lnb as B
DEEP = int(os.environ.get("DEEP", "0")); MP = HERE + "/data/lib_{}_{}_{}_{}.pkl"; ML.MP = MP; _ev = ML.ev; _word = ML.Words.word
def ev(f, e):
    while f and f[0] == "d":
        if e[f[1]] not in f[2]: raise KeyError(f"flag {f[1]}={e[f[1]]} not seen")
        f = f[2][e[f[1]]]
    return _ev(f, e)
def sub(s, f, i):
    if (f, i) not in s.sub: s.sub[f, i] = ML.Words([s.L[j] for j in np.nonzero(s.fl[f][0] == i)[0]])
    return s.sub[f, i]
def word(s, y, dep=2):
    y = np.asarray(y, float); r = _word(s, y)
    if r or not dep or not DEEP: return r
    best = None
    for f in [f for f in s.fl if not isinstance(f, tuple)]:
        code, q = s.fl[f]; D = {}
        if best is not None and len(q) >= len(best[1]): continue
        for i, v in enumerate(q):
            ix = np.nonzero(code == i)[0]
            D[v] = word(sub(s, f, i), y[ix], 0)
            if D[v] is None: break
        else: best = (f, D)
    if best: return ("d",) + best
    if dep < 2: return None
    od = [f for f in ("od", "k") if f in s.fl]
    for f in od:
        code, q = s.fl[f]; D = {v: word(sub(s, f, i), y[np.nonzero(code == i)[0]], 1) for i, v in enumerate(q)}
        if all(D.values()): return ("d", f, D)
    return None
_in = ML.Words.__init__
def init(s, L): _in(s, L); s.sub = {}
ML.Words.__init__ = init; _prep = ML.prep; _fam = ML.fam
def fixsd(e, sd):
    """the pieces read full rows: size and step of the source rows (training rows only)"""
    if not e.get("r"): return
    for b, a in zip(e["I"], (0x8000, 0x9000)): b["u"] = sd["WF"] * b["u"] // -(-e["w"] // B.LN); L_ = e["r"]["L"][a]; b["S"] = (L_[6] // (b["n"] - 1) if a == 0x9000 else L_[33] if e.get("od") in ("col", "mid") or e["k"] == 1 else L_[27]) or b["u"] if b["n"] > 1 else b["S"]
def sdfeat(e):
    sd = e["sd"]; W = e["W"]; C = -(-e["c"] // B.LN); e["sp"] = sd["sp"]; F = dict(x0=sd["x0"], WF=sd["WF"], WFc=sd["WF"] * e["c"], WFC=sd["WF"] * C * 8, WWc=(sd["WF"] - W) * e["c"], W1c=(W + 1) * e["c"], W1C=(W + 1) * C * 8, Wp=W + 1, Wp2=W + 2, W2c=(W + 2) * e["c"])
    F.update(accF=16 * C * (2 * sd["WF"] + 1), accG=16 * e.get("G", 1) * e.get("R", 1) * (2 * sd["WF"] + 1), WF21=2 * sd["WF"] + 1, WF2=2 * sd["WF"], V2s=max(2 * e["V"] - (4 if sd["sp"] == 0 else 2), 0), WFW=sd["WF"] - W, WFx=sd["WF"] - sd["x0"])
    e["X"].update(x0=sd["x0"], WF=sd["WF"]); e["T"].update(F, WcG=(W + 1) * e["c"] * e.get("G", 1), W2cG=(W + 2) * e["c"] * e.get("G", 1))
def prep(L):
    for e in L:
        sd = e.get("sd") or (e.get("r") or {}).get("sd")
        if sd and "x0" in sd: e["sd"] = sd; fixsd(e, sd) # sd["WF"] * b["u"] // e["W"] if e.get("r") else b["u"]; b["S"] = (e["r"]["L"][0x8000][27] or e["r"]["L"][0x8000][33] or b["u"]) if e.get("r") and b["n"] > 1 else b["S"]   # rows of the source are full rows
    out = _prep(L)
    for e in out:
        if e.get("sd"): e["fu"] = 2 + (len(e["I"]) > 1); sdfeat(e)
    for e in out: q = 16 * e["G"] * e["R"]; e["T"]["acc"] = q * (2 * e["W"] + 1); e["T"]["acc1"] = q; e["T"]["acc4"] = 16 * e["G"] * (e["R"] * e["W"] - 1); e["T"]["accv"] = q * (2 * e["V"] + 1)   # room for partial sums inside the subcluster (of 2048)
    return out
def fam(*a, **k): return [e for e in _fam(*a, **k) if not e["dup"]]
ML.FL += ["sp"] if "sp" not in ML.FL else []; ML.prep = prep; ML.fam = fam; ML.ev = ev; ML.Words.word = word
if __name__ == "__main__":
    import multiprocessing as mp, collections
    for a in [x for x in sys.argv[1:] if ":" in x]:
        op, k, s, f = a.split(":"); K = (op, int(k), int(s), int(f))
        if sys.argv[1] != "test": ML.save(*K); continue
        L = ML.fam(*K); print("==", a, "distinct layers", len(L), "shapes", len({(e["h"], e["w"], e["c"], e["o"]) for e in L}), flush=True)
        for e in L: e["r"] = {a: b for a, b in e["r"].items() if a in ("PROG", "L", "probe", "name")}
        with mp.Pool(5) as p: Z = p.map(ML.run, [(f, L, K[:3]) for f in range(5)])
        C, why, bad = (sum((z[i] for z in Z), collections.Counter()) for i in range(3)); print(dict(C)); print("unseen", len(why), why.most_common(6)); print("words without formula", collections.Counter(m for z in Z for m in z[3]).most_common(12)); print("counters", [(x, n) for x, n in bad.most_common() if x[0] == "ctr"][:6]); print("words", [(x, n) for x, n in bad.most_common() if x[0] != "ctr"][:12])
