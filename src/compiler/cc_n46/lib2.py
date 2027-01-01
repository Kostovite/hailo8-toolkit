"""lib2.py: complete layer library = canonical program library (canon.py) + table words (Words of lay/mylib.py) + own loop encoder.
 lib2.py save|test OP:K:S:FUSED ...   ; test = hold-out by shape, counts layers whose program AND all words are right"""
import sys; ARG2 = sys.argv[1:]
if __name__ == "__main__": sys.argv = sys.argv[:1]
import mkconv, mylib as ML, canon as CN, norm, collections, pickle, os, hashlib, struct, functools
from ecc import ecc; HERE = os.path.dirname(os.path.abspath(__file__)); P2 = HERE + "/data/l2_{}_{}_{}_{}.pkl"; import lnb as BB
def path(*K): return P2.format(*K).replace(".pkl", "" if BB.BITS == "a8_w8_a8" else "." + BB.BITS) + (".pkl" if BB.BITS != "a8_w8_a8" else ".pkl")
import enc, lp, gpt, gcol, phr2, keys1, gp16, gph, gp11, gp81
def stream(p, lab): return lp.tree(p, lab)
def encode(t): return enc.encode(t)   # (bytes, labels, rows); the shared encoder (owncc_layers/enc.py)
# ---- words
def words(L):
    F = ML.Words(L); W = {}; u = {}; import numpy as np
    for a in sorted({a for e in L for a in e["r"]["L"]} - {0xcc}):
        n = max(len(e["r"]["L"].get(a, [])) for e in L); Y = np.array([(list(e["r"]["L"].get(a) or []) + [0] * n)[:n] for e in L], float); W[a] = []
        for j in range(n):
            if a == 0 and 37 <= j < 49 or a in (0x8000, 0x9000) and j == 0: W[a].append("core"); continue
            k = Y[:, j].tobytes()
            if k not in u: u[k] = F.word(Y[:, j])
            W[a].append(u[k])
    if BB.LO == 4 and L[0].get("fu") == 1 and L[0]["k"] == 3 and all(e["r"]["L"][0xa000][3] == own3(e) for e in L): W[0xa000][3] = "own3"
    return W
def own3(e): return -(-e["w"] // 4) * (8 * e["G"] * e["nsc"] - 1)   # fused 3x3 with 16-bit result: words of the second input per row - 1 per half tile
def book(L):
    if BB.LO == 4 and BB.LN == 8: return gph.book(L)
    if BB.LN == 4: import gp16; Z = [(e, gp16.cut(e)) for e in L]; return gp16.learn([z for z in Z if not isinstance(z[1], str)])[0]
    """phrase book of the generator (gpt.py) from the layers in order r1"""
    Z = [(e, phr2.cut(e)) for e in L if e["od"] == "r1" and e["c"] > 1]; Z = [z for z in Z if not isinstance(z[1], str)]; B = gpt.learn(Z)[0]; return B if L[0]["ho"] == L[0]["h"] else gpt.close(B)
def stail(L, op, k, s):
    if not (BB.BITS == "a16_w16_a16" and op == "conv" and (k, s) == (3, 1) and L[0].get("fu") == 2): return {}
    Z = [(e, gp16.cut(e)) for e in L]; return gp16.learn([z for z in Z if not isinstance(z[1], str)])[0]["tail"]
def train(L, op, k, s): return dict(TS=stail(L, op, k, s), B=book(L) if op == "conv" and k == 3 and L[0].get("fu", 0) < 2 else None, P=CN.train(L, op, k, s), W=words(L), seen={(e["od"], min(e["G"], 9), e["R"]) for e in L}, cc=len(L[0]["r"]["L"][0xcc]), prog=max(len(e["r"]["PROG"]) // 16 for e in L))
def pwords(M, e): return {a: [None if f == "core" else own3(e) if f == "own3" else ML.ev(f, e) for f in v] for a, v in M["W"].items()} | {0xcc: [0] * M["cc"]}
def sbook(M, s):
    """phrases of whole pictures + row ends which only strips have (a first strip of one unit)"""
    if "SB" not in M: B = lib("conv", 3, s, 0)["B"]; M["SB"] = {**B, "tail": {**(M.get("TS") or {}), **B["tail"]}}
    return M["SB"]
def predict(M, e):
    """as predict_; a form the first library refuses is asked in the second one (data/a2_*: later stock samples, RULES 100)"""
    try: return predict_(M, e)
    except KeyError:
        if not M.get("ADD"): raise
        t, w = predict_(M["ADD"], e); A = M["ADD"]; c = A["P"]["map"].get(tuple(e[f] for f in A["P"]["K"]))
        if "sizes" in A and (e["h"], e["w"], e["c"], e["o"]) not in A["sizes"] and (not c or A["P"]["tpl"][c.most_common(1)[0][0]]["n"] < 2): raise KeyError("form seen in one sample only")   # held-out test: 4 of 15 such 5x5 stride 2 programs wrong, none of 198 with two samples or more
        return t, pwords(M, e)   # words from the first library: it knows more buffer forms (the later samples have one row per block only: a wrong read step, wrong data on the chip)
def padpass(t, e):
    """order col with a zero point: the pass over a row of padding (it starts with the word 0x0 / 0xa00 / 0x0) multiplies every channel and kernel column once: channels * columns - 1 turns of its loop. The phrases learned other counts for one group (144 turns for 16 channels, 11 for 8: wrong on the chip, RULES 102)"""
    mac = lambda x: x[2][0] >> 21 & 1 if x[0] == "r" else any(map(mac, x[2])); n = e["c"] * e["k"] - 1; st = [0]
    def f(t):
        o = []
        for x in t:
            if x[0] == "r": st[0] = 1 if tuple(x[2]) == (0, 0xa00, 0) else st[0]
            elif st[0] == 1 and len(x[2]) > 2 and all(q[0] == "r" or len(q[2]) == 1 for q in x[2]) and mac(x) and x[2][0][0 if x[2][0][0] == "r" else 2] and not (x[2][0] if x[2][0][0] == "r" else x[2][0][2][0])[2][0] >> 3 & 1: x = (x[0], n, x[2]); st[0] = 0
            else: x = (x[0], x[1], f(x[2]))
            o.append(x)
        return tuple(o)
    return f(t)
def predict_(M, e):
    """(program bytes, tables) or KeyError(reason)"""
    if M.get("LAST") and e["wr"] and e["od"] == "col" and not e["ip"] and not e["op"]:   # last width piece, strip not full, second input: stock has another program per remainder (RULES 280); own small samples, any number of units
        Q = M["LAST"]; CN.extra(e)
        try: t = CN.predict(Q["P"], e, relax=False); w = pwords(Q, e); e["via"] = "library last piece"; return padpass(t, e) if "2560" in repr(t) else t, w
        except KeyError: pass
    if M.get("UNITS") and e["nsc"] > 1:   # width piece of a conv 3x3 with a second input: stock has it with one unit per round only, n units = nunit.py (RULES 103.204)
        import nunit
        n = e["nsc"]; G = e["var"][1]; g = 8 * n * G
        if e["od"] != "col" or e["ip"] or e["op"] or e["o"] % g: raise KeyError("units: only order col, full rows, whole rounds")
        z = dict(e["E1"]); t, _ = predict__(M, z); t = nunit.go(t, n); w = pwords(M, e); w[0] = list(w[0]); w[0][3] = w[0][4] = n - 1; e["via"] = "units"
        return (padpass(t, e) if "2560" in repr(t) else t), w
    t, w = predict__(M, e); return (padpass(t, e) if e["od"] == "col" and e["k"] == 3 and M["P"]["K"][0] != "x" and "2560" in repr(t) and not e.get("dw") else t), w
def wide(e): e["Wc"] = e["W"] if e["W"] < 10 else 10 + e["W"] % 2; return e   # second library: a map of 8 strips turns a loop once that runs in every wider one (own class)
def predict__(M, e):
    CN.extra(e)
    if BB.LN == 8 and BB.LO == 8 and M["P"]["K"] == ("ip", "op", "Wa3", "Wb3") and not e["ip"] and not e["op"]:   # join along the width: written from the sizes, any two widths
        import joinw; Wb = e["X"]["Wb"]; e["via"] = "formula"; return joinw.gen(e["V"] - Wb, Wb, e["c"], e["h"]), pwords(M, e)
    if "seen4" not in M: M["seen4"] = {(a, b, min(c, 4)) for a, b, c in M["seen"]}
    own = BB.BITS == "a16_w16_a16" and e["k"] == 1 and M["P"]["K"][:3] == ("ip", "op", "N") and e["c"] > 2 and not e["ip"] and not e["op"]   # 16-bit conv 1x1: written from the sizes (gp11.py), any groups / rounds
    if own: w = pwords(M, e); e["via"] = "formula"; return gp11.gen(e), w
    if BB.LN == 8 and e["k"] == 1 and M["P"]["K"][:3] == ("ip", "op", "N") and e["od"] == "r1" and e["c"] > 2:   # 8-bit input 1x1: written from the sizes (gp81.py)
        try: w = pwords(M, e); e["via"] = "formula"; return gp81.gen(e), w
        except KeyError: pass
    if M.get("PZ") and M["PZ"].get("whole"):   # whole conv 3x3 stride 1 in order col (new samples zk3*, RULES 103.210): few output channels, zero point or not
        if e["od"] != "col" or (e["od"], min(e["G"], 9), min(e["R"], 4)) not in M["PZ"]["seen"]: return predict__(dict(M, PZ=None), e)
        try: t = CN.predict(M["PZ"]["P"], wide(dict(e)), relax=False)
        except KeyError: return predict__(dict(M, PZ=None), e)
        if e["G"] * e["R"] * (2 * -(-e["w"] // 8) + 1) >= 88: raise KeyError("partial sums of a strip row in banks: settings not known")   # 4 of 4 stock layers (64 outputs, 1 unit, 40 wide) differ in 9 words
        w = pwords(M, dict(e, pz=0)); e["via"] = "library k3"; return t, w
    if M.get("PZ") and e.get("pz"):   # width piece behind a layer with a zero point (every silu net): one more pass over the rows of padding in orders col and mid; the words are those of zero point 0 (959 of 959 stock layers, RULES 103.207)
        w = pwords(M, dict(e, pz=0)); e["via"] = "library pz"
        if (e["od"], min(e["G"], 9), min(e["R"], 4)) in M["PZ"]["seen"]:
            try: return CN.predict(M["PZ"]["P"], wide(dict(e))), w
            except KeyError:
                if e["od"] != "r1": raise
        if e["od"] == "r1": return CN.predict(M["P"], dict(e, pz=0)), w   # order r1: the same program (stock 7 of 7)
        raise KeyError("order / groups never seen")
    if M.get("PZ") and not e.get("inner"):   # classes the first library does not have (wide first layers of detectors): the new samples
        try: return predict__(M, dict(e, inner=1))
        except KeyError as no:
            if (e["od"], min(e["G"], 9), min(e["R"], 4)) not in M["PZ"]["seen"]: raise
            try: t = CN.predict(M["PZ"]["P"], wide(dict(e)))
            except KeyError: raise no from None
            e["via"] = "library 2"; return t, pwords(M, e)
    if (e["od"], min(e["G"], 9), min(e["R"], 4)) not in M["seen4"]: raise KeyError("order / groups never seen")
    w = pwords(M, e); e["via"] = "library"
    if BB.BITS == "a16_w16_a16" and e["k"] == 3 and e.get("fu", 0) == 2 and e["od"] == "r1" and e["c"] > 2:   # strip of a 16-bit conv: phrases of whole pictures (gp16.keys)
        try: t = gp16.gen(sbook(M, e["s"]), e); e["via"] = "generator"; return t, w
        except KeyError: pass
    if M.get("B") and e["od"] == "r1" and e["c"] > 1:
        try: t = (gp16 if BB.LN == 4 else gph if BB.LO == 4 else gpt).gen(M["B"], e); e["via"] = "generator"; return t, w
        except KeyError: pass
    try: return CN.predict(M["P"], e), w
    except KeyError as no:
        if WR and B8() and e["k"] == 3 and e["h"] == e["ho"] and e["w"] == e["wo"] and e.get("fu", 0) in (1, 3) and e["od"] == "col" and e["wr"] and not e["ip"] and not e["op"]:
            # last strip not full (28 = 3.5 strips) + second input: stock skips the load of the pixels behind the edge, the calculation is the same.  Their results are not valid in any form (the kernel still reaches the picture), nobody can read them: the program of the full strip, tables of the true width (RULES 258)
            try: t = CN.predict(M["P"], dict(e, wr=0, vr=0, w=8 * e["W"], wo=8 * e["V"], wl=3)); e["via"] = "full strip"; return t, w
            except KeyError: pass
        if not (M.get("COL") and e["od"] == "col" and not e["ip"] and not e["op"]): raise
        t = gcol.gen(M["COL"], e)
        if "(0, 2560, 0)" in str(t): raise KeyError("start phrase not proven") from no   # start phrase with a full row of MACs: right for some sizes only (chip: wrong data for G = 1, R = 1)
        e["via"] = "generator"; return t, w
WR = os.environ.get("OWN_EDGEUNSAFE", "0") != "0"   # OFF: wrong on the chip (RULES 263): the 3x3 window at the last pixel does read the column behind the edge; stock shifts zeros in there (word 8704, no fetch)
def B8(): return BB.BITS == "a8_w8_a8"
def lib(*K): return lib_(BB.BITS, *K)
@functools.lru_cache(40)
def lib_(bits, *K):
    M = pickle.load(open(path(*K), "rb")); a = path(*K).replace("/l2_", "/a2_"); f = HERE + "/data/pc_%d%d%d.pkl" % K[1:]
    if bits == "a8_w8_a8" and K[0] == "conv" and (not K[3:] or K[3] < 2) and os.path.exists(f): M["COL"] = pickle.load(open(f, "rb"))
    if bits == "a8_w8_a8" and K in (("conv", 3, 1, 1), ("conv", 3, 1, 3)): M["P"]["pick"] = 1   # conv 3x3 + second input, full rows out: 67 counters fit "2" (kernel - 1) and "channels / 8" in the 7 stock samples; the same loops of the strip form are 2 in every layer (RULES 103.204)
    if bits == "a8_w8_a8" and K == ("conv", 3, 1, 3):
        M["UNITS"] = 1
        q = path(*K).replace(".pkl", "_last.pkl")
        if os.path.exists(q) and os.environ.get("OWN_LASTP", "1") != "0": M["LAST"] = pickle.load(open(q, "rb"))
    z = path(*K).replace(".pkl", "_pz.pkl")
    if bits == "a8_w8_a8" and (K[1:2] == (3,) and K[3:] == (2,) or K[:3] == ("conv", 3, 1) and K[3:] in ((), (0,))) and os.path.exists(z): M["PZ"] = pickle.load(open(z, "rb"))
    if os.path.exists(a): M["ADD"] = pickle.load(open(a, "rb"))
    return M
def run(a):
    fo, L, K = a; H = lambda e: int(hashlib.md5(repr([e[z] for z in ("h", "w", "c", "o")]).encode()).hexdigest(), 16) % 5; M = train([e for e in L if H(e) != fo], *K); C = collections.Counter(); bad = collections.Counter(); miss = [(hex(a), j) for a, v in M["W"].items() for j, f in enumerate(v) if f is None]
    for e in L:
        if H(e) != fo: continue
        try: t, w = predict(M, e)
        except KeyError as x: C["refused: " + str(x).strip("'\"")[:28]] += 1; continue
        b = [(hex(a), j) for a, v in w.items() if a != 0xcc for j, (x, y) in enumerate(zip(v, e["r"]["L"].get(a) or [0] * len(v))) if x is not None and (x - y) % (1 << 32)]; bad.update(b)
        try: encode(t)
        except (KeyError, AssertionError) as x: C["encoder: " + str(x)[:30]] += 1; continue
        t_, u = (gpt.opened(t), gpt.opened(e["tree"])) if e["via"] == "generator" else (t, e["tree"]); C[e["via"] + " " + ("program wrong " if t_ != u else "") + ("words wrong" if b else "") or "all right"] += 1
    return C, bad, miss
if __name__ == "__main__":
    from multiprocessing import Pool
    for a in ARG2[1:]:
        op, k, s, fu = a.split(":"); K = (op, int(k), int(s)); L = CN.fam(*K, int(fu)); L = [e for e in L if 0xe050 not in e["r"]["L"] and 0x1b8 not in e["r"]["L"]]   # one stock file whose table 0xe000 is written in two pieces
        if ARG2[0] == "save": M = train(L, *K); t = path(*K, int(fu)); pickle.dump(M, open(t + ".t", "wb")); os.replace(t + ".t", t); print("saved", a, len(L), "layers", len(M["P"]["map"]), "classes; words without formula", [(hex(a), j) for a, v in M["W"].items() for j, f in enumerate(v) if f is None]); continue
        with Pool(5) as p: Z = p.map(run, [(f, L, K) for f in range(5)])
        print("==", a, "layers", len(L), dict(sum((z[0] for z in Z), collections.Counter()))); print("   wrong words", sum((z[1] for z in Z), collections.Counter()).most_common(10), "no formula", collections.Counter(m for z in Z for m in z[2]).most_common(12))
