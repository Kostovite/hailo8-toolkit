"""simp.py: library of the layers without a full kernel (dw, max / avg pool, add, concat) with the machinery of mylib.py: own feature set, own structural keys.
python simp.py key OP K S [KEY,...] ; test OP:K:S ; save OP:K:S"""
import sys, collections, lnb as B; ARG = sys.argv[1:]; import mkconv, mylib as ML, keyt, keyf, numpy as np
from pcls import data, tmpl, cnts
KS = {}
KS["dw", 3, 1] = ("Wc", "wr", "C3", "cr", "ho3"); KS["dw", 3, 2] = ("Wc", "wr", "ho2", "C3", "cr")
KS["maxpool", 1, 2] = KS["avgpool", 1, 2] = ("Wc", "ho2", "Vo")
for k_ in (5, 7): KS["dw", k_, 1] = KS["dw", 3, 1]; KS["dw", k_, 2] = KS["dw", 3, 2]
KS["resize", 1, 1] = ("Wc",)
KS["concat", 1, 1] = KS["concatw", 1, 1] = ("ip", "op"); KS["activation", 1, 1] = ("ip", "op")
KS["ew_add", 1, 1] = ("Vc",)
for b_ in (2, 4): KS["space_to_depth", b_, b_] = KS["depth_to_space", b_, b_] = ("Vc",)
for (a, b, c), v in KS.items(): ML.KEY[a, b, c, 0] = v
def even(o): return o + o % 2 if o > 4 else 8
def items(op, k, s, only=None):
    BY = {(r["probe"], r["name"]): r for r in keyt.xlib.everyrow()}; DD = [x for x in data(op, k, s, False, False) if not only or x[3]["probe"] == only]; Q = keyt.quant([x[3] for x in DD])
    for d, I, O, r in DD:
        for b, src in zip(I, r["hn"]["input"]):
            p = BY.get((r["probe"], src.split("/")[-1]))
            if p and p["hn"] and p["hn"]["type"] != "input_layer" and b["n"] > 1 and b["f"] == "cons": b["S"] = p["L"][0xa000][35] or p["L"][0xa000][33]
        od = "x"
        if op == "dw":
            v = keyf.var_of(r); od = v[0] if isinstance(v, tuple) else None
        yield dict(d, od=od, I=I, O=O, r=r, op_=op, cs=[z[3] for z in r["hn"]["input_shapes"]], **Q[r["probe"], r["name"]])
def prep(L):
    out = []
    for e in L:
        sd = e.get("sd") or (e.get("r") or {}).get("sd")
        if sd and "x0" in sd: e["sd"] = sd; mkconv.fixsd(e, sd)
        W = -(-e["w"] // B.LN); V = -(-e["wo"] // B.LN); I, O = e["I"], e["O"]; c, o = e["cs"][0], e["o"]; c1 = e["cs"][1] if len(e["cs"]) > 1 else 0; ip, op = I[0]["p"], O[0]["p"]; VN = (1 if op else V) * even(o) if B.BITS == "a8_w8_a8" else (1 if op else -(-e["wo"] // B.LO)) * (-(-o // 4) * 4 if o > 4 else 8)
        if e.get("r") and O[0]["n"] > 1 and O[0]["f"] == "cons": VN = e["r"]["L"][0xa000][35] or e["r"]["L"][0xa000][33]   # the compiler sometimes writes with a larger step
        for b in O:
            if b["n"] > 1 and b["f"] == "row" and e.get("r") and (e["r"]["L"][0xa000][35] or e["r"]["L"][0xa000][33]) == VN != 0x1000: b["f"] = "cons"
            if b["n"] > 1 and b["f"] == "cons": b["S"] = VN
        C, C1, O8 = -(-c // B.LN), -(-c1 // B.LN), -(-o // B.LN)
        e.update(W=W, V=V, C=C, O8=O8, c=c, ip=ip, op=op, hs=I[0]["host"], if_=I[0]["f"], of_=O[0]["f"], i1p=I[-1]["p"], i1f=I[-1]["f"], i1h=I[-1]["host"], i11=I[-1]["n"] == 1, i1=I[0]["n"] == 1, o1=O[0]["n"] == 1, no=len(O), Wc=W if W < 8 else 8 + W % 2, W2k=min(W, 2), wr=e["w"] % B.LN, vr=e["wo"] % B.LN, ho2=e["h"] % 2, ho3=min(e["ho"], 3), C3=min(C, 3), K3=min(C1, 3), cr=c % B.LN, k1r=c1 % B.LN, or_=o % B.LN, Wo=W % 2, wh=int(1 <= e["w"] % 8 <= 4), W1=W2(W), V1=W2(V), c4=min(c, 9), anyrow=any(b["f"] == "row" for b in O), od2=o % 2, in1=min(I[0]["n"], 6), on1=min(O[0]["n"], 6), Cb=C > 1, crn=c % B.LN > 0, c2=c % 2, k2=c1 % 2, Vc=min(V, 3), nsc=1, fu=0, G=1, R=1, Go=0, Rm=0, N=1, Gc=1, R2=0, Vo=V if V < 8 else 8 + V % 2, ceq=int(C == C1) * (1 + int(c % B.LN > 0)))
        X = dict(c=c, C=C, c8=B.LN * C, o=o, O8=O8, o8=B.LN * O8, h=e["h"], w=e["w"], w8=B.LN * W, W=W, wo=e["wo"], V=V, ho=e["ho"], U=I[0]["u"], T=I[0]["S"], nr=I[0]["n"], Q=O[0]["u"], X=O[0]["S"], m=O[0]["n"], VN=VN, ce=c + c % 2, oe=o + o % 2, ev=even(o), W2=W // 2, C1=c - 1, no=len(O), no2=2 ** (len(O) + 1) - 2, VN1=VN - (1 if op else V), wr=e["wr"], vr=e["vr"], V11=V + 1, cr=e["cr"], C81=C - 1, W11=W - 1, G=1, wq=B.LN * C + 4 * -(-e["k"] ** 2 * B.LN * C // 64), hW=e["ho"] * W, cW_=c * W)
        if e["op_"] == "concatw" if "op_" in e else (e.get("sd") or {}).get("Wb"): sd = e.get("sd") or e["r"]["sd"]; X.update(Wb=sd["Wb"], Wab=sd["Wb"] + W); e["Wb3"] = min(sd["Wb"], 3); e["Wa3"] = min(W, 3)
        X["kC1"] = e["k"] ** 2 * (C - 1)
        VO = -(-e["wo"] // B.LO); oO = -(-o // B.LO) * B.LO; X.update(WI=-(-e["w"] // B.LI), VO=VO, oO=oO, cI=-(-c // B.LI) * B.LI, VoO=VO * oO, Vo_=VO * o, WcI=-(-e["w"] // B.LI) * -(-c // B.LI) * B.LI, Wc_=-(-e["w"] // B.LI) * c)
        if len(I) > 1: X.update(kW_=c1 * W, c1=c1, K8=C1, k8=B.LN * C1, U1=I[1]["u"], n1=I[1]["n"], T1=I[1]["S"], K1=(I[1]["n"] - 1) * I[1]["S"], c1e=c1 + c1 % 2, Wc1=(1 if I[1]["p"] else W) * c1, k1r=e["k1r"], c88=B.LN * C + B.LN * C1)
        T = dict(X); P1 = [k for k in ("c", "W", "V", "C", "O8", "nr", "m", "U", "T", "Q", "X", "W2", "C1", "V11", "h", "ho", "w8", "wo", "o8", "c8", "ce", "oe", "ev", "o", "c1", "K8", "k8", "c1e", "n1", "T1", "C81", "W11") if k in X]
        for i, a in enumerate(P1):
            for b in P1[i:]: T[a + "*" + b] = X[a] * X[b]
        for a in ("U", "T", "Q", "X", "VN"):
            for b, v in (("nr", I[0]["n"]), ("m", O[0]["n"])): T[f"{a}*({b}-1)"] = X[a] * (v - 1)
        Vp = 1 if op else V; Wp = 1 if ip else W
        T.update(cW=Wp * c, cW8=Wp * B.LN * C, ceW=Wp * X["ce"], oV=Vp * o, o8V=Vp * B.LN * O8, evV=VN, oV1=Vp * (o - 1), o8V1=Vp * (B.LN * O8 - 1), evV1=Vp * (X["ev"] - 1), cW1=Wp * (c - 1), c8W1=Wp * (B.LN * C - 1), oV8=Vp * (B.LN * O8 - B.LN), cW8m=Wp * (B.LN * C - B.LN))
        if "Wb" in X: w = X["Wb"]; T.update(cWb=c * w, c8Wb=B.LN * C * w, evWb=X["ev"] * w, Wb1=w - 1, cWb1=w * (c - 1), c8Wb1=w * (B.LN * C - 1), evWb1=w * (X["ev"] - 1), evWa=X["ev"] * W, evWa1=W * (X["ev"] - 1), c8W7=W * (B.LN * C - B.LN), c8Wb7=w * (B.LN * C - B.LN), Wc8=W * B.LN * C)
        if len(I) > 1: T.update(c1W=Wp * c1, k8W=Wp * X["k8"], c1W1=Wp * (c1 - 1), k8W1=Wp * (X["k8"] - 1), c1V=Vp * c1, cV=Vp * c, c8V=Vp * B.LN * C)
        for k in ("c", "o", "c1"):
            if k in X:
                for d in (2, 4, 8, 16, 64): T[f"up({k}/{d})"] = -(-X[k] // d); T[f"dn({k}/{d})"] = X[k] // d
        T.update({f"{a}//{d}": X[a] // d for a, d in ML.CV if a in X}); T.update(W_2=max(W - 2, 0), V_2=max(V - 2, 0), W_3=max(W - 3, 0)); e["X"] = X; e["T"] = T; sd and "x0" in sd and (mkconv.sdfeat(e), e.update(fu=2)); [e.setdefault(f, 0) for f in ML.FL]; e["cr3"] = (e["cr"], 0); out.append(e)
    return out
W2 = lambda v: min(v, 2)
CV = [("ho", 1), ("ho", 2), ("h", 1), ("h", 2), ("C", 1), ("O8", 1), ("K8", 1), ("W", 1), ("V", 1), ("W", 2), ("V", 2), ("c", 1), ("o", 1), ("c1", 1), ("nr", 1), ("m", 1), ("c", 2), ("ho", 4), ("W", 4), ("ce", 2), ("C", 2), ("O8", 2), ("o8", 1), ("c8", 1), ("k8", 1), ("w", 1), ("wo", 1), ("ev", 1), ("hW", 1), ("cW_", 1), ("kW_", 1), ("kC1", 1)]
for a in CV:
    if a not in ML.CV: ML.CV.append(a)
for f in ("ceq", "C3", "K3", "Cb", "crn", "c2", "k2", "k1r", "i1h", "od2", "Vc", "vr", "wh"):
    if f not in ML.FL: ML.FL.append(f)
def fam(op, k, s):
    L = [e for e in items(op, k, s) if e["od"] is not None and not any((o["n"], o["f"]) != (e["O"][0]["n"], e["O"][0]["f"]) for o in e["O"])]
    if op == "ew_add": L = [e for e in L if not scalar(e["r"])]
    if op == "dw": L = [e for e in L if not e["r"]["L"][0][3]]   # rare second form of the compiler
    if op == "dw": L = [e for e in L if e["od"] != "r1" or e["r"]["L"][0x8000][27] in (0, e["I"][0]["S"])]   # row step written by a layer of other precision: misread
    if op == "activation" and B.LN == 8: L = [e for e in L if not (e["r"]["L"].get(0xd000) or [0] * 5)[4]]   # rare form with a stored offset; with 16-bit input it is the normal form for a nonzero input zero point (own class by zi)
    if op in ("resize", "activation"): L = [e for e in L if e["r"]["L"][0x8000][9] == (e["I"][0]["n"] - 1) * e["I"][0]["S"]]   # input step misread
    if op == "concat": L = [e for e in L if e["r"]["L"][0x9000][27] == e["I"][1]["S"] and e["r"]["L"][0x8000][27] == e["I"][0]["S"]]   # one file with a one-row ring has another unused step: it broke the formula of this word
    if op == "concat": L = [e for e in L if not second(e["I"], e["O"])]   # full rows -> strips is another form (offsets in words 2 and 26, inputs in another order): not used
    u = {}
    for e in prep(L): u.setdefault((e["r"]["PROG"], repr([e[z] for z in ("h", "w", "cs", "I", "O")])), e)
    return list(u.values())
second = lambda I, O: O[0]["p"] and not I[0]["p"]   # concat full rows -> strips keeps the base offsets of its inputs in words 2 and 26
def scalar(r): return r["L"][0xd000][4] == 0   # add whose scales are one single number (the compiler writes another form)
if __name__ == "__main__":
    import multiprocessing as mp, pickle
    if ARG[0] == "key":
        op, k, s = ARG[1], int(ARG[2]), int(ARG[3]); L = fam(op, k, s); B = tuple(ARG[4].split(",")) if len(ARG) > 4 else KS[op, k, s]; F = [f for f in L[0] if f not in ("I", "O", "r", "X", "T", "op_", "h", "w", "o", "ho", "wo", "var") and all(isinstance(e.get(f), (int, bool, str)) for e in L)]
        def amb(K):
            G = collections.defaultdict(collections.Counter); [G[tuple(e[f] for f in K)].update([tmpl(e["r"]["PROG"])]) for e in L]; return sum(sum(v.values()) - max(v.values()) for v in G.values()), len(G)
        K = list(B); print(op, k, s, "layers", len(L), "templates", len({tmpl(e["r"]["PROG"]) for e in L}), "base", amb(K))
        for _ in range(5):
            z = sorted((amb(K + [f]) + (f,) for f in F if f not in K))
            print(" add", z[:6])
            if not z or z[0][0] >= amb(K)[0]: break
            K.append(z[0][2])
        a0 = amb(K)[0]
        for f in list(K):
            if amb([x for x in K if x != f])[0] <= a0: K.remove(f); print(" drop", f)
        print("key", K, amb(K))
    for a in [x for x in ARG[1:] if ":" in x]:
        op, k, s = a.split(":"); K = (op, int(k), int(s)); L = fam(*K)
        if ARG[0] == "save": M = ML.slim(ML.train(L, *K)); pickle.dump(M, open(mkconv.MP.format(*K, 0), "wb")); print("saved", a, "templates", len(M["tpl"]), "classes", len(M["map"])); continue
        print("==", a, "distinct layers", len(L), "shapes", len({(e["h"], e["w"], tuple(e["cs"])) for e in L}), flush=True)
        for e in L: e["r"] = {a: b for a, b in e["r"].items() if a in ("PROG", "L", "probe", "name")}
        with mp.Pool(5) as p: Z = p.map(ML.run, [(f, L, K) for f in range(5)])
        C, why, bad = (sum((z[i] for z in Z), collections.Counter()) for i in range(3)); print(dict(C)); print("unseen", len(why), why.most_common(6)); print("words without formula", collections.Counter(m for z in Z for m in z[3]).most_common(30)); print("counters", [(x, n) for x, n in bad.most_common() if x[0] == "ctr"][:6]); print("words", [(x, n) for x, n in bad.most_common() if x[0] != "ctr"][:8])
