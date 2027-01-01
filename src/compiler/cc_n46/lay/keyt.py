"""is the program template a function of a structural key? python keyt.py OP K S FUSED "KEY EXPR" ["filter"] -> layers, keys, templates, ambiguous keys + examples; leave-one-out coverage"""
import sys, xlib, collections; from pcls import data, tmpl; import keyf
def qnum(P):
    """numbers of the quantized layer that change its program: fr = repeats of the second input, br = repeats of the bias, sh = shift, pz / zi = padding value / input zero point not 0"""
    import num, numpy as np; g = lambda k, d: num.i0(P[k]) if k in P and P[k].size else d
    return dict(bz=0 if "bias" not in P or not np.asarray(P["bias"]).any() else 1 if np.ptp(np.asarray(P["bias"]).astype(int)) > 0 else 2, fr=g("elementwise_addition/feed_repeat", 0), br=g("bias_feed_repeat", 1), sh=g("output_stage/mult_shift", 0), pz=int(g("padding_const_value", 0) != 0), zi=int(g("zero_point_in", 0) != 0))
def quant(rs):
    """{(probe, layer): qnum}; cache data/quant.pkl"""
    import num, pickle, os; f = "/dev/shm/hailo_swarm/m2/quant4.pkl"; Q = pickle.load(open(f, "rb")) if os.path.exists(f) else {}; new = sorted({(r["probe"], r["name"]) for r in rs} - set(Q))
    for p, n in new: Q[p, n] = qnum(num.par(p).get(n, {}))
    if new: t = f + str(os.getpid()); pickle.dump(Q, open(t, "wb")); os.replace(t, f)
    return Q
import lnb as B  # B.LN = output lanes and columns of one step
def var_of(r):
    if B.LN == 8: return keyf.var_of(r)
    import conv16w, num, pickle, os; f = "/dev/shm/hailo_swarm/m2/variants16b.pkl"; g = globals()
    if "_V16" not in g: g["_V16"] = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
    q = (r["probe"], r["name"])
    if q not in _V16:
        for z in xlib.allrows():
            if z["hn"] and z["hn"]["type"] == "conv" and (z["probe"], z["name"]) not in _V16: _V16[z["probe"], z["name"]] = conv16w.variant(z, num.par(z["probe"])[z["name"]])
        t = f + str(os.getpid()); pickle.dump(_V16, open(t, "wb")); os.replace(t, f)
    return _V16.get(q)
def items(op, k, s, fu, only=None):
    BY = {(r["probe"], r["name"]): r for r in xlib.everyrow()}
    DD = [x for x in data(op, k, s, bool(fu), False) if not only or x[3]["probe"] == only]; Q = quant([x[3] for x in DD])
    for d, I, O, r in DD:
        if only and r["probe"] != only: continue
        for b, src in zip(I, r["hn"]["input"]):  # row stride of a buffer = what its producer writes
            p = BY.get((r["probe"], src.split("/")[-1]))
            if p and p["hn"] and p["hn"]["type"] != "input_layer" and b["n"] > 1:
                z = p["L"][0xa000][35] or p["L"][0xa000][33]
                if b["f"] == "cons" or z != 0x1000: b["S"] = z; b["f"] = "cons"
        v = var_of(r) if op in ('conv', 'dw') else ("-", 1, 0)
        if op not in ('conv', 'dw'): d = dict(d, nsc=max(d["nsc"], 1))
        e = dict(d, var=v, I=I, O=O, r=r); W = -(-d["w"] // B.LN); V = -(-d["wo"] // B.LN); O8 = -(-d["o"] // B.LN); OL = -(-d["o"] // B.LN); n = d["nsc"]
        od, G, dup = v if isinstance(v, tuple) else (None, 0, 0); G = G or 1 if op != 'conv' else G; m = 1 if dup else n; R = -(-OL // (m * G)) if G else 0
        e.update(Q[r["probe"], r["name"]]); e.update(W=W, V=V, O8=O8, OL=OL, G=G, od=od, dup=dup, R=R, Wc=W if W < 8 else 8 + W % 2, wr=d["w"] % B.LN * 8 // B.LN, vr=d["wo"] % B.LN * 8 // B.LN, ho2=d["h"] % 2, N=min(n,3), ip=I[0]["p"], op=O[0]["p"], hs=I[0]["host"], if_=I[0]["f"], of_=O[0]["f"], C=-(-d["c"] // B.LN)); yield e
if __name__ == "__main__":
    op, k, s, fu, key = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; flt = sys.argv[6] if len(sys.argv) > 6 else "True"; G = collections.defaultdict(lambda: collections.defaultdict(list)); nov = 0
    for e in items(op, k, s, fu):
        if e["od"] is None: nov += 1; continue
        if eval(flt, {}, e): G[eval(key, {}, e)][tmpl(e["r"]["PROG"])].append(e)
    A = {q: v for q, v in G.items() if len(v) > 1}; N = sum(len(l) for v in G.values() for l in v.values()); D = lambda l: len({(e["h"], e["w"], e["c"], e["o"], e["nsc"]) for e in l}); one = sum(1 for v in G.values() if sum(D(l) for l in v.values()) == 1)
    print("layers", N, "no variant", nov, "keys", len(G), "templates", len({t for v in G.values() for t in v}), "ambiguous keys", len(A), "minority layers", sum(sum(map(len, v.values())) - max(map(len, v.values())) for v in A.values()), "keys with one shape", one)
    for q, v in sorted(A.items(), key=str)[:int(sys.argv[7]) if len(sys.argv) > 7 else 12]: print("  ", q, " || ".join(f"{len(t)} rows: " + " ".join(sorted({f"h{e['h']}w{e['w']}c{e['c']}o{e['o']}n{e['nsc']}G{e['G']}i{e['I'][0]['n']}o{e['O'][0]['n']}" for e in l})[:3]) for t, l in v.items()))
