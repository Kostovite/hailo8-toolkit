"""cont.py: complete position-free contents of one layer from the learned library + the quantized numbers (LAYER_API form).
 content(op, k, s, fused, shape dict, I, O, var, P) -> dict(L, PROG, IA, APU, SC, WT); raises KeyError(reason) when the class / a word is not covered"""
from keyt import qnum; import lnb as B; import pickle, struct, functools, sys, mylib as ML, num, xlib; from ecc import ecc
@functools.lru_cache(20)
def lib(op, k, s, fu): return pickle.load(open(ML.MP.format(op, k, s, fu), "rb"))
def spec(d, I, O, var, k, P):
    v = var; W = -(-d["w"] // B.LN); V = -(-d["wo"] // B.LN); O8 = -(-d["o"] // B.LN); OL = -(-d["o"] // B.LN); n = d["nsc"]; od, G, dup = v; m = 1 if dup else n; R = -(-OL // (m * G)); e = dict(d, k=k, var=v, I=I, O=O, r=None, **qnum(P))
    e.update(W=W, V=V, O8=O8, OL=OL, G=G, od=od, dup=dup, R=R, Wc=W if W < 8 else 8 + W % 2, wr=d["w"] % B.LN * 8 // B.LN, vr=d["wo"] % B.LN * 8 // B.LN, ho2=d["h"] % 2, N=min(n, 3), ip=I[0]["p"], op=O[0]["p"], hs=I[0]["host"], if_=I[0]["f"], of_=O[0]["f"], C=-(-d["c"] // B.LN)); return ML.prep([e])[0]
def prog(t, c):
    out = b""
    for r, n in zip(t, c): b = struct.pack("<4I", r[0] | n << 11, r[1], r[2], r[3])[:15]; out += b + bytes([ecc(b)])
    return out
def scword(sh, G, od): f = {"mid": 2, "col": 3}.get(od, 1) * G; return 0x2f000 | (f - 1) << 4 | (sh - 1) << 2 | (G - 1 << 20 if od == "mid" else 0)
def content(op, k, s, fu, e, P):
    M = lib(op, k, s, fu); t, c, L = ML.predict(M, e)
    if op == "resize": return dict(L=L, PROG=prog(t, c), IA=[[1] + [0] * 5], APU=[num.IDENT], SC=[[0x28004, 8] + [0] * 5], WT=[b""])
    i0 = num.i0; sh = i0(P["output_stage/mult_shift"]); od, G, dup = e["var"]; n = e["nsc"]; W = num.wt(op, P, 1 if dup else n, od, G); W = W * n if dup else W
    if max(map(len, W)) > 0x4000: raise KeyError("weights do not fit")
    if any(x < 0 or x > 0x7fff for x in c): raise KeyError("counter range")
    return dict(L=L, PROG=prog(t, c), IA=[[0, 1 << sh, i0(P["zero_point_in"]), 0, 0, 0]], APU=[num.lane(P)] * 1, SC=[[scword(sh, G, od), i0(P["elementwise_addition/input_factor"]) if fu else 0] + [0] * 5 if w else [0] * 7 for w in W], WT=W)
def same(X, r, pr=False):
    """our contents against an oracle layer: number of different items by part"""
    bad = {}
    for a, v in X["L"].items():
        y = r["L"].get(a) or [0] * len(v); q = [j for j, (p, z) in enumerate(zip(v, y)) if p is not None and p != z]
        if q: bad[hex(a)] = q[:5]
    if X["PROG"] != r["PROG"]:
        a, b = X["PROG"], r["PROG"]; bad["PROG"] = "template" if ML.tmpl(a) != ML.tmpl(b) else [(j, x, y) for j, (x, y) in enumerate(zip(ML.cnts(a), ML.cnts(b))) if x != y]
    for k in ("IA", "SC"):
        if [list(z) for z in X[k]] != [list(z) for z in r[k]]: bad[k] = (X[k][:2], r[k][:2])
    if any(list(z) != X["APU"][0] for z in r["APU"] if z): bad["APU"] = 1
    if not all(len(a) >= len(b) and a.endswith(b) and not any(a[:-len(b)]) if b else not any(a or b"") for a, b in zip(r["WT"], X["WT"])): bad["WT"] = 1
    return bad
if __name__ == "__main__":  # python cont.py OP K S FUSED [hold|all] : full contents against the oracle layers of the hold-out probes
    import collections; op, k, s, fu = sys.argv[1], *map(int, sys.argv[2:5]); C = collections.Counter(); ex = {}
    for e in ML.fam(op, k, s, fu, hold=sys.argv[5:6] != ["all"]):
        r = e["r"]
        try: d = {z: e[z] for z in ("h", "w", "c", "ho", "wo", "o", "nsc")}; P = num.par(r["probe"])[r["name"]]; X = content(op, k, s, fu, spec(d, e["I"], e["O"], e["var"], k, P), P)
        except KeyError as x: C["refused " + str(x)[:50]] += 1; continue
        b = same(X, r); C["equal" if not b else "different in " + "+".join(b)] += 1; b and ex.setdefault(tuple(b), (r["probe"], r["name"], d, e['var'], b))
    print(dict(C)); print(list(ex.values())[:6])
