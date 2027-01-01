"""keyf.py OP K S [fused]: greedy smallest set of discrete features that decides the program template"""
from pcls import *; from vari import variants
_V = {}
def var_of(r):
    if not _V: _V.update(variants())
    return _V.get((r["probe"], r["name"]))
def disc(d, I, O, r):
    W8 = -(-d["w"] // 8); o1 = c8(-(-c8(d["o"]) // d["nsc"])); O8 = o1 // 8; C8 = -(-d["c"] // 8); q = {}; Wo8 = -(-d["wo"] // 8)
    for nm, v in (("W8", W8), ("O8", O8), ("c", d["c"]), ("C8", C8), ("h", d["h"]), ("nsc", d["nsc"]), ("O8t", c8(d["o"]) // 8), ("Wo8", Wo8), ("ho", d["ho"]), ("n0", I[0]["n"]), ("m0", O[0]["n"]), ("nout", len(O))):
        for k in (2, 3, 4, 5, 6): q[f"{nm}<{k}"] = min(v, k)
    for nm, v in (("w%8", d["w"] % 8), ("wo%8", d["wo"] % 8), ("o%8", d["o"] % 8), ("c%8", d["c"] % 8)): q[nm] = v; q[nm + ">0"] = v > 0
    q["wl"] = (d["w"] - 1) % 8 // 2; q["W8odd"] = W8 % 2; q["C8odd"] = C8 % 2; q["Oodd"] = O8 % 2; q["w%2"] = d["w"] % 2; q["w%4"] = d["w"] % 4; q["c%2"] = d["c"] % 2; q["c%4"] = d["c"] % 4; q["h%2"] = d["h"] % 2
    for i, b in enumerate(I[:2]): q[f"I{i}p"] = b["p"]; q[f"I{i}f"] = b["f"]; q[f"I{i}host"] = b["host"]; q[f"I{i}1"] = b["n"] == 1
    q["O0p"] = O[0]["p"]; q["O0f"] = O[0]["f"]; q["anyOrow"] = any(o["f"] == "row" for o in O); q["allO"] = tuple(sorted({(o["p"], o["f"]) for o in O}))
    for t in (8, 16, 24, 32, 48, 64, 96, 128, 192, 256): q[f"cO>{t}"] = d["c"] * O8 > t
    v = d.get("var"); 
    if v:
        od, G, dup = v; m = 1 if dup else d["nsc"]; G = G or 1; R = -(-c8(d["o"]) // 8 // (m * G)) if d["nsc"] else 1; q["od"] = od; q["dup"] = dup
        for k in (2, 3, 4, 5): q[f"G<{k}"] = min(G, k); q[f"R<{k}"] = min(R, k); q[f"cG<{k*4}"] = min(d["c"] * G, k * 4)
        q["R1"] = R > 1; q["cG%2"] = d["c"] * G % 2; q["Codd"] = d["c"] % 2; q["G=1"] = G == 1
    q["cO8>=o1"] = (d["c"] * O8 > o1) + (d["c"] * O8 > o1 + 8); q["c>=8"] = d["c"] >= 8; q["act"] = (r["hn"].get("params") or {}).get("activation"); q["c=o"] = d["c"] == d["o"]; q["c4"] = min(d["c"], 9)
    return q
def amb(L, F): 
    G = collections.defaultdict(collections.Counter)
    for q, t in L: G[tuple(q[f] for f in F)][t] += 1
    return sum(sum(v.values()) - max(v.values()) for v in G.values()), len(G), G
def findkey(L, start=(), maxn=8):
    F = list(start); best = amb(L, F)[:2]
    while best[0] and len(F) < maxn:
        c = min(((amb(L, F + [f])[:2], f) for f in L[0][0] if f not in F), key=lambda z: (z[0][0] * 1000 + z[0][1]))
        if c[0][0] >= best[0]: break
        F.append(c[1]); best = c[0]
    for f in list(F):
        G = [x for x in F if x != f]; a = amb(L, G)[:2]
        if a[0] <= best[0]: F, best = G, a
    return F, best
if __name__ == "__main__":
    D_ = data(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4, False); L = [(disc(dict(d, var=var_of(r)), I, O, r), tmpl(r["PROG"])) for d, I, O, r in D_ if sys.argv[1] not in ("conv", "dw") or isinstance(var_of(r), tuple)]; T = collections.Counter(t for _, t in L)
    F, b = findkey(L); print(sys.argv[1:], "layers", len(L), "templates", len(T), "key", F, "ambiguous", b[0], "keys", b[1]); print("lengths", sorted((len(t), n) for t, n in T.items()))
