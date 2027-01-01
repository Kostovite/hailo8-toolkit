"""kcoldil.py CUT.pkl LDS.pkl : books of 3x3 kernels with dilation 2, 4, 8 -> added to data/kcol.pkl.
The stock compiler writes the plain program at these dilations only when the reader takes strips, so only the passes without output (cells 'w') are cut from it: they hold the kernel part, the strip lead and the multiplications before a store.
The rest is known: parts of a pass depend only on "rows are dilated" (taken from dilation 3), a store = its first two multiplications + a general rest."""
import sys, pickle, kcol, lp
def cells(g, t):
    """cells of the second pass without output: {(piece key): nodes}"""
    V, R = g["V"], g["R"]; P = kcol.passes(g); n = V * R; S = kcol.segs(t); i = P.index("w") + 1; assert P[i] == "w" and len(S) == len(P) * n + 1 and R == 1, "form"
    X = S[i * n:(i + 1) * n]; j = next(i for i, x in enumerate(X[0]) if x[0] == "r" and x[1] & 4); D = {}; X[0] = X[0][j + 2:]
    for v in range(V):
        x = X[v][1:] if v else X[v]
        for z, y in zip(kcol.keys(g, ("cell", "w", kcol.sc(v, V), 0)), kcol.cut3(x)): assert D.setdefault(z, y) == y, z
    return D
def main(cut, lds):
    C = pickle.load(open(lds, "rb")); B = pickle.load(open(kcol.BOOK, "rb")); ref = B[3, 3, 3, 3, 3, 3, 3, 3]; one = {}
    for (p, l), s, g, _ in pickle.load(open(cut, "rb")):
        if not g or (g["kh"], g["kw"]) != (3, 3) or g["dh"] != g["dw"] or g["dw"] not in (2, 4, 8) or g["G"] != 1 or not g["same"] or 0 < g["w"] % 8 < g["dw"]: continue
        r = next(r for r in C[p] if r["name"] == l)
        if r["out"][0][1] != 2: continue
        try: one.setdefault(g["dw"], []).append((g, cells(g, lp.tree(r["PROG"], r["L"][0xcc])), p))
        except (AssertionError, IndexError, StopIteration) as e: print("not cut", p, l, repr(e))
    for d, L in sorted(one.items()):
        S = {}
        for g, D, p in L:
            for z, x in D.items(): c = []; t = kcol.tpl(x, c); S.setdefault(z, {}).setdefault(t, set()).add((g["c"], tuple(c)))
        b = {}
        for z, m in S.items():
            assert len(m) == 1, (d, z, "two forms"); (t, v), = m.items(); o = []
            for i in range(len(next(iter(v))[1])):
                q = {(c, n[i]) for c, n in v}
                f = [("c", -1)] if all(n == c - 1 for c, n in q) and (len(q) > 1 or min(q)[1] >= 7) else [("k", min(q)[1])] if len({n for _, n in q}) == 1 else None; assert f, (d, z, q); o.append(f)
            b[z] = (t, o)
        for z in ref:   # pass parts, and the stores that write
            if isinstance(z, str) or z[0] in ("tail", "head", "edge"): b[z] = ref[z]
            if z[0] == "store" and z[1] == "m" and z[3] == 4 and ("store", "w", z[2], 4, 0, 0, 0) in b:
                w = b["store", "w", z[2], 4, 0, 0, 0][0][:2]; m = ref[z][0]; assert all(x[0] == "r" for x in m[:2]); b[z] = ((("r", m[0][1], w[0][2]), ("r", m[1][1], w[1][2])) + m[2:], ref[z][1])
        for z in ref:   # same as first strip of many (seen equal at dilation 1, 3, 6)
            if z[0] == "kern" and z[1] == "b" and ("kern", "a", *z[2:]) in b: b.setdefault(z, b[("kern", "a", *z[2:])])
        bad = [z for z in b if z[0] == "lead" and z in ref and b[z] != ref[z]]
        for z in ref:
            if z[0] == "lead": b.setdefault(z, ref[z])
        B[3, 3, d, d, d, d, d, d] = b; print("dilation", d, "nets", len(L), "pieces", len(b), "strip leads unlike dilation 3:", bad)
    pickle.dump(B, open(kcol.BOOK, "wb"), 4)
if __name__ == "__main__": main(*sys.argv[1:])
