"""stv.py OP K S F "FILTER" [max]: canonical loop trees (norm.py) with letters for the signal words; the legend is shared"""
import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; import mkconv, mylib as ML, simp as SI, collections, norm; from inl import Names
op, k, s, fu = A[0], *map(int, A[1:4]); L = ML.fam(op, k, s, fu) if op == "conv" else SI.fam(op, k, s); N = Names(); seen = set(); n = 0
for e in sorted(L, key=lambda e: (e["W"], e["c"])):
    if not eval(A[4], {}, e): continue
    t = norm.main(e["r"]); u = norm.tpl(t)[0]
    if u in seen: continue
    seen.add(u); print("##", {f: e[f] for f in ("h", "w", "c", "o", "nsc", "var", "W", "V", "R") if f in e}, "".join("FP"[int(e[z])] for z in ("ip", "op")), "cycles", len(norm.ex(t))); print("  ", norm.show(t, N)); n += 1
    if n >= int(A[5]): break
print("\n".join("%s %08x %08x %06x" % ((v,) + k[1:]) for k, v in N.items()))
