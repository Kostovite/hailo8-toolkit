"""sel16.py HAR [weight slope exponent]: puts a 16-bit copy layer in front of the (16-bit) output; prints chip / engine ratio of the outputs (1.0 and all equal = the copy is exact)"""
import sys, os, json; A = sys.argv[1:]; sys.argv = sys.argv[:1]
import verify, legal, numpy as np
if len(A) > 1: legal.SEL16[:] = [int(v) for v in A[1:4]]
old = legal.fanout
def ins(N, want=None):
    k = next(x.inp[0] for x in N.values() if x.op == "output_layer"); s = legal.select(N[k], "copy0", range(N[k].o))
    for y in N.values(): y.inp = ["copy0" if a == k else a for a in y.inp]
    L = list(N.items()); at = 1 + [a for a, _ in L].index(k); L[at:at] = [("copy0", s)]; N.clear(); N.update(L); return old(N, want)
legal.fanout = ins; cmp0 = verify.compare
def cmp(m, eng, o):
    for a, b in zip(sorted(eng), sorted(o)):
        e, c = np.asarray(eng[a]).reshape(-1).astype(float), np.asarray(o[b]).reshape(-1).astype(float); q = e > 200
        if e.size == c.size and q.any(): print("ratio", np.percentile(c[q] / e[q], [5, 50, 95]).round(4), "max", e.max(), c.max())
    return cmp0(m, eng, o)
verify.compare = cmp; r = verify.run(A[0]); r.pop("var", 0); print(json.dumps(r)[:500])
