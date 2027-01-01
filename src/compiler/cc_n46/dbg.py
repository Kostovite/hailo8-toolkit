"""dbg.py HAR LAYER: for every mode and weight variant of one layer: known or why not"""
import sys, collections; A = sys.argv[1:]; import owncc, front, layers as LY, itertools, mylib as ML, cont
c = owncc.C(front.load(A[0])); x = c.L[A[1]]; R = collections.defaultdict(collections.Counter)
for mi in owncc.MODES:
    for mo in owncc.MODES:
        mode = {k: mi for k in c.L}; mode[A[1]] = mo
        for cy, n, v in LY.variants(x):
            I, O = c.bufs(A[1], mode, {A[1]: (n, v)}); w = LY.known(x, I, O, n, v); R[mi, mo][str(w)[:70]] += 1
            if w and "class" in w and len(A) > 2: e = LY.spec(x, I, O, n, v); print(mi, mo, n, v, ML.key(e, *LY.family(x)))
for k, v in R.items(): print(k, dict(v))
