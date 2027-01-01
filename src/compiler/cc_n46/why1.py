"""why1.py NET..: units the whole net needs at the smallest and at a larger budget, against 8 clusters (L 128, SC 512, blocks 1024)"""
import sys; A = sys.argv[1:]; import owncc, front, part, time, layers as LY, collections
for n in A:
    t = time.time()
    try:
        c = owncc.C(front.load(f"{owncc.HERE}/../bench/har/{n}.har")); m = c.modes()
        for b in (400, 230, 120, 30):
            v = c.alloc(m, b); W = {k: v[k][0] * LY.l3blocks(c.L[k], *v[k]) for k in v}; bf = {a: sum(r["b"] for r in c.ring(a, m, v)) for a in c.L}; sc = sum(z[0] for z in v.values())
            big = collections.Counter({k: W.get(k, 0) + bf[k] for k in bf}).most_common(3)
            print(n, "bud", b, "L", len(v), "SC", sc, "buffers", sum(bf.values()), "weight blocks", sum(W.values()), "max SC", max(z[0] for z in v.values()), "top", big, "split", bool(c.clusters(v, m, part.CAP)), "cyc", c.bottleneck, flush=True)
    except BaseException as e: print(n, repr(e)[:200], round(time.time() - t), flush=True)
