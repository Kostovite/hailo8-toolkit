"""ordk.py: order of the weight steps of conv layers whose stream is not the plain one. For each failing layer: per subcluster which output groups, order of (y,x,i,g)"""
from num import *
def look(r, maxs=40):
    P = par(r["probe"])[r["name"]]; K = P["kernel"]; K = K[0] if K.ndim == 5 else K; kh, kw, ci, co = K.shape; K = np.pad(K, ((0, 0),) * 3 + ((0, -co % 8),)); idx = {}
    for y, x, i, g in itertools.product(range(kh), range(kw), range(ci), range(K.shape[3] // 8)): idx.setdefault(K[y, x, i][[8 * g + l for l in LN]].astype(np.int8).tobytes(), (y, x, i, g))
    out = []
    for w in r["WT"]:
        if not w: out.append(None); continue
        out.append([idx.get(w[j:j + 8], "0" if not any(w[j:j + 8]) else "?") for j in range(0, len(w), 8)])
    return out
import itertools
if __name__ == "__main__":
    n = 0; C = collections.defaultdict(list)
    for r in rows(refresh=False):
        if not r["hn"] or r["hn"]["type"] != sys.argv[1]: continue
        b = base(r)
        if (b["k"], b["s"]) != (int(sys.argv[2]), int(sys.argv[3])) or not all(r["WT"]): continue
        P = par(r["probe"])[r["name"]]; W_ = wt("conv", P, r["nsc"]); 
        if all(x.endswith(y) and not any(x[:-len(y)]) for x, y in zip(r["WT"], W_)): continue
        if (b["w"], b["c"], b["o"]) in C: continue
        C[b["w"], b["c"], b["o"]].append(1); L = look(r); s = []
        for l in L:
            q = [z for z in l if isinstance(z, tuple)]; gs = [z[3] for z in q]; s.append(f"groups {min(gs)}-{max(gs)} zeros {l.count('0')} ? {l.count('?')}")
        print(r["probe"], r["name"], b, s); q = [z for z in L[0] if isinstance(z, tuple)]; print("     ", " ".join("%d%d.%d.%d" % z for z in q[:int(sys.argv[4])]), "...", " ".join("%d%d.%d.%d" % z for z in q[-6:]))
