"""ncl.py OP K S F KEYS "FILTER": canonical templates per group of keys, what separates them"""
import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; import mkconv, mylib as ML, simp as SI, collections, norm, pickle, os

def load(op, k, s, fu):
    f = f"/dev/shm/hailo_swarm/m2/canon_{op}{k}{s}{fu}.pkl"
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    from multiprocessing import Pool
    L = ML.fam(op, k, s, fu) if op == "conv" else SI.fam(op, k, s)
    with Pool(12) as p: T = p.map(one, [dict(PROG=e["r"]["PROG"], L={0xcc: e["r"]["L"][0xcc]}) for e in L], chunksize=4)
    out = [({k: v for k, v in e.items() if k not in ("r", "T")} | dict(probe=e["r"]["probe"], name=e["r"]["name"]), t, e["r"]["PROG"], e["r"]["L"][0xcc]) for e, t in zip(L, T)]; pickle.dump(out, open(f, "wb")); return out
def one(r):
    try: return norm.main(r)
    except Exception as x: return repr(x)
if __name__ == "__main__":
    op, k, s, fu = A[0], *map(int, A[1:4]); KS = A[4].split(",")
    D = [d for d in load(op, k, s, fu) if not isinstance(d[1], str)]; G = collections.defaultdict(lambda: collections.defaultdict(list))
    for e, t, p, cc in D:
        if len(A) < 6 or eval(A[5], {}, e): G[tuple(e[z] for z in KS)][norm.tpl(t)[0]].append(e)
    print(len(D), "layers", len({norm.tpl(d[1])[0] for d in D}), "canonical templates", len(G), "groups")
    for g, v in sorted(G.items(), key=lambda z: -sum(map(len, z[1].values())))[:4]:
        print("##", g, sum(map(len, v.values())), "layers", len(v), "templates")
        for t, l in sorted(v.items(), key=lambda z: -len(z[1]))[:14]: print("   ", len(l), "rows", norm.nrows(t) if 0 else "", {f: sorted({min(e[f], 99) for e in l})[:9] for f in ("W", "G", "R", "nsc", "c", "h")})
