"""vari.py: for every conv / dw layer of the data set find the weight layout variant (order, G = output groups per round, dup = every subcluster holds all weights). cache var.pkl"""
from num import *; VP = "/dev/shm/hailo_swarm/m2/variants.pkl"
def var1(r):
    b = base(r); op = r["hn"]["type"]; P = par(r["probe"])[r["name"]]; n = r["nsc"]
    if op not in ("conv", "dw") or not all(r["WT"]): return None
    if op == "conv" and any(r.get("wblk") or []): import l3; return l3.variant(r, P)
    O8 = -(-b["o"] // 8); eq = lambda W_: len(W_) == len(r["WT"]) and all(len(x) >= len(y) and x.endswith(y) and not any(x[:-len(y)]) for x, y in zip(r["WT"], W_))
    for dup in (0, 1) if n > 1 else (0,):
        m = 1 if dup else n; seen = set()
        for G in range(1, min(9, -(-O8 // m)) + 1) if op == "conv" else (0,):
            for od in (("r1", "col", "mid") if op == "conv" and b["k"] > 1 else ("r1", "col") if b["k"] > 1 else ("r1",)):
                W_ = wt(op, P, m, od, G)
                if eq(W_ * n if dup else W_): return (od, G, dup)
    return None
def variants():
    V = pickle.load(open(VP, "rb")) if os.path.exists(VP) else {}; new = [r for r in rows(refresh=False) if r["hn"] and r["hn"]["type"] in ("conv", "dw") and (r["probe"], r["name"]) not in V]
    if new:
        from multiprocessing import Pool
        with Pool(8) as p: V.update(zip([(r["probe"], r["name"]) for r in new], p.imap(safev, new, chunksize=8)))
        pickle.dump(V, open(VP, "wb"))
    return V
def safev(r):
    try: return var1(r)
    except Exception as e: return "ERR " + repr(e)[:60]
if __name__ == "__main__":
    rows(); V = variants(); C = collections.defaultdict(collections.Counter)
    for r in rows(refresh=False):
        if r["hn"] and r["hn"]["type"] in ("conv", "dw"): b = base(r); v = V[r["probe"], r["name"]]; C[r["hn"]["type"], b["k"], b["s"], len(r["hn"]["input"])][v if not v or isinstance(v, str) else (v[0], v[2])] += 1
    for k, v in C.items(): print(k, dict(v))
