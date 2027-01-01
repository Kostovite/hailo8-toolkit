"""lds.py: layer data set from oracle probes. every layer of every probe -> parameters (shape, buffers, subclusters) and its position-free contents.  rows(regex) -> list of dicts; cached in lds.pkl
buffers of a layer: per edge (rows, format, blocks of 32 KiB)"""
from asmt import *; import asm, xbar
LP = "/dev/shm/hailo_swarm/m2/lds.pkl"
def hnlayers(o): return {k.split("/")[-1]: v for k, v in (o["hn"] or {}).get("layers", {}).items()}
def one(name):
    o = obs(name); out = []; HN = hnlayers(o)
    for nm, c, w, U, ED, B, _ in samples(name):
        sq = seqact(o, c); M = mem(B, U["SC"], sq); X = asm.disasm(B, U); wt = wt_of(M); L = layers(o, c); own = {("M", m): l for l, d in L.items() for m in d["M"]}; Lof = {d["L"][0]: l for l, d in L.items() if d["L"]}
        def grp(ms):
            """consecutive block groups"""
            g = []; mm = [(a, b) for a, b in ED["M", "M", "READ"]]
            for m in ms:
                if g and (g[-1][-1], m) in mm: g[-1].append(m)
                else: g.append([m])
            return g
        for l, d in L.items():
            n = o["nm"][l]
            if d["L"]:
                q = d["L"][0]; ap = d["APU"]; ia = d["IA"]; inm = [m for m, b in ED["M", "L", "READ"] if b == q]; om = [m for a, m in ED["L", "M", "READ"] if a == q]; rk = (lambda m: xbar.rank("M", "IA", m, ia[0])) if ia else (lambda m: m)
                src = lambda m: o["nm"][own["M", m]] if ("M", m) in own else "?"; rd = lambda m: [o["nm"][Lof[b]] for a, b in ED["M", "L", "READ"] if a == m and b in Lof] or ["OUT"]
                r = dict(probe=name, name=n, cl=c, hn=HN.get(n), nsc=len(d["SC"]), nia=len(ia), napu=len(ap), inp=[(g[0], len(g), src(g[0]), rk(g[0])) for g in grp(inm)], out=[(g[0], len(g), rd(g[0])) for g in grp(om)], L=X["L", q], PROG=X["LPROG", q], IA=[X.get(("IA", i)) for i in ia], APU=[X.get(("APU", a)) for a in ap], SC=[X.get(("SC", s)) for s in d["SC"]], WT=[wt.get(s) for s in d["SC"]], wblk=[o["other"][c].get(m * 0x8000) for a, m in ED["L", "M", "WEIG"] if a == q])
            elif d["IN"] or d["OUT"]:
                k = "IN" if d["IN"] else "OUT"; q = d[k][0]; r = dict(probe=name, name=n, cl=c, hn=None, port=k, T=X.get((k, q)), out=[(g[0], len(g)) for g in grp([m for a, m in ED["IN", "M", "READ"] if a == q])] if k == "IN" else [], inp=[(g[0], len(g)) for g in grp([m for m, b in ED["M", "OUT", "READ"] if b == q])] if k == "OUT" else [], nb=[o["nm"][Lof[b]] for a, b in ED["IN", "L", "TRIG"] if a == q] if k == "IN" else [o["nm"][Lof[a]] for a, b in ED["L", "OUT", "TRIG"] if b == q])
            else: continue
            r["buf"] = o["buf"]; out.append(r)
    return out
def rows(rx=".*", refresh=True):
    C = pickle.load(open(LP, "rb")) if os.path.exists(LP) else {}; new = [n for n in sorted(os.listdir(D)) if n not in C and os.path.exists(f"{D}/{n}/ok")] if refresh else []
    if new:
        from multiprocessing import Pool
        with Pool(int(os.environ.get("NP", 5))) as p: C.update(zip(new, p.imap(safe, new, chunksize=4)))
        pickle.dump(C, open(LP, "wb"))
    return [r for n, v in C.items() if re.fullmatch(rx, n) for r in v]
def safe(n):
    try: return one(n)
    except Exception as e: print("ERR", n, repr(e)[:150]); return []
if __name__ == "__main__":
    R = rows(); print(len(R), collections.Counter((r["hn"] or {}).get("type", r.get("port", "?")) for r in R)); r = next(r for r in R if r["hn"]); print({k: v for k, v in r["hn"].items()}); print(r["inp"], r["out"], r["buf"])
