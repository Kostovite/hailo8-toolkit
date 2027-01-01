"""pcls.py OP K S "KEYEXPR": are program templates (loop counters blanked) a function of a structural key? lists keys with several templates"""
from lfit import *
import hashlib
def tmpl(p): return tuple((W(p[i:i + 16])[0] & ~(0x7fff << 11),) + tuple(W(p[i:i + 16])[1:3]) + (W(p[i:i + 16])[3] & 0xffffff,) for i in range(0, len(p), 16))
def cnts(p): return [W(p[i:i + 16])[0] >> 11 & 0x7fff for i in range(0, len(p), 16)]
def data(op, k, s, fused=False, refresh=True):
    out = []
    for r in rows(refresh=refresh):
        if not r["hn"] or r["hn"]["type"] != op: continue
        if op in ("conv", "dw") and (len(r["hn"]["input"]) > 1) != fused: continue
        b = base(r)
        if (b["k"], b["s"]) != (k, s): continue
        try: d, I, O = feats(r)
        except StopIteration: continue
        out.append((d, I, O, r))
    return out
if __name__ == "__main__":
    op, k, s, key = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; L = data(op, k, s, len(sys.argv) > 5); G = collections.defaultdict(lambda: collections.defaultdict(list))
    for d, I, O, r in L: G[eval(key, dict(d, I=I, O=O, r=r, mode=mode(I, O), W8=-(-d["w"] // 8), O8=-(-d["o"] // 8), C8=-(-d["c"] // 8), Wo8=-(-d["wo"] // 8)))][tmpl(r["PROG"])].append((d["h"], d["w"], d["c"], d["o"], d["nsc"], mode(I, O)))
    allt = {t for v in G.values() for t in v}; print(op, k, s, "layers", len(L), "keys", len(G), "templates", len(allt), "ambiguous keys", sum(len(v) > 1 for v in G.values()))
    for kk, v in sorted(G.items(), key=str):
        if len(v) > 1: print("  ", kk, [(len(t), sorted(set(q))[:3], len(set(q))) for t, q in v.items()])
