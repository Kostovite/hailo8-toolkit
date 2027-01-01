"""16-bit weights: file image of every subcluster. lanes in groups of 4 (0,2,1,3), kernel (already with zero point) as u16, order input channel, row, column descending, groups descending; then biases (sign and magnitude) and 4 x zero point.
 python w16.py : test on all oracle layers of the data set, with the group count per round G (units of 4 outputs) searched"""
import sys, numpy as np, collections
L4 = [0, 2, 1, 3]
def rounds4(O4, n, G): return [[[g for g in range(t + j * G, min(t + j * G + G, 10**9))] for t in range(0, O4, n * G)] for j in range(n)]
def wt16(K, b, zp, n, G, mode=0, rows=False, zp_per_round=False):
    """rows: order kernel row, channel, column (wcol.py); zp_per_round: pack [W_r, B_r, zp*4] per round for 16-bit dw row lanes"""
    kh, kw, ci, co = K.shape; O4 = -(-co // 4); RR = rounds4(O4, n, G); top = 4 * (max(g for r in RR for q in r for g in q) + 1); K = np.pad(K.astype(int), ((0, 0),) * 3 + ((0, max(top - co, 0)),)); b = np.pad(b.astype(int), (0, max(top - co, 0))); sm = np.where(b < 0, 0x8000 | -b, b); out = []
    st = np.array([(y, x, i) for i in range(ci - 1, -1, -1) for y in range(kh - 1, -1, -1) for x in range(kw - 1, -1, -1)]).T
    if rows: st = np.array([(y, x, i) for y in range(kh - 1, -1, -1) for i in range(ci - 1, -1, -1) for x in range(kw - 1, -1, -1)]).T
    for rs in RR:
        o = []
        for r in reversed(rs):
            G_ = [4 * g + l for g in reversed(r) for l in L4]
            if zp_per_round: o += [K[st[0], st[1], st[2]][:, G_].reshape(-1), sm[G_], np.array([zp] * 4)]
            elif mode == 0: o += [K[st[0], st[1], st[2]][:, G_].reshape(-1), sm[G_]]
            else: o += [K[st[0], st[1], st[2]][:, G_].reshape(-1)]
        if mode and not zp_per_round: o += [sm[[4 * g + l for g in reversed(r) for l in L4]] for r in reversed(rs)]
        out.append(np.concatenate(o + ([] if zp_per_round else [[zp] * 4])).astype("<u2").tobytes())
    return out
def params(P): K = np.asarray(P["kernel"]); K = K[0] if K.ndim == 5 else K; return K, np.asarray(P["bias"]).reshape(-1), int(np.asarray(P["zp_kernel"]).reshape(-1)[0])
def variant3(r, P):
    """as variant for weights that overflow into L3 blocks: the end of the file stays in the subcluster, the rest are the blocks of l3.chain (a file may lack the blocks of some subclusters: at least one must have all of them)"""
    import l3; K, b, zp = params(P); n = r["nsc"]; O4 = -(-K.shape[3] // 4); Z = {bytes(z) for z in r["wblk"] if z}; k = l3.KEEP16
    for G in range(1, 17):
        if n * (G - 1) >= O4 and G > 1: break
        W = wt16(K, b, zp, n, G, 0)
        if len(W) != n or not all(len(w) > k for w in W): continue
        c = {z for w in W for z in l3.chain(w)}   # stock lists the subclusters in any order
        if sorted(bytes(t)[-k:] for t in r["WT"]) == sorted(w[-k:] for w in W) and all(z in c or any(z.startswith(y) for y in c) for z in Z): return ("r1", G, 0)
    return None
def variant(r, P):
    if any(r.get("wblk") or []): return variant3(r, P)
    K, b, zp = params(P); n = r["nsc"]; O4 = -(-K.shape[3] // 4)
    for mode in (0, 1):
        for G in range(1, 17):
            if n * (G - 1) >= O4 and G > 1: break
            W = wt16(K, b, zp, n, G, mode)
            if len(W) == len(r["WT"]) and all(len(a) >= len(w) and a.endswith(w) and not any(a[:-len(w)]) for a, w in zip(r["WT"], W)): return ("r1" if mode == 0 else "rb", G, 0)
    return None
if __name__ == "__main__":
    import xlib, num, feat; C = collections.defaultdict(collections.Counter); ex = collections.defaultdict(list)
    for r in xlib.allrows():
        if not r["hn"] or r["hn"]["type"] != "conv": continue
        d = feat.base(r); v = variant(r, num.par(r["probe"])[r["name"]]); O4 = -(-d["o"] // 4); C[d["k"], d["s"], len(r["hn"]["input"])][v and (v[0], "R%d" % -(-O4 // (v[1] * r["nsc"])))] += 1; v or ex[d["k"], d["s"]].append((r["probe"], r["name"], d["w"], d["c"], d["o"], d["nsc"], [len(x) for x in r["WT"]][:2]))
    for k, v in C.items(): print(k, dict(v))
    for k, v in ex.items(): print("not understood", k, len(v), v[:7])
