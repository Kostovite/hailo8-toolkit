"""gp81.py: program of a conv 1x1 with 8-bit inputs written from the sizes alone: 8-bit or 16-bit output, alone or fused with an add (fr = feed repeats of the second input), full rows or strips.
 row = V blocks of 8 columns; block = R rounds of: load G output groups, c x G multiply steps, [second input: 8 G x (fr feeds), 8 G steps], store of n subclusters.   BITS=.. python gp81.py FUSED : against every stock program"""
import collections, lnb as B
from gp11 import r, rep, Z, ST, SX, Y4, macs, S
L4 = (Z, r(0, 0, 0x20000880, 0x8002), r(0, 4, 0x80000000, 0x220), Y4); X = 0x10000000
def second(G, f, n, st, o):
    """the second input is fed f times, then added; several subclusters take turns (bit 28 = also without own data)"""
    x = X if n > 1 else 0; a, b, c = r(0, 0, 0x80000800 | x, 0xa80a), r(0, 0, x, 0xa00a), r(0, 0x88000, x, 0xa02b)
    if n == 1 and f == 1: return rep(8 * G, Z) + rep(8 * G, r(0, 0x88000, 0x80000800, 0xa82b), *st)
    if f == 1: raise KeyError("feed repeat 1 on several subclusters")
    w = (a,) if f == 2 else rep(f - 2, a) + (b,)
    if o % 8:   # partial last group: only real channels are fed; the wait steps take c, the adding steps the word without bit 15
        if n > 1 or st or o < 8 * G - 7: raise KeyError("fused partial group on several subclusters / rounds / 16 bit")
        return rep(o, Z, *w) + rep(8 * G - o, c) + rep(8 * G, r(0, 0x88000, 0, 0x202b))
    return rep(8 * G, Z, *w) + rep(8 * G, c, *st) if n == 1 else rep(n, *rep(8 * G, Z, *w), c) + (r(0, 0x40, X, 0),)
def tail(G, n, wide, half, fu):
    """store: 8 G words per subcluster (16-bit results: two half words, the second one marked 0x400 when it holds columns 5 - 8)"""
    if not wide: return rep(8 * G, Z) * (not fu) + (ST,) if n == 1 else rep(n, *rep(8 * G - 1, Z), ST) + (SX,)
    H = r(0, 0x200, 0x10000000, 0 if half else 0x400)
    return rep(8 * G, Z, ST) * (not fu) + (H,) if n == 1 else rep(n, *rep(8 * G - 1, Z, ST), H, SX) + (H,)
def gen(e):
    G, R, n, V, c, ho, f = e["G"], e["R"], e["nsc"], e["V"], e["c"], e["ho"], e.get("fr") or 0; wide = B.LO == 4; ip, op = e["ip"], e["op"]
    if c < 3: raise KeyError("few channels")
    if wide and f and n > 1: raise KeyError("fused 16-bit result on several subclusters")
    if -(-e["o"] // 8) != G * R * n: raise KeyError("groups not even over the subclusters")
    if ip and op and (c == 3 or V == 1 and c * G < 8): raise KeyError("strips to strips with very short rows")
    if f and R > 1 and e["o"] % 8: raise KeyError("fused partial group in rounds")
    if wide and (ip or op): raise KeyError("16-bit result with strips")
    h = wide and -(-e["wo"] // 4) % 2
    def blk(half):
        a = r(0, 0x28000, 0, 0) if half and V > 1 else Z
        return rep(R, *rep(G, a, *L4[1:]), Z, *macs(G, c), *(second(G, f, n, (ST,) * wide, e["o"]) if f else ()), *tail(G, n, wide, half, f)) + (Z,)
    N, E, K, F = r(4, 0x14, 0, 0), r(0, 0x40000, 0, 0x80000), r(0, 0, 0, 0x40000), (Z, *rep(8, r(0, 0x1400, 0, 0x40000)), Z)
    if ip and op: row = rep(V, N, *blk(False), r(0, 0x41400, 0, 0x80000)) + (K,)
    elif ip: row = rep(V, N, *blk(False)) + (E, *F[1:])
    elif op: row = (N, Z) + rep(V, *blk(False), r(0, 0x29400, 0, 0), *(rep(5, K) if c == 3 else ())) + ((Z, E) if c == 3 else (K, E))   # 3 input channels: the row change waits 5 steps in every block
    else: row = (N, Z) + (rep(V - 1, *blk(False)) + blk(True) if h else rep(V, *blk(False))) + (r(0, 0x28000, 0, 0), E, *F)
    return (Z, *rep(16, Z), r(0, 0, 0, 0xa0)) + rep(ho, *row) + (Z, r(0, 0x14, 0, 0))
if __name__ == "__main__":
    import sys; fu = int(sys.argv[1]); sys.argv = sys.argv[:1]; import canon as CN; L = CN.fam("conv", 1, 1, fu); C = collections.Counter(); D = collections.Counter(); ex = {}
    for e in L:
        k = ("strips" if e["ip"] else "rows", "strips" if e["op"] else "rows")
        try: ok = gen(e) == e["tree"]
        except KeyError as x: C[k, str(x)] += 1; continue
        C[k, ok] += 1
        if not ok: q = (*k, "V1" if e["V"] == 1 else "", "R" if e["R"] > 1 else "", min(e["nsc"], 2), "G1" if e["G"] == 1 else "", e["fr"], "c%d" % min(e["c"], 4)); D[q] += 1; ex.setdefault(q, e)
    print(B.BITS, fu, len(L), dict(C)); print(D.most_common(12))
    for k, _ in D.most_common(4):
        e = ex[k]; a, b = S(gen(e)), S(e["tree"]); i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), 0); print(k, [(z, e[z]) for z in ("h", "w", "c", "o", "G", "R", "nsc", "fr", "V")], "\n  own  ", a[max(0, i - 90):i + 230], "\n  stock", b[max(0, i - 90):i + 230])
