"""phr2.py K S FU: phrases of order r1 as LOOP TREES (loop counts are operands). Program = PRO, rows; row = [ROWPRO] cells ROWEND ; cell = LOAD, c x ITER, TAIL ; EPI after the last row"""
import sys, collections, pickle, numpy as np, mylib as ML, lp
from multiprocessing import Pool
PW = (0x14000, 0, 0)
def direct(b): return sum(1 for x in b if x[0] == "r" and x[2] == PW)
def hasP(x): return x[0] == "l" and (direct(x[2]) or any(map(hasP, x[2])))
def flat(t, c):
    """open the outer loops only (those that hold an iteration loop); iteration loop -> ('it', n, body)"""
    for x in t:
        if x[0] == "l" and direct(x[2]) == 1 and not any(map(hasP, x[2])): yield ("it", x[1], x[2])
        elif x[0] == "l" and hasP(x):
            b = list(flat(x[2], c))
            for _ in range(x[1]): yield from b
        else: yield x
def cy(x): return 1 if x[0] == "r" else x[1] * sum(map(cy, x[2]))
def cut(e, cap=60000):
    G, R, V, c, ho = e["G"], e["R"], e["V"], e["c"], e["ho"]
    if ho * V * R > 4000: return "big"
    F = list(flat(lp.tree(e["r"]["PROG"], e["r"]["L"][0xcc]), c)); I = [i for i, x in enumerate(F) if x[0] == "it"]
    if len(I) != ho * V * R: return "iteration loops"
    if any(F[i][1] != c for i in I): return "count of the iteration loop"
    S = []
    for i in I:  # start of the load: 4 G cycles before
        n = 0; j = i
        while n < 4 * G: j -= 1; n += cy(F[j])
        if n != 4 * G: return "load not on a node"
        S.append(j)
    out = []; Y = lambda x: x[0] == "r" and x[1] == 2
    for k, i in enumerate(I):
        t = F[i + 1:S[k + 1] if k + 1 < len(I) else len(F)]; r, v, q = k // (V * R), k // R % V, k % R; nxt = ()
        if v == V - 1 and q == R - 1:  # row end: up to the sync row Y and one idle row, the rest belongs to the next row / the end
            y = [m for m, x in enumerate(t) if Y(x)]
            if len(y) != 1: return "row end"
            nxt = tuple(t[y[0] + 2:]); t = t[:y[0] + 2]
        out.append((r, v, q, tuple(F[S[k]:i]), F[i][2], tuple(t), nxt))
    return tuple(F[:S[0]]), out
def job(L): return [(e["r"]["probe"], e["r"]["name"], cut(e)) for e in L]
def layers(k, s, fu, op="conv"):
    L = [e for h in (False, True) for e in ML.fam(op, k, s, fu, hold=h)]; L = [e for e in L if e["od"] == "r1" and e["c"] > 1]
    for e in L: e["r"] = {a: e["r"][a] for a in ("PROG", "L", "probe", "name")}
    return L
if __name__ == "__main__":
    k, s, fu = map(int, sys.argv[1:4]); L = layers(k, s, fu)
    with Pool(12) as p: Z = [z for q in p.imap_unordered(job, [L[i::60] for i in range(60)]) for z in q]
    D = {(e["r"]["probe"], e["r"]["name"]): e for e in L}; print(len(L), collections.Counter(z[2] if isinstance(z[2], str) else "ok" for z in Z)); pickle.dump([(D[a, b], x) for a, b, x in Z if not isinstance(x, str)], open(f"/dev/shm/hailo_layers/t/ph2_{k}{s}{fu}.pkl", "wb"), 4)
    ex = collections.defaultdict(list); [ex[z[2]].append(z[:2] + tuple(D[z[0], z[1]][f] for f in ("G", "R", "V", "c", "w", "h", "ho", "o"))) for z in Z if isinstance(z[2], str)]; print({q: (len(v), v[:4]) for q, v in ex.items()})
