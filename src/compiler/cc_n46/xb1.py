"""xb1.py: which unit owns every word of the crossbar block 0xe00000 (and 0xe0119c), found from random placements: word active <=> unit used"""
from obs import *
SZ = dict(L=16, IA=32, APU=20, SC=64, M=128, IN=8, OUT=8)
def samples(rx=".*"):
    out = []
    for o in allobs(rx):
        for c, B in o["cl"].items():
            X = {d: W(b) for t, d, b in B if 0xe00000 <= d < 0xe02000}; w = {}
            [w.update({d + 4 * i: v for i, v in enumerate(q)}) for d, q in X.items()]
            Us = collections.defaultdict(set); ED = collections.defaultdict(list)
            for i, x in enumerate(o["N"]):
                if x["cl"] == c and x["t"] in S: Us[S[x["t"]]].add(x["ix"])
            for t, a, b in dict.fromkeys(o["E"]):
                A, Bb = o["N"][a], o["N"][b]
                if A["cl"] == c == Bb["cl"] and A["t"] in S and Bb["t"] in S: ED[S[A["t"]], S[Bb["t"]], t[:4]].append((A["ix"], Bb["ix"]))
            out.append((o["name"], c, w, Us, ED, B, o))
    return out
if __name__ == "__main__":
    Q = samples(); print(len(Q), "clusters"); A = sorted({k for q in Q for k in q[2]}); row = []
    mode = {a: collections.Counter(q[2].get(a, 0) for q in Q).most_common(1)[0][0] for a in A}
    for a in A:
        if a >= 0xe00984 and a < 0xe00984 + 512: base = 0x3c000000
        else: base = mode[a] if a >= 0xe0119c else 0
        act = [q[2].get(a, 0) != base for q in Q]
        if not any(act): continue
        best = []
        for k, n in SZ.items():
            for i in range(n):
                u = [i in q[3][k] for q in Q]; both = sum(x and y for x, y in zip(act, u)); miss = sum(x and not y for x, y in zip(act, u)); ex = sum(y and not x for x, y in zip(act, u))
                if both: best.append((miss, ex, -both, k, i))
        best.sort(); row.append((a, sum(act), best[:2]))
    for a, n, b in row: print(hex(a), n, [(k, i, "miss", m, "extra", e) for m, e, _, k, i in b])
