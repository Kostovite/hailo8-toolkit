"""brute.py OP K S [max]: small sets of coarse features (<= 9 values) that decide the program without ambiguity, fewest classes first"""
import sys; A = list(sys.argv[1:]); import simp, itertools, collections; from pcls import tmpl
L = simp.fam(A[0], int(A[1]), int(A[2])); T = [tmpl(e["r"]["PROG"]) for e in L]; ids = {t: i for i, t in enumerate(dict.fromkeys(T))}; T = [ids[t] for t in T]
F = {}
for f in L[0]:
    if f in ("I", "O", "r", "X", "T", "op_", "var", "cs"): continue
    v = [e.get(f) for e in L]
    if all(isinstance(x, (int, bool, str)) for x in v) and 1 < len(set(v)) <= 9 and tuple(v) not in F.values(): F[f] = tuple(v)
print(len(L), "layers", len(ids), "templates", list(F)); res = []
for n in range(1, int(A[3]) + 1 if len(A) > 3 else 5):
    for K in itertools.combinations(F, n):
        if any(set(q) <= set(K) for _, _, q in res if _ == 0): continue
        G = collections.defaultdict(collections.Counter); [G[k].update([t]) for k, t in zip(zip(*[F[f] for f in K]), T)]; res.append((sum(sum(v.values()) - max(v.values()) for v in G.values()), len(G), K))
res.sort(key=lambda r: (r[0] * 3 + r[1])); [print(r) for r in res[:12]]; print([r for r in res if r[0] == 0][:8])
