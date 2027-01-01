"""keyf2.py OP:K:S:FUSED : which further features decide the program template of a class (greedy search)"""
import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]
import canon as CN, norm, collections
for a in A:
    op, k, s, fu = a.split(":"); K = (op, int(k), int(s)); L = CN.fam(*K, int(fu)); q = list(CN.keys(*K, int(fu))); T = [norm.tpl(e["tree"])[0] for e in L]
    F = [f for f in L[0] if f not in ("I", "O", "r", "X", "T", "tree", "op_", "h", "w", "o", "ho", "wo", "var") and all(isinstance(e.get(f), (int, bool, str)) for e in L)]; F.sort(key=lambda f: len({e[f] for e in L}))
    def amb(q):
        g = collections.defaultdict(collections.Counter); [g[tuple(e[z] for z in q)].update([t]) for e, t in zip(L, T)]; return sum(sum(v.values()) - max(v.values()) for v in g.values()), len(g)
    print(a, len(L), "templates", len(set(T)), "key", q, amb(q))
    for _ in range(5):
        if not amb(q)[0]: break
        z = sorted((amb(q + [f]) + (f,) for f in F if f not in q)); print("  +", z[:9])
        if z[0][0] >= amb(q)[0]: break
        q.append(z[0][2])
