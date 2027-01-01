"""part.py: layers -> clusters. Contiguous pieces of the topological order (dynamic programming): least data over cluster borders, every piece inside the unit counts of one cluster.
split(K, sc, cons, blk, extra, cap, thru) : K = layer names in order, sc = subclusters, cons[a] = [consumer layer or None for the host], blk[a] = blocks of one buffer of a, extra[k] = other blocks, host = name of the host input. thru[a] = (blocks of the output buffer, {reader: blocks of its receive ring}) for layers that always send through an output port -> {layer: cluster} or None"""
CAP = dict(L=16, SC=60, M=120, IN=8, OUT=8, APU=16)
if __import__("os").environ.get("OWN_CAP"): CAP.update(eval("dict(%s)" % __import__("os").environ["OWN_CAP"]))
ORDER = (2, 3, 0, 1, 6, 7, 4, 5)   # data moves from hub h to hub h - 1; the host input enters at hub 1
if __import__("os").environ.get("OWN_ORDER"): ORDER = eval(__import__("os").environ["OWN_ORDER"])
def split(K, sc, cons, blk, extra, host, cap=CAP, order=ORDER, words={}, thru={}, bad=()):
    n = len(K); pos = {k: i for i, k in enumerate(K)}; pos.update({h: -1 for h in ([host] if isinstance(host, str) else host)}); INF = 1e18; prod = {k: [] for k in K}
    for a, q in cons.items():
        for k in q:
            if k is not None: prod[k].append(a)
    def segs(i):
        """[(j, cost)] of all legal pieces K[i:j]"""
        out = []; L = S = X = 0
        for j in range(i + 1, n + 1):
            L += 1; S += sc[K[j - 1]]; X += extra.get(K[j - 1], 0)
            if L > cap["L"] or S > cap["SC"]: break
            if bad and any(b <= set(K[i:j]) for b in bad): break   # holds a group of layers that has no legal placement
            M = X; IN = OUT = TH = 0; cost = 0; src = {}
            for k in K[i:j]:
                ext = [q for q in cons.get(k, []) if q is None or not i <= pos[q] < j]
                if k in thru: M += thru[k][0]; OUT += 1; cost += words.get(k, 1) * len(set(ext))
                else: M += blk[k] * (len(cons.get(k, [])) - len(ext) + (1 if ext else 0)); OUT += bool(ext); cost += words.get(k, 1) * len({q for q in ext if q})
                for a in prod[k]:
                    if a in thru: M += thru[a][1][k]; TH += 1; continue
                    if not i <= pos[a] < j: src[a] = src.get(a, 0) + 1; M += blk[a]
            IN = TH + sum((z + 1) // 2 for z in src.values())
            if M <= cap["M"] and IN <= cap["IN"] and OUT <= cap["OUT"]: out.append((j, cost + 2))
        return out
    G = [segs(i) for i in range(n)]; B = [{0: (0, None)}] + [{} for _ in range(n)]
    for i in range(n):
        for c, (v, _) in list(B[i].items()):
            if c == len(order): continue
            for j, w in G[i]:
                if v + w < B[j].get(c + 1, (INF,))[0]: B[j][c + 1] = (v + w, i)
    if not B[n]: return None
    c = min(B[n], key=lambda c: (B[n][c][0], c)); j = n; cut = [n]
    while j: j = B[j][c][1]; c -= 1; cut.append(j)
    cut = cut[::-1]; return {k: order[c] for c, (a, b) in enumerate(zip(cut, cut[1:])) for k in K[a:b]}
