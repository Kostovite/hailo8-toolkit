"""placer3.py: placement of one cluster as a flow. A layer chooses a SET of subclusters and every chosen subcluster gets its weight blocks from the L3 blocks it reaches, so equal units have no names (no symmetry); a buffer is one variable (its first block).
solve(q, sec, workers, seed) as in placer.py; None = a form this model does not cover (use placer.py)."""
import sys, os, json, collections; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../probe/place"))
import legal; from ortools.sat.python import cp_model
NO = "no legal placement"
def solve(q, sec, wk, seed=1):
    T = q["nodes"]; n = len(T); E = {tuple(e) for e in q["edges"]}; cnt = collections.Counter(T)
    for t, v in cnt.items():
        if v > legal.SIZE[t]: return None, f"{v} {t} units needed, a cluster has {legal.SIZE[t]}"
    import placer; no = placer.ban(q)
    if q.get("fix") and "wt" not in q: return None
    into = collections.defaultdict(set); out = collections.defaultdict(set)
    for a, b in E: out[a].add(b); into[b].add(a)
    grp = {i: g for g, z in enumerate(q["order"]) for i in z}; sc = [i for i in range(n) if T[i] == "SUBCLUSTER"]
    if set(sc) != set(grp): return None
    nx = {a: b for a, b in E if T[a] == T[b] == "MEMORY"}; pv = {b: a for a, b in nx.items()}
    wm = {}   # weight block -> its subcluster: a run of blocks all wired to one subcluster and read by nobody else
    for m in range(n):
        if T[m] != "MEMORY" or m in pv: continue
        run = [m]
        while run[-1] in nx: run.append(nx[run[-1]])
        s = [{x for x in into[r] if T[x] == "SUBCLUSTER"} for r in run]
        if len(s[0]) == 1 and all(z == s[0] for z in s) and not any(out[r] - {nx.get(r)} for r in run): [wm.__setitem__(r, min(s[0])) for r in run]
    G = []
    for z in q["order"]:
        if not z: continue
        W = [[m for m in wm if wm[m] == s] for s in z]; W = [sorted(w, key=lambda m: (m in pv, m)) for w in W]; sig = {(frozenset(into[s]), frozenset(out[s] - set(w))) for s, w in zip(z, W)}; ws = {frozenset(into[m] - {s, pv.get(m)}) for s, w in zip(z, W) for m in w}
        if len(sig) != 1 or len({len(w) for w in W}) != 1 or len(ws) > 1: return None
        if any(nx.get(a) != b for w in W for a, b in zip(w, w[1:])) or any(w and (w[0] in pv or w[-1] in nx) for w in W): return None
        G.append((z, W, next(iter(sig)), next(iter(ws), frozenset())))
    root = {}; size = {}
    for i in range(n):
        if i in pv or i in wm or T[i] == "SUBCLUSTER": continue
        k, j = 0, i; root[i] = (i, 0)
        while j in nx: j = nx[j]; k += 1; root[j] = (i, k)
        size[i] = k + 1
    M = cp_model.CpModel(); P = {r: {p: M.NewBoolVar("") for p in range(legal.SIZE[T[r]] - size[r] + 1)} for r in size}; use = collections.defaultdict(list)
    for r, v in P.items():
        M.AddExactlyOne(v.values())
        for p, b in v.items(): [use[T[r], p + o].append(b) for o in range(size[r])]
    for i in q.get("lone", []): [use[T[i], p ^ 1].append(b) for p, b in P[i].items()]   # a heavy stream takes the neighbour port too (RULES 265)
    if no:
        for i, (r, o) in root.items():
            if T[i] == "MEMORY": [M.Add(b == 0) for p, b in P[r].items() if no(i, p + o)]
    for i, x in q.get("fix", {}).items():
        if int(i) in root: r, o = root[int(i)]; M.Add(P[r][x - o] == 1)
    TB = {}
    def tab(a, b):   # allowed positions of b for each position of a, both ways
        k = a, b
        if k not in TB:
            f = collections.defaultdict(set); g = collections.defaultdict(set)
            for x, y in legal.W[legal.TAB[k]]: f[x].add(y); g[y].add(x)
            TB[k] = f, g
        return TB[k]
    def imply(b, other, off, ok): M.AddBoolOr([P[other][p] for p in P[other] if p + off in ok] + [b.Not()])   # b -> the unit stands on an allowed place
    for a, b in E:
        if a not in root or b not in root or nx.get(a) == b: continue
        (ra, oa), (rb, ob) = root[a], root[b]; f, g = tab(T[a], T[b])
        for p, v in P[ra].items(): imply(v, rb, ob, f[p + oa])
        for p, v in P[rb].items(): imply(v, ra, oa, g[p + ob])
    U = []
    for z, W, (si, so), wi in G:
        u = {s: M.NewBoolVar("") for s in range(64)}; M.Add(sum(u.values()) == len(z)); w = {}
        for s, v in u.items():
            use["SUBCLUSTER", s].append(v)
            for a in si: r, o = root[a]; imply(v, r, o, tab(T[a], "SUBCLUSTER")[1][s])
            for b in so: r, o = root[b]; imply(v, r, o, tab("SUBCLUSTER", T[b])[0][s])
        nb = len(W[0])
        if nb:
            for s, v in u.items():
                rc = tab("SUBCLUSTER", "MEMORY")[0][s]; w[s] = {m: M.NewBoolVar("") for m in sorted(rc) if all(m + o in rc for o in range(nb))}; M.Add(sum(w[s].values()) == v)   # m = first block of the run
                for m, b in w[s].items():
                    [use["MEMORY", m + o].append(b) for o in range(nb)]
                    if no and any(no(W[0][o], m + o) for o in range(nb)): M.Add(b == 0)
            by = collections.defaultdict(list); [by[m + o].append(b) for s in w for m, b in w[s].items() for o in range(nb)]
            for m, bs in by.items():
                for a in wi: r, o = root[a]; ok = tab(T[a], "MEMORY")[1][m]; y = [P[r][p] for p in P[r] if p + o in ok]; M.Add(sum(bs) <= sum(y))
        U.append((u, w))
    for v in use.values():
        if len(v) > 1: M.AddAtMostOne(v)
    if "costw" in q:   # resident.py: as few blocks as possible that cannot stay on the chip. costw: a weight of this context on a block others use; costr: anything else on a weight of others
        wt, cw, cr, C = set(q["wt"]), set(q["costw"]), set(q["costr"]), []; pay = lambda i, p: p in (cw if i in wt else cr); own = collections.defaultdict(list)
        for i, (r, o) in root.items():
            if T[i] == "MEMORY": [own[r, p].append(pay(i, p + o)) for p in P[r]]
        C += [sum(v) * P[r][p] for (r, p), v in own.items() if any(v)]
        for (z, W, _, _), (u, w) in zip(G, U):
            for s_ in w:
                for m, b in w[s_].items():
                    k = sum(pay(W[0][o], m + o) for o in range(len(W[0])))
                    if k: C.append(k * b)
        if C: M.Add(sum(C) <= q["most"]); M.Minimize(sum(C))
        at0 = q["now"]; [M.AddHint(b, at0[r] == p) for r, v in P.items() for p, b in v.items()]
        for (z, W, _, _), (u, w) in zip(G, U):
            on = {at0[i]: ws for i, ws in zip(z, W)}
            for s_, b in u.items(): M.AddHint(b, s_ in on)
            for s_ in w: [M.AddHint(b, s_ in on and at0[on[s_][0]] == m) for m, b in w[s_].items()]
    s = cp_model.CpSolver(); s.parameters.max_deterministic_time = 2 * sec; s.parameters.max_time_in_seconds = 60 * sec; s.parameters.num_workers = wk; s.parameters.interleave_search = True; s.parameters.random_seed = seed
    st = s.Solve(M)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE): return None, NO if st == cp_model.INFEASIBLE else "placement not found in time"
    R = [None] * n; at = {r: next(p for p, b in v.items() if s.Value(b)) for r, v in P.items()}
    for i, (r, o) in root.items(): R[i] = at[r] + o
    for (z, W, _, _), (u, w) in zip(G, U):
        for i, ws, p in zip(z, W, [p for p in sorted(u) if s.Value(u[p])]):
            R[i] = p
            if ws: x = next(x for x in w[p] if s.Value(w[p][x])); [R.__setitem__(m, x + o) for o, m in enumerate(ws)]
    return R, ""
def check(q, v):
    T = q["nodes"]; return all(v[b] == v[a] + 1 if T[a] == T[b] == "MEMORY" else (v[a], v[b]) in legal.W[legal.TAB[T[a], T[b]]] for a, b in map(tuple, q["edges"])) and all(len({x for x, y in zip(v, T) if y == t}) == T.count(t) for t in set(T)) and all(v[a] < v[b] for g in q["order"] for a, b in zip(g, g[1:]))
