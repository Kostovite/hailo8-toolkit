"""placer2.py: placer.py with a tighter model: a buffer (chain of L3 blocks) is ONE variable, its tables are the intersection over its blocks, the memories do not overlap as intervals; clusters with the most units first, stop at the first failure.
stdin / stdout as placer.py; clusters after a failure are answered with "skipped"."""
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../probe/place"))
import place_legal as legal; from ortools.sat.python import cp_model
def solve(q, sec, wk, seed=1):
    M = cp_model.CpModel(); T = q["nodes"]; n = len(T); by = {}; [by.setdefault(t, []).append(i) for i, t in enumerate(T)]
    for t, v in by.items():
        if len(v) > legal.SIZE[t]: return None, f"{len(v)} {t} units needed, a cluster has {legal.SIZE[t]}"
    E = {tuple(e) for e in q["edges"]}; nx = {a: b for a, b in E if T[a] == T[b] == "MEMORY"}; pv = {b: a for a, b in nx.items()}; root = {}; size = {}
    for i in range(n):
        if i in pv: continue
        k, j = 0, i; root[i] = (i, 0)
        while j in nx: j = nx[j]; k += 1; root[j] = (i, k)
        size[i] = k + 1
    if len(root) != n: return None, "a buffer is not a chain"
    V = {r: M.NewIntVar(0, legal.SIZE[T[r]] - size[r], "") for r in size}; tab = {}
    for a, b in E:
        if a in nx and nx[a] == b: continue
        (ra, oa), (rb, ob) = root[a], root[b]; S = legal.W[legal.TAB[T[a], T[b]]]; S = {(x - oa, y - ob) for x, y in S if x >= oa and y >= ob}; k = (ra, rb)
        if (rb, ra) in tab: k = (rb, ra); S = {(y, x) for x, y in S}
        tab[k] = tab[k] & S if k in tab else S
    for (a, b), S in tab.items():
        S = sorted(z for z in S if z[0] <= legal.SIZE[T[a]] - size[a] and z[1] <= legal.SIZE[T[b]] - size[b])
        if not S: return None, "no legal placement"
        M.AddAllowedAssignments([V[a], V[b]], S)
    for t, v in by.items():
        R = [i for i in v if i in size]
        if t == "MEMORY" and any(size[i] > 1 for i in R): M.AddNoOverlap([M.NewFixedSizeIntervalVar(V[i], size[i], "") for i in R])
        elif len(R) > 1: M.AddAllDifferent([V[i] for i in R])
    H = {}
    for i in q.get("lone", []):   # RULES 265
        for j in size:
            if T[j] == T[i] and j != i:
                for z in (i, j):
                    if z not in H: H[z] = M.NewIntVar(0, legal.SIZE[T[i]] // 2, ""); M.AddDivisionEquality(H[z], V[z], 2)
                M.Add(H[i] != H[j])
    for g in q["order"]: [M.Add(V[b] > V[a]) for a, b in zip(g, g[1:])]
    sig = {}
    for i in size:   # units of one kind with the same wires are interchangeable: ascending
        if size[i] == 1 and T[i] == "MEMORY": sig.setdefault((frozenset(a for a, b in E if b == i), frozenset(b for a, b in E if a == i)), []).append(i)
    if not q.get("fix"):
        for g in sig.values(): [M.Add(V[b] > V[a]) for a, b in zip(g, g[1:])]
    for i, x in q.get("fix", {}).items(): r, o = root[int(i)]; M.Add(V[r] == x - o)
    import placer; no = placer.ban(q)
    if no:
        mem = {}; [mem.setdefault(r, []).append((i, o)) for i, (r, o) in root.items() if T[i] == "MEMORY"]
        for r, z in mem.items(): M.AddLinearExpressionInDomain(V[r], cp_model.Domain.FromValues([p for p in range(legal.SIZE["MEMORY"] - size[r] + 1) if not any(no(i, p + o) for i, o in z)]))
    s = cp_model.CpSolver(); s.parameters.max_deterministic_time = 2 * sec; s.parameters.max_time_in_seconds = 60 * sec; s.parameters.num_workers = wk; s.parameters.interleave_search = (wk == 1); s.parameters.random_seed = seed
    st = s.Solve(M)
    return ([s.Value(V[root[i][0]]) + root[i][1] for i in range(n)], "") if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else (None, "no legal placement" if st == cp_model.INFEASIBLE else "placement not found in time")
if __name__ == "__main__":
    Q = json.load(sys.stdin); C = Q["clusters"]; R = {}; bad = False
    for c in sorted(C, key=lambda c: -len(C[c]["nodes"])): R[c] = (None, "skipped") if bad else solve(C[c], Q.get("seconds", 60), Q.get("workers", 8), Q.get("seed", 1)); bad = R[c][0] is None
    print(json.dumps({c: R[c] for c in C}))
