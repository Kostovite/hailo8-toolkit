"""mkplace.py BASE K : K random legal placements of a one-cluster probe BASE (graph in /dev/shm/hailo_swarm/m2/p/BASE) as pbatch lines"""
import sys, os; P = "/mnt/storage/lib_project/models/Hailo_model/hailo_re/probe/place"; sys.path.insert(0, P)
import hg, units, legal, own, random; from ortools.sat.python import cp_model; D = "/dev/shm/hailo_swarm/m2/p"
def U(name):
    g = hg.load(f"{D}/{name}/graph.pb"); f = hg.load; hg.load = lambda n: g; u = units.U("x"); hg.load = f; return u
def place(N, E, cl, seed, fixio=False):
    """uniform random targets instead of own.place's extreme corners"""
    M = cp_model.CpModel(); rnd = random.Random(seed); I = [i for i, x in enumerate(N) if x["cl"] == cl]; V = {i: M.NewIntVar(0, legal.SIZE[N[i]["t"]] - 1, f"n{i}") for i in I}
    for t in legal.SIZE:
        g = [V[i] for i in I if N[i]["t"] == t]
        if len(g) > 1: M.AddAllDifferent(g)
    for t, a, b in set(E):
        k = (N[a]["t"], N[b]["t"])
        if a in V and b in V and k in legal.TAB:
            if k == ("MEMORY", "MEMORY"): M.Add(V[b] == V[a] + 1)
            else: M.AddAllowedAssignments([V[a], V[b]], sorted(legal.W[legal.TAB[k]]))
    if fixio: [M.Add(V[i] == N[i]["ix"]) for i in I if N[i]["t"] in ("INPUT", "OUTPUT")]
    last = {}
    for i in I:
        if N[i]["t"] == "SUBCLUSTER":
            k = (N[i]["layer"], tuple(sorted(a for t, a, b in E if b == i and N[a]["t"] == "IALIGNER")))
            if k in last: M.Add(V[i] > V[last[k]])
            last[k] = i
    c = []
    for i in I:
        n = legal.SIZE[N[i]["t"]]; d = M.NewIntVar(0, n, f"d{i}"); r = rnd.randrange(n); M.AddAbsEquality(d, V[i] - r); c.append(d * (128 // n))
    M.Minimize(sum(c)); s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = 5; s.parameters.num_workers = 4; s.parameters.random_seed = seed; st = s.Solve(M)
    assert st in (cp_model.OPTIMAL, cp_model.FEASIBLE), s.StatusName(st); return {i: s.Value(V[i]) for i in I}
if __name__ == "__main__":
    b, K = sys.argv[1], int(sys.argv[2]); u = U(b); N, E = u.ctx[0]; sp, al = open(f"{D}/{b}/spec.txt").read().split("\n")[:2]; SH = own.SH
    cls = sorted({x["cl"] for x in N if x["cl"] >= 0})
    for s in range(K):
        L = []
        for cl in cls:
            Q = place(N, E, cl, s * 17 + 5); cnt = {}
            for i in sorted(Q):
                x = N[i]; k = (x["layer"], x["t"]); j = cnt.get(k, 0); cnt[k] = j + 1
                if x["t"] in SH and not u.nm(x["layer"]).startswith(("input_to", "output_from")): L.append(f"force_mapping({u.nm(x['layer'])}, {SH[x['t']]}, {j}, {Q[i]})")
        print(f"{b}_p{s}\t{sp}\t{al};" + ";".join(L))
