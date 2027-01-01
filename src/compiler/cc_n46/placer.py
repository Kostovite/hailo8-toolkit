"""placer.py (OR-tools env): stdin = {clusters: {c: {nodes: [type], edges: [[a, b]], order: [[sc node ids in layer order]], fix: {node: index}}}, seconds, workers} -> stdout {c: [index]} or {c: null}. Legality tables = probe/place/legal.py"""
import sys, os, json, subprocess
import place_legal as legal; from ortools.sat.python import cp_model
def ban(q):
    """blocks that belong to other contexts: banw for own weights (nodes wt), banr for everything else (resident.py)"""
    if not (q.get("banw") or q.get("banr")): return None
    w, bw, br = set(q["wt"]), set(q["banw"]), set(q["banr"]); return lambda i, p: p in (bw if i in w else br)
def solve(q, sec, wk, seed=1):
    M = cp_model.CpModel(); T = q["nodes"]; V = [M.NewIntVar(0, legal.SIZE[t] - 1, "") for t in T]; by = {}; [by.setdefault(t, []).append(v) for t, v in zip(T, V)]
    for t, v in by.items():
        if len(v) > legal.SIZE[t]: return None, f"{len(v)} {t} units needed, a cluster has {legal.SIZE[t]}"
        if len(v) > 1: M.AddAllDifferent(v)
    for a, b in {tuple(e) for e in q["edges"]}:
        k = (T[a], T[b])
        if k == ("MEMORY", "MEMORY"): M.Add(V[b] == V[a] + 1)
        else: M.AddAllowedAssignments([V[a], V[b]], sorted(legal.W[legal.TAB[k]]))
    H = {}
    for i in q.get("lone", []):   # this port moves a heavy stream together with its neighbour p ^ 1: nobody else may stand there (RULES 265)
        for j, t in enumerate(T):
            if t == T[i] and j != i:
                for z in (i, j):
                    if z not in H: H[z] = M.NewIntVar(0, legal.SIZE[t] // 2, ""); M.AddDivisionEquality(H[z], V[z], 2)
                M.Add(H[i] != H[j])
    for g in q["order"]: [M.Add(V[b] > V[a]) for a, b in zip(g, g[1:])]
    for i, x in q.get("fix", {}).items(): M.Add(V[int(i)] == x)
    no = ban(q)
    if no:
        for i, t in enumerate(T):
            if t == "MEMORY": M.AddLinearExpressionInDomain(V[i], cp_model.Domain.FromValues([p for p in range(legal.SIZE[t]) if not no(i, p)]))
    s = cp_model.CpSolver(); s.parameters.max_deterministic_time = 2 * sec; s.parameters.max_time_in_seconds = 60 * sec; s.parameters.num_workers = wk; s.parameters.interleave_search = True; s.parameters.random_seed = seed;   # same result on a busy and on an idle machine
    st = s.Solve(M)
    return ([s.Value(v) for v in V], "") if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else (None, "no legal placement" if st == cp_model.INFEASIBLE else "placement not found in time")
BOSS = os.getppid()
def follow():
    """the solver ends together with the process that started it"""
    import ctypes, signal; ctypes.CDLL(None).prctl(1, signal.SIGKILL)
def alone(f, *a):
    """one model in a process of its own: the solver library destroys its memory when it solves a second model in the same process (RULES 103.154). A crash says nothing about the model: the same question again"""
    import multiprocessing as mp
    for _ in range(6):
        r, w = mp.Pipe(False); p = mp.get_context("fork").Process(target=lambda: (follow(), w.send(f(*a)))); p.start(); w.close()
        try:
            while not r.poll(1):   # the compiler that asked is gone: nobody waits for the answer
                if os.getppid() != BOSS: p.kill(); os._exit(71)
            v = r.recv()
        except EOFError: v = "crash"
        p.join(); r.close()
        if v != "crash": return v
        print("model", f.__module__, "crashed", p.exitcode, file=sys.stderr, flush=True)
    os._exit(70)
def solve_(q, sec, wk, seed):
    if "costw" in q: import placer3; return alone(placer3.solve, q, sec, wk, seed) or (None, "form not covered")   # best placement, not any (resident.py)
    """small clusters: the first model, as before. Large ones, and clusters it gives up on: the flow model (placer3), then the model that proves a cluster impossible (placer2)"""
    import placer2, placer3; big = len(q["nodes"]) > 100 and not (q.get("fix") and "wt" not in q)
    if not big:
        r = alone(solve, q, sec, wk, seed)
        if r[0] or r[1] != "placement not found in time": return r
    r = alone(placer3.solve, q, sec, wk, seed)
    if r and (r[0] or r[1] != "placement not found in time"): return r
    return alone(placer2.solve, q, sec, wk, seed)
def _try_cpp(Q):
    if os.environ.get("OWN_CPP_PLACER", "1") == "0": return None
    if any("costw" in q for q in Q["clusters"].values()): return None
    here = os.path.dirname(os.path.abspath(__file__))
    binp = os.path.realpath(os.path.join(here, "../../../build/h8placer"))
    if not os.path.exists(binp): return None
    wpath = os.path.join(here, "wiring_hailo8.json")
    try:
        p = subprocess.run([binp, wpath, "--budget-ms", "150"], input=json.dumps(Q), text=True, capture_output=True, timeout=15)
        if p.returncode != 0: return None
        R = json.loads(p.stdout)
        if all(v[0] is not None for v in R.values()): return R
    except Exception:
        return None
    return None
if __name__ == "__main__":
    Q = json.load(sys.stdin); C = Q["clusters"]; fast = _try_cpp(Q)
    if fast is not None:
        print(json.dumps({c: fast[c] for c in sorted(C, key=lambda c: int(c))}))
        sys.exit(0)
    R = {}; bad = False   # fullest cluster first, nothing more after the first failure
    for c in sorted(C, key=lambda c: -len(C[c]["nodes"])): R[c] = (None, "skipped") if bad else solve_(C[c], Q.get("seconds", 60), Q.get("workers", 8), Q.get("seed", 1)); bad = bad or R[c][0] is None
    print(json.dumps({c: R[c] for c in sorted(C, key=lambda c: (R[c][1] == "skipped", int(c)))}))
