"""parter.py (OR-tools python): layers -> clusters for nets whose layers are split into pieces that are read side by side (glued tensors). Any assignment, not only cuts of the layer order: strips of neighbouring layers stay together.
stdin = {K: [layer], sc: {k: subclusters}, extra: {k: weight blocks}, blk: {a: blocks of one buffer}, cons: {a: [consumer or null = host]}, host: [inputs], groups: [[reader, [pieces read side by side]]], cap: {L, SC, M, IN, OUT}, seconds, seed}
-> stdout {k: cluster 0..} or null.  Rules of the wiring (sp_space.py): at most 2 pieces of a reader come through ports; 5 or more pieces: all from the reader's own cluster."""
import sys, json, time, os, subprocess
from ortools.sat.python import cp_model
def solve(q, C):
    M = cp_model.CpModel(); K = q["K"]; cap = q["cap"]; R = range(C); host = set(q["host"]); x = {k: [M.NewBoolVar("") for _ in R] for k in K}; ob = []
    for k in K: M.AddExactlyOne(x[k])
    for i, k in enumerate(K[:C]): [M.Add(x[k][c] == 0) for c in range(i + 1, C)]   # names of the clusters do not matter
    cap_in = q["cap"].get("HOSTIN", 1)   # 2 = the picture through two joined ports (RULES 278)
    IN = [[] for _ in R]; OUT = [[] for _ in R]; MEM = [[] for _ in R]
    for a, cs in q["cons"].items():
        two = 2 if q.get("pair") and a in q.get("big", ()) else 1   # a heavy stream needs two joined ports at both ends (RULES 265, 305)
        b = q["blk"].get(a, 0); L = [k for k in cs if k is not None]; far = []
        if a in q.get("thru", {}):   # the output always goes through a port; every reader has its own port and receive ring (part.py counts the same)
            w, ring = q["thru"][a]
            for c in R:
                OUT[c].append(x[a][c]); MEM[c].append(w * x[a][c])
                for k in L: IN[c].append(x[k][c]); MEM[c].append(ring[k] * x[k][c]); e = M.NewBoolVar(""); M.Add(e >= x[k][c] - x[a][c]); ob.append(6 * e)
            continue
        for c in R:
            n = sum(x[k][c] for k in L); MEM[c].append(b * n)
            if not L: continue
            if a in host: u = M.NewIntVar(0, 8, ""); M.Add(2 * u >= n); IN[c] += [u] * cap_in; ob.append(2 * u); continue
            e = M.NewBoolVar(""); far.append(e); u = M.NewIntVar(0, 8, "")   # e: a is read in cluster c but written elsewhere
            for k in L: M.Add(e >= x[k][c] - x[a][c])
            M.Add(2 * u >= n).OnlyEnforceIf(e); M.Add(u >= e); IN[c].append(two * u); ob += [(q.get("bigw", 6) if a in q.get("big", ()) else 6) * e, u]
        if a in host: continue
        if a in q.get("heavy", ()): [M.Add(e == 0) for e in far]   # more words than the port moves in the time of the slowest layer
        o = M.NewBoolVar(""); [M.Add(o >= e) for e in far]
        if None in cs: M.Add(o == 1)
        if two == 2: ob.append(q.get("bigw", 6) * o)
        for c in R: y = M.NewBoolVar(""); M.Add(y >= o + x[a][c] - 1); OUT[c].append(two * y); MEM[c].append(b * y)
    for k, P in q["groups"]:
        P = [p for p in P if p in x]
        if len(P) < 3: continue
        F = []
        for p in P:
            e = M.NewBoolVar(""); F.append(e)
            for c in R: M.Add(e >= x[k][c] - x[p][c])
        M.Add(sum(F) <= (0 if len(P) > 4 else 2))
    for D, P, m in q.get("near", []):   # copies the output units reach
        P = [p for p in P if p in x]; D = [k for k in D if k in x]
        for c in R:
            for p in P: M.Add(sum(x[k][c] for k in D) <= m).OnlyEnforceIf(x[p][c])   # one piece next to too many readers is enough: smallest refused group = one writer + two readers (3 pieces of 7 blocks, conv2 of yolo26n); before only when ALL pieces stood there
    for B, far, sure in q.get("bad", []):   # layers that found no placement in one cluster; sure = the smallest such group, while the writers `far` stood in other clusters
        B = [k for k in B if k in x]
        for c in R:
            if B: M.Add(sum(x[k][c] for k in B) <= len(B) - (1 if sure else max(1, len(B) // 5)) + sum(x[k][c] for k in far if k in x))
    U = []
    for c in R:
        M.Add(sum(x[k][c] for k in K) <= cap["L"]); M.Add(sum(q["sc"][k] * x[k][c] for k in K) <= cap["SC"]); M.Add(sum(MEM[c]) + sum(q["extra"].get(k, 0) * x[k][c] for k in K) <= cap["M"]); M.Add(sum(IN[c]) <= cap["IN"]); M.Add(sum(OUT[c]) <= cap["OUT"])
    if not q.get("quick"): M.Minimize(sum(ob))   # quick: the planner of contexts only asks whether the net fits
    s = cp_model.CpSolver(); s.parameters.num_workers = 8; s.parameters.random_seed = q.get("seed", 1) + 7 * (int(__import__("os").environ.get("OWN_SEED", 1)) - 1); s.parameters.interleave_search = True; s.parameters.max_deterministic_time = q.get("seconds", 8) / (3 if len(K) > 90 else 1); s.parameters.max_time_in_seconds = 60
    if q.get("pair"): s.parameters.max_deterministic_time = 3; s.parameters.max_time_in_seconds = 5   # one of several tries: an answer comes early or not at all
    if len(K) > 90 and not q.get("quick"): s.parameters.interleave_search = False; s.parameters.max_deterministic_time = 1e9; s.parameters.max_time_in_seconds = 25; s.parameters.relative_gap_limit = .25   # real parallel search: the interleaved one needed 100 s for 120 layers
    st = s.Solve(M); return {k: next(c for c in R if s.Value(x[k][c])) for k in K} if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
H8PARTER = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../build/h8parter"))
def quickly(q, C, moves=None):
    """the same question to the annealer (cpp/parter_fast.cpp, RULES 309): repeatable, a fixed number of moves. None = found nothing, which proves nothing"""
    if os.environ.get("OWN_PARTER", "1") == "0" or not os.access(H8PARTER, os.X_OK): return None
    K = q["K"]; I = {k: i for i, k in enumerate(K)}; host = set(q["host"]); cap = q["cap"]; row = lambda v: [len(v), *v]; ids = lambda v: row([I[k] for k in v if k in I])
    o = [C, len(K), cap["L"], cap["SC"], cap["M"], cap["IN"], cap["OUT"], cap.get("HOSTIN", 1), q.get("bigw", 6), int(bool(q.get("pair"))), 8, moves or int(os.environ.get("OWN_PMOVES", 1500000)), q.get("seed", 1) + 7 * (int(os.environ.get("OWN_SEED", 1)) - 1)]
    for k in K: o += [q["sc"][k], q["extra"].get(k, 0)]
    o.append(len(q["cons"])); big = set(q.get("big", ())); heavy = set(q.get("heavy", ())); thru = q.get("thru", {})
    for a, cs in q["cons"].items():
        L = [k for k in cs if k is not None]; t = a in thru; o += [-1 if a in host else I[a], q["blk"].get(a, 0), int(None in cs), int(a in big), int(a in heavy), int(t), *ids(L)]
        if t: o += [thru[a][0], *(thru[a][1][k] for k in L)]
    G = [(k, [p for p in P if p in I]) for k, P in q["groups"]]; G = [(k, P) for k, P in G if len(P) > 2]; o.append(len(G))
    for k, P in G: o += [I[k], *ids(P)]
    o.append(len(q.get("near", [])))
    for D, P, m in q.get("near", []): o += [m, *ids(D), *ids(P)]
    B = [([k for k in B if k in I], far, sure) for B, far, sure in q.get("bad", [])]; B = [z for z in B if z[0]]; o.append(len(B))
    for b, far, sure in B: o += [len(b) - (1 if sure else max(1, len(b) // 5)), *ids(b), *ids(far)]
    p = subprocess.run([H8PARTER], input=" ".join(map(str, o)), capture_output=True, text=True); l = p.stdout.split("\n")
    return dict(zip(K, map(int, l[0].split()))) if p.returncode == 0 and l[0] and l[0] != "none" else None
def answer(q):
    if os.environ.get('OWN_PREC'): open(os.environ['OWN_PREC'], 'a').write(json.dumps(q) + '\n')   # questions kept for tests
    r = None; cap = q["cap"]; lo = max(-(-len(q["K"]) // cap["L"]), -(-sum(q["sc"].values()) // cap["SC"]), 1)
    big = len(q["K"]) > 90
    lo = min(8, lo + q.get("more", 0))   # one or two clusters more than the least: easier to place, more streams between the clusters
    t0 = time.time()
    for C in range(8 if (q.get("quick") or big) and lo <= 8 else lo, 9):
        if q.get("pair") and time.time() - t0 > 8: break
        r = quickly(q, C) if not q.get("quick") else None
        if r: break
        r = solve(q, C)
        if r: break
    return r
if __name__ == "__main__":
    if "serve" in sys.argv:   # one question per line: the start of python + or-tools takes longer than most answers
        for l in sys.stdin: print(json.dumps(answer(json.loads(l))), flush=True)
    else: print(json.dumps(answer(json.load(sys.stdin))))
