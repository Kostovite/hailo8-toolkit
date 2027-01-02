"""corefind.py (OR-tools env): a cluster without a legal placement -> the smallest group of its layers that already has none.  stdin = {nodes, edges, order, lay: {node: layer}} -> stdout [layer] or null (no proof in time).
A part of a placeable cluster is placeable, so whatever this returns can never stand together in one cluster in this form."""
import sys, os, json, time, collections, subprocess, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); H8 = os.path.realpath(HERE + "/../../../build/h8placer"); FAST = os.access(H8, os.X_OK)
def fast(Q, ms=300):
    """the C++ search: True = proven impossible, False = placed or not decided in time. Milliseconds instead of up to 20 s (RULES 311)"""
    p = subprocess.run([H8, HERE + "/wiring_hailo8.json", "--budget-ms", str(ms), "--threads", "1"], input=json.dumps(dict(clusters={"0": dict(Q, fix={})}, seconds=1, workers=1, seed=1)), capture_output=True, text=True)
    r = json.loads(p.stdout)["0"]; return r[0] is None and "in time" not in r[1]
def ask(a):
    q, L, *z = a; z = z[0] if z else 6; L = set(L); N = q["nodes"]; lay = {int(k): v for k, v in q["lay"].items()}; adj = collections.defaultdict(set)
    for x, y in q["edges"]: adj[x].add(y); adj[y].add(x)
    keep = {i for i in range(len(N)) if lay.get(i) in L}; keep |= {i for i in range(len(N)) if i not in lay and adj[i] & keep}; m = {i: j for j, i in enumerate(sorted(keep))}
    Q = dict(nodes=[N[i] for i in sorted(keep)], edges=[(m[x], m[y]) for x, y in q["edges"] if x in m and y in m], order=[[m[z] for z in g if z in m] for g in q["order"]])
    if FAST: return fast(Q)
    import placer, placer3; r = placer3.solve(Q, z, 4 if z < 10 else 12) or placer.solve(Q, 2, 4); return r[0] is None and "in time" not in r[1]   # the flow model first: it has no equal units to swap and proves in 5 s what the first model does not decide in 20 s (RULES 103.245)
def find(q, end):
    K = list(dict.fromkeys(q["lay"].values())); f = lambda A: mp.get_context("fork").Pool(min(6, len(A)), maxtasksperchild=1)
    if not ask((q, K, 20)): return None
    n = max(1, len(K) // 3)
    while time.time() < end:
        C = [K[:i] + K[i + n:] for i in range(0, len(K), n) if len(K) > n]
        if not C: n //= 2; 
        if not n: break
        if not C: continue
        with f(C) as p: R = p.map(ask, [(q, c) for c in C], 1)
        ok = [c for c, r in zip(C, R) if r]
        if ok: K = min(ok, key=len)
        elif n == 1: break
        else: n = max(1, n // 2)
    return K
if __name__ == "__main__": q = json.load(sys.stdin); print(json.dumps(find(q, time.time() + (12 if FAST else 45))))
