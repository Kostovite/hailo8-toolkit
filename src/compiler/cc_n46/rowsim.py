"""rowsim.py: the net as a chain of workers, one job = one output row (from turbo/lab/map/pipesim.py). sim(..) -> (steps between two pictures, ...).  tune(s, mode, var): blocks to add to rings so that nobody waits (RULES 103.247)"""
import heapq, collections, math
import wcol, layers as LY
def sim(s, mode, var, NF=6, room={}):
    J = {}; IN = collections.defaultdict(list); OUT = collections.defaultdict(list); G = s.glue; W = {}
    for k, x in s.L.items():
        if x.op == "output_layer": continue
        host = x.op == "input_layer"; L = 1 if host else wcol.lanes(x) or 1; n = max(1, x.ho // L)
        c = 2 * x.ho * -(-x.wo * x.o // 8) if host else LY.cost(x, *s.bufs(k, mode, var), *var[k])[0]
        J[k] = dict(n=n, L=L, d=c / n, x=x, host=host)
    for k, j in J.items():
        if j["host"]: continue
        x = j["x"]; B = s.bufs(k, mode, var)[0]
        for i, a in enumerate(x.inp):
            src = list(G[a].inp) if a in G else [a]
            kh = wcol.reach(x) if wcol.mine(x) else (x.k if x.op in ("conv", "dw", "maxpool", "avgpool", "kpool") else 1); st = x.s if x.op in ("conv", "dw", "maxpool", "avgpool", "kpool") else x.h / x.ho; g = getattr(x, "g", None) or {}
            pt = g["pt"] if isinstance(g, dict) and "pt" in g else max(0, (kh - 1) // 2 if st == 1 else (kh - st) // 2 + (kh - int(st)) % 2 * 0); whole = x.op in ("gap", "rmax", "rsum")
            h = x.h; L = j["L"]; need = [h if whole else min(h, max(1, math.ceil(st * L * y - pt + kh))) for y in range(j["n"])]; free = [h if y == j["n"] - 1 else 0 if whole else max(0, min(h, math.floor(st * L * (y + 1) - pt))) for y in range(j["n"])]
            rows = B[i]["n"] + room.get((a, k), 0) - (x.op == "activation"); 
            for w in src: IN[k].append((w, need, free)); OUT[w].append((k, len(IN[k]) - 1, rows, h))
    done = {k: 0 for k in J}; busy = {k: 0. for k in J}; freed = collections.defaultdict(int); H = []; run = set(); wait = {k: collections.Counter() for k in J}; since = {}; fin = []; t = 0.
    def why(k):
        j = J[k]; q = done[k]
        if q >= NF * j["n"]: return "END"
        f, y = divmod(q, j["n"])
        for w, need, free in IN[k]:
            if J[w]["L"] * done[w] < f * J[w]["x"].ho + need[y]: return "IN " + w
        for r, i, rows, h in OUT[k]:
            if (q + 1) * j["L"] - freed[r, i] > max(rows, j["L"]): return "OUT " + r
    def go(k):
        if k in run: return
        w = why(k)
        if w is None:
            if k in since: wait[k][since[k][1]] += t - since[k][0]; del since[k]
            run.add(k); heapq.heappush(H, (t + J[k]["d"], k))
        elif k in since and since[k][1] != w: wait[k][since[k][1]] += t - since[k][0]; since[k] = (t, w)
        elif k not in since: since[k] = (t, w)
    for k in J: go(k)
    last = [k for k in J if not OUT[k]] or list(J)[-1:]
    while H:
        t, k = heapq.heappop(H); run.discard(k); j = J[k]; f, y = divmod(done[k], j["n"]); done[k] += 1; busy[k] += j["d"]
        for i, (w, need, free) in enumerate(IN[k]): freed[k, i] = f * j["x"].h + free[y]
        if k == last[-1] and done[k] % j["n"] == 0: fin.append(t)
        for z in {k, *(w for w, *_ in IN[k]), *(r for r, *_ in OUT[k])}: go(z)
    if len(fin) < NF: return None, {k: (why(k), done[k], J[k]["n"]) for k in J}, J, busy, wait, t
    q = NF // 2; return (fin[-1] - fin[q - 1]) / (NF - q), None, J, busy, wait, t
def tune(s, mode, var, most=6):
    """s.blk = {writer: blocks more} for the rings in which a layer waits, one after the other, as long as the simulated time falls; a copy for every reader stays within the reach of the output unit (22 blocks)"""
    s.blk = {}; E = [a for a, x in s.L.items() if x.op not in ("output_layer",) and s.cons.get(a) and a not in s.comp]; T = s.bottleneck[1]
    f = lambda: sim(s, mode, var, 5)[0] or 1e18
    try: p = f()
    except (KeyError, ZeroDivisionError, ValueError): return
    while p > T * 1.004 and len(s.blk) < most:
        best = None; _, _, J, busy, wait, t = sim(s, mode, var, 5); W = {w.split()[1] for c in wait.values() for w in c if " " in w} | {k for k, c in wait.items() if any(w.startswith("OUT") for w in c)}
        for a in [a for a in E if a in W or len(s.cons[a]) > 1 or any((k, j) in s.extra for k, j in s.cons[a])]:
            old = dict(s.blk); R0 = s.ring(a, mode, var); seen = [z["n"] for z in R0]
            for more in range(1, 23):   # whole blocks until the ring holds a row more, then two, four, eight rows: one block can be less than a row
                s.blk = dict(old); s.blk[a] = old.get(a, 0) + more; R = s.ring(a, mode, var)
                if sum(z["b"] for z in R) > 22: break
                g = max(z["n"] - y["n"] for z, y in zip(R, R0))
                if g < 1 or [z["n"] for z in R] == seen or g not in (1, 2, 4, 8) and more > 1 and g < 8: continue
                seen = [z["n"] for z in R]; q = f()
                if best is None or q < best[0] * .998: best = q, a, more
                if g >= 8: break
            s.blk = old
        if best is None or best[0] > p * .998: break
        p = best[0]; s.blk[best[1]] = s.blk.get(best[1], 0) + best[2]
    if s.blk: s.log("  deeper rings", s.blk, "simulated", round(p), "slowest layer", round(T))
