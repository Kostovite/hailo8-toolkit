"""rowsim.py: the net as a chain of workers, one job = one output row (from turbo/lab/map/pipesim.py). sim(..) -> (steps between two pictures, ...).  tune(s, mode, var): blocks to add to rings so that nobody waits (RULES 103.247)"""
import heapq, collections, math, os, ctypes, numpy as np
import wcol, layers as LY
adds = lambda x: x.op in ("gap", "rmax", "rsum") and x.ho == 1 < x.h   # pools and sums over the whole image: add row after row and give each row back at once; they never store the image (RULES 329)
_L = None
def lib():
    """C++ event loop (cpp/rowsim.cpp), None without it (OWN_ROWSIM=py or not built)"""
    global _L
    if _L is None:
        f = os.path.join(os.environ.get("OWN_BUILD") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../build"), "librowsim.so")
        _L = ctypes.CDLL(f) if os.path.exists(f) and os.environ.get("OWN_ROWSIM") != "py" else False
    return _L or None
def fast(J, IN, OUT, NF, last):
    K = sorted(J); N = {k: i for i, k in enumerate(K)}; E = [(w, k, i) for k in J for i, (w, *_) in enumerate(IN[k])]; at = {(k, i): j for j, (_, k, i) in enumerate(E)}; ring = {(r, i): (rows, h) for w in J for r, i, rows, h in OUT[w]}
    f = lambda v: np.array(v, np.float64); g = lambda v: np.array(v, np.int32); p = lambda a: a.ctypes.data_as(ctypes.c_void_p); nj, ne = len(K), len(E); off, need, free = [], [], []
    for w, k, i in E: off.append(len(need)); need += IN[k][i][1]; free += IN[k][i][2]
    fin, busy, wait, done, why, end = np.zeros(NF + 1), np.zeros(nj), np.zeros(2 * ne + 1), g([0] * nj), g([0] * nj), np.zeros(1)
    A = [f([J[k]["d"] for k in K]), f([J[k]["d0"] for k in K]), g([J[k]["n"] for k in K]), g([J[k]["L"] for k in K]), g([J[k]["x"].ho for k in K]), np.array([adds(J[k]["x"]) for k in K], np.uint8), g([N[w] for w, _, _ in E]), g([N[k] for _, k, _ in E]), g([ring[k, i][0] for _, k, i in E]), g([ring[k, i][1] for _, k, i in E]), g(off), g(need), g(free), fin, busy, wait, done, why, end]
    n = lib().rowsim(nj, ne, NF, N[last], *map(p, A)); W = {k: collections.Counter() for k in J}
    name = lambda a: "END" if a == -2 else None if a == -1 else ("IN " + E[a // 2][0] if a % 2 == 0 else "OUT " + E[a // 2][1])
    for j, (w, k, i) in enumerate(E):
        if wait[2 * j]: W[k]["IN " + w] += float(wait[2 * j])
        if wait[2 * j + 1]: W[w]["OUT " + k] += float(wait[2 * j + 1])
    return fin[:n].tolist(), {k: int(done[N[k]]) for k in J}, {k: float(busy[N[k]]) for k in J}, W, float(end[0]), lambda k: name(int(why[N[k]]))
def sim(s, mode, var, NF=6, room={}):
    J = {}; IN = collections.defaultdict(list); OUT = collections.defaultdict(list); G = s.glue; W = {}
    for k, x in s.L.items():
        if x.op == "output_layer": continue
        host = x.op == "input_layer"; L = 1 if host else wcol.lanes(x) or 1; n = x.h if adds(x) else max(1, x.ho // L)   # adds: one job per row it READS, its result comes with the last one
        c = 2 * x.ho * -(-x.wo * x.o // 8) if host else LY.cost(x, *s.bufs(k, mode, var), *var[k])[0]
        J[k] = dict(n=n, L=L, d=c / n, d0=c / n, x=x, host=host)
        if x.op == "bcast" and x.bits[:2] == "a8" and n > 1:   # unpacks all channels before the first row of every picture, then writes row after row: the ring behind it must last through that time (RULES 330)
            e = 12 + x.c * (1 + -(-x.wo // 8))
            if e * n < c: J[k].update(d=e, d0=c - e * (n - 1))
    for k, j in J.items():
        if j["host"]: continue
        x = j["x"]; B = s.bufs(k, mode, var)[0]
        for i, a in enumerate(x.inp):
            src = list(G[a].inp) if a in G else [a]
            kh = wcol.reach(x) if wcol.mine(x) else (x.k if x.op in ("conv", "dw", "maxpool", "avgpool", "kpool") else 1); st = x.s if x.op in ("conv", "dw", "maxpool", "avgpool", "kpool") else x.h / x.ho; g = getattr(x, "g", None) or {}
            pt = g["pt"] if isinstance(g, dict) and "pt" in g else max(0, (kh - 1) // 2 if st == 1 else (kh - st) // 2 + (kh - int(st)) % 2 * 0); whole = False
            if adds(x): st = 1; pt = 0; kh = 1
            h = x.h; L = j["L"]; need = [h if whole else min(h, max(1, math.ceil(st * L * y - pt + kh))) for y in range(j["n"])]; free = [h if y == j["n"] - 1 else 0 if whole else max(0, min(h, math.floor(st * L * (y + 1) - pt))) for y in range(j["n"])]
            rows = B[i]["n"] + room.get((a, k), 0) - (x.op == "activation"); 
            for w in src: IN[k].append((w, need, free)); OUT[w].append((k, len(IN[k]) - 1, rows, h))
    last = [k for k in J if not OUT[k]] or list(J)[-1:]
    if lib():
        fin, done, busy, wait, t, why = fast(J, IN, OUT, NF, last[-1])
        if len(fin) < NF: return None, {k: (why(k), done[k], J[k]["n"]) for k in J}, J, busy, wait, t
        q = NF // 2; return (fin[-1] - fin[q - 1]) / (NF - q), None, J, busy, wait, t
    done = {k: 0 for k in J}; busy = {k: 0. for k in J}; freed = collections.defaultdict(int); H = []; run = set(); wait = {k: collections.Counter() for k in J}; since = {}; fin = []; t = 0.
    made = lambda w, q: q // J[w]["n"] * J[w]["x"].ho if adds(J[w]["x"]) else J[w]["L"] * q   # rows written after q jobs
    def why(k):
        j = J[k]; q = done[k]
        if q >= NF * j["n"]: return "END"
        f, y = divmod(q, j["n"])
        for w, need, free in IN[k]:
            if made(w, done[w]) < f * J[w]["x"].ho + need[y]: return "IN " + w
        for r, i, rows, h in OUT[k]:
            if made(k, q + 1) - freed[r, i] > max(rows, j["L"]): return "OUT " + r
    def go(k):
        if k in run: return
        w = why(k)
        if w is None:
            if k in since: wait[k][since[k][1]] += t - since[k][0]; del since[k]
            run.add(k); heapq.heappush(H, (t + J[k]["d" if done[k] % J[k]["n"] else "d0"], k))
        elif k in since and since[k][1] != w: wait[k][since[k][1]] += t - since[k][0]; since[k] = (t, w)
        elif k not in since: since[k] = (t, w)
    for k in J: go(k)
    while H:
        t, k = heapq.heappop(H); run.discard(k); j = J[k]; f, y = divmod(done[k], j["n"]); done[k] += 1; busy[k] += j["d" if y else "d0"]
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
    G = list({s.comp[g][0]: 0 for g in s.glue if g in s.comp} | {k: 0 for k, x in s.L.items() if x.op == "bcast"})   # tensors written in pieces: one layout for all that share pieces, its first name stands for them. All whose writers stand still go deeper together (equal blocks one behind the other hold the net back equally: one alone gains nothing), then those that do not matter go back (RULES 329)
    p0 = p; b0 = dict(s.blk)
    for turn in range(3):
        if p <= T * 1.004 or not G: break
        _, _, J, busy, wait, t = sim(s, mode, var, 5); full = {k for k, c in wait.items() if sum(v for w, v in c.items() if w.startswith("OUT")) > .001 * t}; old = dict(s.blk); up_ = []
        for g in G:
            if g in s.glue and not any(q in full for q in s.glue[g].inp) or g not in s.glue and not any(c["IN " + g] > .001 * t for c in wait.values()): continue
            s.blk[g] = s.blk.get(g, 0) + 1
            try: [s.ring(q, mode, var) for q in (s.glue[g].inp if g in s.glue else [g])]; up_.append(g)
            except Exception: s.blk = {k: v for k, v in s.blk.items() if k != g} | ({g: old[g]} if g in old else {})   # beyond the reach of its writers
        q = f() if up_ else 1e18
        if q > p * .998 and turn < 2: continue   # the next block of the chain may hold the net back now: one more round before the verdict
        if q > p0 * .998: s.blk = b0; break
        p = q
        for g in up_:
            b = dict(s.blk); s.blk = {k: v - (k == g) for k, v in b.items() if v - (k == g)}
            if f() > p * 1.002: s.blk = b
    while p > T * 1.004 and len(s.blk) < most + len(G):
        best = None; _, _, J, busy, wait, t = sim(s, mode, var, 5); W = {w.split()[1] for c in wait.values() for w in c if " " in w} | {k for k, c in wait.items() if any(w.startswith("OUT") for w in c)}
        for a in [a for a in E if a in W or len(s.cons[a]) > 1 or any((k, j) in s.extra for k, j in s.cons[a])]:
            old = dict(s.blk); R0 = s.ring(a, mode, var); seen = [z["n"] for z in R0]
            for more in range(1, 23):   # whole blocks until the ring holds a row more, then two, four, eight rows: one block can be less than a row
                s.blk = dict(old); s.blk[a] = old.get(a, 0) + more; R = s.ring(a, mode, var)
                if (sum if a in s.thru else max)(z["b"] for z in R) > 22: break   # one ring for all readers, or a copy for each (RULES 340)
                g = max(z["n"] - y["n"] for z, y in zip(R, R0))
                if g < 1 or [z["n"] for z in R] == seen or g not in (1, 2, 4, 8) and more > 1 and g < 8: continue
                seen = [z["n"] for z in R]; q = f()
                if best is None or q < best[0] * .998: best = q, a, more
                if g >= 8: break
            s.blk = old
        if best is None or best[0] > p * .998: break
        p = best[0]; s.blk[best[1]] = s.blk.get(best[1], 0) + best[2]
    if s.blk: s.log("  deeper rings", s.blk, "simulated", round(p), "slowest layer", round(T))
