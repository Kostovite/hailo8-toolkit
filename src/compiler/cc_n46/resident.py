"""resident.py: weights that stay on the chip while the contexts change.  L3 keeps its content over a context switch (RULES 103.203), so a block that belongs to ONE context is written once, in the preliminary part.
note(): what is needed to write a finished context again; run(X): places the memory of all contexts of a net together, cluster by cluster:
  own weights of a context may not stand on any block another context uses, its rings and other blocks not on weights of another context.  Ports keep their places (the wires between clusters stay).
  No such placement: the old one stays, and blocks used twice are loaded in every round as before.  Loading images go to blocks nobody needs (they stay too) or to blocks without anything that stays."""
import os, sys, json, pickle, itertools, subprocess, collections, time, concurrent.futures as cf
import asm, legal
def note(s, K, N, E, PL, mode, var, cl0):
    keep = s.log, s.cl; s.log = None; s.cl = cl0
    try:
        wt = {c: sorted({u["WB"] for k, u in s.unit.items() if cl0[k] == c and "WB" in u} | {m for k, u in s.unit.items() if cl0[k] == c for m in u.get("W3", ())}) for c in N}
        g = {c: next(b for b, k in K.items() if k["used"] == sorted(p for p, (t, _) in zip(PL[c], N[c]) if t == "MEMORY") and set(k["extra"]) == {PL[c][m] for m in wt[c]} and s.cl == cl0 and all(l in k["lcu"] for l in [PL[c][u["L"]] for q, u in s.unit.items() if cl0[q] == c]) and b == MAP(keep[1], cl0, c)) for c in N}
        K[min(K)]["re"] = pickle.dumps((s, N, E, PL, mode, var, g, wt, asm.SINGLE, legal.GLUE), 4)
    except Exception as e: print("resident.note:", repr(e)[:200], file=sys.stderr, flush=True)
    finally: s.log, s.cl = keep
TRIES = int(os.environ.get("STAY_TRIES", 2))   # placement questions per context and cluster
def MAP(new, old, c): return next(new[k] for k in old if old[k] == c)
def ask(q, sec=int(os.environ.get("STAY_SEC", 5))):
    import owncc
    p = subprocess.run(["nice", owncc.OR, owncc.HERE + "/placer.py"], input=json.dumps(dict(clusters={0: q}, seconds=sec, workers=4, seed=1)), capture_output=True, text=True)
    return json.loads(p.stdout)["0"] if not p.returncode else (None, "crash " + p.stderr[-200:])
def run(X, log=lambda *a: print(*a, file=sys.stderr, flush=True)):
    import owncc
    t0 = time.time(); R = []
    if len(X) < 2: return
    if os.environ.get("STAY_DUMP"): pickle.dump(X, open(os.environ["STAY_DUMP"], "wb"), 4)
    for x in X:
        z = next((k.pop("re") for k in x["clusters"].values() if "re" in k), None)
        if z is None: log("weights that stay: a context has no notes, left out"); return
        R.append(pickle.loads(z))
    inv = [{b: a for a, b in r[6].items()} for r in R]; cls = sorted({c for g in inv for c in g})
    def cluster(c):
        J = {}
        for i, (r, g) in enumerate(zip(R, inv)):
            if c not in g: continue
            s, N, E, PL, mode, var, _, wt, *_ = r; o = g[c]; T = [t for t, _ in N[o]]; W = set(wt[o])
            J[i] = dict(q=dict(nodes=T, edges=sorted({(a, b) for a, b, _ in E[o]}), order=[[z for z in s.unit[k]["SC"]] for k in s.unit if s.cl[k] == o], fix={n: PL[o][n] for n, t in enumerate(T) if t in ("INPUT", "OUTPUT")}, wt=sorted(W)), v=PL[o], T=T, W=W, o=o)
        w = lambda i: {J[i]["v"][n] for n in J[i]["W"]}; u = lambda i: {p for p, t in zip(J[i]["v"], J[i]["T"]) if t == "MEMORY"}; old = {i: J[i]["v"] for i in J}
        def stays(): return sum(len({b for b in w(i) if not any(b in u(j) for j in J if j != i)}) for i in J)
        nw = {i: len(J[i]["W"]) for i in J}; before = stays(); best = before, dict(old); note_ = []
        for order in (sorted(J, key=lambda i: (-nw[i], -len(u(i)))), sorted(J, key=lambda i: (-len(u(i)), -nw[i]))):
            for i in J: J[i]["v"] = old[i]
            done = []; note_ = []
            for i in order:
                bw = set().union(*[u(j) for j in done]) if done else set(); br = set().union(*[w(j) for j in done]) if done else set()
                if not (w(i) & bw or (u(i) - w(i)) & br): done.append(i); continue
                a = None; tr = 0; sub = [z for k in range(len(done), -1, -1) for z in itertools.combinations(done, k)][:64]   # contexts whose weights are spared: all of them, else the subset with the most weights
                for z in sorted(sub, key=lambda z: -sum(len(w(j)) for j in z)):
                    br = set().union(*[w(j) for j in z]) if z else set()
                    for x in ((bw, br), (br, br)):   # own weights off all blocks of the others (they stay), else only off the spared ones (loaded every round)
                        if len(J[i]["W"]) > 128 - len(x[0]) or len(u(i)) > 128 - len(x[1] & x[0]) or tr >= TRIES: continue
                        tr += 1; a, why = ask(dict(J[i]["q"], banw=sorted(x[0]), banr=sorted(x[1])))
                        if a: break
                    if a: break
                if a: J[i]["v"] = a
                else: note_.append(i)
                done.append(i)
            n = stays()
            if n > best[0]: best = n, {i: J[i]["v"] for i in J}
            if best[0] == sum(nw.values()): break
        for i in J: J[i]["v"] = best[1][i]
        for turn in range(2):   # not everything fits: one context after the other to the place where the most blocks stay, the others stand still
            if best[0] == sum(nw.values()): break
            b0 = best[0]
            for i in sorted(J, key=lambda i: -len(u(i))):
                oth = set().union(*[u(j) for j in J if j != i]); live = {b for j in J if j != i for b in w(j) if not any(b in u(k) for k in J if k not in (i, j))}
                cost = len(w(i) & oth) + len((u(i) - w(i)) & live) + 0
                if not cost: continue
                a, why = ask(dict(J[i]["q"], costw=sorted(oth), costr=sorted(live), most=cost - 1, now=J[i]["v"]))
                if not a: continue
                v0 = J[i]["v"]; J[i]["v"] = a; n = stays()
                if n > best[0]: best = n, {k: J[k]["v"] for k in J}
                else: J[i]["v"] = v0
            if best[0] == b0: break
        for i in J: R[i][3][J[i]["o"]] = best[1][i]
        return f"cluster {c}: {sum(nw.values())} weight blocks, stay {before} -> {best[0]}"
    with cf.ThreadPoolExecutor(int(os.environ.get("STAY_JOBS", 8))) as p: L = list(p.map(cluster, cls))
    keep = owncc.KEEPIMG, asm.SINGLE, legal.GLUE; owncc.KEEPIMG = True
    try:
        for x, (s, N, E, PL, mode, var, g, wt, single, glue) in zip(X, R):
            s.log = lambda *a: None; asm.SINGLE, legal.GLUE = single, glue; K, nets = s.emit(N, E, PL, mode, var, None); x["clusters"] = {g[c]: k for c, k in K.items()}
        tot = all_ = img = 0
        for c in cls:
            I = [i for i, x in enumerate(X) if c in x["clusters"]]; k = {i: X[i]["clusters"][c] for i in I}; use = {i: set(k[i]["used"]) for i in I}; st = {i: {b for b in k[i]["extra"] if not any(b in use[j] for j in I if j != i)} for i in I}
            allst = set().union(*st.values()); anyw = set().union(*[set(k[i]["extra"]) for i in I]); never = [b for b in range(128) if not any(b in use[i] for i in I)]
            s0 = {}; pool = list(never)
            for i in I:   # start pointer: any block without something that stays; one block of the pool for all contexts when there is one
                s0[i] = None
            if pool: z = pool.pop(); s0 = {i: z for i in I}
            own = {}
            for i in sorted(I, key=lambda i: -len(k[i]["chunks"])): n = len(k[i]["chunks"]); own[i], pool = pool[:n], pool[n:]
            fixed = allst | set().union(*[set(v) for v in own.values()]) | ({s0[I[0]]} if s0[I[0]] is not None else set())
            for i in I:
                rest = [b for b in range(128) if b not in fixed and b not in k[i]["extra"]]
                if s0[i] is None:
                    if not rest: raise RuntimeError("no block for the start pointer")
                    s0[i] = rest.pop(0)
                n = len(k[i]["chunks"]); sl = own[i] + rest
                if len(sl) < n: raise RuntimeError("no blocks for a loading image")
                U, ED, Y = k[i].pop("img"); ch, sq = asm.image(U, ED, Y, sorted(U["L"]), sl + [0] * 2); assert len(ch) <= len(sl), "image got longer"
                k[i].update(chunks=ch, slots=sl, start=s0[i], sq=sq, stay=st[i] | set(own[i][:len(ch)])); tot += len(st[i]); all_ += len(k[i]["extra"]); img += len(own[i][:len(ch)])
        log(f"weights that stay: {tot} of {all_} blocks, loading images {img}, {time.time() - t0:.0f} s; " + "; ".join(L))
    finally: owncc.KEEPIMG, asm.SINGLE, legal.GLUE = keep
