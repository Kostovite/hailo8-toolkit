"""l3reach.py: can a layer with n subclusters, m weight blocks (32 KB) behind each, an input ring of bi and an output ring of bo blocks stand in ONE cluster at all?
The units reach only a window of the 128 L3 blocks (wiring tables of RULES 60 / 62): the layer unit 64, a subcluster 16, an activation unit 22-23, and the blocks of one ring or chain stand side by side. This, not a number of bytes, limits
the weights of a layer piece: 26 of 26 stock compiles of the 1 MiB question (RULES 54), 960 KiB .. 1.33 MiB pieces exact on the chip.
data/l3reach.json = {"n,m": [longest output ring for an input ring of 1, 2, 3 .. blocks]}, for the layer ALONE in the cluster: "no" here is final, "yes" is not a promise.
 python l3reach.py n,m .. (OR-tools env) : prints lines of the table"""
import os, json, functools
HERE = os.path.dirname(os.path.abspath(__file__))
@functools.lru_cache(None)
def table(): f = HERE + "/data/l3reach.json"; return json.load(open(f)) if os.path.exists(f) else {}
def why(n, m, bi, bo):
    """None or the reason"""
    t = table().get(f"{n},{m}")
    if t is None or bo <= (t[bi - 1] if bi <= len(t) else 0): return None
    return f"{n * m} weight blocks ({n} subclusters x {m}) with an input ring of {bi} and an output ring of {bo} blocks: out of reach of the units of one cluster"
def ask(n, m, bi, bo):
    import placer; N = []; E = []
    def nd(t): N.append(t); return len(N) - 1
    L, I, A = nd("LAYER"), nd("IALIGNER"), nd("APU"); S = [nd("SUBCLUSTER") for _ in range(n)]; E += [(L, a) for a in [I, A] + S] + [(I, s) for s in S] + [(s, A) for s in S]
    for s in S: w = [nd("MEMORY") for _ in range(m)]; E += [(s, x) for x in w] + [(L, x) for x in w] + list(zip(w, w[1:]))
    for k, u, f in ((bi, I, 0), (bo, A, 1)): b = [nd("MEMORY") for _ in range(k)]; E += list(zip(b, b[1:])) + [(u, x) if f else (x, u) for x in b]
    v, w = placer.solve_(dict(nodes=N, edges=E, order=[S]), 10, 2, 1); return bool(v) or w != "no legal placement"   # not decided in time = not refused
def line(n, m, top=24):
    r = []; hi = top
    for bi in range(1, top + 1):
        lo = 0
        while lo < hi:   # the output ring can only get shorter when the input ring grows
            z = (lo + hi + 1) // 2
            if ask(n, m, bi, z): lo = z
            else: hi = z - 1
        if not hi: break
        r.append(hi)
    return r
if __name__ == "__main__":
    import sys
    for a in sys.argv[1:]: print(json.dumps({a: line(*map(int, a.split(",")))}), flush=True)
