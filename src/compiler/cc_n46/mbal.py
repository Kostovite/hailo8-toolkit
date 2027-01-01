"""mbal.py: balanced cut into contexts.   python mbal.py IN.har OUT.hef|- [batch]
For a target T (steps of the slowest layer of a context): convolutions slower than T become parallel pieces, then the longest contexts whose layers all stay under T.
Small T = more pieces and more contexts, large T = slow layers; the cheapest plan of a list of targets is built (next best when a placement fails)."""
import sys, os, json, time, math; ARGV = list(sys.argv)
import front, mcut, mc, asm, layers as LY; from front import Unsupported
FIX = float(os.environ.get("OWN_T", 0)); CTL = os.environ.get("OWN_CTL", "")   # one given target instead of the search; control: one bias of this layer changed (the output must differ)
def load(har):
    net = front.load(har)
    if CTL:
        import numpy as np; x = net.L[CTL]; b = np.array(x.P["bias"]); b.reshape(-1)[0] += 4000; x.P = dict(x.P, bias=b)
    return net
class Plan(mcut.Plan):
    T = 9e18
    def look(s, i, j):
        r = super().look(i, j)
        if isinstance(r, str) or r[0] <= s.T: return r
        if j == i + 1: s.slow = r[2], r[0]   # one layer alone is over the target
        return f"{r[2]} needs {r[0]} steps"
def least(x):
    try: return min((v[0] for v in LY.variants(x)), default=0)
    except (Unsupported, KeyError, ValueError): return 0
def loads(P): return sum(getattr(x.P.get("kernel"), "size", 0) for x in P.net.L.values() if x.op in ("conv", "dw") and getattr(x, "P", None))
def plans(har, batch, log):
    base = mcut.Plan(load(har), log=lambda *a: None); lo = {k: least(x) for k, x in base.net.L.items() if x.op == "conv" and len(x.inp) == 1 and x.groups == 1 and x.o > 8 and "__" not in k}; top = max([*lo.values(), *(least(x) for x in base.net.L.values() if x.op not in ("input_layer", "output_layer")), 1e6]) * 1.5; out = []; T = FIX or top * 1.3; bad = 0
    while T > 2e5 and bad < 2 and not (FIX and T < FIX):
        want = {k: min(16, -(-x.o // 8), math.ceil(1.3 * v / T)) for k, v in lo.items() for x in [base.net.L[k]] if 1.3 * v > T}; t = time.time()
        try:
            floor = 0
            for _ in range(40):   # a layer still too slow gets more pieces; one that cannot be split sets the pace
                P = Plan(load(har), dict(want), lambda *a: None); P.T = max(T, floor); P.slow = None
                try: cut = P.greedy(); break
                except Unsupported:
                    if not P.slow: raise
                    k = P.slow[0].split("__")[0]; p = want.get(k, 1); q = min(16, -(-base.net.L[k].o // 8), max(p + 1, math.ceil(p * P.slow[1] / P.T))) if k in lo else p
                    if q > p: want[k] = q
                    else: floor = P.slow[1]
            else: raise Unsupported("splits do not settle")
            c = P.cost(cut, batch) + (loads(P) * mcut.WBYTE / batch if len(cut) > 2 else 0); out.append((c, T, P, cut)); bad = bad + 1 if c > min(z[0] for z in out) * 1.02 else 0; log(f"T {T:.0f} split {sum(want.values())}/{len(want)} contexts {len(cut) - 1} {c * 1e6:.0f} us, {time.time() - t:.0f} s")
        except Unsupported as e: log(f"T {T:.0f} refused {str(e)[:170]}"); bad += bool(out)
        T /= 1.6
    return sorted(out, key=lambda z: z[0])
def compile(har, out, batch=8, log=lambda *a: None):
    t = time.time(); net = front.load(har); err = None
    if net.why: raise Unsupported("; ".join(net.why))
    L = plans(har, batch, log)
    if not L: raise Unsupported("no cut into contexts found")
    single = asm.SINGLE; asm.SINGLE = 0
    try:
        for c, T, P, cut in L[:3]:
            for _ in range(8):
                r = dict(contexts=len(cut) - 1, T=round(T), cut=[P.K[a] for a in cut[1:-1]], est_fps=round(1 / P.cost(cut, batch), 1), t_plan=round(time.time() - t, 1)); log("cut", json.dumps(r))
                if out == "-": return r
                try: mc.build(P.net, mc.cut(P.net, {k: next(i for i, b in enumerate(cut[1:]) if a < b) for a, k in enumerate(P.K)}), out, P.want); r["t_all"] = round(time.time() - t, 1); return r
                except Unsupported as e:
                    i = getattr(e, "ctx", None); err = e; log("build", i, str(e)[:170])
                    if i is None: break
                    a, b = cut[i], cut[i + 1]; n = a + max(1, (b - a) * 5 // 6)
                    if n == b: break
                    P.memo[a, b] = str(e); cut = cut[:i + 1] + [n]
                    while cut[-1] < len(P.K):
                        j = P.far(cut[-1])
                        if j == cut[-1]: break
                        cut.append(j)
                    if cut[-1] < len(P.K): break
        raise err
    finally: asm.SINGLE = single
if __name__ == "__main__":
    try: print(json.dumps(compile(ARGV[1], ARGV[2], int(ARGV[3]) if len(ARGV) > 3 else 8, log=lambda *a: print(*a, file=sys.stderr, flush=True))))
    except Exception as e: print(json.dumps(dict(error=repr(e)[:300])))
