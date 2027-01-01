"""mcut.py: automatic cut into contexts.   python mcut.py IN.har OUT.hef [batch]
Every context is a contiguous piece of the layer order. plan(): from the first layer on the longest piece that really compiles (units, clusters, placement), then the cuts are balanced for speed.
time per frame = sum over contexts of (steps of its slowest layer / 400 MHz + switch / batch)."""
import sys, os, json, time, collections; ARGV = list(sys.argv)
import owncc, front, legal, part, mc, asm, mm; from front import Unsupported, L_
BUD = (400, 340, 280, 230, 190, 150, 120, 90, 60, 30); SWITCH = 1.1e-3; FILL = 2.15; WBYTE = 0.; LIST = 1 << 25; WISH = 32; LINK = 1.6e9   # per batch: seconds per context (settings + weights) and frames a pipeline needs to fill and drain, in steps of its slowest layer. Measured with whole nets, batch 1 / 8 / 32 (29 December: 2, 3, 4 contexts, all within 8 %); before 0.18 ms and 1.4 ns per byte of weights, which made many contexts look free
class Plan:
    def __init__(s, net, want={}, log=print, seconds=20):
        f = legal.FAN; legal.FAN = 10**6   # copies for many readers are made inside each context
        try: s.net = legal.run(L_(**net.__dict__), dict(want))
        finally: legal.FAN = f
        s.K = [k for k, x in s.net.L.items() if x.op not in ("input_layer", "output_layer")]; s.memo = {}; s.want = want; s.log = log; s.seconds = seconds
    def sub(s, i, j): return mc.cut(s.net, {k: 0 if a < i else 1 if a < j else 2 for a, k in enumerate(s.K)})[1 if i else 0] if i else mc.cut(s.net, {k: 0 if a < j else 1 for a, k in enumerate(s.K)})[0]
    def look(s, i, j):
        """units of the piece [i, j) with every budget -> (steps of the slowest layer, budget, C object, modes) or a text"""
        if (i, j) in s.memo: return s.memo[i, j]
        try:
            n = s.sub(i, j); (I, O), = mc.streams([n]); n.mc = dict(ins=I, outs=O); c = owncc.C(n, want=dict(s.want)); c.net.mc = n.mc; m = c.modes(); r = "does not fit into 8 clusters"; last = None
            for b in BUD:
                v = c.alloc(m, b)
                if v == last: continue
                last = v; bott = c.bottleneck
                if c.clusters(v, m, dict(part.CAP, SC=52, M=104)): r = (bott[1], b, bott[0]); break
        except (Unsupported, KeyError, ValueError) as e: r = str(e)[:160]
        s.memo[i, j] = r; s.log("look", i, j, r); return r
    def ends(s):
        """places where a context may end: every tensor that crosses has a frame a stream takes (rows x pieces in 16 bits)"""
        if not hasattr(s, "ends_"):
            at = {k: p for p, k in enumerate(s.K)}; last = {}; [last.__setitem__(a, max(last.get(a, -1), at[k])) for k in s.K for a in s.net.L[k].inp if a in at]; bad = set()
            for a, r in last.items():
                x = s.net.L[a]; w = 4 if x.bits.endswith("a16") else 8
                if mc.pieces(-(-x.wo // w) * 8 * mc.group(x)) * x.ho > 0xffff: bad.update(range(at[a] + 1, r + 1))
            for k in s.K:   # the second operand of a matrix product (keys: extra correction channel, own row layout) never travels over a border: wrong data in silence (attention of yolo26n, 29 December)
                x = s.net.L[k]
                if x.op in mm.OPS and len(x.inp) > 1 and x.inp[1] in at: bad.update(range(at[x.inp[1]] + 1, last[x.inp[1]] + 1))
            s.ends_ = [j for j in range(1, len(s.K)) if j not in bad] + [len(s.K)]
            # a tensor that waits in the PC between two contexts: HailoRT's list holds 65,536 pieces of 512 bytes, so largest tensor x batch <= 32 MiB, else the rate drops by a third (measured: 278 -> 193 FPS from batch 20 to 21 with 1,638,400 bytes; stock from 40 to 41 with 819,200)
            must = set(getattr(s, 'must', ())); big_ = [j for j in s.ends_ if j in must or s.traffic(j)[1] <= LIST // WISH]; g = lambda E: max(b - a for a, b in zip([0] + E, E))
            if big_ and big_[-1] == len(s.K) and g(big_) <= max(g(s.ends_), len(s.K) // 5): s.ends_ = big_
        return s.ends_
    def traffic(s, j):
        """(bytes per frame over the border in front of layer j, largest single tensor); j = 0: input of the net, j = end: its outputs"""
        if not hasattr(s, "tr_"):
            at = {k: p for p, k in enumerate(s.K)}; n = len(s.K); s.tr_ = [[0, 0] for _ in range(n + 1)]
            for a, x in s.net.L.items():
                R = [k for k, y in s.net.L.items() if a in y.inp]; r = [at[k] for k in R if k in at]
                if x.op == "output_layer" or not R: continue
                two = 2 if x.bits.endswith("a16") else 1; w = 4 if two == 2 else 8; b = x.ho * -(-x.wo // w) * w * -(-x.o // 8) * 8 * two; h = x.ho * x.wo * x.o * two   # to and from the host only the real channels travel
                J = [0] if a not in at else list(range(at[a] + 1, max(r, default=-1) + 1)) + ([n] if any(k not in at for k in R) else [])
                for i in J: z = h if i in (0, n) else b; s.tr_[i][0] += z; s.tr_[i][1] = max(s.tr_[i][1], z)
        return s.tr_[j]
    def far(s, i):
        """largest allowed end j such that [i, j) fits (steps grow, then bisection); i = nothing fits"""
        J = [j for j in s.ends() if j > i]; n = len(s.K); lo = -1; hi = None; ok = lambda q: not isinstance(s.look(i, J[q]), str)
        q = next((q for q, j in enumerate(J) if j - i >= max(4, n // 6)), len(J) - 1)
        while hi is None or hi - lo > max(1, (J[lo] - i if lo >= 0 else 0) // 12):
            if ok(q): lo = q
            else: hi = q
            if lo == len(J) - 1 or hi == 0: break
            q = next((z for z, j in enumerate(J) if z > lo and j - i >= 2 * (J[lo] - i)), len(J) - 1) if hi is None else (lo + hi) // 2
            if q == lo: break
        if lo < 0:   # not monotone at the start (a buffer or an unwritable first layer): try short pieces
            for z in range(min(len(J), 12)):
                if ok(z): lo = z
        return J[lo] if lo >= 0 else i
    def greedy(s):
        cut = [0]
        while cut[-1] < len(s.K):
            j = s.far(cut[-1])
            if j == cut[-1]: e = next(z for z in s.ends() if z > j); raise Unsupported(f"no context can hold layer {s.K[j]}: up to {s.K[e - 1]}, the first allowed end: {s.look(j, e)}")
            cut.append(j)
        return cut
    def cost(s, cut, batch):
        r = [s.look(a, b) for a, b in zip(cut, cut[1:])]
        if any(isinstance(z, str) for z in r): return 1e18
        if len(r) == 1: return r[0][0] / 400e6
        t = [max(z[0] / 400e6, s.traffic(a)[0] / LINK, s.traffic(b)[0] / LINK) for z, a, b in zip(r, cut, cut[1:])]   # layers and both directions of the link work at the same time
        return sum(t) * (1 + FILL / batch) + SWITCH * len(r) / batch
def compile(har, out, batch=8, want={}, log=lambda *a: None, tries=12):
    net = front.load(har); t = time.time()
    if net.why: raise Unsupported("; ".join(net.why))
    P = Plan(net, want, log); cut = P.greedy(); single = asm.SINGLE; asm.SINGLE = 0; err = None
    try:
        for _ in range(tries):
            part_ = {k: next(i for i, b in enumerate(cut[1:]) if a < b) for a, k in enumerate(P.K)}; log("cut", cut, round(P.cost(cut, batch) * 1e6), "us")
            try: info = mc.build(P.net, mc.cut(P.net, part_), out, P.want); return dict(contexts=len(cut) - 1, cut=[P.K[a] for a in cut[1:-1]], est_fps=round(1 / P.cost(cut, batch), 1), t_all=round(time.time() - t, 1), parts=info)
            except Unsupported as e:   # placement failed: this context gets shorter, the rest is cut again
                i = getattr(e, "ctx", None); err = e; log("build", str(e)[:150])
                if i is None: raise
                a, b = cut[i], cut[i + 1]; n = a + max(1, (b - a) * 5 // 6)
                if n == b: raise
                P.memo[a, b] = str(e); cut = cut[:i + 1] + [n]
                while cut[-1] < len(P.K):
                    j = P.far(cut[-1])
                    if j == cut[-1]: raise
                    cut.append(j)
        raise err
    finally: asm.SINGLE = single
if __name__ == "__main__":
    try: print(json.dumps(compile(ARGV[1], ARGV[2], int(ARGV[3]) if len(ARGV) > 3 else 8, log=lambda *a: print(*a, file=sys.stderr, flush=True))))
    except Exception as e: print(json.dumps(dict(error=repr(e)[:300])))
