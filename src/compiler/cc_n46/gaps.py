"""gaps.py NET ...: every layer of a net and of its channel pieces: number of forms (full rows -> full rows) the library can write, and why not. Shows all missing classes of a net at once (owncc.py stops at the first)"""
import sys, collections; A = sys.argv[1:]; import owncc, front, legal, layers as LY
FF = [m for m in owncc.MODES if not m[0]]
def forms(c, k):
    x = c.L[k]; c.memo = {}; o = []; why = collections.Counter()
    for mi in FF:
        for mo in FF:
            I, O = c.bufs(k, {**{a: mi for a in x.inp}, k: mo}, {k: (1, ("r1", 1, 0))})
            r, w = c.options(k, {**{a: mi for a in x.inp}, k: mo}, {}); o += r
            if w: why[w] += 1
    return min(o)[0] if o else 0, len(o), why.most_common(1)[0][0] if why else ""
def net(n):
    N = front.load(n if "/" in n else f"../bench/har/{n}.har"); out = {}; base = None
    for p in (1, 2, 3, 4, 6, 8, 12, 16):
        want = {} if p == 1 else {k: p for k, x in N.L.items() if x.op == "conv" and len(x.inp) == 1 and p <= -(-x.o // 8)}
        try: c = owncc.C(N, want=want); 
        except Exception as e: print(n, p, "ERR", repr(e)[:200]); continue
        for k, x in c.L.items():
            if x.op == "input_layer" or p > 1 and "__s" not in k: continue
            q = (x.op, x.k, x.s, x.bits, len(x.inp), x.h, x.w, x.c, x.o)
            if q in out: out[q][3].append((p, k)); continue
            try: out[q] = [*forms(c, k), [(p, k)]]
            except Exception as e: out[q] = [0, 0, repr(e)[:100], [(p, k)]]
    return out
if __name__ == "__main__":
    for n in A:
        o = net(n); by = collections.defaultdict(list)
        for q, v in o.items():
            for p, k in v[3]: by[k.split("__s")[0]].append((p, k, q, v[:3]))
        print("==", n)
        for k, l in by.items():
            P = collections.defaultdict(list); [P[p].append((q, v)) for p, _, q, v in l]; ok = [p for p, z in P.items() if all(v[1] for _, v in z)]
            if not ok: print("  NONE", k); [print("      ", p, q, v[2][:150]) for p, z in P.items() for q, v in dict(z).items()]
