"""cover.py [NET regex]: for the 8 bit bench nets: which layers have no known writer in any buffer mode, and which nets are complete (without splitting, layers whose weights do not fit are counted apart)"""
import sys, re, glob, os, collections; A = sys.argv[1:]; import owncc, front, layers as LY
B = os.path.join(owncc.HERE, "../bench/har/"); miss = collections.Counter(); ex = {}; tot = collections.Counter(); memo = {}
for f in sorted(glob.glob(B + "*_8.har")):
    nm = os.path.basename(f)[:-4]
    if A and not re.search(A[0], nm): continue
    n = front.load(f); c = owncc.C(n); bad = collections.Counter()
    for k, x in c.L.items():
        if x.op == "input_layer": continue
        kk = (x.op, x.k, x.s, len(x.inp), x.w, x.c, x.o, x.h, tuple(c.net.L[a].op == "input_layer" for a in x.inp), len(c.cons[k]))
        if kk not in memo:
            r = []
            for mi in owncc.MODES[:2]:
                for mo in owncc.MODES[:2]:
                    c.memo = {}; mode = {q: mi for q in c.L}; mode[k] = mo
                    try: o, w = c.options(k, mode, {})
                    except Exception as e: o, w = [], "ERR " + repr(e)[:80]
                    r.append((bool(o), str(w)))
            memo[kk] = "".join("FP"[i // 2] + "FP"[i % 2] + " " for i in range(4) if r[i][0]) or r[0][1]
        m = memo[kk]; tot[bool(re.match("[FP][FP] ", m))] += 1
        if not re.match("[FP][FP] ", m): bad[f"{x.op}{x.k}s{x.s}{'F' if len(x.inp) > 1 and x.op == 'conv' else ''} {m[:44]}"] += 1; miss[f"{x.op}{x.k}s{x.s} w{x.w} c{x.c} o{x.o}: {m[:40]}"] += 1
    print(nm, "layers", len(c.L) - 1, "outs", len(n.outputs), "missing", sum(bad.values()), dict(bad.most_common(3)), "; ".join(sorted({w.split("): ")[-1] for w in n.why}))[:120])
print(dict(tot)); print(miss.most_common(40) if len(A) > 1 else "")
