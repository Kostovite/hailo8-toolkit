"""words.py OP [FILTER]: table words, IA / SC words of one layer type over all my probes, one line per word that is not constant, with the shapes on top"""
import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, "lay")
import lds, lfit
R = [r for r in lds.rows() if r["hn"] and r["hn"]["type"] == A[0]]; Z = []
for r in R:
    h, w, c = r["hn"]["input_shapes"][0][1:]; ho, wo, o = r["hn"]["output_shapes"][0][1:]
    try: I, O = lfit.bufs(r)
    except Exception as e: print("buf?", r["probe"], repr(e)[:80]); continue
    d = dict(h=h, w=w, c=c, ho=ho, wo=wo, I=I, O=O, r=r)
    if len(A) < 2 or eval(A[1], {}, d): Z.append(d)
b = lambda B: "+".join(f"{x['n']}{'P' if x['p'] else 'F'}{x['f'][0]}{x['b']}" for x in B)
Z.sort(key=lambda d: (d["c"], d["w"], d["h"])); print(A[0], len(Z)); print("probe", [d["r"]["probe"] for d in Z]); print("shape", [f"{d['h']}x{d['w']}x{d['c']}>{d['ho']}x{d['wo']}" for d in Z]); print("in", [b(d["I"]) for d in Z]); print("out", [b(d["O"]) for d in Z])
for a in sorted({a for d in Z for a in d["r"]["L"]}):
    n = max(len(d["r"]["L"].get(a, [])) for d in Z)
    for j in range(n):
        v = [(d["r"]["L"].get(a, []) + [0] * n)[j] for d in Z]
        if any(v): print(f"{a:5x}[{j}]", "=" + str(v[0]) if len(set(v)) == 1 else v)
for k in ("IA", "SC"):
    for j in range(7):
        v = [[(u or [0] * 7 + [0])[j] if j < len(u or [0] * 7) else 0 for u in d["r"][k]] for d in Z]
        if any(any(x) for x in v): print(k, j, "=" + str(v[0]) if len(set(map(str, v))) == 1 else v)
