"""ctrs.py OP K S: loop counters without a decided formula, with samples"""
import sys; A = list(sys.argv[1:]); import simp, mylib as ML, collections; from pcls import tmpl, cnts
K = (A[0], int(A[1]), int(A[2])); L = simp.fam(*K); M = ML.train(L, *K); T = collections.defaultdict(list); [T[tmpl(e["r"]["PROG"])].append(e) for e in L]
for t, q in M["tpl"].items():
    seen = set()
    for j, (c, am) in enumerate(zip(q["c"], q["amb"])):
        y = tuple(cnts(e["r"]["PROG"])[j] for e in T[t])
        if c is None and y not in seen: seen.add(y); print("rows", len(t), "shapes", q["ns"], "row", j, hex(t[j][0]), [(v, e["h"], e["w"], e["wo"], *e["cs"], e["ip"], e["op"]) for v, e in list(zip(y, T[t]))[:: max(1, len(y) // 9)]][:10])
        elif c and am and any(len({ML.ev(("f", a), e) for a in am + ([c[1]] if c[0] == "f" else [])}) > 1 for e in L) and len(A) > 3: print("amb rows", len(t), "ns", q["ns"], j, c, [a[1:] for a in am][:5])
