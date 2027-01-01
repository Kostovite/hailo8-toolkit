"""kcolsave.py CUT.pkl : phrase books of all kernels from stock programs cut by kcol.parts -> data/kcol.pkl"""
import sys, pickle, collections, kcol
C = collections.defaultdict(list); Z = pickle.load(open(sys.argv[1], "rb"))
for i, s, g, D in Z:
    if s == "equal" and g["G"] == 1 and not (g["dw"] > 1 and g["W"] > 1 and 0 < g["w"] % 8 < g["dw"]):   # the last: stock programs of dilated kernels are wrong at these widths (RULES)
        C[kcol.conf(g)].append((g, D))
B = {}
for k, L in sorted(C.items()): b, bad = kcol.learn(L); print(k, "layers", len(L), "pieces", len(b), "left out", len(bad)); B[k] = b
a, b = B[5, 5, 1, 1, 2, 2, 2, 2], B[7, 7, 1, 1, 3, 3, 3, 3]; A = {}   # pieces that only know the kernel height: seen for heights 5 and 7 with the same words and loops that differ by 0 or 2
for z in a:
    if z[0] not in ("store", "edge", "tail", "head", "end") or z not in b or a[z][0] != b[z][0]: continue
    o = []
    for x, y in zip(a[z][1], b[z][1]): o.append(x if x == y else [("h", x[0][1] - 4)] if x[0][0] == y[0][0] == "k" and y[0][1] - x[0][1] == 2 else None)
    if None not in o: A[z] = (a[z][0], o)
for k, d in B.items():   # check against all other kernels
    if k[0] in (1, 5, 7) and k[1] == k[0]: continue
    n = [z for z in d if z in A and k[0] > 1]; w = [z for z in n if (d[z][0], [x[0][1] for x in d[z][1]]) != (A[z][0], [k[0] - 1 + x[0][1] if x[0][0] == "h" else x[0][1] for x in A[z][1]])]; print("general pieces against", k, len(n), "different", w[:8])
for z, (t, o) in A.items():
    if z[0] == "store" and z[1] == "m" and z[3] == 4: assert t[:2] == A["store", "m", z[2], 4, 0, 1, 0][0][:2], z
B["any"] = A; print("general pieces", len(A)); pickle.dump(B, open(kcol.BOOK, "wb"), 4)
