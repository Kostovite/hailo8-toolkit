"""tup.py: distinct layers (op, k, s, fused, w, c, o) of the 8 bit bench nets without heights -> data/tuples.json"""
import glob, os, json, collections, front
T = collections.defaultdict(set); B = front.__file__.replace("owncc/front.py", "bench/har/")
for f in sorted(glob.glob(B + "*_8.har")):
    n = front.load(f); nm = os.path.basename(f)[:-6]
    if nm.startswith(("hard", "xf", "hyb")): continue
    for x in n.L.values():
        if x.op in ("input_layer", "output_layer"): continue
        T[x.op, x.k, x.s, len(x.inp) if x.op != "concat" else len(x.inp), x.w, x.c if x.op != "concat" else tuple(x.cs), x.o].add(nm)
C = collections.Counter(k[:4] for k in T); print(C); print(sorted({k[4] for k in T})); json.dump([[list(k), sorted(v)] for k, v in T.items()], open("data/tuples.json", "w"))
print("big weights", sum(k[0] == "conv" and k[1] ** 2 * k[5] * k[6] > 131072 for k in T), {n for k, v in T.items() if k[0] == "conv" and k[1] ** 2 * k[5] * k[6] > 131072 for n in v})
