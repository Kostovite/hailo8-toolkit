from xb1 import *; import random
Q = samples(); random.seed(1); R = []
for nm, c, w, U, ED, B, o in Q:
    nl = {}; 
    for i, x in enumerate(o["N"]):
        if x["cl"] == c and x["t"] == "MEMORY": nl[x["ix"]] = o["nm"][x["layer"]]
    for u in sorted(U["M"]):
        i = sorted((k[0], k[2][0], a) for k, v in ED.items() for a, z in v if k[1] == "M" and z == u); e = sorted((k[1], k[2][0], z) for k, v in ED.items() for q, z in v if k[0] == "M" and q == u)
        R.append((u, hex(w[0xe00984 + 4 * u]), "in", " ".join(a + b + str(z) for a, b, z in i), "out", " ".join(a + b + str(z) for a, b, z in e), nl[u], nm))
G = collections.defaultdict(list)
for r in R: G[" ".join(sorted(set("".join(ch for ch in z if not ch.isdigit()) for z in r[3].split())) + ["->"] + sorted("".join(ch for ch in z if not ch.isdigit()) for z in r[5].split()))].append(r)
for k, v in G.items(): print("##", k, len(v)); [print("  ", *r) for r in random.sample(v, min(5, len(v)))]
