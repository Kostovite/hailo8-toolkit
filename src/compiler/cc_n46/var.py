"""var.py BASE...: words that change between random placements of the same net. For each unit block kind: (net, layer) groups; prints word offset, values with unit numbers"""
from obs import *
KIND = lambda d: ("L", d - 0x800000 >> 17, d - 0x800000 & 0x1ffff) if 0x800000 <= d < 0xa00000 else ("IN", d >> 16 & 15, d & 0xffff) if d >> 20 == 0xa else ("OUT", d >> 16 & 15, d & 0xffff) if d >> 20 == 0xb else ("G", 0, d)
def words(o, c):
    """{(kind, unit, block offset, word)}"""
    X = {}
    for t, d, b in o["cl"][c]:
        k, u, a = KIND(d)
        if k == "G" and (d < 0x400000): continue
        for i, w in enumerate(W(b)): X[k, u, a, i] = w
    return X
if __name__ == "__main__":
    tot = collections.defaultdict(list)
    for b in sys.argv[1:]:
        G = collections.defaultdict(dict)
        for o in allobs(b + r"(_p\d+)?"):
            c = list(o["cl"])[0]; X = words(o, c); L = layers(o, c); by = {("L", d["L"][0]): o["nm"][l] for l, d in L.items() if "L" in d}; by.update({(k, i): o["nm"][l] + f"#{n}" for l, d in L.items() for k in ("IN", "OUT") for n, i in enumerate(d.get(k, []))})
            for (k, u, a, i), w in X.items():
                if k == "G": continue
                G[by.get((k, u), "?"), k, a, i][o["name"]] = w
        for k, v in sorted(G.items()):
            if len(set(v.values())) > 1: tot[k[1], k[2] + 4 * k[3]].append((b, k[0], len(v), sorted(set(v.values()))[:5]))
    for k, v in sorted(tot.items()): print(k[0], hex(k[1]), len(v), [(q[0], q[1], q[2], [hex(z) for z in q[3]]) for q in v[:3]])
