"""feat.py: named shape terms of a layer / buffer and a small formula finder.  word = term + const (or const), one formula per discrete mode"""
from lds import *
up = lambda a, b: -(-a // b) * b
c8 = lambda x: up(x, 8)
def bufinfo(r, src, dst):
    """(rows at producer side, rows at consumer side, partial?) from the compiler's buffers() line"""
    for b in r["buf"]:
        p = [x.strip() for x in b.split(",")]
        if p[0] == src and p[1] == dst: n = [int(x) for x in p[2:-1]]; return n[0], n[-1], p[-1] == "PARTIAL_ROW", p[-1]
    return None
def shape_of(R_by, probe, n):
    r = R_by.get((probe, n)); return r["hn"]["output_shapes"][0] if r and r["hn"] else None
def base(r):
    h = r["hn"]; I = h["input_shapes"][0]; O = h["output_shapes"][0]; p = h.get("params", {}); ks = p.get("kernel_shape", [1, 1, 0, 0]); st = p.get("strides", [1, 1, 1, 1])
    if "block_sizes" in p: ks = p["block_sizes"]; st = [1, *ks, 1]   # space to depth / depth to space: k = s = block
    return dict(h=I[1], w=I[2], c=I[3], ho=O[1], wo=O[2], o=O[3], k=ks[0], s=st[1], nsc=r["nsc"])
def terms(d):
    """products of 1-3 basic quantities, with roundings"""
    T = {"1": 1}
    q = {}
    for k in ("h", "w", "c", "ho", "wo", "o"):
        if k in d: v = d[k]; q[k] = v
    for k in ("w", "c", "wo", "o"):
        if k in d: q[k + "8"] = up(d[k], 8); q[k + "/8"] = -(-d[k] // 8); q[k + "%8"] = d[k] % 8; q[k + "e"] = up(d[k], 2); q[k + "4"] = up(d[k], 4)
    for k, v in d.items():
        if k not in q: q[k] = v
    T.update(q); K = list(q)
    for i, a in enumerate(K):
        for b in K[i:]: T[a + "*" + b] = q[a] * q[b]
    three = [a for a in K if a.endswith("/8") or a in ("k", "s", "nsc", "o8", "c", "c8", "o", "U", "V")]
    for i, a in enumerate(three):
        for j, b in enumerate(three[i:]):
            for c in three[i + j:]: T[f"{a}*{b}*{c}"] = q[a] * q[b] * q[c]
    return T
def find(samples, maxk=1, consts=range(-20, 21), scale=(1, 2, 4, 8, 16, .5, .25, .125), neg=(0,)):
    """samples = [(terms, value)]; formulas exact on all: value = N +- s*T + c"""
    vals = [v for _, v in samples]; out = []
    if len(set(vals)) == 1: return [f"={vals[0]:#x}"]
    names = list(samples[0][0])
    for n in names:
        x = [t.get(n) for t, _ in samples]
        if None in x or len(set(x)) < 2: continue
        for s in scale:
            for sg, N in ((1, 0),) + tuple((-1, N) for N in neg):
                c = vals[0] - sg * s * x[0] - N
                if c != int(c) or (c not in consts): continue
                if all(N + sg * s * a + c == b for a, b in zip(x, vals)): out.append(f"{'' if sg > 0 else str(N) + '-'}{'' if s == 1 else str(s) + '*'}{n}{int(c):+d}")
    return sorted(out, key=lambda z: (len(z), z))
