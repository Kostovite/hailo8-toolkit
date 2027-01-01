"""tabt.py: semantic table formulas against every oracle layer.  python tabt.py conv1"""
from lfit import *; import tabs as T
def conv1(d, I, O, r):
    c, o, w, wo = d["c"], d["o"], d["w"], d["wo"]; ns = d["nsc"]; o1 = c8(-(-c8(o) // ns)); a = T.agu_in(I[0], c, w); b = T.agu_out(O[0], o, wo); wb = 1024 - -(-(o1 * c // 16 + o1) // 4) * 4
    return {0: T.head(O, o1, ns, r["hold"]), 0x120: T.L120, 0x8000: a, 0xa000: b, 0xb000: T.tab({1: 4095}, 44), 0xd000: T.tab({1: 4095, 3: c * o1 // 8 - 1, 27: 1}, 39), 0xe000: T.tab({1: 4095, 2: o1 - 4, 6: wb, 26: 4, 30: wb}, 42)}
FN = dict(conv1=(conv1, "conv", 1, 1))
if __name__ == "__main__":
    fn, op, k, s = FN[sys.argv[1]]; bad = collections.defaultdict(list); n = ok = err = 0; seen = set()
    RR = rows(); BY = {(r["probe"], r["name"]): r for r in RR}
    for r in RR:
        if not r["hn"] or r["hn"]["type"] != op or len(r["hn"]["input"]) > 1 and op in ("conv", "dw"): continue
        b = base(r)
        if (b["k"], b["s"]) != (k, s): continue
        try: d, I, O = feats(r)
        except StopIteration: err += 1; continue
        for i, src in zip(I, r["hn"]["input"]):
            q = BY.get((r["probe"], src.split("/")[-1]))
            if q and q["cl"] == r["cl"] and q["hn"]["type"] != "input_layer" and i["f"] == "cons" and i["n"] > 1: i["S"] = q["L"][0xa000][35]
        def hold(b):
            q = BY.get((r["probe"], b["to"])); 
            if not q or not q["hn"] or q["cl"] != r["cl"]: return 0
            z = base(q); return (0 if z["k"] == 1 else 2 if "pool" in q["hn"]["type"] else 3)
        r["hold"] = [hold(b) for b in O]; P = fn(d, I, O, r); n += 1; w = 0; seen.add((d["w"], d["c"], d["o"], mode(I, O)))
        for t, v in P.items():
            for i, (x, y) in enumerate(zip(v, r["L"].get(t, []))):
                if x != y: w += 1; bad[hex(t), i].append((r["probe"], r["name"], "h%(h)d w%(w)d c%(c)d o%(o)d ns%(nsc)d" % d, mode(I, O), "chip", y, "own", x))
        ok += not w
    print("layers", n, "distinct", len(seen), "all words right", ok, "no buffer line", err)
    for k_, v in sorted(bad.items(), key=lambda z: -len(z[1])): print(k_, len(v), v[0], v[len(v) // 2][3:], v[-1])
