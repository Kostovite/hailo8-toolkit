"""xbt.py: compare xbar.emit with every oracle cluster word by word"""
from xb1 import *; import xbar
if __name__ == "__main__":
    bad = collections.Counter(); tot = act = 0; ex = collections.defaultdict(list); rx = sys.argv[1] if len(sys.argv) > 1 else ".*"; n = err = 0
    for nm, c, w, U, ED, B, o in samples(rx):
        n += 1
        try: e = xbar.emit(U, ED)
        except Exception as x: err += 1; print("ERR", nm, repr(x)[:100]) if err < 6 else 0; continue
        for a, v in w.items():
            if a >= 0xe01190: continue
            if a > 0xe00b80 and a not in e: base = {}
            tot += 1; p = e.get(a, 0)
            if v != p:
                f = next(k for k, lo, hi in (("IAm", 0xe00000, 0xe00084), ("APa", 0, 0xe001c4), ("APb", 0, 0xe00444), ("X444", 0, 0xe00544), ("IN", 0, 0xe005c4), ("OUT", 0, 0xe005e4), ("X5e4", 0, 0xe007b4), ("SC", 0, 0xe008b4), ("APc", 0, 0xe00904), ("IAl", 0, 0xe00984), ("M", 0, 0xe00b84), ("rest", 0, 1 << 32)) if a < hi)
                bad[f] += 1; ex[f].append((nm, hex(a), hex(v), hex(p)))
            else: act += v not in (0, 0x3c000000)
    print(n, "clusters, words", tot, "active right", act, "wrong", dict(bad), "errors", err)
    import random; random.seed(2)
    for f, l in ex.items():
        if f != "rest": print(f, random.sample(l, min(7, len(l))))
    print("rest", {a: dict(collections.Counter(z[2] for z in ex["rest"] if z[1] == a).most_common(4)) for a in sorted({z[1] for z in ex["rest"]})})
