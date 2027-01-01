"""gp11.py: program of a 16-bit conv 1x1 (order r1) written from the sizes alone, no stored templates or phrases.
 row = V blocks of 4 columns; block = sum over the c input channels, then R rounds: load G output groups, add the bias br times (gp16.bias), c x G multiply steps, store of n subclusters.   BITS=a16_w16_a16 python gp11.py : against every stock program"""
import collections
r = lambda s, *w: ("r", s, w); rep = lambda n, *x: x if n == 1 else (("l", n, x),) if n > 1 else ()
Z = r(0, 0, 0, 0); P100 = r(0, 0, 0, 0x100); H5, H7 = r(0, 0x500000, 0, 0), r(0, 0x700000, 0, 0); ST = r(0, 0x200, 0x10800000, 0x429); SX = r(0, 0x2c0, 0x10800000, 0x429)
A = r(0, 0x210000, 0x80000800, 0x8820); I = r(0, 0x200000, 0, 0x8020); Y4 = r(0, 4, 0, 0x220)
def load(G, b):
    from gp16 import bias, E1, A1
    x = (H7, r(0, 0, 0x20000880, 0x8002), r(0, 4, 0x80000000, 0x220))
    return bias((x + rep(2, Y4) if G == 1 and b == 1 else rep(G, *x, Y4) + (Z,)) + rep(G, Z) + rep(G, E1) + (A1,), G, b)
def macs(G, c):
    """c input channels x G output groups; the last step carries the sync 2"""
    if G == 1: return rep(c - 2, A) + (A, ("r", 2, A[2]))
    if G == 2: return (A,) + rep(c - 2, I, A) + (I, A, ("r", 2, I[2]))
    m = rep(G - 2, I); return (A, *m) + rep(c - 2, I, A, *m) + (I, A, *m, ("r", 2, I[2]))
def tail(G, n): return rep(4 * G, Z) + (ST,) if n == 1 else rep(n, *rep(4 * G - 1, Z), ST) + (SX,)
def gen(e):
    G, R, n, V, c, ho, b = e["G"], e["R"], e["nsc"], e["V"], e["c"], e["ho"], e.get("br") or 1
    if c < 3: raise KeyError("few channels")
    rnd = load(G, b) + (H5,) + macs(G, c) + tail(G, n)
    blk = (Z,) + rep(c - 1, r(0, 0x10000, 0x80000800, 0x8810)) + (r(0, 0x10000, 0x80000800, 0x8800), P100, P100, Z, Z) + rep(R, *rnd) + (Z, H5, H7)
    row = (r(4, 0, 0, 0xa0), Z) + rep(V, *blk) + (r(0, 0x28000, 0, 0), r(0, 0x40000, 0, 0x80000), Z, *rep(8, r(0, 0x1400, 0, 0x40000)), Z)
    return (Z, *rep(16, Z)) + rep(ho, *row) + (Z,)
S = lambda p: " ".join(f"{x[1]}:{x[2][0]:x},{x[2][1]:x},{x[2][2]:x}" if x[0] == "r" else f"[{x[1]}x {S(x[2])}]" for x in p)
if __name__ == "__main__":
    import sys; sys.argv = sys.argv[:1]; import canon as CN; L = CN.fam("conv", 1, 1, 0); C = collections.Counter(); ex = {}
    for e in L:
        try: ok = gen(e) == e["tree"]
        except KeyError as x: C[str(x)] += 1; continue
        C[ok] += 1
        if not ok: k = (min(e["G"], 3), min(e["R"], 2), min(e["nsc"], 2), min(e["br"], 3), min(e["V"], 2), min(e["c"], 4)); C[k] += 1; ex.setdefault(k, e)
    print(len(L), C)
    for k, e in list(ex.items())[:5]:
        a, b = S(gen(e)), S(e["tree"]); i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), 0); print(k, [(z, e[z]) for z in ("h", "w", "c", "o", "G", "R", "nsc", "br")], "\n  own  ", a[max(0, i - 60):i + 260], "\n  stock", b[max(0, i - 60):i + 260])
