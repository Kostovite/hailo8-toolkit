"""gph.py: program generator for 3x3 convs with 8-bit inputs and 16-bit output (a8_w8_a16), order r1: the 8-bit cells (gpt.py) with another store part.
 The last block of 8 columns may give only half a tile pair (ceil(wo / 4) odd): then every store word (0x200, 0x10000000, x) has x = 0 instead of 0x400. Load and iteration phrases are those of the 8-bit book.
 learn(Z) -> book; gen(B, e) -> tree.   BITS=a8_w8_a16 python gph.py K S : hold-out by shape"""
import gpt, keys1, collections, hashlib, os, pickle
HALF, FULL = (0x200, 0x10000000, 0), (0x200, 0x10000000, 0x400); HERE = os.path.dirname(os.path.abspath(__file__))
def sub(p, a, b): return tuple(("r", x[1], b if x[2] == a else x[2]) if x[0] == "r" else ("l", x[1], sub(x[2], a, b)) for x in p)
half = lambda e, v: v == e["V"] - 1 and -(-e["wo"] // 4) % 2 == 1
def learn(Z):
    """phrases with full stores only; one form per key or KeyError"""
    N = []
    for e, (pro, cells) in Z:
        q = []
        for r, v, r_, ld, it, tl, nx in cells:
            t = sub(tl, HALF, FULL)
            if half(e, v) != (t != tl): raise KeyError(f"half store rule: {e['wo']} {v}")
            q.append((r, v, r_, ld, it, t, nx))
        N.append((e, (pro, q)))
    with fix(): return gpt.learn(N)
class fix:
    """stride 2: the load phrase also depends on more than one subcluster (as at stride 1)"""
    def __enter__(s):
        s.k = k0 = gpt.keys
        def keys(e, r, v, q):
            d = k0(e, r, v, q)
            if e["ho"] != e["h"]: d["load"] += (e["nsc"] > 1,)
            return d
        gpt.keys = keys
    def __exit__(s, *a): gpt.keys = s.k
def gen(B, e):
    with fix():
        lk0 = gpt.lk; cur = [False]
        # gpt.gen builds block after block; the half stores belong to the last block only, so its tails are marked by the key place vl (k[3])
        def lk(B_, a, k):
            p = lk0(B_, a, k); return sub(p, FULL, HALF) if a == "tail" and k[3] and half(e, e["V"] - 1) else p
        gpt.lk = lk
        try: return gpt.gen(B, e)
        finally: gpt.lk = lk0
def join(B, b8, s):
    """phrases of the 8-bit book of the same stride that are missing here; equal ones must agree (iteration: both strides; load: stride 2 only, at stride 1 the 8-bit load phrases are different)"""
    for a in ("load", "iter") if s == 2 else ("iter",):
        for k, p in b8[a].items():
            if a == "load" and len(k) == 2: k = (*k, False)
            if a == "iter" and k[5]: continue
            if B[a].setdefault(k, p) != p: raise KeyError(f"8-bit phrase differs: {a} {k}")
    return B
def book(L):
    """book for the library (lib2.train): own phrases + those of the 8-bit library of the same stride"""
    import phr2, lib2; Z = [(e, phr2.cut(e)) for e in L if e["od"] == "r1" and e["c"] > 1]; Z = [z for z in Z if not isinstance(z[1], str)]; s = 1 if L[0]["ho"] == L[0]["h"] else 2
    if not Z or L[0].get("fu"): return None
    return join(learn(Z)[0], pickle.load(open(lib2.P2.format("conv", 3, s, 0), "rb"))["B"], s)
def test(Z, b8=None, s=1):
    H = lambda e: int(hashlib.md5(repr([e[z] for z in "hwco"]).encode()).hexdigest(), 16) % 5; C = collections.Counter(); ex = []
    for i in range(5):
        B = learn([z for z in Z if H(z[0]) != i])[0]
        if b8: join(B, b8, s)
        for e, _ in Z:
            if H(e) != i: continue
            try: ok = gpt.opened(gen(B, e)) == gpt.opened(e["tree"])
            except KeyError as x: C[str(x)] += 1; continue
            C[ok] += 1; ok or ex.append([e[z] for z in ("h", "w", "c", "o", "G", "R", "nsc")])
    return dict(C), ex[:6]
if __name__ == "__main__":
    import sys; A = sys.argv[1:]; k, s = A[:2]; sys.argv = sys.argv[:1]; import canon as CN, phr2, lib2, lnb; from lib2 import P2
    L = [e for e in CN.fam("conv", int(k), int(s), 0) if e["od"] == "r1" and e["c"] > 1]; Z = [(e, phr2.cut(e)) for e in L]; print(collections.Counter(z if isinstance(z, str) else "ok" for _, z in Z)); Z = [z for z in Z if not isinstance(z[1], str)]
    B, am, _ = learn(Z); print("book", {n: len(d) for n, d in B.items()}, "two forms", am); b8 = pickle.load(open(P2.format("conv", k, s, 0), "rb"))["B"]; print("own", test(Z)); print("with the 8-bit book", test(Z, b8, int(s)))
    if A[2:] == ["save"]:
        f = lib2.path("conv", int(k), int(s), 0); M = pickle.load(open(f, "rb")); M["B"] = join(B, b8, int(s)); pickle.dump(M, open(f + ".t", "wb")); os.replace(f + ".t", f); print("book added to", f)
