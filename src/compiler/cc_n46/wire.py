"""wire.py: mux select numbers from the wiring reach tables. rank(A, B, a, b) = position of source a in destination b's window (window starts after the largest gap); rrank = position of b in a's window"""
import os, json, functools, collections
HERE = os.path.dirname(os.path.abspath(__file__)); _W = {t["id"]: t["rows"] for t in json.load(open(os.path.join(HERE, "../../probe/wiring_hailo8.json")))}
SZ = dict(L=16, IA=32, APU=20, SC=64, M=128, IN=8, OUT=8)
TAB = {("IN", "L"): 1, ("IN", "M"): 0, ("L", "APU"): 5, ("L", "IA"): 4, ("L", "M"): 7, ("L", "OUT"): 14, ("L", "SC"): 6, ("M", "IA"): 2, ("M", "L"): 3, ("M", "OUT"): 15, ("SC", "APU"): 11, ("APU", "M"): 10, ("IA", "SC"): 9, ("SC", "M"): 12, ("M", "M"): 13, ("L", "L"): 8}
def ring(v, n):
    """sorted window of a set on a ring of n: start after the largest gap"""
    v = sorted(v)
    if len(v) < 2: return v
    g = [((v[(i + 1) % len(v)] - v[i]) % n or n, i) for i in range(len(v))]; m = max(g); i = (m[1] + 1) % len(v); return v[i:] + v[:i]
@functools.lru_cache(None)
def src(A, B, b): return ring([x for x, y in _W[TAB[A, B]] if y == b], SZ[A])
@functools.lru_cache(None)
def dst(A, B, a): return ring([y for x, y in _W[TAB[A, B]] if x == a], SZ[B])
def rank(A, B, a, b): return src(A, B, b).index(a)
def rrank(A, B, a, b): return dst(A, B, a).index(b)
if __name__ == "__main__":
    for (A, B) in TAB: print(A, B, "src windows", sorted({len(src(A, B, b)) for b in range(SZ[B])}), [src(A, B, b)[:1] for b in range(6)], "dst windows", sorted({len(dst(A, B, a)) for a in range(SZ[A])}), [dst(A, B, a)[:1] for a in range(6)])
