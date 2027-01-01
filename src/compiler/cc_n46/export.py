"""export.py OUT_DIR: learned libraries (data/*.pkl) -> portable JSON (gzip) for the C++ port, and read back to prove nothing is lost.
Coding: scalars and lists as they are; {"t": [..]} tuple, {"s": [..]} set, {"f": [..]} frozenset, {"b": hex} bytes, {"d": [[key, value], ..]} dict (order kept), {"c": [[value, n], ..]} counter"""
import sys, os, glob, gzip, json, pickle, collections; import numpy as np
def enc(x):
    if isinstance(x, np.generic): x = x.item()
    if x is None or isinstance(x, (bool, int, float, str)): return x
    if isinstance(x, bytes): return {"b": x.hex()}
    if isinstance(x, tuple): return {"t": [enc(a) for a in x]}
    if isinstance(x, list): return [enc(a) for a in x]
    if isinstance(x, collections.Counter): return {"c": [[enc(k), enc(v)] for k, v in x.items()]}
    if isinstance(x, dict): return {"d": [[enc(k), enc(v)] for k, v in x.items()]}
    if isinstance(x, (set, frozenset)): return {"s" if isinstance(x, set) else "f": sorted((enc(a) for a in x), key=json.dumps)}
    raise TypeError(type(x).__name__ + " " + repr(x)[:80])
def dec(x):
    if isinstance(x, list): return [dec(a) for a in x]
    if not isinstance(x, dict): return x
    (k, v), = x.items()
    if k == "b": return bytes.fromhex(v)
    if k in "tsf": return {"t": tuple, "s": set, "f": frozenset}[k](dec(a) for a in v)
    return (collections.Counter if k == "c" else dict)({dec(a): dec(b) for a, b in v})
if __name__ == "__main__":
    o = sys.argv[1]; os.makedirs(o, exist_ok=True); n = bad = 0
    for f in sorted(glob.glob("data/l2_*.pkl") + glob.glob("data/a2_*.pkl") + ["data/io.pkl", "data/pc_310.pkl"]):
        try: x = pickle.load(open(f, "rb")); s = json.dumps(enc(x), separators=(",", ":")); ok = dec(json.loads(s)) == x
        except Exception as e: print("FAIL", f, repr(e)[:160]); bad += 1; continue
        with open(o + "/" + os.path.basename(f)[:-4] + ".json.gz", "wb") as g: g.write(gzip.compress(s.encode(), 6, mtime=0))
        n += 1; bad += not ok
        if not ok: print("DIFFERENT", f)
    print(n, "files written,", bad, "bad")
