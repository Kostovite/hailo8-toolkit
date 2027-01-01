"""bufcls.py: which (order, strips in, strips out) every layer family has in stock files -> data/bufcls.json; layers.ready refuses all others (a program generator can write forms that stock never uses; they hang)"""
import sys, os, json, collections; A = sys.argv[1:]; sys.argv = sys.argv[:1]
import mkconv, canon as CN, lib2, glob, re
out = {}; bits = os.environ.get("BITS", "a8_w8_a8"); sd = bool(os.environ.get("OWN_SD"))
for f in sorted(glob.glob("data/l2_*.pkl")):
    m = re.fullmatch(r"l2_(.+)_(\d)_(\d)_(\d)(?:\.(.+))?\.pkl", os.path.basename(f)); K = m[1], int(m[2]), int(m[3]); fu = int(m[4])
    if (m[5] or "a8_w8_a8") != bits or (fu > 1 or K[0] == "concatw") != sd: continue
    try: L = CN.fam(*K, fu % 2 if sd else fu)
    except Exception as e: print("no rows", f, repr(e)[:80]); continue
    C = collections.Counter((e.get("od") or "x", int(bool(e["I"][0]["p"])), int(bool(e["O"][0]["p"]) if e.get("O") else 0)) for e in L)
    out["_".join(map(str, (*K, fu))) + "." + bits] = {" ".join(map(str, k)): n for k, n in sorted(C.items())}; print(K, fu, bits, dict(C), flush=True)
json.dump(out, open(A[0], "w"), indent=0)
