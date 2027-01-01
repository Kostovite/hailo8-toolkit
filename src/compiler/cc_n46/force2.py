"""force2.py HAR LAYER ORDER [most]: every writable form of LAYER in ORDER, one file each: chip against the exact engine (1 and 40 frames); a second run with OWN_TRY shows what a test switch adds"""
import sys, os; A = sys.argv[1:]; import owncc, front, legal, layers as LY, fr40, collections
os.environ["OWN_BIG"] = "0"; legal.ways = lambda x: []; har, k, od = A[:3]; O = LY.variants; L = owncc.C(front.load(har)); x = L.net.L[k]; F = [(n, v) for _, n, v in O(x) if v[0] == od]; R = collections.Counter(); f = f"/dev/shm/hailo_swarm/m2/m/force_{os.getpid()}.hef"; print(har.split("/")[-2], x, "forms", len(F), "zero point", LY.known and [a for a in ("zero_point_in",) if a in x.P and x.P[a].reshape(-1)[0]] )
for n, v in F:
    LY.variants = lambda y: [z for z in O(y) if y.name != k or z[1:] == (n, v)]
    try: i = owncc.C(front.load(har)).compile(f); assert i["var"][k][0] == (n, v), "other form taken"
    except Exception as e: R["refused"] += 1; R[repr(e)[:110]] += 1; continue
    r = fr40.frames(har, f); ok = all(isinstance(z, list) and min(z) == 1 for _, z in r); R["exact" if ok else "WRONG"] += 1; print("  ", n, v, i["est_fps"], r if not ok else "exact", flush=True)
print(har.split("/")[-2], dict(R)); os.path.exists(f) and os.remove(f)
