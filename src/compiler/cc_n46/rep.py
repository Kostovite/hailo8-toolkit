"""rep.py FILE..: counts of verify.py result lines: exact / wrong / refused (with reasons)"""
import sys, json, collections
C = collections.Counter(); R = collections.Counter(); D = {}
for f in sys.argv[1:]:
    for l in open(f):
        try: d = json.loads(l); D[d["name"] if "name" in d else l[:40]] = d
        except ValueError: pass
for n, d in D.items():
    k = "refused" if "refused" in d else "error" if "error" in d else "exact" if isinstance(d["exact"], list) and all(v == 1 for v in d["exact"]) else "WRONG"; C[k] += 1
    if k == "refused": R[d["refused"].split(": ", 1)[-1][-90:]] += 1
    if k in ("WRONG", "error"): print(k, n, str(d.get("exact", d.get("error")))[-300:])
    if k == "exact" and "control" in d: C["control differs" if d["control"] != [1.0] else "CONTROL EQUAL"] += 1
print(dict(C)); [print("  ", n, r) for r, n in R.most_common(12)]
