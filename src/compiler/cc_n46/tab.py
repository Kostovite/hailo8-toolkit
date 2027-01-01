"""tab.py LIST RESULTS..: one short line per net: exact / wrong / refused + spec"""
import sys, json, collections; S = {l.split("\t")[0]: l.split("\t")[1].strip() for l in open(sys.argv[1])}; C = collections.Counter()
for f in sys.argv[2:]:
    for l in open(f):
        try: r = json.loads(l)
        except ValueError: continue
        k = "exact" if r.get("exact") else "refused" if "refused" in r else "ERROR" if "error" in r else "WRONG"; C[k] += 1; print(k, r["name"], S.get(r["name"], "")[:110], "" if k == "exact" else (r.get("refused") or r.get("error") or str(r.get("frames")))[-110:].replace("\n", " "))
print(dict(C))
