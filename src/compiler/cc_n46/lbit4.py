from keyf import *
import sys; sys.path.insert(0,"../owncc_layers"); import isa
def rowsof(p): return [isa.fields(p[i:i+16]) for i in range(0,len(p),16)]
C=collections.defaultdict(collections.Counter); E=collections.Counter(); D=collections.defaultdict(collections.Counter)
for r in rows(refresh=False):
    if not r.get("PROG"): continue
    R=rowsof(r["PROG"])
    for j,f in enumerate(R):
        p=R[j-1]
        if f["beg"] and p["end"]: C[f["ctr"]-p["ctr"],"prev end2",p["end2"]][f["load"]]+=1
        if j: D["d",f["ctr"]-p["ctr"],"beg",f["beg"],"prevend",p["end"],"prevbeg",p["beg"]][f["load"]]+=1
for k,v in sorted(C.items()): print(k,dict(v))
for k,v in sorted(D.items()): print(k,dict(v))
