from inl import *
n=0
for r in rows(refresh=False):
    if not r.get("PROG"): continue
    cc=r["L"][0xcc]
    if sum(1 for x in cc if x)>9:
        R=fl(r["PROG"]); print(r["probe"],r["name"],len(R),"end2",sum(f["end2"] for f in R),"cc",cc); print([(j,"call%d"%(f["sig"][0]>>2) if f["sig"][0]&3==1 else "ret" if f["sig"][0]==2 else hex(f["sig"][0])) for j,f in enumerate(R) if f["sig"][0]]); print([(j,f["n"],f["ctr"],f["beg"],f["end"],f["sync"]) for j,f in enumerate(R) if f["end2"]]); n+=1
        if n>1: break
