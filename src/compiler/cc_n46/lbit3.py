from keyf import *
def rowsof(p): return [isa.fields(p[i:i+16]) for i in range(0,len(p),16)]
import sys; sys.path.insert(0,"../owncc_layers"); import isa
ALL=[r for r in rows(refresh=False) if r.get("PROG")]
for key in (("conv",1,1),("conv",3,1),("dw",3,1),("ew_add",1,1),("concat",1,1),("maxpool",1,2)):
    T=set();U=collections.defaultdict(set)
    for r in ALL:
        b=base(r)
        if (r["hn"]["type"],b["k"],b["s"])!=key: continue
        R=rowsof(r["PROG"]); t=tmpl(r["PROG"]); T.add(t); U[tuple((z[0]&~0x100,)+tuple(z[1:]) for z in t)].add(t)
    print(key,"templates",len(T),"without L",len(U))
# L vs the previous row / length of loop body / position
C=collections.defaultdict(collections.Counter)
for r in ALL:
    R=rowsof(r["PROG"]); last={}
    for j,f in enumerate(R):
        if f["beg"]:
            p=R[j-1]; sig=any(f["sig"]); C["prev ends",p["end"],"single",f["end"]][f["load"]]+=1; C["zero sig",not sig,"prev zero",not any(p["sig"])][f["load"]]+=1; C["same count as last use of ctr",last.get(f["ctr"])==f["n"]][f["load"]]+=1; C["ctr",f["ctr"]][f["load"]]+=1; last[f["ctr"]]=f["n"]
for k,v in C.items(): print(k,dict(v))
