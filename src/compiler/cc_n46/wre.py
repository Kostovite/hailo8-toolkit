"""stream of the last strip, one line per wr"""
import sys; _a=sys.argv[1:]; sys.argv=sys.argv[:1]
from ncl import *
A=_a; op,k,s,fu=A[0],*map(int,A[1:4]); ROW=int(A[8]); STR=int(A[9]); N0=int(A[10])
D=[d for d in load(op,k,s,fu) if not isinstance(d[1],str)]; seen=set()
for e,t,p,cc in sorted(D,key=lambda d:(d[0]["wr"],d[0]["c"]*d[0]["h"]*d[0]["W"])):
    if (e["ip"],e["op"],e["od"])!=eval(A[4]) or e["G"]!=int(A[5]) or e["R"]!=int(A[6]) or min(e["nsc"],2)!=int(A[7]) or e["c"]<8 or e["W"]<3 or e["wr"] in seen or e["h"]<4: continue
    x=norm.ex(t); seen.add(e["wr"]); cyc=e["c"]*k*k*e["G"]*e["R"]*e["W"]; ho=e["ho"]; W=e["W"]
    # offset
    off=len(x)-cyc*ho; sp=cyc//W; a=off0=int(A[11]) if len(A)>11 else 0; a+=ROW*cyc+(STR%W)*sp
    print("wr",e["wr"],{f:e[f] for f in ("c","h","W")},"len",len(x),"over",off, " ".join("%x/%x/%x%s"%(z[1][1],z[1][2],z[1][3],"'%d"%z[0] if z[0] else "") for z in x[a:a+N0]))
