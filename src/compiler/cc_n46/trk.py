import sys; _a=sys.argv[1:]; sys.argv=sys.argv[:1]
from ncl import *
import numpy as np
A=_a; op,k,s,fu=A[0],*map(int,A[1:4]); D=[d for d in load(op,k,s,fu) if not isinstance(d[1],str)]
D=[d for d in D if eval(A[4],{},d[0])]; print(len(D))
def sigs(t,o):
    for x in t:
        if x[0]=="r": o.add((x[1],)+x[2])
        else: sigs(x[2],o)
    return o
S=[sigs(d[1],set()) for d in D]; U=sorted(set().union(*S))
big=lambda z: z[0]|z[1]<<4|z[2]<<16|z[3]<<48|z[4]<<80
B=[big(z) for z in U]; bits=[i for i in range(110) if any(b>>i&1 for b in B)]
col={i:tuple(b>>i&1 for b in B) for i in bits}; G=collections.defaultdict(list); [G[col[i]].append(i) for i in bits]
nm=lambda i: "s%d"%i if i<4 else "a%d"%(i-4) if i<16 else "b%d"%(i-16) if i<48 else "c%d"%(i-48) if i<80 else "d%d"%(i-80)
print("signals",len(U),"bits",len(bits),"groups",len(G))
def proj(t,m): return tuple(("r",0,big((x[1],)+x[2])&m) if x[0]=="r" else ("l",x[1],proj(x[2],m)) for x in t)
def nr(t): return sum(1 if x[0]=="r" else nr(x[-1]) for x in t)
KS=["ip","op","od","W4","wr","G","R3","N2","c5","ho3","pf","cr","of_","if_"]
for d in D: e=d[0]; e["W4"]=min(e["W"],4); e["R3"]=min(e["R"],3); e["N2"]=min(e["nsc"],2)
def job(g):
    m=sum(1<<i for i in g); T=[norm.tpl(norm.norm(proj(d[1],m)))[0] for d in D]
    def amb(K):
        q=collections.defaultdict(collections.Counter); [q[tuple(d[0][f] for f in K)].update([t]) for d,t in zip(D,T)]; return sum(sum(v.values())-max(v.values()) for v in q.values())
    K=[];cur=amb(K)
    while cur:
        z=min((amb(K+[f]),f) for f in KS if f not in K) if len(K)<len(KS) else (cur,0)
        if z[0]>=cur: break
        cur=z[0];K.append(z[1])
    return ".".join(map(nm,g)),"templates",len(set(T)),"rows",max(nr(t) for t in T),"keys",K,"amb",cur
from multiprocessing import Pool
with Pool(14) as p:
    for r in p.imap(job,G.values()): print(*r,flush=True)
