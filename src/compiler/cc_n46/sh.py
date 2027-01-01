"""sh.py OP:K:S:FU "FILTER" [n]: canonical trees printed as indented loops, equal rows by letter"""
import sys; B=sys.argv[1:]; sys.argv=sys.argv[:1]
from canon import *
op,k,s,fu=B[0].split(":"); L=fam(op,int(k),int(s),int(fu)); n=0; seen=set()
N={}
def nm(r):
    g=r[2]
    if not any(g): return "."+("'%d"%r[1] if r[1] else "")
    if g not in N: N[g]=chr(65+len(N)) if len(N)<26 else chr(97+len(N)-26) if len(N)<52 else "{%d}"%len(N)
    return N[g]+("'%d"%r[1] if r[1] else "")
def out(t,ind):
    line=[]
    for x in t:
        if x[0]=="r": line.append(nm(x))
        elif all(y[0]=="r" for y in x[2]) and len(x[2])<9: line.append("%d(%s)"%(x[1]," ".join(map(nm,x[2]))))
        else:
            if line: print(" "*ind+" ".join(line)); line=[]
            print(" "*ind+"%d("%x[1]); out(x[2],ind+3); print(" "*ind+")")
    if line: print(" "*ind+" ".join(line))
for e in L:
    if not eval(B[1],{},e): continue
    t=norm.tpl(e["tree"])[0]
    if t in seen: continue
    seen.add(t); print("##",e["r"]["probe"],e["r"]["name"],{f:e[f] for f in ("h","w","c","o","nsc","ip","op","W","G","R","wr","od") if f in e},"cycles",len(norm.ex(e["tree"]))); out(e["tree"],0); n+=1
    if n>=int(B[2] if len(B)>2 else 1): break
print("  ".join("%s=%x/%08x/%08x/%06x"%((v,)+k) for k,v in N.items()))
