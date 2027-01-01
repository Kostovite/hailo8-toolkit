import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
_a=A
from ncl import *
A=_a
op,k,s,fu=A[0],*map(int,A[1:4])
D=[d for d in load(op,k,s,fu) if not isinstance(d[1],str)]
def lets(t):
    N={}
    def f(x): return tuple((a[0],a[1],N.setdefault(a[2],len(N))) if a[0]=="r" else ("l",f(a[2])) for a in x)
    return f(t),list(N)
G=collections.defaultdict(lambda: collections.defaultdict(list))
W3=lambda e:min(e["W"],4)
for e,t,p,cc in D:
    if (e["ip"],e["op"],e["od"])!=eval(A[4]) or e["G"]!=int(A[5]) or min(e["R"],3)!=int(A[6]) or (min(e["nsc"],2))!=int(A[7]) or e["c"]<int(A[9] if len(A)>9 else 5) or W3(e)!=int(A[8]): continue
    sk,w=lets(t); G[e["wr"]][norm.tpl(t)[0]].append((e,t))
base=None
def rows(t): 
    o=[]
    for x in t: o+= [x] if x[0]=="r" else [("L",)]+rows(x[2])+[("E",)]
    return o
import difflib
for wr in sorted(G):
    for tt,l in sorted(G[wr].items(),key=lambda z:-len(z[1])):
        t=l[0][1]; r=rows(t); print("wr",wr,"n",len(l),"rows",norm.nrows(t),{f:sorted({e[f] for e,_ in l})[:6] for f in ("c","h","W","ho3","pf","Rm","of_","if_","cr")})
        if base is None: base=r; continue
        a,b=[str(x) for x in base],[str(x) for x in r]; n=0
        for tg,i1,i2,j1,j2 in difflib.SequenceMatcher(None,a,b,False).get_opcodes():
            if tg!="equal" and n<6: n+=1; f=lambda R:[ "%s:%d %08x %08x %06x"%(q[0],q[1],*q[2][1:]) if q[0]=="r" else q[0] for q in R]; print("   ",i1,f(base[i1:i2])[:3],"->",f(r[j1:j2])[:3])
