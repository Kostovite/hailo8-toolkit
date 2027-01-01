import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import canon as CN, lib2, gp16, gpt, collections
k,s=int(A[0]),int(A[1]); L=CN.fam("conv",k,s,2); B=lib2.lib("conv",k,s,0)["B"]
def w0(p): return hex(p[0][2][0]) if p[0][0]=="r" else "loop"
print("== book"); C=collections.defaultdict(collections.Counter)
for q,p in B["sfirst"].items(): C[(q[3],q[4],q[6])][w0(p),str(p[0][1])]+=1
for q,c in sorted(C.items(),key=str): print("first",q[0],"wrem",q[1],"last/last&v1",q[2],dict(c))
D=collections.defaultdict(collections.Counter)
for e in L:
    pro,cells=gp16.cut(e); V=e["V"]
    for r,v,q,ph,nx in cells:
        if q==0: D[e["sp"],V,v][w0(ph[0])]+=1
print("== strips (sp,V,v)")
for q,c in sorted(D.items()): print(q,dict(c))
