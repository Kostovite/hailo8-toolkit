"""stride 2 strips and one-unit strips: first differing instruction"""
import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import canon as CN, lib2, gp16, gpt, collections
k,s=int(A[0]),int(A[1]); L=CN.fam("conv",k,s,2); B=lib2.lib("conv",k,s,0)["B"]; op=gpt.opened; D=collections.defaultdict(collections.Counter)
if s==1: L=[e for e in L if e["V"]==1]
for e in L:
    z=gp16.cut(e)
    if isinstance(z,str): D["cut",z][0]+=1; continue
    pro,cells=z; V=e["V"]
    if op(pro)!=op(B["pro"][0]): D["pro",e["sp"]][(str(op(pro))[:300],str(op(B["pro"][0]))[:300])]+=1
    for r,v,q,ph,nx in cells:
        pos="F" if v==0 else "L" if v==V-1 else "i"
        try: ky=gp16.keys(e,r,v,q)
        except KeyError: ky=gp16.keys(dict(e,fu=0),r,v,q); ky["w0"]=None
        for a,p in list(zip(gp16.NM,ph))+([("nxt",nx)] if v==V-1 and q==e["R"]-1 else []):
            try: m=gp16.look(B,a,ky[a])
            except KeyError as x: D[a,e["sp"],pos,"refused "+str(x)][str(ky[a])]+=1; continue
            if a=="sfirst": m=gp16.word0(m,ky["w0"])
            x,y=op(p),op(m)
            if x!=y:
                i=next((i for i,(f,g) in enumerate(zip(x,y)) if f!=g),min(len(x),len(y))); D[a,e["sp"],pos,"V%d"%V if V<3 else "V3+"][(i,len(x),len(y),str(x[i:i+1])[:150],str(y[i:i+1])[:150])]+=1
            else: D["ok",a][0]+=1
for q,c in sorted(D.items(),key=str): print(q,c.most_common(2))
