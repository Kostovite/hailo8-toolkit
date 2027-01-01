"""which key of the whole-picture book gives the phrase stock uses in a strip"""
import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import canon as CN, lib2, gp16, gpt, collections
k,s=int(A[0]),int(A[1]); L=CN.fam("conv",k,s,2); B=lib2.lib("conv",k,s,0)["B"]; D=collections.defaultdict(collections.Counter); op=lambda t:repr(gpt.opened(t))
R={a:collections.defaultdict(set) for a in gp16.NM+("nxt",)}
for a in R:
    for q,p in B[a].items(): R[a][op(p)].add(q)
print("books",{a:len(B[a]) for a in R}, {a:list(B[a])[:2] for a in R})
for e in L:
    pro,cells=gp16.cut(e); V=e["V"]
    if op(pro)!=op(B["pro"][0]): D["pro",e["sp"]]["other"]+=1
    for r,v,q,ph,nx in cells:
        ky=gp16.keys(e,r,v,q); pos=("F" if v==0 else "")+("L" if v==V-1 else "") or "i"
        if v==1 and V>2: pos="i1"
        for a,p in list(zip(gp16.NM,ph))+([("nxt",nx)] if v==V-1 and q==e["R"]-1 else []):
            c=R[a].get(op(p))
            mine=ky[a]
            if not c: D[a,e["sp"],pos,"r0" if r==0 else "rl" if r==e["ho"]-1 else "ri"]["NOT IN BOOK "+str(mine)]+=1
            else:
                same=mine in c; D[a,e["sp"],pos,"r0" if r==0 else "rl" if r==e["ho"]-1 else "ri"]["same key" if same else f"mine {mine} real {sorted(c,key=lambda z:sum(x!=y for x,y in zip(z,mine)) if isinstance(mine,tuple) else 0)[0]}"]+=1
for k_,c in sorted(D.items(),key=str):
    if set(c)!={"same key"}: print(k_,c.most_common(3))
