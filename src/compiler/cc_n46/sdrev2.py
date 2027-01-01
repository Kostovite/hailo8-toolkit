"""which key of the whole-picture book gives the phrase stock uses in a strip"""
import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import canon as CN, lib2, gp16, gpt, collections
k,s=int(A[0]),int(A[1]); L=CN.fam("conv",k,s,2); B=lib2.lib("conv",k,s,0)["B"]; D=collections.defaultdict(collections.Counter); op=lambda t:repr(gpt.opened(t))
R={a:collections.defaultdict(set) for a in gp16.NM+("nxt",)}
for a in R:
    for q,p in B[a].items(): R[a][op(p)].add(q)
print("books",{a:len(B[a]) for a in R}, {a:list(B[a])[:2] for a in R})
def keys(e,r,v,q):
    d=gpt.keys(e,r,v,q); sp=e.get("sp",0); l=v==0 and sp==0; rr=v==e["V"]-1 and sp==2; vl=v==e["V"]-1; it=d["iter"]
    it=(it[0],it[1],it[2],l,it[4] if rr else 0,it[5]); t=d["tail"]; t=(t[0],t[1],t[2],vl,l,t[5]); b=e.get("br") or 1; ss=it[1:]+((rr,rr and v==1),)
    return dict(sfirst=(1,*ss),srest=(1,*ss),mid=(e["G"],b,r==0 and v==0),iter=it,tail=t+(b,),nxt=d["nxt"])
gp16.keys=keys; SH={}
for e in L:
    pro,cells=gp16.cut(e); V=e["V"]
    if op(pro)!=op(B["pro"][0]): D["pro",e["sp"]]["other"]+=1
    for r,v,q,ph,nx in cells:
        ky=gp16.keys(e,r,v,q); pos=("F" if v==0 else "")+("L" if v==V-1 else "") or "i"
        if v==1 and V>2: pos="i1"
        for a,p in list(zip(gp16.NM,ph))+([("nxt",nx)] if v==V-1 and q==e["R"]-1 else []):
            c=R[a].get(op(p))
            mine=ky[a]
            if not c: SH.setdefault((a,e["sp"],pos,"r0" if r==0 else "rl" if r==e["ho"]-1 else "ri"),collections.Counter())[(op(p),op(B[a][mine]) if mine in B[a] else "no key")]+=1
            if not c: D[a,e["sp"],pos,"r0" if r==0 else "rl" if r==e["ho"]-1 else "ri"]["NOT IN BOOK "+str(mine)]+=1
            else:
                same=mine in c; D[a,e["sp"],pos,"r0" if r==0 else "rl" if r==e["ho"]-1 else "ri"]["same key" if same else f"mine {mine} real {sorted(c,key=lambda z:sum(x!=y for x,y in zip(z,mine)) if isinstance(mine,tuple) else 0)[0]}"]+=1
for k_,c in sorted(D.items(),key=str):
    if set(c)!={"same key"}: print(k_,c.most_common(3))

print("=== phrases stock has and the book has not")
for k_,c in sorted(SH.items(),key=str)[:14]:
    (p,m),n=c.most_common(1)[0]; print(k_,len(c),n); print("   stock",p[:330]); print("   book ",m[:330])
