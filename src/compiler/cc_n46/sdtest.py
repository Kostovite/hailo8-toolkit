"""sdtest.py K S : stock strips of 16-bit 3x3 convs against the generator of whole pictures with the edge flags set per strip"""
import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import canon as CN, lib2, gp16, gpt, collections, mylib as ML
k,s=int(A[0]),int(A[1]); L=CN.fam("conv",k,s,2); print("strips",len(L),collections.Counter(e["od"] for e in L),"sp",collections.Counter(e["sp"] for e in L),"probes",len({e["r"]["probe"] for e in L}))
M=lib2.lib("conv",k,s,0); B=M["B"]; Z=[(e,gp16.cut(e)) for e in L]; print("cut",collections.Counter(z if isinstance(z,str) else "ok" for _,z in Z))
K0=gpt.keys
def mk(tf,tv,mf):
    def keys(e,r,v,q):
        d=gpt.keys(e,r,v,q); sp=e.get("sp",0); l=v==0 and sp==0; rr=v==e["V"]-1 and sp==2; vl=v==e["V"]-1; it=d["iter"]
        it=(it[0],it[1],it[2],l,it[4] if rr else 0,it[5]); t=d["tail"]; t=(t[0],t[1],t[2],vl if tv else rr, l if tf else v==0, t[5]); b=e.get("br") or 1; ss=it[1:]+((rr,rr and v==1),)
        return dict(sfirst=(1,*ss),srest=(1,*ss),mid=(e["G"],b,r==0 and (l if mf else v==0)),iter=it,tail=t+(b,),nxt=d["nxt"])
    return keys
for h in [(a,b,c) for a in (0,1) for b in (0,1) for c in (0,1)]:
    gp16.keys=mk(*h); C=collections.Counter(); ex={}
    for e,z in Z:
        try: ok=gpt.opened(gp16.gen(B,e))==gpt.opened(e["tree"])
        except KeyError as x: ok=str(x)[:30]
        C[e["sp"],ok]+=1
    print("flags tail-first/last/mid",h,dict(C))
