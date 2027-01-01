import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import canon as CN, lib2, gp16, gpt, collections
L=CN.fam("conv",3,2,2); B=lib2.lib("conv",3,2,0)["B"]; op=gpt.opened; D=collections.defaultdict(set); n=0; print("s field",{e.get("s") for e in L},"k",{e.get("k") for e in L})
def sh(p): return " ".join(f"{x[0][0]}{x[1]}:{'/'.join(hex(z) for z in x[2]) if x[0]=='r' else '['+sh(x[2])+']'}" for x in p)
for e in L:
    pro,cells=gp16.cut(e); V=e["V"]
    for r,v,q,ph,nx in cells:
        if v!=V-1 or r not in (0,3): continue
        ky=gp16.keys(e,r,v,q)
        try: m=gp16.look(B,"tail",ky["tail"])
        except KeyError as x: continue
        D[e["sp"],op(ph[4])==op(m),ky["tail"],r==0].add((e["r"]["probe"],V,e["W"],e["c"],sh(ph[4]),sh(m)))
for q,c in sorted(D.items(),key=str)[:60]:
    a=sorted(c)[0]; print(q,len({x[4] for x in c}),{x[:4] for x in list(c)[:3]}); 
    if not q[1] and n<3: n+=1; print("   stock",a[4]); print("   ours ",a[5])
