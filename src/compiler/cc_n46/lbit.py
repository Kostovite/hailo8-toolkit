from pt import *
C=collections.Counter(); D=collections.Counter(); E=collections.Counter(); ex={}
for r in rows(refresh=False):
    if not r.get("PROG"): continue
    p=r["PROG"]; R=[isa.fields(p[i:i+16]) for i in range(0,len(p),16)]
    st=[]
    for j,f in enumerate(R):
        k=("beg" if f["beg"] else "", f["load"], (f["n"]-1)&1); C[k]+=1
        if f["beg"]: st.append(f["ctr"]); D["ctr=depth+0" if f["ctr"]==len(st) else "ctr other"]+=1; ex.setdefault(f["ctr"]==len(st),(r["probe"],r["name"],j))
        else: D["plain ctr=depth" if f["ctr"]==len(st) else "plain other"]+=1
        E["beg%d end%d end2%d"%(f["beg"],f["end"],f["end2"])]+=1
        for _ in range(f["end"]+f["end2"]):
            if st: st.pop()
            else: E["underflow last%d"%(len(R)-j)]+=1
    if st: E["open"]+=1
print(C);print(D);print(E);print(ex)
