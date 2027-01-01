from pt2 import *
mx=collections.Counter(); C=collections.Counter()
for r in rows(refresh=False):
    if not r.get("PROG"): continue
    p=r["PROG"]; R=[isa.fields(p[i:i+16]) for i in range(0,len(p),16)]; mx[len(R)]+=1; cc=r["L"][0xcc]; ops=[f["sig"][0] for f in R]; lab={o>>2 for o in ops if o&3==1}; ret=[j for j,o in enumerate(ops) if o==2]; ns=sum(1 for x in cc if x); C[(len(lab),"labels nonzero",ns,"max",max(lab,default=-1))]+=1
print("longest",sorted(mx)[-6:]); print(C.most_common(14)); print(collections.Counter(o&3 for o in ops))
for w in sys.argv[1:]:
    r=next(r for r in rows(refresh=False) if r["probe"]+"/"+r["name"]==w); p=r["PROG"]; R=[isa.fields(p[i:i+16]) for i in range(0,len(p),16)]; print(w,len(R),"cc",r["L"][0xcc]); print([(j,"call%d"%(f["sig"][0]>>2) if f["sig"][0]&3==1 else "ret" if f["sig"][0]==2 else hex(f["sig"][0])) for j,f in enumerate(R) if f["sig"][0]], "sync",[(j,f["sync"]) for j,f in enumerate(R) if f["sync"]])
