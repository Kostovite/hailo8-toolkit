from pt import *
A=collections.defaultdict(collections.Counter); B=collections.defaultdict(collections.Counter)
for r in rows(refresh=False):
    if not r.get("PROG"): continue
    p=r["PROG"]; R=[isa.fields(p[i:i+16]) for i in range(0,len(p),16)]
    for j,f in enumerate(R):
        if f["beg"]: B[f["n"]-1][f["load"]]+=1; A[r["hn"]["type"]][(f["load"],f["n"]-1&1)]+=1
print({k:dict(v) for k,v in sorted(B.items())[:40]}); print(dict(A))
