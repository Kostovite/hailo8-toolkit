from inl import *
C=collections.Counter()
for r in rows(refresh=False):
    if not r.get("PROG"): continue
    cc=r["L"][0xcc]; big=sum(1 for x in cc if x)>8
    for f in fl(r["PROG"]): C[big,f["sig"][0]&3,f["sig"][1]&3]+=1
print(C)
