from iol import *
S=data(); C=collections.defaultdict(list)
for d,q,v in S: C[("12" if len(v["order"])==12 else hex(v["order"][6])),d["ic"]%8,].append((d["ih"],d["iw"],d["ic"],d["oh"],d["ow"],d["oc"]))
for k,v in sorted(C.items()): print(k,len(v),v[:5])
print("stride out: ou8 -> 0x4000?"); print(sorted({(d["ou8"],d["oh"],v["R"][0x202004e4]==0x4000, v["R"][0x30000000+0xc8]) for d,q,v in S if len(v["order"])==12}))
A=[s for s in S if len(s[2]["order"])==12]; r=[a for a in A[0][2]["R"] if len({s[2]["R"][a] for s in A})>1]; print(len(r),"varying")
