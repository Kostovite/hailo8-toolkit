"""sdtest2.py K S OLD.pkl : generator of whole pictures + strip rule against stock's strips; probes in OLD.pkl were used to find the rule, the others were not"""
import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import canon as CN, lib2, gp16, gpt, collections, pickle
k,s=int(A[0]),int(A[1]); old=set(pickle.load(open(A[2],"rb"))); B=lib2.lib("conv",k,s,0)["B"]
for fu,nm in ((0,"whole"),(2,"strips")):
    try: L=CN.fam("conv",k,s,fu)
    except Exception as x: print(nm,"fam",repr(x)[:200]); continue
    C=collections.Counter(); bad=[]; P=collections.defaultdict(set)
    for e in L:
        g=("old" if e["r"]["probe"] in old else "NEW") if fu else "all"
        try: ok=gpt.opened(gp16.gen(B,e))==gpt.opened(e["tree"])
        except KeyError as x: ok=str(x)[:40]
        C[g,e["sp"] if fu else "-",ok]+=1; P[g].add(e["r"]["probe"])
        if ok is not True: bad.append((e["r"]["probe"],e["sp"],ok,[e[z] for z in ("h","w","c","o","V","G","R","nsc")]))
    print(nm,len(L),"probes",{g:len(p) for g,p in P.items()}); [print("  ",q,n) for q,n in sorted(C.items(),key=str)]; [print("   bad",b) for b in bad[:12]]
