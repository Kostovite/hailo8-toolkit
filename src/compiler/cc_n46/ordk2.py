from ordk import *
for r in rows(refresh=False):
    if f"{r['probe']}/{r['name']}" in sys.argv[1:]:
        L=look(r)
        for l in L[:3]:
            q=[(z if isinstance(z,tuple) else z) for z in l]; out=[]; 
            # compress: runs of same (y,x,i) -> list of groups
            for z in q:
                k,g=(z[:3],z[3]) if isinstance(z,tuple) else (z,"")
                if out and out[-1][0]==k: out[-1][1].append(g)
                else: out.append([k,[g]])
            f=lambda k:("%d%d.%d"%k if isinstance(k,tuple) else k); print(r["probe"],r["name"],len(out)," ".join(f(k)+":"+(",".join(map(str,g)) if g[0]!="" else "x%d"%len(g)) for k,g in out if True)[:700]," ... "," ".join(f(k)+":"+",".join(map(str,g)) for k,g in out[-12:]))
