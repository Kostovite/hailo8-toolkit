from num import *
r=next(r for r in rows(refresh=False) if r["probe"]==sys.argv[1] and r["name"]==sys.argv[2]); P=par(r["probe"])[r["name"]]; print(P["kernel"].shape, P["bias"][:8]); x=r["WT"][0]; k=len(x)-len(x.lstrip(b"\0")); print(k); print(np.frombuffer(x[k//64*64:],np.int8).reshape(-1,16)[:24]); print(np.asarray(P["kernel"]).reshape(-1)[:40])
