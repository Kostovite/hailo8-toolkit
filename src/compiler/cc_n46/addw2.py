from num import *
from lib import samples_of
def ewb(P): e=np.asarray(P["kernel"]).reshape(2,-1).astype(np.uint8); return b"".join(bytes([e[0,i]]*8+[e[1,i]]*8) for i in range(e.shape[1]))
C=collections.Counter(); n=0
for op in ("ew_add",):
  for e,q,I,O,r in samples_of(op,1,1,False):
    P=par(r["probe"])[r["name"]]; w=r["WT"][0] or b""; b=np.asarray(P["bias"]).reshape(-1); x=ewb(P); y=r["wblk"][0] or b""; C["wblk", y[:len(x)]==x and not any(y[len(x):]) or y.endswith(x) and not any(y[:-len(x)]), len(y)-len(x), "scalar",r["L"][0xd000][4]==0]+=1; C["wt nonzero",any(w),"bias",bool(np.any(b))]+=1
    if any(w) and n<3: n+=1; print(r["probe"],e["o"],len(w),b[:4],[(i,np.frombuffer(w,"<i2")[i]) for i in np.nonzero(np.frombuffer(w,"<i2"))[0][:12]])
print(C)
