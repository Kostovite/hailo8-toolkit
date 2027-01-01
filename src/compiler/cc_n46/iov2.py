from iov import *; from lds import obs
C={k:v for k,v in allio().items()}
S=[]
for k,v in C.items():
    if len(v["cls"])!=1: continue
    try: o=obs(k)
    except Exception: continue
    L=(o["hn"] or {}).get("layers",{}); I=[x["output_shapes"][0] for x in L.values() if x["type"]=="input_layer"]; O=[x["input_shapes"][0] for x in L.values() if x["type"]=="output_layer"]
    v["I"]=I;v["O"]=O;v["n"]=k;S.append(v)
pickle.dump(S,open("/dev/shm/hailo_swarm/m2/ios.pkl","wb"))
print(len(S),collections.Counter((len(v["I"]),len(v["O"])) for v in S))
for pat in (0x20710000,0x20700000):
    A=[v for v in S if len(v["order"])==17 and v["order"][6]==pat]; print(hex(pat),len(A),collections.Counter((len(v["I"]),len(v["O"])) for v in A))
    V=collections.defaultdict(collections.Counter)
    for v in A:
        for a,w in v["R"].items(): V[a][w]+=1
    print(" vary:", " ".join("%x(%d)"%(a,len(c)) for a,c in sorted(V.items()) if len(c)>1 or sum(c.values())<len(A)))
B=[v for v in S if len(v["order"])!=17]; print("short",len(B),[(v["n"],v["I"],v["O"]) for v in B[:4]])
