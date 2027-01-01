from iol import *; from xb1 import samples
A=[v for v in pickle.load(open("/dev/shm/hailo_swarm/m2/ios.pkl","rb"))]
seen=collections.Counter()
for v in A:
    P=[(sorted(u for u in U["IN"]),sorted(U["OUT"])) for nm,c,w,U,ED,B,_ in samples(v["n"])]
    k=(len(v["order"]),v["order"][6] if len(v["order"])==17 else 0,v["cls"][0],str(P)); seen[k]+=1
    if seen[k]>1: continue
    R=v["R"]; d=[]
    for h in range(4): d.append(" ".join("%x>%x"%(R[a],a-0x29040000-0x4000*h>>2) for a in range(0x29040000+0x4000*h,0x29040000+0x4000*h+0x98,4) if R[a]!=0x3f))
    print(len(v["order"]),"%x"%k[1],"cl",v["cls"][0],"in/out",P,"|",*d,sep=" / ")
