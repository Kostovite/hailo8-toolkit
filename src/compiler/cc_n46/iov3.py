from iov import *
S=pickle.load(open("/dev/shm/hailo_swarm/m2/ios.pkl","rb"))
def num(v): return {hex(a):w for a,w in v["R"].items()}
# classes by few-valued words per block
for blk in (0x20200000,0x20208000,0x20600000,0x20620000,0x20700000,0x20710000,0x30000000,0x20240000):
    size=0x8000 if blk>>16==0x2020 else 0x10000
    G=collections.defaultdict(list); V=collections.defaultdict(set)
    for v in S:
        for a,w in v["R"].items():
            if blk<=a<blk+size: V[a].add(w)
    few=[a for a in V if 1<len(V[a])<=3]
    for v in S: G[tuple(v["R"].get(a) for a in few), len([a for a in v["R"] if blk<=a<blk+size])].append(v)
    print(hex(blk),"classes",len(G),"words varying more:",[(hex(a-blk),len(V[a])) for a in sorted(V) if len(V[a])>3])
    for k,L in sorted(G.items(),key=lambda z:-len(z[1]))[:6]: print("    ",len(L),k[1],[(v["n"],v["I"][0][1:],v["O"][0][1:],v["cls"][0]) for v in L[:3]])
