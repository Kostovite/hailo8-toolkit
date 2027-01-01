from iol import *
A=[v for v in pickle.load(open("/dev/shm/hailo_swarm/m2/ios.pkl","rb")) if len(v["order"])==12]
def sk(v): return tuple(re.sub(r"\d+","#",x) if x.startswith(("enable_seq","wait_for_seq","allow","ccw")) else x for x in v["sk"])
def rl(t):
    o=[]
    for x in t:
        if o and o[-1][0]==x: o[-1][1]+=1
        else: o.append([x,1])
    return o
C=collections.Counter(tuple(x for x,_ in rl(sk(v))) for v in A); print(len(C)); [print(n,"\n   ".join(k)) for k,n in C.most_common(2)]
print(collections.Counter(tuple(x for x in v["sk"] if x.startswith(("allow","enable_seq")))+(v["cls"][0],) for v in A).most_common(12))
print([ (n, [x for x,_ in rl(k)][:0]) for k,n in list(C.items())[:0]])
