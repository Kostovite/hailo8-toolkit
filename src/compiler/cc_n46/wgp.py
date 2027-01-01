import pickle,collections
W=pickle.load(open('/dev/shm/hailo_swarm/m2/wg.pkl','rb'))
for k,L in W.items():
    if k[0]!='conv':continue
    D=collections.defaultdict(set)
    for od,G,n,O8,C8,W8,w,c,p,nm in L:D[(od,G)].add((n,O8))
    print(k);[print('  ',a,sorted(b)) for a,b in sorted(D.items())]
