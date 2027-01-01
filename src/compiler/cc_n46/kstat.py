"""kstat.py: over all layers in data: which layer kinds, how many"""
from pcls import *
R=rows(); C=collections.Counter(); D2=collections.defaultdict(set)
for r in R:
    if not r["hn"] or r["hn"]["type"] in("input_layer","output_layer"): continue
    b=base(r); k=(r["hn"]["type"],b["k"],b["s"],len(r["hn"]["input"]),r["hn"].get("params",{}).get("activation"));C[k]+=1;D2[k].add(tuple(b.values()))
for k,n in C.most_common(): print(k,n,len(D2[k]))
