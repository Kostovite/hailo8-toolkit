import sys; from mcregs import *
import glob
for f in sys.argv[1:]:
    R,l,g=ctxregs(f)
    if len(R)<2: continue
    print("##",os.path.basename(f))
    for i,(r,cx) in enumerate(zip(R,g.contexts)):
        for e in edges(cx): print("  ",i,*e[:-1]) if e[1]!="host" and (e[12]==2 or e[3][1]%8 or e[3][2]%8 or e[1]=="ddr") else 0
