"""regression: generator with the strip rule against the old one, on whole-picture forms (own books, no stock rows needed)"""
import sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import lib2, gp16, gpt, collections, importlib.util, importlib.machinery
sp=importlib.util.spec_from_loader("gp16o",importlib.machinery.SourceFileLoader("gp16o","gp16_m9.py.txt")); o=importlib.util.module_from_spec(sp); sp.loader.exec_module(o)
C=collections.Counter()
for s in (1,2):
    B=lib2.lib("conv",3,s,0)["B"]
    for h in (8,20,21):
        for w in (4,8,12,24,30,40):
            for c in (8,24,64):
                for G in (1,2,4,6):
                    for R in (1,2):
                        for nsc in (1,2,8):
                            e=dict(h=h,w=w,c=c,o=32,ho=-(-h//s),V=-(-(-(-w//s))//4),G=G,R=R,nsc=nsc,fu=0,fr=0,br=1,sp=0,s=s)
                            def g(m):
                                try: return repr(m.gen(B,e))
                                except KeyError as x: return "refused "+str(x)
                            a,b=g(o),g(gp16); C[s,"same" if a==b else "DIFF","refused" if a.startswith("ref") else "written"]+=1
print(dict(C))
