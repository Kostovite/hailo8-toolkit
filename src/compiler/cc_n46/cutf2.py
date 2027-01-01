"""cutfast.py CHIP NET LAYER.. : the net cut after each LAYER (own compiler), chip against our exact engine: finds the first wrong layer without Hailo's simulator"""
import sys,os,collections,numpy as np; A=sys.argv[1:]; sys.path[:0]=[os.getcwd()+"/lay",os.getcwd()]
import owncc,front; from ocrun import chip
import layers; FORCE=eval(os.environ.get("FORCE","{}")); _v=layers.variants   # FORCE={layer:(units,passes)}
def variants(x):
    f=FORCE.get(x.name) if x.op=="conv" else None
    for q in _v(x):
        if not f or (q[1],q[2][1])==f[:2] and (len(f)<3 or q[2][0]==f[2]): yield q
layers.variants=variants
H=os.environ["H"]; har=H+f"/turbo/bench/har/{A[1]}.har"; keepm={k:sys.modules.pop(k,None) for k in("plan","quant","graph")}; sys.path[:0]=[H+"/turbo/ownquant",H+"/turbo/bench"]
import plan as PL
net=PL.load_har(har); i=net.ends("input_layer")[0]; y=net.L[i]; X=np.random.default_rng(1).integers(0,256,(2,y.ho,y.wo,y.o),dtype=np.uint8); T=PL.run(net,X,keep=tuple(A[2:]))
sys.path[:]=sys.path[2:]
for k,v in keepm.items():
    sys.modules.pop(k,None)
    if v is not None: sys.modules[k]=v
print("engine keys",list(T)[:12],flush=True)
for l in A[2:]:
    N=front.load(har); up=set(); st=[l]
    while st:
        k=st.pop()
        if k not in up: up.add(k); st+=N.L[k].inp
    z=N.L[l]; o=N.L[N.outputs[0]]; c=front.L_(**dict(o.__dict__,name="cut_out",inp=[l],h=z.ho,w=z.wo,c=z.o,ho=z.ho,wo=z.wo,o=z.o,cs=[z.o],bits=z.bits))
    N.L=collections.OrderedDict([(k,v) for k,v in N.L.items() if k in up]+[("cut_out",c)]); N.outputs=["cut_out"]
    for k,v in N.L.items():
        if hasattr(v,"out"): v.out=[q for q,w in N.L.items() if k in w.inp]
    f=f"{os.environ['LAB']}/hyb/cut_{l}_{os.environ.get('TAG','')}.hef"
    want={k:v for k,v in eval(os.environ.get("WANT","{}")).items() if k.split(":")[0] in N.L}   # the forms of a given plan
    try: inf=owncc.C(N,want=want).compile(f)
    except front.Unsupported as x: print(l,"refused",str(x)[:120],flush=True); continue
    r=chip(f,{i:X},"0000:%s:00.0"%A[0]) 
    if isinstance(r,str): print(l,r[:90],flush=True); continue
    r=np.asarray(next(iter(r.values()))).astype(int); e=np.asarray(T[l]).astype(int); d=r.reshape(e.shape)!=e
    print("slowest",inf.get("bottleneck"),l,e.shape,"wrong",int(d.sum()),"of",d.size,{k:(v[0][0],*v[0][1]) for k,v in inf["var"].items() if k.split("__")[0]==l},"rows",np.unique(np.argwhere(d)[:,1])[:12].tolist() if d.any() else "","channels",np.unique(np.argwhere(d)[:,-1])[:12].tolist() if d.any() else "",flush=True)
