import sys,traceback; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import owncc,front,legal,layers as LY
n=front.load(A[0]); x=n.L["conv2"]; print(x.bits,x.op,x.k,x.s,x.groups,x.inp,x.wo,x.w,"GLUE",legal.GLUE)
try:
    q=legal.splitw(x,int(A[1])); print([(y.name,y.w,y.wo,y.sd) for y in q if y.op!="glue"])
    for y in q[:3]:
        I=[dict(n=8,p=False,f="cons",b=2,u=20*64,S=20*64,host=False,need=8)]
        for cy,m,v in LY.variants(y)[:40] if isinstance(LY.variants(y),list) else list(LY.variants(y))[:40]:
            O=[dict(n=8,p=False,f="cons",b=2,u=1,S=LY.stride(y,False,m,v),host=False,need=8)]; O[0]["u"]=O[0]["S"]; c=LY.cost(y,I,O,m,v)
            if c[0] or v[0]=="r1": print(y.name,m,v,c)
except Exception: traceback.print_exc()
c=owncc.C(n,want={"conv2":"w"+A[1]}); print("why",c.why)
