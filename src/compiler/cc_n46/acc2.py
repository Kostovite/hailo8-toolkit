"""acc2.py SEED: like owncc_accept/own.py, with adds fused into convs, concats of 3-5 inputs, wide convs (coverage beyond the first acceptance test)"""
import sys,os,json,subprocess,time,shutil
import numpy as np,onnx
T="/mnt/storage/lib_project/models/Hailo_model/hailo_re/turbo";sys.path.insert(0,T+"/verify")
from onnx import TensorProto as P,helper as oh,numpy_helper as nh
def net(seed,path):
    r=np.random.default_rng(90000+seed);N=[];I=[];desc=[];c=int(r.choice([3,8,16,24]));h=int(r.integers(12,50));w=int(r.integers(12,72));s0=(h,w,c);k=[0]
    def cst(a):k[0]+=1;n=f"w{k[0]}";I.append(nh.from_array(a.astype(np.float32),n));return n
    def op(t,i,**a):k[0]+=1;o=f"t{k[0]}";N.append(oh.make_node(t,i,[o],**a));return o
    def conv(x,ci,co,kk,s=1,g=1,act="Relu"):
        W=r.normal(0,1.3/np.sqrt(ci//g*kk*kk),(co,ci//g,kk,kk));p=kk//2
        y=op("Conv",[x,cst(W),cst(r.normal(0,.2,co))],kernel_shape=[kk,kk],pads=[p]*4,strides=[s,s],group=g)
        return op("Mul",[y,op("Sigmoid",[y])]) if act=="silu" else op("Relu",[y])
    x="x";co=int(r.choice([16,24,32,48]));x=conv(x,c,co,int(r.choice([1,3])));c=co;desc.append(f"in{s0} c{co}")
    for _ in range(int(r.integers(1,5))):
        t=r.choice(["c1","c3","c3s2","dw","max","res","cat","fa1","fa3","catn","wide"],p=[.04,.08,.08,.05,.03,.04,.03,.2,.2,.15,.1]);a="silu" if r.random()<.2 else "Relu"
        if t in("c3s2","max") and min(h,w)<16:t="c1"
        o=int(r.choice([16,24,32,40,64]))
        if t=="c1":x=conv(x,c,o,1,act=a);c=o
        elif t=="c3":x=conv(x,c,o,3,act=a);c=o
        elif t=="c3s2":x=conv(x,c,o,3,2,act=a);c=o;h=(h+1)//2;w=(w+1)//2
        elif t=="dw":x=conv(x,c,c,3,g=c)
        elif t=="max":x=op("MaxPool",[x],kernel_shape=[2,2],strides=[2,2]);h//=2;w//=2
        elif t=="res":x=op("Relu",[op("Add",[x,conv(x,c,c,1)])])
        elif t in("fa1","fa3"):
            k_=int(t[2]);y=conv(x,c,int(r.choice([16,24,32])),int(r.choice([1,3])));z=int(next(q.dims[0] for q in I if q.name==N[-2].input[1]));W=r.normal(0,1.3/np.sqrt(z*k_*k_),(c,z,k_,k_));y=op("Conv",[y,cst(W),cst(r.normal(0,.2,c))],kernel_shape=[k_,k_],pads=[k_//2]*4);x=op("Add",[x,y]);x=op("Relu",[x]) if r.random()<.6 else x
        elif t=="catn":n_=int(r.integers(3,6));q_=[conv(x,c,int(r.choice([8,16,20,24])),int(r.choice([1,3]))) for _ in range(n_)];c=sum(int(next(a.dims[0] for a in I if a.name==b.input[1])) for b in N if b.op_type=="Conv" and any(d.op_type=="Relu" and d.input[0]==b.output[0] and d.output[0] in q_ for d in N));x=op("Concat",q_,axis=1)
        elif t=="wide":o=int(r.choice([128,192,256]));x=conv(x,c,o,3);x=conv(x,o,32,1);c=32
        elif t=="cat":y=conv(x,c,16,1);z=conv(x,c,16,3);x=op("Concat",[y,z],axis=1);c=32
        desc.append(f"{t}{o if t[0]=='c' and t!='cat' else ''}{'~' if a=='silu' else ''}")
    x=conv(x,c,16,1);N[-1].output[0]="y"
    m=oh.make_model(oh.make_graph(N,"g",[oh.make_tensor_value_info("x",P.FLOAT,[1,s0[2],s0[0],s0[1]])],[oh.make_tensor_value_info("y",P.FLOAT,[1,16,h,w])],I),opset_imports=[oh.make_opsetid("",17)]);m.ir_version=8;onnx.checker.check_model(m);onnx.save(m,path);return s0," ".join(desc)
def one(s):
    d=os.environ["TMPDIR"]+f"/n{s}";shutil.rmtree(d,1);os.makedirs(d);os.chdir(d);R=dict(seed=s)
    try:
        sh,R["net"]=net(s,"m.onnx");from hailo_sdk_client import ClientRunner;r=np.random.default_rng(s)
        q=ClientRunner(hw_arch="hailo8");q.translate_onnx_model("m.onnx","net");q.load_model_script("model_optimization_flavor(optimization_level=0, compression_level=0)\nmodel_optimization_config(calibration, batch_size=8, calibset_size=32)\n");q.optimize(r.normal(0,1,(32,*sh)).astype(np.float32));q.save_har("q.har")
        t=time.time();p=subprocess.run([sys.executable,T+"/owncc/owncc.py","compile","q.har","o.hef"],capture_output=True,text=True,env=dict(os.environ));R["sec"]=round(time.time()-t,1)
        if p.returncode or not os.path.exists("o.hef"):R["status"]="refused" if "Unsupported" in p.stderr else "crash";R["why"]=p.stderr.strip().splitlines()[-1][:230] if p.stderr.strip() else "?"
        else:
            from hailo_verify import verify
            for i in range(20):
                try:v=verify("q.har","o.hef",np.random.default_rng(s+5).normal(0,1,(3,*sh)).astype(np.float32),n=3,chip_device=["0000:02:00.0","0000:02:00.0"][i%2],locate=False);break
                except Exception as e:
                    if i==19 or not any(z in str(e) for z in("IN_USE","PHYSICAL","busy","in use")):raise
                    time.sleep(4)
            R["status"]=v.status;R["out"]=[(round(o["exact"],4),o["max"],o["values"]) for o in v.outputs]
    except BaseException as e:R["status"]="harness";R["why"]=f"{type(e).__name__} {e}"[:200]
    open(os.environ["TMPDIR"]+"/own.jsonl","a").write(json.dumps(R,default=str)+"\n");os.chdir("/");shutil.rmtree(d,1)
one(int(sys.argv[1]));os._exit(0)
