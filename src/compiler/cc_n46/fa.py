import sys,os,json,re,subprocess; sys.path[:0]=[".","lay"]; import speed,fr40
n=sys.argv[1]; h=f"../bench/har/{n}.har"; f=f"/dev/shm/hailo_swarm/m2/f/{n}.hef"
def fps(p):
    for d in ("0000:02:00.0","0000:02:00.0"):
        r=subprocess.run(["timeout","40","hailortcli","run",p,"-m","hw_only","-t","4","-s",d],capture_output=True,text=True,cwd="/dev/shm/hailo_swarm/m2/f"); m=re.search(r"FPS:\s*([\d.]+)",r.stdout+r.stderr)
        if m: return float(m[1])
    return (r.stdout+r.stderr)[-160:]
try: i=speed.fast(h,f); e=fr40.frames(h,f,(1,40)); print(json.dumps(dict(name=n,clusters=i["clusters"],sc=i["sc"],layers=i["layers"],bottleneck=i["bottleneck"],est=i["est_fps"],exact=e,search=i.get("search"),want=i.get("want"),fps=fps(f),stock=fps(os.path.abspath("../bench/hef_stock")+f"/{n}.hef") if os.path.exists(f"../bench/hef_stock/{n}.hef") else None)))
except BaseException as e: print(json.dumps(dict(name=n,error=repr(e)[:300])))
