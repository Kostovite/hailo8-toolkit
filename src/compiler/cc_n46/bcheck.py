"""bcheck.py OUT.jsonl: can_compile + place + emit (no chip) for every bench net"""
import sys, glob, os, json, time; A = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__))
from multiprocessing import Pool
def one(f):
    import owncc, front; n = os.path.basename(f)[:-4]; t = time.time(); o = f"/dev/shm/hailo_swarm/m2/t/b_{n}.hef"
    try: i = owncc.C(front.load(f)).compile(o); return dict(name=n, ok=1, t=round(time.time() - t, 1), sc=i["sc"], layers=i["layers"], est=i["est_fps"])
    except front.Unsupported as e: return dict(name=n, ok=0, why=str(e))
    except Exception as e: return dict(name=n, ok=-1, why=repr(e)[:300])
if __name__ == "__main__":
    os.makedirs("/dev/shm/hailo_swarm/m2/t", exist_ok=True)
    with Pool(4) as p, open(A[0], "w") as w:
        for r in p.imap_unordered(one, sorted(glob.glob(HERE + "/../bench/har/*.har"))): w.write(json.dumps(r) + "\n"); w.flush()
