"""go.py NET|HAR ...: compile, then chip against the exact engine at 1 and 40 frames; one JSON line each"""
import sys, os, json, time; A = sys.argv[1:]; import owncc, front, fr40, traceback
for n in A:
    f = n if "/" in n else f"../bench/har/{n}.har"; nm = os.path.basename(os.path.dirname(f)) if f.endswith("q.har") else os.path.basename(f)[:-4]; o = f"{os.environ.get('OWN_TMP', '/dev/shm/hailo_swarm/m2/t')}/{nm}.hef"; r = dict(name=nm); t = time.time()
    try:
        i = owncc.C(front.load(f)).compile(o); r.update(sc=i["sc"], clusters=i["clusters"], est=i["est_fps"], bn=i["bottleneck"], t=round(time.time() - t, 1)); r["frames"] = fr40.frames(f, o)
        r["exact"] = len(r["frames"]) == 2 and all(isinstance(z, list) and min(z) == 1 for _, z in r["frames"])
        if not os.environ.get("KEEP"): os.remove(o)
    except front.Unsupported as e: r["refused"] = str(e)[:400]
    except Exception as e: r["error"] = traceback.format_exc()[-500:]
    print(json.dumps(r), flush=True)
