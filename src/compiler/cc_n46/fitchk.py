"""fitchk.py NET..: does the net fit one context? prints time, result, unit counts per budget"""
import sys; A = sys.argv[1:]; import owncc, front, time, json, os
for n in A:
    t = time.time(); r = {}
    try: c = owncc.C(front.load(f"{owncc.HERE}/../bench/har/{n}.har")); i = c.compile(f"/dev/shm/hailo_swarm/m2/m/{n}.hef"); i.pop("var"); r = i
    except BaseException as e: r = dict(error=repr(e)[:260])
    print(json.dumps(dict(net=n, t=round(time.time() - t), **r)), flush=True)
