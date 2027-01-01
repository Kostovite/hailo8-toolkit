"""verify.py [ctl] HAR...: compile with owncc, run on the chip, compare every output integer with the exact engine (hailo_verify). ctl = also a control HEF with one loop counter lowered, must differ. n=IMAGES"""
import sys, os, json, time; ARGS = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, HERE + "/lay"]; os.environ.setdefault("HAILORT_LOGGER_PATH", "NONE")
import owncc, front, numpy as np, struct; sys.path.insert(0, HERE + "/../verify"); from hailo_verify import capture; from hailo_verify.core import load_inputs, get_model, compare; import runhef
TD = "/dev/shm/hailo_swarm/m2/t"; os.makedirs(TD, exist_ok=True); VC = "/dev/shm/hailo_swarm/m2/vc"; os.makedirs(VC, exist_ok=True)
from ocrun import chip
def control(X, U, ED):
    """one slope of every activation unit is halved: every output with data must change"""
    for a in U["APU"]:
        w = list(X["APU", a]); w[10:19] = [(v & ~0xfff) | (v & 0xfff) // 2 for v in w[10:19]]; X["APU", a] = w
def run(har, ctl=False, n=4, dev="0000:02:00.0", **kw):
    nm = os.path.basename(os.path.dirname(har)) if har.endswith("/q.har") else os.path.basename(har)[:-4]; f = f"{TD}/{nm}.hef"
    try: net = front.load(har); c = owncc.C(net); info = c.compile(f, **kw)
    except front.Unsupported as e: return dict(name=nm, refused=str(e)[:300])
    q = capture.har_params(har); x, _ = load_inputs(capture.har_hn(har), q, None, n); m = get_model(har, x, VC); xi = {k: m.quantize_input(k, v)[0].astype(np.int64) for k, v in x.items()}; eng = {}
    for i in range(n):
        for k, v in m.run({k: v[i:i + 1] for k, v in xi.items()}, "cpu").items(): eng.setdefault(k, []).append(v)
    eng = {k: np.concatenate(v) for k, v in eng.items()}; r = dict(name=nm, **info)
    def test(f):
        for d in (dev, "0000:02:00.0"):
            o = chip(f, {k: np.concatenate([v] * (40 // n)) for k, v in xi.items()}, d)   # 40 frames: faults of the flow control stop a net only after 255 rows
            if o != "chip busy": break
        return o if isinstance(o, str) else [round(float(z["exact"]), 6) for z in compare(m, {k: np.concatenate([v] * (40 // n)) for k, v in eng.items()}, o)]
    r["exact"] = test(f); r["distinct"] = [int(len(np.unique(v))) for v in eng.values()]
    if ctl: c2 = owncc.C(net); c2.compile(f + "c", bad={k: control for k in set(c.cl.values())}, **kw); r["control"] = test(f + "c"); os.remove(f + "c")
    return r
if __name__ == "__main__":
    A = ARGS
    for h in [a for a in A if a.endswith(".har")]:
        try: r = run(h, "ctl" in A)
        except Exception as e: import traceback; r = dict(name=h[-60:], error=traceback.format_exc()[-600:])
        r.pop("var", None) if "v" not in A else 0; print(json.dumps(r), flush=True); open(HERE + "/data/verify.jsonl", "a").write(json.dumps(r) + "\n")
