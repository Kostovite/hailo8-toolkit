"""fr40.py HAR HEF [frames..]: chip against exact engine with many different frames in one run (hangs of the flow control only show after 255 rows)"""
import sys, os; A = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, HERE + "/lay"]; import numpy as np; from ocrun import chip; sys.path.insert(0, HERE + "/../verify"); from hailo_verify import capture; from hailo_verify.core import load_inputs, get_model
def frames(har, hef, N=(1, 40), dev=os.environ.get("DEV", "0000:02:00.0")):
    q = capture.har_params(har); x, _ = load_inputs(capture.har_hn(har), q, None, 2); m = get_model(har, x, "/dev/shm/hailo_swarm/m2/vc"); xi = {k: m.quantize_input(k, v)[0].astype(np.int64) for k, v in x.items()}
    from hailo_verify.core import compare; e = [m.run({k: v[i:i + 1] for k, v in xi.items()}, "cpu") for i in range(2)]; e = {k: np.concatenate([a[k] for a in e]) for k in e[0]}; out = []
    for n in N:
        ix = np.arange(n) % 2; o = chip(hef, {k: v[ix] for k, v in xi.items()}, dev, ms=4000); out.append((n, o[:40] if isinstance(o, str) else [round(float(z["exact"]), 5) for z in compare(m, {k: v[ix] for k, v in e.items()}, o)]))
        if isinstance(o, str): break
    return out
if __name__ == "__main__": print(os.path.basename(os.path.dirname(A[1])) + "/" + os.path.basename(A[1]), frames(A[0], A[1], [int(z) for z in A[2:]] or (1, 40)), flush=True)
