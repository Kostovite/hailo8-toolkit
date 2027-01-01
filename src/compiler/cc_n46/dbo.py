"""dbo.py HAR HEF [N]: where the outputs differ (rows, columns, channels), and whether rows are shifted"""
import sys; A = sys.argv[1:]; import fr40, numpy as np; from ocrun import chip; from hailo_verify import capture; from hailo_verify.core import load_inputs, get_model
q = capture.har_params(A[0]); x, _ = load_inputs(capture.har_hn(A[0]), q, None, 2); m = get_model(A[0], x, "/dev/shm/hailo_swarm/m2/vc"); xi = {k: m.quantize_input(k, v)[0].astype(np.int64) for k, v in x.items()}; e = m.run({k: v[:1] for k, v in xi.items()}, "cpu")
for rep in range(int(A[2]) if len(A) > 2 else 2):
    o = chip(A[1], {k: v[:1] for k, v in xi.items()}, ms=4000)
    if isinstance(o, str): print(o); continue
    for (a, u), (b, v) in zip(sorted(o.items(), key=lambda z: z[1].size), sorted(e.items(), key=lambda z: z[1].size)):
        u = u.reshape(v.shape)[0]; v = v[0]; d = u != v; print(rep, a, b, v.shape, "wrong rows", int(d.any((1, 2)).sum()), "first", np.argwhere(d)[:2].tolist(), "all", round(1 - d.mean(), 4), "head", u[0, 0, :6], v[0, 0, :6], "found shifts", [(r) for r in range(v.shape[0]) if (u[0] == v[r]).mean() > .5][:3])
