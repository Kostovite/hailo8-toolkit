"""cutnet.py HAR LAYER ... : the net is cut after each LAYER (own compiler), run on the chip and compared with the exact engine: finds the first wrong layer"""
import sys, os, collections; A = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, HERE + "/lay"]; sys.argv = sys.argv[:1]
import owncc, front, numpy as np, layers as LY; from ocrun import chip; sys.path.insert(0, HERE + "/../verify"); from hailo_verify import capture; from hailo_verify.core import load_inputs, get_model
if "nol3" in A: A.remove("nol3"); o3 = LY.l3room; LY.l3room = lambda x, n, v: None if o3(x, n, v) is None else False
if "full" in A: A.remove("full"); owncc.MODES = [(False, "cons"), (False, "row")]
CC=[]; oc_=owncc.C.compile
def cp(s,*a,**k): CC.append(s); return oc_(s,*a,**k)
owncc.C.compile=cp
har = A[0]; q = capture.har_params(har); x, _ = load_inputs(capture.har_hn(har), q, None, 1); m = get_model(har, x, "/dev/shm/hailo_swarm/m2/vc"); xi = {k: m.quantize_input(k, v)[0].astype(np.int64)[:1] for k, v in x.items()}; T = m.run(xi, "cpu", keep="all"); T = {k.split("/")[-1]: v for k, v in T.items()}
for l in A[1:] or [k for k, y in front.load(har).L.items() if y.op not in ("input_layer", "output_layer")]:
    N = front.load(har); up = set(); st = [l]
    while st:
        k = st.pop()
        if k not in up: up.add(k); st += N.L[k].inp
    z = N.L[l]; o = N.L[N.outputs[0]]; y = front.L_(**dict(o.__dict__, name="cut_out", inp=[l], h=z.ho, w=z.wo, c=z.o, ho=z.ho, wo=z.wo, o=z.o, cs=[z.o], bits=z.bits)); N.L = collections.OrderedDict([(k, v) for k, v in N.L.items() if k in up] + [("cut_out", y)]); N.outputs = ["cut_out"]
    try: inf = owncc.C(N).compile(f"/dev/shm/hailo_swarm/m2/t/cut{os.getpid()}.hef")
    except front.Unsupported as e: print(z, "refused", str(e)[:120]); continue
    fn = f"/dev/shm/hailo_swarm/m2/t/cut{os.getpid()}.hef"; FR = []
    for nf in (1, 16):
        r = chip(fn, {k: np.repeat(v, nf, 0) for k, v in xi.items()}, "0000:02:00.0", ms=3000); FR.append(nf if not isinstance(r, str) else -nf)
        if isinstance(r, str): break
    print("frames", FR, "n", [(P["t"], P["a"], P["b"]["n"], P["b"]["need"]) for P in CC[-1].ports], flush=True); cl_=collections.OrderedDict()
    for k,v in CC[-1].cl.items(): cl_.setdefault(v,[]).append(k)
    CLS=list(cl_.values()); r = r if isinstance(r,str) else {k: v[-1:] for k,v in r.items()}
    if isinstance(r, str): print(CLS, z, r[:90],flush=True); continue
    r = np.asarray(next(iter(r.values()))).reshape(-1); e = np.asarray(T[l]); e = e.transpose(0, 2, 3, 1) if e.shape[1:] == (z.o, z.ho, z.wo) and not z.ho == z.wo == z.o else e; d = r == e.reshape(-1).astype(np.int64)
    if "map" in os.environ.get("CUT", ""): D = d.reshape(-1, z.ho, z.wo, z.o); print("rows", D.mean((0, 2, 3)).round(2)[:12], "cols/4", D.mean((0, 1, 3)).reshape(-1, 4).mean(1).round(2), "ch/4", D.mean((0, 1, 2))[: z.o // 4 * 4].reshape(-1, 4).mean(1).round(2))
    print(CLS, z, inf["var"].get(l), {k: v for k, v in inf["var"].items() if k.startswith(l + "__")}, "exact", round(float(d.mean()), 5), "" if d.all() else f"max |d| {int(np.abs(r - e.reshape(-1)).max())} by channel {[round(float(v), 2) for v in d.reshape(-1, z.o).mean(0)[:16]]}", flush=True)
