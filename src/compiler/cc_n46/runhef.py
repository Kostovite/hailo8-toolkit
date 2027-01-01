"""runhef.py OUT.npz HEF...: run every HEF on the chip with the same random uint8 input (seed 7, 4 images), save raw uint8 outputs. env DEV = PCI id"""
import sys, os, numpy as np
if __name__ == "__main__": O, A = sys.argv[1], sys.argv[2:]
else: A = sys.argv[1:]
sys.argv = sys.argv[:1]
from hailo_platform import HEF, ConfigureParams, FormatType, HailoStreamInterface, InferVStreams, InputVStreamParams, OutputVStreamParams, VDevice
def run(hefs, dev=None, tries=40, **kw):
    """waits while a chip is used by somebody else (both chips are tried in turn)"""
    import time
    D = [os.environ.get("DEV", "0000:02:00.0")]; D += [x for x in ("0000:02:00.0", "0000:02:00.0") if x not in D]
    for t in range(tries):
        try: return run1(hefs, dev or D[t % 2], **kw)
        except Exception as e:
            if "73" not in str(e) and "74" not in str(e) or t == tries - 1: raise
            time.sleep(3)
def run1(hefs, dev=os.environ.get("DEV", "0000:02:00.0"), n=4, inp=None, fmt=FormatType.UINT8):
    p = VDevice.create_params(); p.device_ids = [dev]; R = {}
    with VDevice(p) as vd:
        for f in hefs:
            try:
                h = HEF(f); ng = vd.configure(h, ConfigureParams.create_from_hef(h, interface=HailoStreamInterface.PCIe))[0]; X = {i.name: (inp[i.name] if inp else np.random.default_rng(7).integers(0, 256, (n,) + tuple(i.shape), dtype=np.uint8)) for i in h.get_input_vstream_infos()}
                with ng.activate(ng.create_params()), InferVStreams(ng, InputVStreamParams.make(ng, format_type=fmt, timeout_ms=5000), OutputVStreamParams.make(ng, format_type=fmt, timeout_ms=5000)) as pipe: R[f] = {k: np.asarray(v) for k, v in pipe.infer(X).items()}
            except Exception as e: R[f] = repr(e)[:150]
    return R
if __name__ == "__main__":
    R = run(A); ref = None
    for f in A:
        r = R[f]
        if isinstance(r, str): print(os.path.basename(f), "FAILED", r); continue
        y = np.concatenate([v.reshape(-1) for v in r.values()]); ref = y if ref is None else ref; print(os.path.basename(f), y.shape, "distinct", len(np.unique(y)), "equal to first %.4f%%" % (100 * (y == ref).mean()) if y.shape == ref.shape else "shape differs")
