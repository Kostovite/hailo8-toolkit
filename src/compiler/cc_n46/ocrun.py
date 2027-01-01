"""chiprun.py: run a HEF on one chip with raw integer data (copy of the function in owncc_layers/chipt.py)"""
import time, numpy as np
import shutil
import os, sys, signal, subprocess, tempfile
def match(name, layers):
    """stream name of the file -> layer name of the net (split layers carry suffixes such as _sdc or _defuse_..)"""
    import re
    if name in layers: return name
    short = {n.split("/")[-1]: n for n in layers}; s = name.split("/")[-1]
    while s:
        if s in short: return short[s]
        t = re.sub(r"(_sdc|_dc|_sd\d+|_d\d+|_defuse\w*|_fs|_\d+)$", "", s)
        if t == s: return None
        s = t
DEVS = tuple((os.environ.get("OWN_DEVS") or "0000:02:00.0").split(","))   # chips to use; until 26 Dec this line was fixed to 02:00.0 and OWN_DEVS was ignored
def chip1(hef_path, xi, dev, ms):
    """in the child: takes the first free chip, dev first"""
    from hailo_platform import HEF, ConfigureParams, FormatType, HailoStreamInterface, InferVStreams, InputVStreamParams, OutputVStreamParams, VDevice
    import fcntl; q = open(f"/dev/shm/hailo_queue_{dev.replace(':', '_')}", "a"); fcntl.flock(q, fcntl.LOCK_EX)   # one process at a time asks for the chip: 30 of them polling the driver blocked each other for minutes. Free again when this child ends
    for t in range(1500):
        try:
            p = VDevice.create_params(); p.device_ids = [dev]
            with VDevice(p) as vd:
                signal.alarm(20 + 4 * ms // 1000)   # a stuck run ends this child only
                h = HEF(hef_path); cp = ConfigureParams.create_from_hef(h, interface=HailoStreamInterface.PCIe); [setattr(z, "batch_size", int(os.environ["OWN_BATCH"])) for z in cp.values() if os.environ.get("OWN_BATCH")]; ng = vd.configure(h, cp)[0]; feed = {}
                for i in h.get_input_vstream_infos(): a = np.asarray(xi[match(i.name, xi) or next(iter(xi))]); feed[i.name] = np.ascontiguousarray(a.reshape((-1,) + tuple(i.shape)).astype(np.uint16 if "16" in str(i.format.type) else np.uint8))
                fi = {i.name: FormatType.UINT16 if "16" in str(i.format.type) else FormatType.UINT8 for i in h.get_input_vstream_infos()}; fo = {i.name: FormatType.UINT16 if "16" in str(i.format.type) else FormatType.UINT8 for i in h.get_output_vstream_infos()}
                ip = InputVStreamParams.make(ng, timeout_ms=ms); op = OutputVStreamParams.make(ng, timeout_ms=ms)
                for k in ip: ip[k].user_buffer_format.type = fi[k]
                for k in op: op[k].user_buffer_format.type = fo[k]
                with ng.activate(ng.create_params()), InferVStreams(ng, ip, op) as pipe: return {k: np.asarray(v).astype(np.int64) for k, v in pipe.infer(feed).items()}
        except Exception as e:
            if "PHYSICAL_DEVICES" in repr(e) or "IN_USE" in repr(e).upper() or "NOT_ENOUGH" in repr(e).upper(): time.sleep(.2); continue   # shared chip: short polls find the gaps between the runs of others
            return repr(e)[:160]
    return "chip busy"
def chip(hef_path, xi, dev=DEVS[0], ms=8000):
    """run in a child process with a hard time limit -> {output: array} or a text with the reason; no reset of a chip, ever"""
    d = tempfile.mkdtemp(prefix="ch", dir=os.environ.get("OWN_TMP", "/dev/shm/hailo_swarm/m2/t"))
    try:
        np.savez(d + "/i.npz", **{k.replace("/", "|"): v for k, v in xi.items()})
        try: r = subprocess.run([sys.executable, os.path.abspath(__file__), hef_path, d, dev, str(ms)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=900, env={**os.environ, "PYTHONPATH": os.pathsep.join(z for z in sys.path if z)})
        except subprocess.TimeoutExpired: return "chip busy"
        if os.path.exists(d + "/e.txt"): return open(d + "/e.txt").read()
        if not os.path.exists(d + '/o.npz'): return f'HardTimeout(child ended with {r.returncode}: ' + ' '.join((r.stderr or '').strip().splitlines()[-1:]) + ')'
        return {k.replace("|", "/"): v for k, v in np.load(d + "/o.npz").items()}
    finally: shutil.rmtree(d, ignore_errors=True)
if __name__ == "__main__":
    f, d, dev, ms = sys.argv[1:5]; o = chip1(f, {k.replace("|", "/"): v for k, v in np.load(d + "/i.npz").items()}, dev, int(ms)); signal.alarm(0)
    if isinstance(o, str): open(d + "/e.txt", "w").write(o)
    else: np.savez(d + "/t.npz", **{k.replace("/", "|"): v for k, v in o.items()}); os.rename(d + "/t.npz", d + "/o.npz")

