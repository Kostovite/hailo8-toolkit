"""swcost.py HEF..: switch cost: FPS at batch 1, 4, 16 -> time per frame = s / batch + c; with the size of the configuration per round"""
import sys; A = sys.argv[1:]; from hefw import *; import subprocess, re, time, numpy as np
def fps(f, b, dev="0000:02:00.0"):
    r = subprocess.run(["timeout", "40", "hailortcli", "run", os.path.abspath(f), "-m", "hw_only", "-t", "3", "--batch-size", str(b), "-s", dev], capture_output=True, text=True, cwd="/dev/shm/hailo_swarm/m2/m"); m = re.findall(r"FPS:\s*([\d.]+)", r.stdout + r.stderr); return float(m[-1]) if m else None
if __name__ == "__main__":
    for f in A:
        hef = load(f)[0]; g = hef.network_groups[0]; B = [sum(a.write_data_ccw_ptr.size for o in c.operations for a in o.actions if a.WhichOneof("action") == "write_data_ccw_ptr") for c in g.contexts]; l = sum(a.WhichOneof("action") == "enable_lcu" for c in g.contexts for o in c.operations for a in o.actions); e = sum(len(c.metadata.edge_layers) for c in g.contexts)
        F = [next((v for i in range(8) for v in [fps(f, b, ("0000:02:00.0", "0000:02:00.0")[i % 2]) or time.sleep(3)] if v), None) for b in (1, 4, 16)]   # the chips are shared: try again
        if None in F: print(f, "no result", F); continue
        t = [1e6 / x for x in F]; M = np.array([[1, 1], [1 / 4, 1], [1 / 16, 1]]); w = 1 / np.array(t); s, c = np.linalg.lstsq(M * w[:, None], np.ones(3), rcond=None)[0]
        print("/".join(f.split("/")[-2:]), "ctx", len(B), "KB", round(sum(B) / 1024), "lcu", l, "edges", e, "FPS", [round(x) for x in F], "s us", round(s), "c us", round(c, 1), "fit", [round((s / b + c) / x, 2) for b, x in zip((1, 4, 16), t)], flush=True)
