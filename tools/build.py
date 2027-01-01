#!/usr/bin/env python3
"""build.py MODEL.onnx OUT --calib IMAGES.npy [options of h8.py compile] [--workers 4] [--host OP,NAME] [--keep OP,NAME] [--switch MS]
Whole way for a model the chip cannot run alone: cohost_parts.py cuts it, the PC runs the float model once to learn what every chip part gets, h8.py compiles and checks each chip part, bind.py joins them.
A node the chip compiler refuses goes to the PC and the model is cut again.  Result: OUT/plan.txt for cohost;  OUT/split.json says why a node is on the PC."""
import argparse, json, os, re, shutil, subprocess, sys, numpy as np, onnx
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path[:0] = [HERE]; import cohost_parts as CP
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("model"); a.add_argument("out"); a.add_argument("--calib", required=True); a.add_argument("--workers", type=int, default=4); a.add_argument("--host", default=""); a.add_argument("--keep", default="")
a.add_argument("--switch", type=float, default=CP.SWITCH * 1e3, help="ms per frame that one more chip part costs; 0 keeps every chip part"); a, more = a.parse_known_args()
import onnxruntime as ort; o = ort.SessionOptions(); o.log_severity_level = 3; c = lambda t: set(filter(None, t.split(","))); m = onnx.load(a.model); host, refused, done = c(a.host), {}, {}; x = np.load(a.calib).astype(np.float32)
def attempt():
    """-> list of chip files, or the name of a node that has to go to the PC"""
    s = CP.Split(m, a.workers, c(a.keep), host, a.switch / 1e3); s.why.update({k: v for k, v in refused.items() if k in s.why}); R = s.run(a.out); print(f"{len(R)} parts:", " -> ".join(f"{p['on']} ({p['nodes']} nodes)" for p in R), flush=True); D = [{s.I[0]: x[i:i + 1]} for i in range(len(x))]; hef = []
    if not any(p["on"] == "chip" for p in R): sys.exit("nothing is left for the chip: " + json.dumps(refused))
    for j, p in enumerate(R):
        if p["on"] == "chip":
            I = list(p["inputs"]); key = tuple(sorted(p["outputs"])), tuple(I), p["nodes"]; d = f"{a.out}/chip{len(done)}"
            if len(I) != 1 or len(p["inputs"][I[0]]) != 4: sys.exit(f"part {j}: the one-command compiler takes one input batch x channels x height x width, this part has {p['inputs']}")
            if key not in done:
                os.makedirs(d, exist_ok=True); np.save(d + "/calib.npy", np.concatenate([z[I[0]] for z in D])); r = subprocess.run([sys.executable, HERE + "/../tool/h8.py", "compile", f"{a.out}/{p['file']}", d, "--calib", d + "/calib.npy", *more]); os.remove(d + "/calib.npy")
                if r.returncode == 3: sys.exit(f"part {j}: the chip gave other numbers than the exact engine")
                if r.returncode:
                    why = json.load(open(d + "/report.json")).get("why_not", {}); have = {n.name: n.op_type for n in onnx.load(f"{a.out}/{p['file']}").graph.node}
                    for t in why.values():
                        n = re.search(r"node (\S+) \((\w+)\)", str(t))
                        if n and n[1] in have and n[1] not in host: refused[n[1]] = f"{n[2]}: the chip compiler refuses it: {str(t)[:160]}"; return n[1]
                    sys.exit(f"part {j}: refused, and no node is named: {why}")
                done[key] = d + "/model.hef"
            hef.append(done[key])
        if j + 1 < len(R):
            q = ort.InferenceSession(f"{a.out}/{p['file']}", o, providers=["CPUExecutionProvider"]); O = [z.name for z in q.get_outputs()]
            for z in D: z.update(zip(O, q.run(O, {i.name: z[i.name] for i in q.get_inputs()})))
    J = json.load(open(a.out + "/split.json")); J["why"].update({k: v for k, v in refused.items() if k in J["why"]}); json.dump(J, open(a.out + "/split.json", "w"), indent=1); return hef
for _ in range(40):
    r = attempt()
    if isinstance(r, list): break
    host.add(r); print("to the PC:", r, refused[r][:200], flush=True)
else: sys.exit("too many refused nodes")
sys.exit(subprocess.run([sys.executable, HERE + "/bind.py", a.out, *r, "--workers", str(a.workers)]).returncode)
