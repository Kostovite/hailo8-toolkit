#!/usr/bin/env python3
"""bind.py FOLDER HEF.. [--workers 4]: joins the parts of cohost_parts.py with the compiled chip files (one HEF per chip part, in order) -> FOLDER/plan.txt for cohost.
The PC parts get the chip's own numbers (8 or 16 bit, channels last) as inputs, so nothing is converted twice: zero point, scale and channel order become the first nodes of the PC part (one operator of kern/: AVX2 or AVX-512)."""
import argparse, json, onnx, numpy as np
from onnx import helper as oh, numpy_helper as nh, TensorProto as TP
from hailo_platform import HEF
a = argparse.ArgumentParser(); a.add_argument("folder"); a.add_argument("hef", nargs="+"); a.add_argument("--workers", type=int); a.add_argument("--plain", action="store_true", help="border in ONNX nodes instead of the cokern operators (same numbers, 4 to 5 times slower)"); a = a.parse_args(); J = json.load(open(a.folder + "/split.json")); W = a.workers or J["workers"]
name = {TP.FLOAT: "f32", TP.INT64: "i64", TP.INT32: "i32", TP.UINT8: "u8", TP.UINT16: "u16", TP.BOOL: "bool"}; T, S, raw = {}, [], {}; H = iter(a.hef)
def steps(f, v):
    """(step, zero point) of stream v of chip file f; the step is an array when the file has a step per channel (v.quant_info is not valid then, RULES 303)"""
    import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "../src/compiler/cc_n46")); import hef_pb2 as pb
    b = open(f, "rb").read(); m = pb.ProtoHEFHef(); q = []
    for o in (*range(8, 120),):
        try: m.ParseFromString(b[o:])
        except Exception:
            try: m.ParseFromString(b[o:o + int.from_bytes(b[8:12], "big")])
            except Exception: continue
        if len(m.network_groups): break
    def walk(x):
        for d, w in x.ListFields():
            if d.name == "numeric_info" and len(set(w.qp_scales)) > 1: q.append((np.array(w.qp_scales, np.float32), np.array(w.qp_zps, np.float32)))
            if d.type == 11:
                for y in (w if d.label == 3 else [w]): walk(y)
    walk(m)
    if not q: return float(v.quant_info.qp_scale), float(v.quant_info.qp_zp)
    if str(v.direction).split(".")[-1] == "H2D": return float(v.quant_info.qp_scale), float(v.quant_info.qp_zp)
    c = [(a, z) for a, z in q if len(a) == v.shape[-1]]
    if len(c) != 1 or len(set(c[0][1])) != 1: raise SystemExit(f"{f}: {len(c)} sets of steps per channel fit to stream {v.name}; build this part with one step for all channels (--set out=0)")
    return c[0][0], float(c[0][1][0])
def nhwc(s): s = list(s); return (s[-2:] if len(s) > 3 else [1, *s[-1:]]) + [s[1]] if len(s) != 2 else [1, 1, s[1]]
for p in J["parts"]:   # chip parts first: they say how the crossing tensors look
    if p["on"] != "chip": continue
    f = next(H); h = HEF(f); io = []
    for side, V, X in (("in", h.get_input_vstream_infos(), p["inputs"]), ("out", h.get_output_vstream_infos(), p["outputs"])):
        V = list(V)
        for t, s in X.items():
            c = [v for v in V if list(v.shape) == nhwc(s)]
            if len(c) != 1: raise SystemExit(f"{t} {s}: {len(c)} streams of the chip file have this shape {[(v.name, v.shape) for v in V]}")
            v = c[0]; V.remove(v); k = str(v.format.type).split(".")[-1]; ty = {"UINT8": TP.UINT8, "UINT16": TP.UINT16}[k]; raw[t] = ty, list(v.shape), *steps(f, v); T[t] = name[ty], [1, *v.shape]; io.append((side, f"{t} {v.name}"))
    S.append((p, f"chip {f}", io))
P = []
for p in J["parts"]:
    if p["on"] == "chip": P.append(next(x[1:] for x in S if x[0] is p)); continue
    m = onnx.load(f"{a.folder}/{p['file']}"); g = m.graph; ver = m.opset_import[0].version; pre, post = [], []; c = lambda v, n, t=np.float32: (g.initializer.append(nh.from_array(np.asarray(v, t), n)), n)[1]
    for i in g.input:
        if i.name not in raw: T.setdefault(i.name, (name[i.type.tensor_type.elem_type], p["inputs"][i.name])); continue
        t = i.name; ty, s, q, z = raw[t]; b = "raw_" + t
        for n in g.node: n.input[:] = [b + "_f" if x == t else x for x in n.input]
        bits = 8 if ty == TP.UINT8 else 16; own = not a.plain; fm = []
        if np.ndim(q): fm = [oh.make_node("Reshape", [b + "_u", c([1, s[2], s[0], s[1]], b + "_chw", np.int64)], [b + "_w"]), oh.make_node("Mul", [b + "_w", c(q.reshape(1, -1, 1, 1), b + "_qc")], [b + "_m"])]; q = 1.0   # a step per channel
        u = b + ("_u" if fm else "_m")
        if own: pre += [oh.make_node(f"Unpack{bits}", [t], [u], domain="cokern", scale=q, zero_point=z), *fm, oh.make_node("Reshape", [b + "_m", c(p["inputs"][t], b + "_shape", np.int64)], [b + "_f"])]
        else: pre += [oh.make_node("Transpose", [t], [b + "_t"], perm=[0, 3, 1, 2]), oh.make_node("Cast", [b + "_t"], [b + "_c"], to=TP.FLOAT), oh.make_node("Sub", [b + "_c", c(z, b + "_z")], [b + "_s"]), oh.make_node("Mul", [b + "_s", c(q, b + "_q")], [u]), *fm, oh.make_node("Reshape", [b + "_m", c(p["inputs"][t], b + "_shape", np.int64)], [b + "_f"])]
        i.type.CopyFrom(oh.make_tensor_type_proto(ty, [1, *s]))
    for o in g.output:
        t = o.name; T.setdefault(t, (name[o.type.tensor_type.elem_type], p["outputs"][t]))
        if t not in raw: continue
        ty, s, q, z = raw[t]; b = "raw_" + t; top = 255 if ty == TP.UINT8 else 65535
        for n in g.node: n.output[:] = [b + "_f" if x == t else x for x in n.output]; n.input[:] = [b + "_f" if x == t else x for x in n.input]
        if not a.plain: post += [oh.make_node("Reshape", [b + "_f", c([1, s[2], s[0], s[1]], b + "_shape", np.int64)], [b + "_r"]), oh.make_node("Pack8" if ty == TP.UINT8 else "Pack16", [b + "_r"], [t], domain="cokern", scale=q, zero_point=z)]
        else: post += [oh.make_node("Reshape", [b + "_f", c([1, s[2], s[0], s[1]], b + "_shape", np.int64)], [b + "_r"]), oh.make_node("Transpose", [b + "_r"], [b + "_t"], perm=[0, 2, 3, 1]), oh.make_node("Div", [b + "_t", c(q, b + "_q")], [b + "_d"]), oh.make_node("Add", [b + "_d", c(z, b + "_z")], [b + "_a"]),
                 oh.make_node("Round", [b + "_a"], [b + "_n"]), oh.make_node("Clip", [b + "_n", c(0, b + "_lo"), c(top, b + "_hi")], [b + "_l"]), oh.make_node("Cast", [b + "_l"], [t], to=ty)]
        o.type.CopyFrom(oh.make_tensor_type_proto(ty, [1, *s]))
    m.opset_import.append(oh.make_opsetid("cokern", 1)) if not a.plain and (pre or post) else None; N = pre + list(g.node) + post; del g.node[:]; g.node.extend(N); del g.value_info[:]; f = f"{a.folder}/{p['file'][:-5]}_bound.onnx"; onnx.checker.check_model(m); onnx.save(m, f)
    P.append((f"pc {f} {W}", [("in", t) for t in p["inputs"]] + [("out", t) for t in p["outputs"]]))
with open(a.folder + "/plan.txt", "w") as f:
    for t, (k, s) in T.items(): f.write(f"tensor {t} {k} {'x'.join(map(str, s))}\n")
    for h, io in P: f.write(h + "\n" + "".join(f"{x} {y}\n" for x, y in io))
    f.write("".join(f"input {t}\n" for t in J["inputs"]) + "".join(f"output {t}\n" for t in J["outputs"]))
print(open(a.folder + "/plan.txt").read())
