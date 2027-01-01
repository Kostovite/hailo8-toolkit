"""general small probe net. python net.py NAME "SPEC" "ALLS;ALLS;.." -> out/NAME/{m.hef|err.txt, auto.alls, cp/solves.pack}
SPEC: h=16,w=16,c=32,b16=0,fps=0 | a=conv(x,O,k[,s]) | b=dw(a,k) | d=add(a,b) | e=cat(a,b) | m=max(a,k,s) ...   layer names in ALLS: write {a} for the compiler layer name of node a.
copy of probe/place/net.py: uncompressed image, random bias, saves q.har; output in /dev/shm/hailo_swarm/m2/p/NAME"""
import os, sys, re, time, json, traceback, numpy as np, onnx
os.environ['HAILO_CPCACHE'] = os.environ.get('MYCP', '/dev/shm/hailo_swarm/m2/cp')   # own solver cache: the shared 3.3 GB one is locked for minutes by the first reader
from onnx import helper as oh, numpy_helper as nh, TensorProto as T
name, spec = sys.argv[1], sys.argv[2]; alls = sys.argv[3] if len(sys.argv) > 3 else ""
D = os.path.join(os.environ.get("PROBE_OUT", "/dev/shm/hailo_swarm/m2/p"), name); os.makedirs(D, exist_ok=True); os.chdir(D); open("spec.txt", "w").write(spec + "\n" + alls + "\n")
parts = [s.strip() for s in spec.split("|")]; p = dict(h=16, w=16, c=32, b16=0, fps=0, n=8); p.update({a: int(b) for a, b in (x.split("=") for x in parts[0].split(",") if "=" in x)})
r = np.random.default_rng(int(p.get("seed", 0))); ini = []; nodes = []; sh = {"x": (p["c"], p["h"], p["w"])}; used = set(); hl = {}
def W(n, s): w = (r.uniform(-1, 1, s) * 2.2 / np.sqrt(s[1] * s[2] * s[3]) + .02 / np.sqrt(s[1] * s[2] * s[3])).astype(np.float32); ini.append(nh.from_array(w, n)); ini.append(nh.from_array(r.uniform(-.1, .2, s[0]).astype(np.float32), n + "b")); return [n, n + "b"]
for s in parts[1:]:
    y, op, a = re.match(r"(\w+)=(\w+)\((.*)\)", s).groups(); a = a.split(","); i = [q for q in a if q in sh]; v = [int(q) for q in a if q not in sh]; used |= set(i); c, h, w = sh[i[0]]
    if op in ("conv", "dw", "lin"):
        g = c if op == "dw" else 1; o = c if op == "dw" else v.pop(0); k = v[0] if v else 1; st = v[1] if len(v) > 1 else 1; pad = (k - 1) // 2
        nodes += [oh.make_node("Conv", [i[0]] + W("W" + y, (o, c // g, k, k)), [y + "_c" if op != "lin" else y], name=y + "_c", kernel_shape=[k, k], strides=[st, st], pads=[pad] * 4, group=g)] + ([] if op == "lin" else [oh.make_node("Relu", [y + "_c"], [y], name=y + "_r")])
        sh[y] = (o, -(-h // st), -(-w // st)); hl[y] = y
    elif op == "g":   # general conv: g(x,O,kh,kw,sh,sw,top,left,bottom,right,dh,dw[,groups]); O = 0: depthwise
        o, kh, kw, sh_, sw_, pt, pl, pb, pr, dh, dw = v[:11]; g = v[11] if len(v) > 11 else 1
        if o == 0: o = g = c
        nodes += [oh.make_node("Conv", [i[0]] + W("W" + y, (o, c // g, kh, kw)), [y + "_c"], name=y + "_c", kernel_shape=[kh, kw], strides=[sh_, sw_], pads=[pt, pl, pb, pr], dilations=[dh, dw], group=g), oh.make_node("Relu", [y + "_c"], [y], name=y + "_r")]
        sh[y] = (o, (h + pt + pb - dh * (kh - 1) - 1) // sh_ + 1, (w + pl + pr - dw * (kw - 1) - 1) // sw_ + 1); hl[y] = y
    elif op == "ct":   # transposed conv ct(x,O,k,s,pad)
        o, k, st, pd = v[:4]; w_ = (r.uniform(-1, 1, (c, o, k, k)) * 2.2 / np.sqrt(c * k * k / st / st) + .02 / np.sqrt(c * k * k / st / st)).astype(np.float32); ini += [nh.from_array(w_, "W" + y), nh.from_array(r.uniform(-.1, .2, o).astype(np.float32), "W" + y + "b")]
        nodes += [oh.make_node("ConvTranspose", [i[0], "W" + y, "W" + y + "b"], [y + "_c"], name=y + "_c", kernel_shape=[k, k], strides=[st, st], pads=[pd] * 4), oh.make_node("Relu", [y + "_c"], [y], name=y + "_r")]; sh[y] = (o, (h - 1) * st - 2 * pd + k, (w - 1) * st - 2 * pd + k); hl[y] = y
    elif op == "sconv":
        o = v[0]; k = v[1]; pad = (k - 1) // 2; nodes += [oh.make_node("Conv", [i[0]] + W("W" + y, (o, c, k, k)), [y + "_c"], name=y + "_c", kernel_shape=[k, k], pads=[pad] * 4), oh.make_node("Sigmoid", [y + "_c"], [y + "_g"], name=y + "_g"), oh.make_node("Mul", [y + "_c", y + "_g"], [y], name=y + "_m")]; sh[y] = (o, h, w); hl[y] = y
    elif op == "addr": nodes += [oh.make_node("Add", i, [y + "_s"], name=y), oh.make_node("Relu", [y + "_s"], [y], name=y + "_r")]; sh[y] = sh[i[0]]
    elif op == "up": ini.append(nh.from_array(np.array([1, 1, 2, 2], np.float32), y + "sc")); nodes += [oh.make_node("Resize", [i[0], "", y + "sc"], [y], name=y, mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor")]; sh[y] = (c, 2 * h, 2 * w)
    elif op == "gap": nodes += [oh.make_node("GlobalAveragePool", i, [y], name=y)]; sh[y] = (c, 1, 1)
    elif op in ("sig", "relu", "hsig"): nodes += [oh.make_node(dict(sig="Sigmoid", relu="Relu", hsig="HardSigmoid")[op], i, [y], name=y)]; sh[y] = sh[i[0]]
    elif op == "mul": nodes += [oh.make_node("Mul", i, [y], name=y)]; sh[y] = max((sh[q] for q in i), key=lambda z: z[1] * z[2])
    elif op == "sfc":   # 1x1 conv + sigmoid
        o = v[0]; nodes += [oh.make_node("Conv", [i[0]] + W("W" + y, (o, c, 1, 1)), [y + "_c"], name=y + "_c", kernel_shape=[1, 1]), oh.make_node("Sigmoid", [y + "_c"], [y], name=y + "_g")]; sh[y] = (o, h, w); hl[y] = y
    elif op == "bup": n1, n2 = v[0], v[-1]; ini.append(nh.from_array(np.array([1, 1, n1, n2], np.float32), y + "sc")); nodes += [oh.make_node("Resize", [i[0], "", y + "sc"], [y], name=y, mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor")]; sh[y] = (c, n1 * h, n2 * w)
    elif op == "avr": kh, kw_, s1, s2 = v; nodes += [oh.make_node("AveragePool", i, [y], name=y, kernel_shape=[kh, kw_], strides=[s1, s2])]; sh[y] = (c, (h - kh) // s1 + 1, (w - kw_) // s2 + 1)
    elif op == "add": nodes += [oh.make_node("Add", i, [y], name=y)]; sh[y] = sh[i[0]]
    elif op == "cat": nodes += [oh.make_node("Concat", i, [y], name=y, axis=1)]; sh[y] = (sum(sh[q][0] for q in i), h, w)
    elif op == "s2d": b_ = v[0]; ini += [nh.from_array(np.array([0, c, h // b_, b_, w // b_, b_]), y + "s1"), nh.from_array(np.array([0, c * b_ * b_, h // b_, w // b_]), y + "s2")]; nodes += [oh.make_node("Reshape", [i[0], y + "s1"], [y + "_1"], name=y + "_1"), oh.make_node("Transpose", [y + "_1"], [y + "_2"], name=y + "_2", perm=[0, 1, 3, 5, 2, 4]), oh.make_node("Reshape", [y + "_2", y + "s2"], [y], name=y)]; sh[y] = (c * b_ * b_, h // b_, w // b_)   # pixel unshuffle, channel order of torch
    elif op == "s2dd": b_ = v[0]; nodes += [oh.make_node("SpaceToDepth", [i[0]], [y], name=y, blocksize=b_)]; sh[y] = (c * b_ * b_, h // b_, w // b_)
    elif op in ("d2s", "d2sd"): b_ = v[0]; nodes += [oh.make_node("DepthToSpace", [i[0]], [y], name=y, blocksize=b_, mode="CRD" if op == "d2s" else "DCR")]; sh[y] = (c // b_ // b_, h * b_, w * b_)
    elif op in ("relu", "sigm", "gelu", "hsw", "tanh", "exp", "sqrt", "silu", "elu", "abs"):
        if op == "gelu": ini += [nh.from_array(np.float32(2 ** .5), y + "k2"), nh.from_array(np.float32(1), y + "k1"), nh.from_array(np.float32(.5), y + "kh")]; nodes += [oh.make_node("Div", [i[0], y + "k2"], [y + "_1"], name=y + "_1"), oh.make_node("Erf", [y + "_1"], [y + "_2"], name=y + "_2"), oh.make_node("Add", [y + "_2", y + "k1"], [y + "_3"], name=y + "_3"), oh.make_node("Mul", [i[0], y + "_3"], [y + "_4"], name=y + "_4"), oh.make_node("Mul", [y + "_4", y + "kh"], [y], name=y)]
        elif op == "hsw": nodes += [oh.make_node("HardSigmoid", [i[0]], [y + "_1"], name=y + "_1", alpha=1 / 6, beta=.5), oh.make_node("Mul", [i[0], y + "_1"], [y], name=y)]
        elif op == "silu": nodes += [oh.make_node("Sigmoid", [i[0]], [y + "_1"], name=y + "_1"), oh.make_node("Mul", [i[0], y + "_1"], [y], name=y)]
        else: nodes += [oh.make_node(dict(relu="Relu", sigm="Sigmoid", hsw="HardSwish", tanh="Tanh", exp="Exp", sqrt="Sqrt", elu="Elu", abs="Abs")[op], [i[0]], [y], name=y)]
        sh[y] = sh[i[0]]
    elif op in ("tok", "grid"):   # tok: picture -> tokens (1, h * w, c) kept as N x tokens x c; grid(a, h, w): back
        if op == "tok": ini.append(nh.from_array(np.array([0, c, h * w]), y + "s")); nodes += [oh.make_node("Reshape", [i[0], y + "s"], [y + "_1"], name=y + "_1"), oh.make_node("Transpose", [y + "_1"], [y], name=y, perm=[0, 2, 1])]; sh[y] = (c, 1, h * w)
        else: ini.append(nh.from_array(np.array([0, c, v[0], v[1]]), y + "s")); nodes += [oh.make_node("Transpose", [i[0]], [y + "_1"], name=y + "_1", perm=[0, 2, 1]), oh.make_node("Reshape", [y + "_1", y + "s"], [y], name=y)]; sh[y] = (c, v[0], v[1])
    elif op == "heads": ini.append(nh.from_array(np.array([0, w, v[0], c // v[0]]), y + "s")); nodes += [oh.make_node("Reshape", [i[0], y + "s"], [y + "_1"], name=y + "_1"), oh.make_node("Transpose", [y + "_1"], [y], name=y, perm=[0, 2, 1, 3])]; sh[y] = (c, v[0], w)   # tokens -> N x heads x tokens x c / heads
    elif op == "tr": nodes += [oh.make_node("Transpose", [i[0]], [y], name=y, perm=[0, 1, 3, 2])]; sh[y] = (w * h, h, c // h)   # K transposed
    elif op == "mm": nodes += [oh.make_node("MatMul", i, [y], name=y)]; sh[y] = (sh[i[1]][0], sh[i[0]][1], sh[i[0]][2])
    elif op == "soft": nodes += [oh.make_node("Softmax", [i[0]], [y], name=y, axis=-1 if "x" not in i else 1)]; sh[y] = sh[i[0]]
    elif op == "csoft": nodes += [oh.make_node("Softmax", [i[0]], [y], name=y, axis=1)]; sh[y] = sh[i[0]]
    elif op == "unh": ini.append(nh.from_array(np.array([0, w, c]), y + "s")); nodes += [oh.make_node("Transpose", [i[0]], [y + "_1"], name=y + "_1", perm=[0, 2, 1, 3]), oh.make_node("Reshape", [y + "_1", y + "s"], [y], name=y)]; sh[y] = (c, 1, w)
    elif op in ("mean", "rsum", "rmax", "gmean"): nodes += [oh.make_node(dict(mean="ReduceMean", rsum="ReduceSum", rmax="ReduceMax", gmean="ReduceMean")[op], [i[0]] + ([y + "ax"] if op == "rsum" else []), [y], name=y, keepdims=1, **({} if op == "rsum" else dict(axes=[1] if op != "gmean" else [2, 3])))]; op == "rsum" and ini.append(nh.from_array(np.array([1]), y + "ax")); sh[y] = (1, h, w) if op != "gmean" else (c, 1, 1)
    elif op in ("sub", "mul"): nodes += [oh.make_node(dict(sub="Sub", mul="Mul")[op], i, [y], name=y)]; sh[y] = tuple(max(a, b) for a, b in zip(sh[i[0]], sh[i[1]]))
    elif op == "lnc":   # layer norm over the channels
        [ini.append(nh.from_array(np.ones((1, c, 1, 1), np.float32) * q, y + n)) for n, q in (("g", 1), ("t", 0))]; ini += [nh.from_array(np.float32(2), y + "p"), nh.from_array(np.float32(1e-6), y + "e")]
        nodes += [oh.make_node("ReduceMean", [i[0]], [y + "_1"], name=y + "_1", axes=[1], keepdims=1), oh.make_node("Sub", [i[0], y + "_1"], [y + "_2"], name=y + "_2"), oh.make_node("Pow", [y + "_2", y + "p"], [y + "_3"], name=y + "_3"), oh.make_node("ReduceMean", [y + "_3"], [y + "_4"], name=y + "_4", axes=[1], keepdims=1), oh.make_node("Add", [y + "_4", y + "e"], [y + "_5"], name=y + "_5"), oh.make_node("Sqrt", [y + "_5"], [y + "_6"], name=y + "_6"), oh.make_node("Div", [y + "_2", y + "_6"], [y], name=y)]; sh[y] = sh[i[0]]
    elif op == "gn": ini += [nh.from_array(np.array([0, v[0], -1]), y + "s"), nh.from_array(np.ones(v[0], np.float32), y + "g"), nh.from_array(np.zeros(v[0], np.float32), y + "t"), nh.from_array(np.array([0, c, h, w]), y + "r")]; nodes += [oh.make_node("Reshape", [i[0], y + "s"], [y + "_1"], name=y + "_1"), oh.make_node("InstanceNormalization", [y + "_1", y + "g", y + "t"], [y + "_2"], name=y + "_2", epsilon=1e-5), oh.make_node("Reshape", [y + "_2", y + "r"], [y], name=y)]; sh[y] = sh[i[0]]
    elif op == "red":   # red(a, kind 0 mean 1 max 2 sum, axes..)
        kd, ax = v[0], v[1:]; nodes += [oh.make_node(("ReduceMean", "ReduceMax", "ReduceSum")[kd], [i[0]] + ([y + "ax"] if kd == 2 else []), [y], name=y, keepdims=1, **({} if kd == 2 else dict(axes=ax)))]; kd == 2 and ini.append(nh.from_array(np.array(ax), y + "ax")); sh[y] = tuple(1 if q + 1 in ax else z for q, z in enumerate((c, h, w)))
    elif op == "div": nodes += [oh.make_node("Div", i, [y], name=y)]; sh[y] = sh[i[0]]
    elif op == "rz":   # rz(a, factor h, factor w, 0 nearest / 1 bilinear, 0 asymmetric 1 half_pixel 2 align_corners)
        f1, f2, md, cm = v; ini.append(nh.from_array(np.array([1, 1, f1, f2], np.float32), y + "sc")); nodes += [oh.make_node("Resize", [i[0], "", y + "sc"], [y], name=y, mode=("nearest", "linear")[md], coordinate_transformation_mode=("asymmetric", "half_pixel", "align_corners")[cm], **({} if md else dict(nearest_mode="floor")))]; sh[y] = (c, f1 * h, f2 * w)
    elif op == "slc":   # slc(a, axis, from, to[, step])
        ax, b0, b1 = v[:3]; stp = v[3] if len(v) > 3 else 1; ini += [nh.from_array(np.array([z]), y + n) for n, z in (("s", b0), ("e", b1), ("a", ax), ("t", stp))]; nodes += [oh.make_node("Slice", [i[0], y + "s", y + "e", y + "a", y + "t"], [y], name=y)]; z = [c, h, w]; z[ax - 1] = len(range(b0, b1, stp)); sh[y] = tuple(z)
    elif op == "trp": nodes += [oh.make_node("Transpose", [i[0]], [y], name=y, perm=[0] + v)]; sh[y] = tuple((c, h, w)[q - 1] for q in v)
    elif op == "inst": ini += [nh.from_array(np.ones(c, np.float32), y + "g"), nh.from_array(np.zeros(c, np.float32), y + "t")]; nodes += [oh.make_node("InstanceNormalization", [i[0], y + "g", y + "t"], [y], name=y, epsilon=1e-5)]; sh[y] = sh[i[0]]
    elif op in ("max", "avg"): k, st = v; nodes += [oh.make_node("MaxPool" if op == "max" else "AveragePool", i, [y], name=y, kernel_shape=[k, k], strides=[st, st])]; sh[y] = (c, (h - k) // st + 1, (w - k) // st + 1)
outs = [q for q in sh if q not in used]
g = oh.make_graph(nodes, "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, *sh["x"]])], [oh.make_tensor_value_info(q, T.FLOAT, [1, *sh[q]]) for q in outs], ini)
m = oh.make_model(g, opset_imports=[oh.make_opsetid("", 13)]); m.ir_version = 8; onnx.save(m, "m.onnx"); t = time.time()
try:
    from hailo_sdk_client import ClientRunner; import hailo_sdk_client.allocator.hailo_tools_runner as HR; o_ds = HR.HailoToolsRunner.deserialize
    def ds(self, *a, **k):
        if self._output_integrated_pb_graph: open("graph.pb", "wb").write(bytes(self._output_integrated_pb_graph))
        return o_ds(self, *a, **k)
    HR.HailoToolsRunner.deserialize = ds
    q = ClientRunner(hw_arch="hailo8"); q.translate_onnx_model("m.onnx", "m"); L = q.get_hn_dict()["layers"]; nm = {}
    for n, v in L.items():
        for on in (v.get("original_names", []) if v["type"] not in ("input_layer", "output_layer") else []):
            for y in sh:
                if on in (y, y + "_c", y + "_r"): nm[y] = n.split("/")[-1]
    LT = [(n.split('/')[-1], v["type"]) for n, v in L.items() if v["type"] in ("conv", "dw", "deconv", "base_conv", "base_dw", "avgpool", "maxpool", "concat", "ew_add", "normalization", "resize", "ew_mult", "dense")]
    pm = lambda t: "a8_w8_a16" if p["b16"] == 3 and t == "ew_add" else "a16_w16" if p["b16"] in (1, 3) or t not in ("conv", "dw", "base_conv", "base_dw") else str(r.choice(["a16_w16", "a16_w16", "a8_w8", "a8_w8_a16"]))   # b16=2: mixed
    pm = (lambda t: "a16_w16" if t in ("dw", "base_dw") else "a8_w8") if p["b16"] == 8 else pm   # 8: only depthwise layers 16 bit
    b16 = "".join(f"quantization_param({n}, precision_mode={m})\n" for n, t in LT if p["b16"] for m in [pm(t)] if m != "a8_w8" and (p["b16"] in (1, 3) or t in ("conv", "dw", "base_conv", "base_dw")))
    cv = [n for n, t in LT if t in ("conv", "dw", "deconv", "base_conv", "base_dw")]   # b16=4: every conv 16 bit, 5 / 6: every second one, the rest is left to the compiler
    if p["b16"] == 7: b16 = "".join(f"quantization_param({n}, precision_mode={'a8_w8_a16' if i == p.get('kx', 1) else 'a16_w16'})\n" for i, n in enumerate(cv) if i >= p.get('kx', 1) + p.get('fz', 0)); b16 += "".join(f"quantization_param({n}, precision_mode=a8_w8_a16)\n" for n, t in LT if t == "ew_add") if p.get("fz") else ""   # first conv 8 bit, second one 8 -> 16 bit, the rest 16 bit
    elif 4 <= p["b16"] < 8: b16 = "".join(f"quantization_param({n}, precision_mode=a16_w16)\n" for i, n in enumerate(cv) if p["b16"] == 4 or i % 2 == p["b16"] - 5)
    q.load_model_script("model_optimization_flavor(optimization_level=0, compression_level=0)\nmodel_optimization_config(calibration, batch_size=4, calibset_size=8)\n" + b16)
    q.optimize(np.random.default_rng(1).uniform(0, 1, (8, p["h"], p["w"], p["c"])).astype(np.float32)); q.save_har("q.har"); json.dump(dict(names=nm, layers={n: (v["type"], v.get("input_shapes"), v.get("output_shapes")) for n, v in q.get_hn_dict()["layers"].items()}), open("names.json", "w"))
    if os.environ.get("HARONLY"): os.remove("m.onnx"); print("HAR"); sys.exit(0)
    A = "hef_param(params_load_time_compression=disabled, should_compress_sequencer_data=False)\ncontext_switch_param(mode=disabled)\nallocator_param(timeout=2000000, splitter_timeout=2000000, enable_lanes=False)\n" + "context_switch_param(mode=disabled)\n" + (f"performance_param(fps={p['fps']})\n" if p["fps"] else "")
    for x in alls.split(";"):
        if x.strip(): A += re.sub(r"\{(\w+)\}", lambda z: nm[z[1]], x.strip()) + "\n"
    open("in.alls", "w").write(A); q.load_model_script(A); hef = q.compile(); open("m.hef", "wb").write(hef)
    try: q.save_autogen_allocation_script("auto.alls")
    except Exception as e: open("auto_err.txt", "w").write(repr(e))
    try: json.dump(q.get_hn_dict(), open("m.hn.json", "w"))
    except Exception as e: pass
    open("ok", "w").write(str(round(time.time() - t, 1)))
except BaseException: open("err.txt", "w").write(traceback.format_exc()[-4000:])
