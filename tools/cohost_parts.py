#!/usr/bin/env python3
"""cohost_parts.py: cuts an ONNX model into parts for the Hailo-8 and parts for the PC, so that the chip works as a co-processor.
  cohost_parts.py MODEL.onnx OUT [--workers 4] [--keep OP,OP] [--host NAME,NAME]        -> OUT/part0.onnx .. and OUT/split.json (order, kind, tensors, estimate)
Rules: 1. an operator goes to the PC when the chip has no way to do it (HOST, or whole numbers that are not fixed);  2. nodes are numbered in layers PC, chip, PC .. so each part runs in one go;
3. cheap nodes at the border move to the PC while that does not make more bytes cross (box decoding, Concat, Sigmoid: exact there, rounded on the chip);
4. a chip part too small to pay for its switch goes to the PC.  The parts overlap in time (cohost.cpp): frames per second = 1 / slowest part, not 1 / sum."""
import argparse, json, os, sys, time, numpy as np, onnx
from onnx import helper as oh, numpy_helper as nh, shape_inference, TensorProto as TP
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.realpath(__file__))) + "/ownquant"]
HOST = {"NonMaxSuppression", "NonZero", "Unique", "Loop", "If", "Scan", "RoiAlign", "MaxRoiAlign", "MaxUnpool", "DeformConv", "StringNormalizer", "TfIdfVectorizer", "Bernoulli", "RandomNormal", "RandomNormalLike", "RandomUniform",
        "RandomUniformLike", "Multinomial", "Det", "BitShift", "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "ImageDecoder", "Optional", "SequenceAt", "SequenceConstruct", "SplitToSequence", "ConcatFromSequence", "GatherElements", "GatherND", "ScatterND", "ScatterElements", "Scatter", "Compress", "CumSum"}
CHEAP = {"Reshape", "Transpose", "Concat", "Flatten", "Squeeze", "Unsqueeze", "Slice", "Split", "Sigmoid", "Add", "Sub", "Mul", "Div", "Cast", "Identity", "Clip", "Softmax", "Expand", "Relu", "ReduceMax", "ReduceMin", "ReduceSum", "ReduceMean", "ArgMax"}
PEAK, STREAM, SWITCH = 13.1e12 * .25, 1.6e9, 6.7e-3 / 8   # multiplications/s at the usual share of the peak, bytes/s of one stream, seconds per frame for one more chip file: measured 6.7 ms per round with two files, shared by the batch (8)
at = lambda n, k, d=None: next((oh.get_attribute_value(a) for a in n.attribute if a.name == k), d)
class Split:
    def __init__(s, m, workers=4, keep=(), host=(), switch=SWITCH):
        import xops; m = xops.run(m); s.m = m = shape_inference.infer_shapes(m, data_prop=True); g = m.graph; s.workers = workers; s.switch = switch
        s.T = {v.name: (v.type.tensor_type.elem_type, [d.dim_value for d in v.type.tensor_type.shape.dim]) for v in [*g.value_info, *g.input, *g.output]}; s.C = {i.name for i in g.initializer}
        for i in g.initializer: s.T[i.name] = i.data_type, list(i.dims)
        s.I = [i.name for i in g.input if i.name not in s.C]; s.O = [o.name for o in g.output]; s.N = s.sort(g.node); s.fold(); s.make = {o: k for k, n in enumerate(s.N) for o in n.output}; s.use = {}
        for k, n in enumerate(s.N):
            for i in n.input: s.use.setdefault(i, []).append(k)
        s.why = {}; s.pc = [s.no(n, keep, host) for n in s.N]
    def sort(s, N):
        N, have, out = list(N), {*s.I, *s.C, ""}, []
        while N:
            L = [n for n in N if all(i in have for i in n.input)]; assert L, "the model has a loop or a missing tensor"; ids = {id(n) for n in L}; out += L; N = [n for n in N if id(n) not in ids]
            for n in L: have |= set(n.output)
        return out
    def fold(s):
        """nodes that depend only on constants are constants for every part"""
        s.fixed = set(s.C); s.K = []
        for n in s.N:
            if all(i in s.fixed or not i for i in n.input) and not n.op_type.startswith("Random"): s.fixed |= set(n.output); s.K.append(n)
        k = {id(n) for n in s.K}; s.N = [n for n in s.N if id(n) not in k]
    def live(s, n): return [i for i in dict.fromkeys(n.input) if i and i not in s.fixed]
    def size(s, t): return int(np.prod([max(1, d) for d in s.T.get(t, (1, [1]))[1]]))
    def no(s, n, keep, host):
        w = None
        if n.name in host or n.op_type in host: w = "asked for"
        elif n.op_type in keep or n.name in keep: pass
        elif n.op_type in HOST: w = "the chip has no way to do it"
        elif n.op_type == "TopK": w = "sorting"
        elif n.op_type == "Mod" or any(s.T.get(t, (TP.FLOAT,))[0] in (TP.INT64, TP.INT32, TP.STRING) for t in s.live(n)): w = "whole numbers that depend on the picture"
        elif n.op_type == "MatMul" and False: pass
        if w: s.why[n.name or n.output[0]] = f"{n.op_type}: {w}"
        return bool(w)
    def peel(s):
        """cheap nodes next to a PC part move there"""
        moved = True
        while moved:
            moved = False
            for k in reversed(range(len(s.N))):
                n = s.N[k]; u = [j for o in n.output for j in s.use.get(o, [])]
                if s.pc[k] or n.op_type not in CHEAP or not u or not all(s.pc[j] for j in u) or not s.live(n): continue
                cross = lambda t: t in s.O or any(s.pc[j] for j in s.use.get(t, []))   # crosses already
                if sum(s.size(i) for i in s.live(n) if not cross(i)) <= sum(s.size(o) for o in n.output) * 1.01: s.pc[k] = moved = True; s.why[n.name or n.output[0]] = f"{n.op_type}: cheap, exact on the PC, and no more bytes cross"
            for t in {i for n in s.N for i in s.live(n)}:   # several cheap nodes that together use one tensor up (box corners from one map)
                U = {j for j in s.use.get(t, []) if not s.pc[j]}; ok = lambda n: n.op_type in CHEAP and s.live(n) == [t] and [j for o in n.output for j in s.use.get(o, [])] and all(s.pc[j] for o in n.output for j in s.use.get(o, []))
                if len(U) > 1 and all(ok(s.N[j]) for j in U) and s.size(t) <= 1.01 * sum(s.size(o) for j in U for o in s.N[j].output):
                    for j in U: s.pc[j] = moved = True; s.why[s.N[j].name or s.N[j].output[0]] = f"{s.N[j].op_type}: cheap, exact on the PC, and no more bytes cross"
    def stages(s):
        L = []
        for k, n in enumerate(s.N):
            b = max([L[s.make[i]] for i in s.live(n) if i in s.make], default=0); L.append(b + (b % 2 != (0 if s.pc[k] else 1)))
        return L
    def macs(s, n):
        if n.op_type in ("Conv", "ConvTranspose", "Gemm", "MatMul"):
            w = s.T.get(n.input[1], (1, [1]))[1]; o = s.size(n.output[0])
            return o * int(np.prod(w[1:])) if n.op_type == "Conv" else s.size(n.input[0]) * int(np.prod(w[1:])) if n.op_type == "ConvTranspose" else o * (s.T.get(n.input[0], (1, [1]))[1] or [1])[-1]
        return 0
    def border(s, K):
        K = set(K); I = list(dict.fromkeys(i for k in sorted(K) for i in s.live(s.N[k]) if s.make.get(i) not in K)); O = [o for k in sorted(K) for o in s.N[k].output if o in s.O or any(j not in K for j in s.use.get(o, []))]; return I, O
    def model(s, K, path):
        I, O = s.border(K); N = [s.N[k] for k in sorted(K)]; need = {i for n in N for i in n.input}; F = []
        for n in reversed(s.K):
            if need & set(n.output): F.append(n); need |= set(n.input)
        v = lambda t: oh.make_tensor_value_info(t, *s.T[t]); g = oh.make_graph(F[::-1] + N, os.path.basename(path)[:-5], [v(t) for t in I], [v(t) for t in O], [i for i in s.m.graph.initializer if i.name in need])
        m = oh.make_model(g, opset_imports=s.m.opset_import, ir_version=min(s.m.ir_version, 9)); onnx.save(m, path); return I, O
    def pc_ms(s, path, I):
        import onnxruntime as ort; o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.log_severity_level = 3; q = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"]); r = np.random.default_rng(0)
        f = {i: (r.normal(0, 1, [max(1, d) for d in s.T[i][1]]).astype(oh.tensor_dtype_to_np_dtype(s.T[i][0]))) for i in I}; t = []
        for _ in range(4): a = time.perf_counter(); q.run(None, f); t.append(time.perf_counter() - a)
        return min(t) * 1e3
    def run(s, out):
        os.makedirs(out, exist_ok=True)
        if any(s.pc): s.peel()
        while True:
            L = s.stages(); P = {}
            for k, l in enumerate(L): P.setdefault(l, []).append(k)
            odd = [l for l in P if l % 2]; small = None
            if len(odd) > 1:   # a part that takes the PC less time than one more switch costs the chip
                for l in sorted(odd, key=lambda l: sum(s.macs(s.N[k]) for k in P[l]))[:-1]:
                    I, _ = s.model(P[l], out + "/try.onnx"); t = s.pc_ms(out + "/try.onnx", I) / s.workers; os.remove(out + "/try.onnx")
                    if t < s.switch * 1e3 + sum(s.macs(s.N[k]) for k in P[l]) / PEAK * 1e3: small = l; break
            if small is None: break
            for k in P[small]: s.pc[k] = True; s.why[s.N[k].name or s.N[k].output[0]] = f"{s.N[k].op_type}: chip part too small to pay for a switch"
        R = []
        for j, l in enumerate(sorted(P)):
            f = f"part{j}.onnx"; I, O = s.model(P[l], f"{out}/{f}"); chip = l % 2 == 1; b = sum(map(s.size, I + O))
            R.append(dict(file=f, on="chip" if chip else "pc", nodes=len(P[l]), inputs={i: s.T[i][1] for i in I}, outputs={o: s.T[o][1] for o in O}, values_crossing=b, ms=round(max(sum(s.macs(s.N[k]) for k in P[l]) / PEAK, b / STREAM) * 1e3 if chip else s.pc_ms(f"{out}/{f}", I), 3)))
        json.dump(dict(inputs=s.I, outputs=s.O, workers=s.workers, parts=R, why=s.why), open(out + "/split.json", "w"), indent=1); return R
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("model"); a.add_argument("out"); a.add_argument("--workers", type=int, default=4); a.add_argument("--keep", default=""); a.add_argument("--host", default=""); a = a.parse_args(); c = lambda t: set(filter(None, t.split(",")))
    for p in Split(onnx.load(a.model), a.workers, c(a.keep), c(a.host)).run(a.out): print(f"{p['file']} {p['on']:4} {p['nodes']:4} nodes  {p['ms']:8.3f} ms (estimate)  in {p['inputs']}  out {p['outputs']}" if p["on"] == "chip" else f"{p['file']} {p['on']:4} {p['nodes']:4} nodes  {p['ms']:8.3f} ms (measured, one core)  out {p['outputs']}")
