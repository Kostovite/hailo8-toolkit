"""front.py: quantized HAR -> list of layers (position-free, own names) + numbers.  load(har) -> Net(layers, params, inputs, outputs)"""
import json, tarfile, io, collections, numpy as np
import num, kcol
class Unsupported(Exception): pass
class L_: 
    def __init__(_o, **k): _o.__dict__.update(k)
    def __repr__(s): return f"{s.name}:{s.op}{s.k}s{s.s} {s.h}x{s.w}x{s.c}->{s.ho}x{s.wo}x{s.o}"
def scal(v): return float(np.asarray(v).reshape(-1)[0])
def steps(v):
    """steps of a host tensor: one number, or a list when the channels have different ones (the host turns every channel back with its own)"""
    v = np.asarray(v, np.float32).reshape(-1); return float(v[0]) if (v == v[0]).all() else [float(x) for x in v]
def pm8(x): q = x.qp.get("precision_mode", "a8_w8_a8"); return "a8_w8_a8" if q in ("a8_w8", "a8_w4_a8") else q
def load(har):
    t = tarfile.open(har); n = next(x for x in t.getnames() if x.endswith(".hn") and "native" not in x and ".fp." not in x); J = json.loads(t.extractfile(n).read()); P = num.loadpar(har); N = collections.OrderedDict(); why = []
    sh = lambda k: k.split("/")[-1]
    for k, v in J["layers"].items():
        p = v.get("params") or {}; op = v["type"]; nm = sh(k); I = v["input_shapes"]; O = v["output_shapes"]; bad = lambda m: why.append(f"layer {nm} ({op}): {m}")
        ks = p.get("kernel_shape", [1, 1, 0, 0]); st = p.get("strides", [1, 1, 1, 1])
        if any(len(x) != 4 for x in I + O): bad("data that is not height x width x channels"); continue
        if op in ("maxpool", "avgpool"): ks = [ks[1], ks[2]]  # NHWC form
        if op == "dense": ks = [1, 1]
        x = L_(name=nm, full=k, op=op, h=I[0][1], w=I[0][2], c=I[0][3], ho=O[0][1], wo=O[0][2], o=O[0][3], k=ks[0], kw=ks[1], s=st[1], sw=st[2], inp=[sh(a) for a in v["input"]], out=[sh(a) for a in v["output"]], cs=[a[3] for a in I], P=P.get(nm, {}), act=p.get("activation"), orig=(v.get("original_names") or [nm])[-1], pad=p.get("padding"), qp=v.get("quantization_params", {}), prm=p, groups=int(p.get("groups") or 1), bits="a8_w8_a8")
        if op == "dense": op = x.op = "fc"; (x.h, x.w) == (1, 1) or bad(f"fully connected layer over {x.h}x{x.w} pixels")
        if op == "avgpool" and (x.ho, x.wo) == (1, 1) and (x.k, x.kw) == (x.h, x.w) and (x.h * x.w > 1 or x.name.endswith("_pack")): op = x.op = "gap"; x.k = x.kw = x.s = x.sw = 1; (p.get("padding") == "VALID") or bad("padding")
        if op == "resize" and (x.h, x.w, x.c) == (1, 1, x.o) and p.get("method") == "nearest_neighbor": op = x.op = "bcast"
        own = __import__("onnxop").front(x, I, O); op = x.op
        q = not own and __import__("soft").kind(op, p, I, O)
        q = q or not own and __import__("norm16").kind(op, p, I, O)
        if q: op, x.g = q; x.op = op; x.k = x.kw = x.s = x.sw = 1; pm8(x) == "a8_w8_a8" and op != "sqsum" or op in ("esub", "smul", "cmean", "sqsum", "gap") and pm8(x) in ("a16_w16", "a16_w16_a16") or bad(f"precision {pm8(x)}")
        if op == "matmul": op = x.op = "mmq" if p.get("transpose_matmul_input") else "mmv"; x.g = x.groups; x.groups = 1; x.k = x.kw = 1; (len(I) == 2 and pm8(x) == "a8_w8_a8") or bad("only two maps, 8 bit")
        if op == "ew_mult" and (len(I) != 2 or I[0] != I[1] or I[0] != O[0]): bad("inputs of different shapes")
        if op in ("fc", "gap", "bcast", "ew_mult") and pm8(x) not in ("a8_w8_a8", "a16_w16", "a16_w16_a16"): bad(f"precision {pm8(x)}")
        if op not in ("input_layer", "output_layer"):
            pm = x.qp.get("precision_mode", "a8_w8_a8")
            x.bits = pm if pm in ("a8_w8_a16", "a16_w16_a8", "a16_w16_a16") else {"a16_w16": "a16_w16_a16"}.get(pm, "a8_w8_a8")
            if pm not in ("a8_w8_a8", "a8_w8", "a8_w4_a8", "a16_w16", "a8_w8_a16", "a16_w16_a16") and not (op == "activation" and pm == "a16_w16_a8"): bad(f"precision {pm}")
            if op == "space_to_depth" and (p["block_sizes"][0] != p["block_sizes"][1] or p["block_sizes"][0] not in (2, 4, 8, 16, 32) or [x.ho, x.wo] != [x.h // p["block_sizes"][0], x.w // p["block_sizes"][0]] or x.bits != "a8_w8_a8"): bad(f"block {p['block_sizes']} {x.bits}")
            if op == "depth_to_space" and (p["block_sizes"] != [2, 2] or x.bits != "a8_w8_a8"): bad(f"block {p['block_sizes']} {x.bits}")
            if op == "activation" and (p.get("activation") not in (None, "linear") and x.bits not in ("a8_w8_a8", "a8_w8_a16") or p.get("activation") in (None, "linear") and x.bits not in ("a8_w8_a8", "a8_w8_a16", "a16_w16_a8")): bad("table function")
            if x.bits == "a16_w16_a16" and op in ("conv", "dw") and len(I) > 1: bad("16 bit conv with a second input")
            if op in ("conv", "dw") and int(scal(x.P.get("bias_feed_repeat", 1))) != 1 and x.bits != "a16_w16_a16": bad("bias fed several times")
            dl = tuple((p.get("dilations") or [1, 1, 1, 1])[1:3]); old = dl == (1, 1) and x.k == x.kw and x.s == x.sw and (ks[0] == 1 and st[1] == 1 or p.get("padding") == "SAME" or p.get("padding") == "SAME_TENSORFLOW" and (st[1] == 1 and ks[0] % 2 or I[0][1] % 2 and I[0][2] % 2 and ks[0] == 3 and st[1] == 2))   # these have (k - 1) / 2 zeros on every side
            if op in ("conv", "dw"):
                e_ = N.get(x.inp[0]); e_ = e_ if e_ is not None and e_.op == "external_pad" and len(I) == 1 else None
                f_ = N.get(x.inp[0]); d_ = N.get(f_.inp[0]) if f_ is not None and f_.op == "activation" and len(f_.out) == 1 and len(I) == 1 and p.get("padding") == "VALID" else None
                if d_ is not None and d_.op == "external_pad" and not any(np.any(q.P.get(z, 0)) for q in (d_, f_, x) for z in ("zero_point_in", "zero_point_out", "padding_const_value")) and not np.any(f_.P.get("bias", 0)):   # padding, precision change, conv: zeros stay zeros, so the change of precision may come first
                    f_.inp = list(d_.inp); f_.h = f_.ho = d_.h; f_.w = f_.wo = d_.w; f_.cs = list(d_.cs); e_ = d_; x.inp = [f_.name]
                if e_ is not None or not old or __import__("os").environ.get("OWN_WCOL") == "all" or op == "conv" and (x.k, x.s) not in ((1, 1), (3, 1), (3, 2)) or op == "dw" and (x.k, x.s) == (7, 2) and x.bits == "a8_w8_a8":   # depthwise 7x7 stride 2, 8 bit: stride 1 and every second pixel (kgeo.py)
                    if len(I) > 1: bad(f"kernel {x.k}x{x.kw} stride {x.s} with a second input")
                    ex = None
                    if e_ is not None: ex = list(e_.prm["external_pad_params"]); x.h, x.w = e_.h, e_.w; x.inp = list(e_.inp) if e_ is not d_ else x.inp; any(ex[4:]) and bad("padding of channels"); int(scal(e_.P.get("padding_const_value", 0))) != int(scal(x.P.get("zero_point_in", 0))) and bad("padding with another value than zero")
                    if e_ is not None and p.get("padding") != "VALID": bad(f"padding {p.get('padding')} behind a padding layer")
                    x.geo = (tuple(kcol.pads(x, p, (ex or [0] * 4)[:4])), dl)
                elif len(I) == 1: x.geo0 = (tuple(kcol.pads(x, p, [0] * 4)), dl)   # spare: the geometry, in case no learned program fits (owncc.modes, wish ":calc")
            if op == "resize" and (p.get("method") != "nearest_neighbor" or [x.ho, x.wo, x.o] != [2 * x.h, 2 * x.w, x.c]): bad(f"resize {p.get('method')} {x.h}x{x.w} -> {x.ho}x{x.wo}: only nearest neighbour times 2")
            if op not in ("conv", "dw", "kpool") and (x.k != x.kw or x.s != x.sw): bad(f"kernel {x.k}x{x.kw} stride {x.s}x{x.sw}: only square kernels and strides")
        elif op == "input_layer" and x.qp.get("precision_mode", "a8_w8_a8")[:2] != "a8": bad("16 bit host input")
        if op == "output_layer": x.bits = N[x.inp[0]].bits if x.inp[0] in N else x.bits
        N[nm] = x
        for a in x.inp:   # the stock compiler refuses such a file too ("precision mode is not accurate")
            if op != "output_layer" and a in N and N[a].bits.endswith("a16") != x.bits.startswith("a16"): bad(f"reads {'16' if N[a].bits.endswith('a16') else '8'} bit data of {a} as {x.bits[:x.bits.index('_')][1:]} bit data")
    use = {a for x in N.values() for a in x.inp}
    for k in [k for k, x in N.items() if x.op == "external_pad"]:   # now part of its readers
        if k in use: why.append(f"layer {k}: padding layer in front of a layer that is no conv")
        else: del N[k]
    return L_(name=n.split("/")[-1][:-3], L=N, why=why, inputs=[a for a, x in N.items() if x.op == "input_layer"], outputs=[a for a, x in N.items() if x.op == "output_layer"])
if __name__ == "__main__":
    import sys; n = load(sys.argv[1]); print(n.name, n.why); [print(x, x.inp, x.pad, x.act) for x in n.L.values()]
