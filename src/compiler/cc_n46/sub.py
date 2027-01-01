"""sub.py HAR LAYER OUT.har : same quantized net cut after LAYER (its output becomes the net output); only for owncc + engine tests"""
import sys, tarfile, io, json, numpy as np
def cut(src, layer, dst):
    t = tarfile.open(src); hn = next(x for x in t.getnames() if x.endswith(".hn") and "native" not in x and ".fp." not in x); J = json.loads(t.extractfile(hn).read()); L = J["layers"]; full = next(k for k in L if k.split("/")[-1] == layer); keep = set(); st = [full]
    while st:
        k = st.pop()
        if k not in keep: keep.add(k); st += L[k]["input"]
    oname = next(k for k, v in L.items() if v["type"] == "output_layer"); o = json.loads(json.dumps(L[oname])); N = {k: v for k, v in L.items() if k in keep}
    for k, v in N.items():
        q = [(a, s) for a, s in zip(v["output"], v["output_shapes"]) if a in keep]; v["output"] = [a for a, _ in q]; v["output_shapes"] = [s for _, s in q]
    sh = L[full]["input_shapes"] and json.loads(t.extractfile(hn).read())["layers"][full]["output_shapes"][0]; N[full]["output"] = [oname]; N[full]["output_shapes"] = [sh]; o.update(input=[full], input_shapes=[sh], output_shapes=[sh]); N[oname] = o; J["layers"] = N; J["net_params"]["output_layers_order"] = [full]
    qn = next(x for x in t.getnames() if x.endswith(".q.npz")); z = dict(np.load(io.BytesIO(t.extractfile(qn).read()), allow_pickle=True)); net = full.split("/")[0]; s = oname; 
    c = sh[3]; g = lambda k: z.get(f"{full}/{k}", z.get(f"{full}/{k}:0"))
    for k in list(z):
        if k.startswith(oname + "/"):
            b = k[len(oname) + 1:]; col = ":0" if b.endswith(":0") else ""; r = b.replace("_in", "_out") if "qp_in" in b or "limvals_in" in b or "zero_point_in" in b else b; r = r.replace("input_", "output_"); v = z.get(f"{full}/{r}"); z[k] = v if v is not None else z[k]
    out = tarfile.open(dst, "w")
    for m in t.getmembers():
        d = t.extractfile(m).read() if m.isfile() else b""
        if m.name == hn: d = json.dumps(J).encode()
        if m.name == qn: b = io.BytesIO(); np.savez(b, **z); d = b.getvalue()
        m.size = len(d); out.addfile(m, io.BytesIO(d))
    out.close()
if __name__ == "__main__": cut(*sys.argv[1:4])
