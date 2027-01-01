"""sdrow.py: layers of a net whose convs are split along the image width, as rows for the library training (OWN_SD=1). A piece = an ordinary conv that reads strips x0 .. of full rows and writes V whole strips of its own;
the join = one layer that writes the strips of its inputs one behind the other. piece i of p: strips are shared out larger pieces first. x0 = v0 * stride - (k > 1)"""
import re, copy
import lnb
up = lambda a, b: -(-a // b)
def strips(V, p): return [V // p + (i < V % p) for i in range(p)]
def rows(R):
    BY = {}; out = []
    for r in R: BY.setdefault(r["probe"], {})[r["name"]] = r
    for pr, D in BY.items():
        S = {}
        for n in D:
            m = re.fullmatch(r"(.+)_sd(\d+)", n)
            if m and not n.startswith(("sh_", "concat_w")) and "L" in D[n]: S.setdefault(m[1], {})[int(m[2])] = D[n]
        for k, P in S.items():
            j = D.get(k + "_sdc"); q = [P[i] for i in sorted(P)]; V = [r["L"][0xa000][4] + 1 for r in q]
            H = next((h for h in HN(pr).items() if h[0] == k), None)
            if j is None or H is None or sorted(P) != list(range(len(P))): continue
            if H[1]["type"] not in ("conv", "dw") or "strides" not in H[1].get("params", {}): continue
            h = H[1]; I, O = h["input_shapes"][0], h["output_shapes"][0]; st = h["params"]["strides"][1]; kk = h["params"]["kernel_shape"][0]
            if h["type"] not in ("conv", "dw") or len(h["input"]) > 2 or V != strips(up(O[2], lnb.LN), len(q)): continue
            v0 = 0; ok = True
            for i, r in enumerate(q):
                g = copy.deepcopy(h); src = [b.split(", ")[0] for b in r["buf"] if b.split(", ")[1] == r["name"]]; x0 = v0 * st - (kk > 1)
                src = [next((q_ for q_ in src if q_ == z or q_ == z + "_sdc" or f"_from_{z}_to" in q_ or q_ == f"auto_reshape_from_{z}_to_{r['name']}"), None) for z in (z.split("/")[-1] for z in h["input"])]; w0 = [r["L"][a][0] & 0xfff for a in (0x8000, 0x9000)[:len(src)]]
                if None in src or w0 != [max(x0, 0), v0][:len(src)]: ok = False; break
                g.update(input=src, input_shapes=[[-1, z[1], min(V[i] * lnb.LN * st, z[2] - v0 * lnb.LN * st), z[3]] for z in h["input_shapes"]], output_shapes=[[-1, O[1], min(V[i] * lnb.LN, O[2] - v0 * lnb.LN), O[3]]]); out.append(dict(r, hn=g, sd=dict(x0=max(x0, 0), WF=up(I[2], lnb.LN), v0=v0, sp=0 if i == 0 else 2 if i == len(q) - 1 else 1))); v0 += V[i]
            if ok and len(q) == 2 and len(j["inp"]) == 2:
                g = copy.deepcopy(h); g.update(type="concatw", input=[r["name"] for r in q], input_shapes=[[-1, O[1], V[0] * lnb.LN, O[3]], [-1, O[1], O[2] - V[0] * lnb.LN, O[3]]], output_shapes=[O], params={}); out.append(dict(j, hn=g, sd=dict(Wb=V[1])))
    return out
def HN(pr):
    import json; return {k.split("/")[-1]: v for k, v in json.load(open(f"/dev/shm/hailo_swarm/m2/p/{pr}/m.hn.json"))["layers"].items()}
class Par(dict):
    """numbers of a piece = numbers of the whole layer"""
    def _k(s, k): return k if dict.__contains__(s, k) else re.sub(r"_sd(\d+|c)$", "", k)
    def get(s, k, d=None): return dict.get(s, s._k(k), d)
    def __getitem__(s, k): return dict.__getitem__(s, s._k(k))
