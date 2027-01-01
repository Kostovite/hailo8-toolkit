"""obs.py: read an oracle probe: placed graph (units, wires), layer list, buffers, and every configuration word sorted by unit. obs(NAME) -> dict, cached in /dev/shm/hailo_swarm/m2/obs/NAME.pkl"""
import sys, os, re, json, struct, pickle, collections
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "../../hefre"); P = os.path.join(HERE, "../../probe/place"); [sys.path.append(x) for x in (H, H + "/onefac", P)]
D = os.environ.get("OWNCC_P", "/dev/shm/hailo_swarm/m2/p"); C = "/dev/shm/hailo_swarm/m2/obs"; os.makedirs(C, exist_ok=True)
S = {"LAYER": "L", "IALIGNER": "IA", "APU": "APU", "SUBCLUSTER": "SC", "MEMORY": "M", "INPUT": "IN", "OUTPUT": "OUT"}
def graph(name):
    import hg, units; g = hg.load(f"{D}/{name}/graph.pb"); f = hg.load; hg.load = lambda n: g; u = units.U("x"); hg.load = f; return u
def blocks(im):
    i = 0; out = []
    while i + 8 <= len(im):
        h, d = struct.unpack_from("<II", im, i); n = h & 0x1fff; t = h >> 13
        if i + 8 + 4 * n > len(im) or (t == 0 and n == 0 and d == 0): break
        out.append((t, d & 0x7fffffff, im[i + 8:i + 8 + 4 * n])); i = (i + 8 + 4 * n + 7) & ~7
    return out, i
W = lambda b: list(struct.unpack(f"<{len(b) // 4}I", b[:len(b) // 4 * 4]))
LANES = lambda t: (t & 7) + 1 if t & 7 else 1
def lcu(d): return (d - 0x800000 >> 17, d - 0x800000 & 0x1ffff) if 0x800000 <= d < 0xa00000 else None
def obs(name, force=False):
    f = f"{C}/{name}.pkl"
    if os.path.exists(f) and not force: return pickle.load(open(f, "rb"))
    from ccwdec import records; from hef_dump import load
    u = graph(name); N, E = u.ctx[0]; nm = {x["layer"]: u.nm(x["layer"]) for x in N}; R = records(f"{D}/{name}/m.hef"); im = collections.OrderedDict(); reg = []
    for r in R:
        a = r["addr"]
        if 0x11000000 <= a < 0x20000000: im.setdefault(a, []).append(r["data"])
        else: reg.append((a, r["ch"], r["data"]))
    cl = {}; other = {}; sl = {}; slot = {}; cuts = []
    for a, q in im.items():
        q = b"".join(q); c = (a - 0x11000000) >> 25
        o = (a - 0x11000000) & 0x1ffffff; sl.setdefault(c, {})[o] = q
    for c, d in sl.items():
        h0 = [k for k, v in d.items() if k % 0x8000 == 0x7fc0 and len(v) == 64]; assert len(h0) == 1, (name, h0); d[0x7fc0] = d.pop(h0[0]); out = []; o = start = h0[0] + 64; end = False
        while o in d and not end:
            for t, x, b in blocks(d.pop(o))[0]:
                end = x == 0xe012a0; pt = t & 7
                if out and out[-1][3] and x == out[-1][1] + len(out[-1][2]) and not pt: out[-1][2] += b; out[-1][3] = bool(t & 8); cuts.append((c, hex(x), pt))
                else: out.append([16 | pt, x, bytearray(b), bool(t & 8)])
            o += 0x8000
            if not end and o not in d: o = next((k for k in sorted(d) if k > o and k % 0x8000 == 0), o)   # the image goes on in a later block
        cl[c] = [(t, x, bytes(b)) for t, x, b, _ in out]; other[c] = d; slot[c] = start >> 15
    al = open(f"{D}/{name}/auto.alls").read(); buf = re.findall(r"^buffers\((.*)\)", al, re.M); cp = re.findall(r"^compilation_param\((\w+), (.*)\)", al, re.M)
    J = json.load(open(f"{D}/{name}/names.json")); h = load(f"{D}/{name}/m.hef")[0]
    o = dict(name=name, spec=open(f"{D}/{name}/spec.txt").read().split("\n")[0], N=N, E=E, nm=nm, cl=cl, cuts=cuts, slot=slot, other=other, reg=reg, buf=buf, cp={a: dict(x.split("=") for x in b.split(", ")) for a, b in cp}, names=J["names"], layers=J["layers"], hef=h.SerializeToString(), hn=json.load(open(f"{D}/{name}/m.hn.json")) if os.path.exists(f"{D}/{name}/m.hn.json") else None)
    pickle.dump(o, open(f + ".t", "wb")); os.replace(f + ".t", f); return o
def allobs(rx): return [obs(n) for n in sorted(os.listdir(D)) if re.fullmatch(rx, n) and os.path.exists(f"{D}/{n}/ok")]
def layers(o, c):
    """{layer index: {unit letter: [indices]}} of cluster c in graph order"""
    d = collections.OrderedDict()
    for x in o["N"]:
        if x["cl"] == c and x["t"] in S: d.setdefault(x["layer"], collections.defaultdict(list))[S[x["t"]]].append(x["ix"])
    return d
