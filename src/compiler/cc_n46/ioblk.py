"""ioblk.py: everything outside the clusters for ONE host input (sent in 8-column form, straight into a cluster) and ONE host output (through the format converter of the I/O cluster).
 words(I, O) -> {addr: word}; blocks = constant record layout; route(nets) -> hub registers.   python ioblk.py : fit + hold-out test on the oracle files"""
from iol import *
HP = os.path.join(HERE, "data/io.pkl"); HUB = 0x29040000
def S12(): return [s for s in data() if len(s[2]["order"]) == 12]
def fit(A):
    for d, q, v in A: d["S"] = v["R"][0x202004e4]; q["row"] = d["S"] == 0x4000
    f = IOFit([s[0] for s in A], [s[1] for s in A]); M = {}
    for a in sorted(A[0][2]["R"]):
        if a >> 16 == 0x2904: continue
        M[a] = f.word([s[2]["R"][a] for s in A])
    return M
def words(M, I, O):
    d = nums(I, O, 0); d["S"] = d["ou8"]; q = dict(disc(I, O, 0), row=False); return {a: 0 if a == 0x300000c8 else ev(w, d, q) for a, w in M.items()}  # 0x300000c8 = 0: the host pads the width (padded_width in the header)
def direct(I, outs, more=(), ins=None):
    """input and every output go straight to / from the clusters in 8-column form; outs = [(stream, (h, w, c[, bytes per value]))]; 16-bit rows are strips of 4 columns, sizes in bytes; ins = the same for several inputs (then I is None)"""
    import json; W = {int(a, 16): v for a, v in json.load(open(os.path.join(HERE, "data/io_direct.json")))["words"].items()}
    ins = [(1, I)] if ins is None else ins
    for k, (h, w, c, *nb) in list(ins) + list(outs): w *= (nb or [1])[0]; W[0x30000000 + 4 * k] = h << 16 | -(-w // 8) * 8 * c; W[0x300000c4 + 4 * k] = w
    W[0x202408e4] = sum({1 << k // 2 for k in [k for k, _ in ins] + [k for k, _ in outs] + list(more)})   # enable mask, one bit per pair of streams
    W.update({0x300000c4 + 4 * k: 0 for k, _ in ins}); return W   # the host pads the input width
def hubaddr(a, h):
    """address of a word of the hub-0 converter in the converter of hub h"""
    return a + {0x2020: 0x8000, 0x2060: 0x10000, 0x2070: 0x20000}[a >> 16] * h
def out16(O, hub=0, stream=0):
    """registers of the output converter for 16-bit data (channels = multiple of 8): tiles are 4 columns wide"""
    import json; h, w, c = O; W4 = -(-w // 4); c8 = -(-c // 8) * 8; N = {"oc": c, "oc8": c8, "ou": -(-w // 8) * c, "o(W4-1)c": (W4 - 1) * c, "oW4": W4, "oW4c8": W4 * c8, "oW4c": W4 * c, "owc8": w * c8, "oW8c8": -(-w // 8) * c8, "o(W4)(c8-1)": W4 * (c8 - 1), "o2frame": h << 16 | 2 * w * c}
    return {(hubaddr(int(a, 16), hub) if a.startswith("0x20") else int(a, 16) + 4 * stream): int(v if isinstance(v, int) else N[v[0]] * v[1] + v[2]) for a, v in json.load(open(os.path.join(HERE, "data/io_out16.json")))["words"].items()}
def recs(v):
    """record layout [(addr, words)]"""
    raw = open(f"/dev/shm/hailo_swarm/m2/p/{v['n']}/m.hef", "rb").read(); hef, _, _, bo = load(f"/dev/shm/hailo_swarm/m2/p/{v['n']}/m.hef"); return [(ad, len(d) // 4) for op in ops(hef) for a in op.actions if a.WhichOneof("action") == "write_data_ccw_ptr" for ad, d, _ in stream(raw[bo + a.write_data_ccw_ptr.offset:][:a.write_data_ccw_ptr.size]) if ad >= 0x20000000]
LANES = (6, 8, 8, 8)   # lanes from hub h to hub h - 1. Hub 0: 7 lanes hang on the chip, stock never uses more than 6 (42 contexts of large nets)
HEAVY = []; WIDE = set()   # sources that should move two words per 2 steps (set by owncc), and those that do
def route(nets):
    """joined ports (RULES 103.229 / 265): a heavy stream takes its port and the neighbour (p, p ^ 1) at both ends and a pair of lanes; the even lane goes from the even port to the even port. What does not fit stays single"""
    WIDE.clear(); hv = [h for h in HEAVY if any(h == a for a, _ in nets)]
    while hv:
        try: r = route2(nets, hv); WIDE.update(hv); return r
        except Narrow as e: WHY[e.args[0]] = e.args[1]; hv = [h for h in hv if h != e.args[0]]
    return route1(nets)
class Narrow(Exception): pass
WHY = {}   # stream -> why it stays on one port
def route2(nets, hv):
    ix = lambda z: (1, 0x22) if z[0] == "H" else (z[1] // 2, 8 * (z[1] % 2) + z[2]); srcs = {ix(a) for a, _ in nets if a[0] == "C"}; base = [(a, d) for a, d in nets if a not in hv]; W = {}; use = [[False] * 8 for _ in range(4)]; D = [[0x3f] * 38 for _ in range(4)]
    taken = {ix(z) for _, d in nets for z in d if z[0] == "C"}
    for src, dst in ((a, d) for h in hv for a, d in nets if a == h):
        if src[0] not in "CH" or any(z[0] != "C" for z in dst): raise Narrow(src, "goes to the host too")
        h, s = ix(src); at = {}
        if (h, s ^ 1) in srcs: raise Narrow(src, "neighbour output port used")
        for z in dst:
            g, p = ix(z); at.setdefault(g, []).append(p)
            if (g, p ^ 1) in taken: raise Narrow(src, f"neighbour input port of hub {g} place {p} used")
        W[h, 38 + (s // 2 if s < 0x20 else 8 + (s - 0x20) // 2)] = 1 + s % 2; s &= ~1
        for step in range(4):
            for p in at.pop(h, []): D[h][p & ~1] = s; D[h][p | 1] = s | 1; W[h, 49 + p // 2] = 1 + p % 2
            if not at: break
            l = next((l for l in range(0, LANES[h], 2) if not use[h][l]), None)
            if l is None: raise Narrow(src, f"no pair of lanes behind hub {h}")
            use[h][l] = use[h][l + 1] = True; D[h][0x18 + l] = s; D[h][0x19 + l] = s | 1; h = (h - 1) % 4; s = 0x10 + l
    try: R = route1(base, use)
    except ValueError: raise Narrow(hv[-1], "no lanes left for the other streams") from None
    for h in range(4):
        for i, x in enumerate(D[h]):
            if x != 0x3f:
                if R[HUB + 0x4000 * h + 4 * i] != 0x3f: raise Narrow(hv[-1], "hub place used twice")
                R[HUB + 0x4000 * h + 4 * i] = x
    R.update({HUB + 0x4000 * h + 4 * i: v for (h, i), v in W.items()}); return R
def route1(nets, use=None):
    """nets = [(source, [destinations])]; places: ("H", 0) host input 8-column form (hub 1, source 0x22), ("C", cluster, port), ("F",) format converter input (hub 0, dest 0x20), ("D", k) device-to-host stream k (hub k mod 4, dest 0x22 + k div 4). Data moves hub h -> h - 1 (mod 4) on 8 lanes. -> register values per hub"""
    R = [[0x3f] * 38 for _ in range(4)]; R[0][0x22] = 0x20 if any(z == ("F",) for _, d in nets for z in d) else 0x3f
    for z in {z for _, d in nets for z in d if z[0] == "F" and len(z) > 1}: R[z[1] % 4][0x22 + z[1] // 4] = 0x20   # ("F", stream): converter of hub stream % 4
    use = use or [[False] * 8 for _ in range(4)]
    for src, dst in nets:
        h, s = (1, 0x22) if src[0] == "H" else (src[1], src[2]) if src[0] == "S" else (src[1] // 2, 8 * (src[1] % 2) + src[2]); at = {}
        for z in dst:
            if z[0] == "P": at.setdefault(z[1], []).append(z[2]); continue   # converter input (hub, port)
            at.setdefault((z[1] % 4 if len(z) > 1 and z[0] == "F" else 0 if z[0] == "F" else z[1] % 4 if z[0] == "D" else z[1] // 2), []).append(0x20 if z[0] == "F" else 0x22 + z[1] // 4 if z[0] == "D" else 8 * (z[1] % 2) + z[2])
        for step in range(4):
            for p in at.pop(h, []):
                if R[h][p] != 0x3f: raise ValueError(f"hub {h} port {p} used twice")
                R[h][p] = s
            if not at: break
            l = next((l for l in range(LANES[h]) if not use[h][l]), None)
            if l is None: raise ValueError(f"no free lane between hub {h} and {(h - 1) % 4}")
            use[h][l] = True; R[h][0x18 + l] = s; h = (h - 1) % 4; s = 0x10 + l
        if at: raise ValueError("destination not reached")
    return {HUB + 0x4000 * h + 4 * i: x for h in range(4) for i, x in enumerate(R[h])}
if __name__ == "__main__":
    from xb1 import samples
    A = S12(); C = collections.Counter(); bad = collections.Counter()
    for k in range(5):
        H = lambda s: int(hashlib.md5(str((s[2]["I"], s[2]["O"])).encode()).hexdigest(), 16) % 5; M = fit([s for s in A if H(s) != k])
        for d, q, v in [s for s in A if H(s) == k]:
            try: w = {a: ev(M[a], dict(nums(v["I"][0][1:], v["O"][0][1:], 0), S=v["R"][0x202004e4]), dict(q, row=v["R"][0x202004e4] == 0x4000)) for a in M}
            except (KeyError, TypeError) as e: C["refused"] += 1; continue
            b = [hex(a) for a in w if w[a] != v["R"][a]]; C["wrong" if b else "right"] += 1; bad.update(b)
    print("hold-out I/O words:", dict(C), bad.most_common(5)); r = collections.Counter()
    for v in pickle.load(open("/dev/shm/hailo_swarm/m2/ios.pkl", "rb")):
        if len(v["order"]) != 12: continue
        (nm, c, w, U, ED, B, _), = samples(v["n"]); R = route([(("H", 0), [("C", c, U["IN"][0] if isinstance(U["IN"], list) else min(U["IN"]))]), (("C", c, min(U["OUT"])), [("F",)])]); r[all(v["R"][a] == x for a, x in R.items())] += 1
    print("routing registers equal:", dict(r)); M = fit(A); lay = recs(A[0][2]); same = all(recs(s[2]) == lay for s in A[:12]); print("record layout constant:", same, len(lay)); os.makedirs(os.path.join(HERE, "data"), exist_ok=True); pickle.dump(dict(M=M, lay=lay), open(HP, "wb")); print("words", len(M), "constant", sum(w[0] == "f" and w[1][0] == "c" for w in M.values()), "zero", sum(w == ("f", ("c", 0), len(A)) for w in M.values()), "none", [hex(a) for a, w in M.items() if w is None], "splits", collections.Counter(w[1] for w in M.values() if w and w[0] == "s"))
