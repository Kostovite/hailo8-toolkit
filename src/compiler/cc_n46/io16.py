"""io16.py: global registers for nets with several 16-bit outputs. For n outputs the event routing (0x2024....) and the converter slots are a fixed table; the other words are constants or a * size + b of one tensor.
 fit(dirs) -> data/io16.json;  words(I, outs) -> ({addr: word}, slots)   python io16.py fit"""
import json, os, sys, collections, itertools; HERE = os.path.dirname(os.path.abspath(__file__)); PATH = HERE + "/data/io16.json"
up = lambda a, b: -(-a // b)
def sizes(T, inp):
    h, w, c = T; B = 1 if inp else 2; t = 8 if inp else 4; W = up(w, t); c8 = up(c, 8) * 8
    F = {"h": h, "w": w, "c": c, "c8": c8, "W": W, "W8": up(w, 8), "wc": w * c, "Wc": W * c, "Wc8": W * c8, "W8c": up(w, 8) * c, "W8c8": up(w, 8) * c8, "wc8": w * c8, "(W-1)c": (W - 1) * c, "(W-1)c8": (W - 1) * c8, "W(c-1)": W * (c - 1), "W(c8-1)": W * (c8 - 1), "c8/8": c8 // 8, "Wc8/8": W * c8 // 8, "wB": w * B, "frame": h << 16 | w * c * B, "frame8": h << 16 | up(w, 8) * 8 * c * B, "frame88": h << 16 | up(w, 8) * 8 * c8 * B, "framec8": h << 16 | w * c8 * B, "hW": h * W, "hw": h * w, "hWc": h * W * c, "hWc8": h * W * c8, "hwc": h * w * c, "(w-1)": w % 8, "wt": (w - 1) % 8 + 1, "wcB/8": up(w * c * B, 8), "frameu": h << 16 | up(w * c * B, 8) * 8, "m": (1 << ((w - 1) % 8 + 1)) - 1}
    return F
def feats(I, outs): return {(i, k): v for i, T in enumerate([I] + list(outs)) for k, v in sizes(T, i == 0).items()}
def fit1(ys, Fs):
    if len(set(ys)) == 1: return ["c", ys[0]]
    best = None
    for k in Fs[0]:
        x = [f[k] for f in Fs]; j = next((j for j in range(len(x)) if x[j] != x[0]), None)
        if j is None: continue
        a, r = divmod(ys[j] - ys[0], x[j] - x[0]) if x[j] > x[0] else divmod(ys[0] - ys[j], x[0] - x[j])
        if r or a <= 0: continue
        b = ys[0] - a * x[0]
        if all(y == a * z + b for y, z in zip(ys, x)):
            q = (abs(b) + (a - 1) + (0 if a in (1, 2, 4, 8) else 100) - (.5 if k[1] == "wcB/8" and b == -1 else 0), len(k[1]))
            if best is None or q < best[0]: best = (q, ["f", k[0], k[1], a, b])
    return best and best[1]
def ev(w, F): return w[1] if w[0] == "c" else F[w[1], w[2]] * w[3] + w[4]
# (outputs, input channels) proven on the chip with our own clusters; everything else is refused
def table(n, c=None, ask=False):
    M = json.load(open(PATH)).get(str(n)) if os.path.exists(PATH) else None; ok = bool(M and M["slots"] and (c is None or str(c) in M["by"]) and (c is None or [n, c] in PROVEN or os.environ.get("OWN_IO16")))
    if ask: return ok
    if not ok: raise ValueError(f"no table for {n} outputs with 16 bit data and {c} input channels")
    return M
PROVEN = [[2, 3], [2, 8], [3, 3], [3, 8], [4, 3], [4, 8]]
def words(I, outs):
    M = table(len(outs), I[2]); F = feats(I, outs); W = {int(a, 16): ev(w, F) & 0xffffffff for a, w in M["by"][str(I[2])]["words"].items()}; return W, M
if __name__ == "__main__":
    import glob; src = open("/dev/shm/hailo_swarm/m2/slot.py").read().split("if __name__")[0]; g_ = {}; exec(src, g_); one_ = g_["one"]; G = collections.defaultdict(list); import pickle, lds
    for d in sorted(glob.glob("/dev/shm/hailo_swarm/m2/p/z[qrs]*")):
        if not os.path.exists(d + "/ok"): continue
        try: R, E, back_, o = one_(d); P = {r["name"]: r["nb"][0] for r in lds.one(os.path.basename(d)) if r.get("port") == "OUT"}
        except Exception as e: print("ERR", d[-5:], repr(e)[:80]); continue
        O = sorted((e for e in E if e[1] == "D2H"), key=lambda e: e[2]); i = next(e for e in E if e[1] != "D2H"); hn = json.load(open(d + "/m.hn.json"))["layers"]; inl = next(v for v in hn.values() if v["type"] == "input_layer")["output_shapes"][0]
        pt = {}
        for (h, p), s in back_.items():
            if isinstance(s, str): src_ = P.get(s, s); k = next((j for j, e in enumerate(O) if e[0].split("/")[-1] == src_), None); pt[k if k is not None else src_] = (h, int(p, 16))
        hub = {hex(0x29040000 + 0x4000 * h + 4 * int(p, 16)): s[1] for (h, p), s in back_.items() if not isinstance(s, str)}
        G[len(O)].append((os.path.basename(d), R, inl[1:], [(e[5], e[6], e[7]) for e in O], tuple(e[2] for e in O), pt, hub, i[2], [e[9] for e in O]))
    out = {}
    for n, l in sorted(G.items()):
        sg = collections.Counter(repr((x[4], sorted(x[5].items(), key=str), sorted(x[6].items()), x[7])) for x in l); print(n, "samples", len(l), "slot tables", len(sg), sg.most_common(1)[0][0][:400], {tuple(x[8]) for x in l})
        l = [x for x in l if repr((x[4], sorted(x[5].items(), key=str), sorted(x[6].items()), x[7])) == sg.most_common(1)[0][0]]; by = {}; hb = set()
        for x in l: hb |= {((a - 0x29040000) // 0x4000, x[1][a]) for a in x[1] if a >> 16 == 0x2904 and (a & 0x3fff) // 4 < 0x20 and x[1][a] in range(0x20, 0x26)}
        for c in sorted({x[2][2] for x in l}):
            m = [x for x in l if x[2][2] == c]; Fs = [feats(x[2], x[3]) for x in m]; W = {}; bad = {}
            if len(m) < 5: print("   c", c, "only", len(m)); continue
            for a in sorted({a for x in m for a in x[1] if a >> 16 != 0x2904}):
                y = [x[1].get(a, 0) for x in m]; w = fit1(y, Fs)
                if w is None: bad[hex(a)] = y[:6]
                else: W[hex(a)] = w
            H = lambda x: sum(map(ord, x[0])) % 4; ho = collections.Counter()
            for k in range(4):   # hold-out
                tr = [j for j, x in enumerate(m) if H(x) != k]; te = [j for j, x in enumerate(m) if H(x) == k]
                if len(tr) < 3 or not te: continue
                for a in W:
                    y = [x[1].get(int(a, 16), 0) for x in m]; w = fit1([y[j] for j in tr], [Fs[j] for j in tr])
                    for j in te: ho["none" if w is None else ev(w, Fs[j]) == y[j]] += 1
            print("   c", c, "samples", len(m), "words", len(W), "without", len(bad), list(bad.items())[:3], "hold-out", dict(ho))
            if not bad: by[c] = dict(words=W)
        print("   input leaves", sorted(hb)); out[n] = dict(streams=l[0][4], slots=[l[0][5][j] for j in range(n)] if all(j in l[0][5] for j in range(n)) else None, hub=l[0][6], insys=l[0][7], src=sorted(hb)[0] if len(hb) == 1 else sorted(hb), by=by)
    pickle.dump(G, open("/dev/shm/hailo_swarm/m2/io16g.pkl", "wb"))
    if "fit" in sys.argv or 1: json.dump(out, open(PATH, "w"))
