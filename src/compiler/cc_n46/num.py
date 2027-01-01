"""num.py: the number-dependent contents of a layer (weights + biases stream, APU block, IA word, SC word) from the quantized parameters; test against oracle layers"""
from feat import *; import io, tarfile, functools, numpy as np
sys.path.insert(0, "../../hefre/onefac")
LN = [0, 2, 4, 6, 1, 3, 5, 7]; D_ = "/dev/shm/hailo_swarm/m2/p"
def loadpar(har):
    t = tarfile.open(har); n = next(x for x in t.getnames() if x.endswith(".q.npz")); z = np.load(io.BytesIO(t.extractfile(n).read()), allow_pickle=True); P = collections.defaultdict(dict)
    for k in z.files:
        a = k.split("/", 2)
        if len(a) == 3: P[a[1]][a[2].split(":")[0]] = z[k]
    return dict(P)
par = functools.lru_cache(4)(lambda probe: loadpar(f"{D_}/{probe}/q.har"))

i0 = lambda v: int(np.asarray(v).reshape(-1)[0])
def lane(p, mode=0, wide=False):
    """43 words of an APU from the piecewise numbers"""
    x, m, e, off = (np.asarray(p["output_stage/piecewise/" + k]).reshape(-1).tolist() for k in ("x_points", "slopes_m", "slopes_e", "offsets")); pad = lambda v, n: ([int(a) for a in v] + [int(v[-1])] * n)[:n]
    mx, mo = 0xffffffff if wide else 0xffff, 0xffffffff if wide or mode & 8 else 0x1fff   # mode 8 = 16-bit result: the offset (zero point of the output) is a full number
    return [mode, 0] + [a & mx for a in pad(x[1:], 8)] + [a & 0xffffffff for a in [(a & 0xfff) | b << 12 for a, b in zip(pad(m[1:], 9), pad(e[1:], 9))] ] + [a & mo for a in pad(off[1:], 9)] + [0xa] + [0] * 14
IDENT = [0] * 10 + [0x200] * 9 + [0] * 9 + [0xa] + [0] * 14
def rounds(O8, nsc, G):
    """output groups of 8 of every subcluster, per round: subcluster j takes G groups of each round of nsc * G"""
    return [[[g for g in range(t + j * G, t + j * G + G)] for t in range(0, O8, nsc * G)] for j in range(nsc)]
def wsteps(K, rs, order="r1"):
    """conv weights of one subcluster (rs = its rounds) in file order"""
    kh, kw, ci, co = K.shape; K = np.pad(K, ((0, 0),) * 3 + ((0, 8 * max(g + 1 for r in rs for g in r) - co if co < 8 * max(g + 1 for r in rs for g in r) else -co % 8),)); Y = range(kh - 1, -1, -1); X = range(kw - 1, -1, -1); C = range(ci - 1, -1, -1)
    st = dict(kc=lambda: [(y, x, i) for y in Y for i in C for x in X], r1=lambda: [(y, x, i) for i in C for y in Y for x in X], col=lambda: [(y, x, i) for i in C for x in X for y in reversed(Y)], mid=lambda: [(1, x, i) for i in C for x in X] + [(y, x, i) for i in C for x in X for y in (0, 2)])[order](); y, x, i = np.array(st).T; out = []
    for r in reversed(rs):
        if r: G = [8 * g + l for g in reversed(r) for l in LN]; out.append(K[y, x, i][:, G].reshape(-1))
    return np.concatenate(out) if out else np.zeros(0, np.int8)
def dwsteps(K, order="r1"):
    kh, kw, c = K.shape[:3]; c8_ = -(-c // 8) * 8; K = np.pad(K[..., 0] if K.ndim == 4 else K, ((0, 0), (0, 0), (0, c8_ - c))); Y = range(kh - 1, -1, -1); X = range(kw - 1, -1, -1); st = [(y, x) for y in Y for x in X] if order == "r1" else [(y, x) for x in X for y in reversed(Y)]; return np.array([K[y, x, 8 * g + q] for g in range(c8_ // 8 - 1, -1, -1) for y, x in st for q in LN])
def bias8(b): return np.repeat(np.asarray(b).astype("<i2"), 8).tobytes()
def stream(b, w): w = w.astype(np.int8).tobytes(); return bias8(b) + bytes(-len(w) % 64) + w
def padto(b, n): b = np.asarray(b).reshape(-1); return np.pad(b, (0, n - len(b)))
def wt(op, p, nsc, order="r1", G=None):
    if op == "dw": K = p["kernel"]; c8_ = -(-K.shape[2] // 8) * 8; return [stream(padto(p["bias"], c8_), dwsteps(K, order))]
    K = p["kernel"]; K = K[0] if K.ndim == 5 else K; o = K.shape[3]; b = padto(p["bias"], o + 8 * nsc * 9); out = []
    for rs in rounds(-(-o // 8), nsc, G or -(o // -8 // nsc)): out.append(stream(np.concatenate([b[8 * g:8 * g + 8] for r in rs for g in r] or [b[:0]]), wsteps(K, rs, order)))
    return out
if __name__ == "__main__" and sys.argv[1] == "test":
    C = collections.defaultdict(collections.Counter); ex = {}; WG = collections.defaultdict(list)
    for r in rows(refresh=False):
        h = r["hn"]
        if not h or h["type"] in ("input_layer", "output_layer"): continue
        b = base(r); P = par(r["probe"])[r["name"]]; op = h["type"]; key = (op, b["k"], b["s"], len(h["input"]))
        if op in ("conv", "dw"):
            for od, G in [(od, G) for G in (range(1, 9) if op == "conv" else (0,)) for od in (("r1", "col", "mid") if op == "conv" and b["k"] > 1 else ("r1", "col") if b["k"] > 1 else ("r1",))]:
                W_ = wt(op, P, r["nsc"], od, G); ok = all(x is not None and (len(x) >= len(y) and x.endswith(y) and not any(x[:-len(y)])) for x, y in zip(r["WT"], W_)); perm = sorted(x.lstrip(b"\0") for x in r["WT"] if x) == sorted(y.lstrip(b"\0") for y in W_)
                if ok or perm: break
            if ok: WG[key].append((od, G, r["nsc"], -(-b["o"] // 8), -(-b["c"] // 8), -(-b["w"] // 8), b["w"], b["c"], r["probe"], r["name"]))
            res = "wt " + (od if ok else "PERM " + od if perm else "NO"); C[key][res + (" n%d" % min(r["nsc"], 2))] += 1; ex.setdefault((key, res, b["o"] % 8), (r["probe"], r["name"], b, [len(x) if x else 0 for x in r["WT"]], [len(y) for y in W_]))
        A = [list(a) if a else None for a in r["APU"]]; q = lane(P) if "output_stage/piecewise/x_points" in P else None
        res = "apu " + ("own" if all(a == q for a in A) else "ident" if all(a == IDENT for a in A) else "none" if not any(A) else "NO"); C[key][res] += 1; ex.setdefault((key, res), (r["probe"], r["name"], A[0] and [hex(v) for v in A[0][:29]], q and [hex(v) for v in q[:29]]))
        sh = i0(P["output_stage/mult_shift"]) if "output_stage/mult_shift" in P else 0
        for i, v in enumerate(r["IA"][0] or []) if r["IA"] else []: C[key][f"ia{i} " + ("2^sh" if v == 1 << sh else hex(v) if v < 16 else "?")] += 1
        for i in range(7): v = {s[i] if s else None for s in r["SC"]}; C[key][f"sc{i} n{len(v)}"] += 0 if v == {0} else 1
    for k, v in C.items(): print(k, dict(v))
    for k, v in ex.items():
        if "NO" in k[1] or "PERM" in k[1]: print(k, v)
    pickle.dump(dict(WG), open("/dev/shm/hailo_swarm/m2/wg.pkl", "wb"))
elif __name__ == "__main__":
    for pr, nm in (x.split("/") for x in sys.argv[1:]):
        P = par(pr)
        for k, v in sorted(P[nm].items()): v = np.asarray(v); print(k, v.shape, v.dtype, v.reshape(-1)[:6])
