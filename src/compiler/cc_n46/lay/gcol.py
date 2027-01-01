"""gcol.py: program generator order col (3x3 stride 1 and fused, full-width buffers): phrase book of loop trees with counts = constant or c + k.
 python gcol.py K S FU [keys]: hold-out over whole old classes and shapes"""
import lnb as B, os, sys, collections, pickle, mylib as ML, lp, phc, itertools
K2 = {}
def pc(p, ho): return "0" if p == 0 else "F" if p == ho + 1 else "o" if ho == 1 else "1" if p == 1 else "L" if p == ho else "m"
def feats(e, kind, p, v):
    V, R, ho, G, c = e["V"], e["R"], e["ho"], e["G"], e["c"]; vl = v == V - 1
    P = pc(p, ho); vv = "o" if V == 1 else "f" if v == 0 else "l" if vl else "m"; pa = "m" if P in "1L" else P
    return dict(G=G, pa=pa, va=vv, pb=P if P == "1" and vv in "fo" else pa, R=R, R1=min(R, 2) if V == 1 else 0, GR=G * R, R2=min(R, 2), p=pc(p, ho), v="o" if V == 1 else "f" if v == 0 else "l2" if vl and V == 2 else "l" if vl else "m", V2=V == 2, V=min(V, 4), w8=e["w"] % B.LN * 8 // B.LN if vl else 0, w8a=e["w"] % B.LN * 8 // B.LN, wl=e["w"] % B.LN * 8 // B.LN != 0, c3=min(c, 3), c4=min(c, 4), c5=min(c, 5), c2=c % 2, fr=e.get("fr") or 0, N=e["nsc"], N3=min(e["nsc"], 3), pz=e["pz"], pf=e["pf"], n1=e["I"][0]["n"] > 1, h2=e["h"] % 2, no=len(e["O"]))
mac = lambda x: x[2][0] >> 21 & 1 if x[0] == "r" else any(map(mac, x[2]))
sto = lambda x: x[2] == (0x200, 0x10800000, 0x429) if x[0] == "r" else any(map(sto, x[2]))
def split(D):
    """cell -> load part (ca), kernel part (cb: first .. last node with a MAC word), store part (cc)"""
    o = {}
    for (k, p, v), x in D.items():
        if k != "cell": o[k, p, v] = x; continue
        i = [j for j, y in enumerate(x) if mac(y)]; a, b = (i[0], i[-1] + 1) if i else (len(x),) * 2
        if not i and any(map(sto, x)): a = b = next(j for j, y in enumerate(x) if y[0] == "r" and y[1] == 2) + 1
        o["cl", p, v], o["ca", p, v], o["cb", p, v], o["cc", p, v] = x[:1], x[1:a], x[a:b], x[b:]
    return o
KEYS = dict(cl=("G", "R", "pa", "v", "pz"), ca=("G", "pa", "va", "w8", "pz", "R1"), cb=("G", "pb", "va", "w8", "c4", "pz"), cc=("G", "p", "pz", "N3"), head=("p", "R", "v"), tail=("p", "v"))
if os.environ.get("K2") != "0": KEYS |= K2
def tpl(t, c): return tuple(x if x[0] == "r" else ("l", c.append(x[1]) or len(c), tpl(x[2], c)) for x in t)
def fill(t, n): return tuple(x if x[0] == "r" else ("l", n[x[1] - 1], fill(x[2], n)) for x in t)
z_ = lambda a: dict(k=0, c=1, N=1000).get(a, 3)
def interp(d, k):
    """key whose G was not seen: same phrase at two or more other G > 1 with counts linear in G"""
    G = k[0]; T = collections.defaultdict(list)
    for q, (t, o) in d.items():
        if q[1:] == k[1:] and q[0] > 1 and all(z and z[0] != "?" for z in o): T[t, tuple(z[0] for z in o)].append((q[0], [z[1] for z in o]))
    for (t, a), l in sorted(T.items(), key=lambda z: -len(z[1])):
        l.sort()
        if len(l) < 2 or G < 2 or G < l[0][0]: continue
        (g0, x), (g1, y) = l[0], l[-1]; r = [divmod(v - u, g1 - g0) for u, v in zip(x, y)]
        if any(m for _, m in r) or any(n[i] != x[i] + r[i][0] * (g - g0) for g, n in l for i in range(len(x))): continue
        return t, [(a[i], x[i] + r[i][0] * (G - g0)) for i in range(len(x))]
def learn(Z, K=KEYS):
    """book[kind][key] = (template, [("k", n) | ("c", k) | None (not decided)])"""
    S = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(set)))
    for e, _, D in Z:
        for (kind, p, v), x in D.items():
            f = feats(e, kind, p, v); c = []; t = tpl(x, c); S[kind][tuple(f[a] for a in K[kind])][t].add((e["c"], tuple(c), e["nsc"]))
    B = {}; two = collections.Counter()
    for kind, d in S.items():
        B[kind] = {}
        for k, m in d.items():
            if len(m) > 1: two[kind] += 1
            t, u = max(m.items(), key=lambda z: len(z[1])); o = []
            for i in range(len(next(iter(u))[1])):
                a = {(c, n[i]) for c, n, _ in u}; an = {(N, n[i]) for _, n, N in u}; ns = {n for _, n in a}; ds = {n - c for c, n in a}
                if len(ns) == 1: o.append(("k", ns.pop()) if len({c for c, _ in a}) > 1 or min(ds) < -2 or min(ds) > 1 else ("?", ns.pop(), next(iter(a))[0]))
                elif len(ds) == 1: o.append(("c", ds.pop()))
                elif len({n - N for N, n in an}) == 1: N, n = next(iter(an)); o.append(("N", n - N))
                elif len({n - 3 * c for c, n in a}) == 1: c, n = next(iter(a)); o.append(("3", n - 3 * c))
                else: o.append(None); two[kind + " count"] += 1
            B[kind][k] = (t, o)
        T = collections.defaultdict(set)  # a count seen for one c only takes the form it has in the same phrase of another key, if all of those agree with it
        for t, o in B[kind].values():
            for i, q in enumerate(o): q and q[0] != "?" and T[t, i].add(q)
        for t, o in B[kind].values():
            for i, q in enumerate(o):
                if q and q[0] == "?":
                    w = {z for z in T[t, i] if z[1] + z_(z[0]) * q[2] == q[1]}; kinds = {z[0] for z in T[t, i]}
                    if len(w) == 1 and len(kinds) == 1: o[i] = w.pop()
    return B, dict(two)
EDGES = {"ca": (3, 4, 1), "cb": (3, 5, 1), "cl": (4, 1), "cc": (3, 2), "head": ()}
SAME = {"cl": ("R",), "head": ("R",), "ca": ("w8",), "cb": ("w8",), "cc": ("N3",)}  # places whose value often does not matter
def val(q, e):
    """phrase with its counts for this layer, None when a count is open"""
    t, o = q; n = []
    for q in o:
        if q is None or q[0] == "?" and q[2] != e["c"]: return
        n.append(q[1] + e["c"] * dict(c=1).get(q[0], 3 if q[0] == "3" else 0) + (e["nsc"] if q[0] == "N" else 0))
    return None if any(x < 2 for x in n) else fill(t, n)
def derive(B, kind, k, e, deep=1):
    """unseen key: parallelogram of three seen phrases (gpt.corner); all that apply must agree. Else the same for other G, then linear in G"""
    import gpt; m = B.setdefault("memo", {}); z = (kind, e["c"], e["nsc"])
    if kind == "cc" and k[2] and k[3] > 1 and "ccpz" in os.environ.get("OWN_TRY", "").split(","):   # zero point and several subclusters
        D = B["cc"]; one = D.get((k[0], k[1], k[2], 1))   # padding pass: stores nothing, so the number of subclusters does not matter; other passes: as without zero point, when both agree for one subcluster
        q = one if k[1] == "0" else D.get((k[0], k[1], 0, k[3])) if one and one == D.get((k[0], k[1], 0, 1)) else None
        if q: return val(q, e)
    if z not in m: m[z] = {q: v for q, x in B[kind].items() if (v := val(x, e)) is not None}
    d = m[z]; f = B.setdefault("memd", {})
    if (z, k) not in f:
        for a in SAME[kind] if k[PI[kind]] in "0F" or kind in ("cl", "head", "cc") else ():  # the same phrase for every other value of that place (3 or more seen)
            i = KEYS[kind].index(a); v = {q[i]: x for q, x in d.items() if q[:i] + q[i + 1:] == k[:i] + k[i + 1:] and q != k and not (a in ("R", "R1") and min(q[i], 2) != min(k[i], 2))}
            if len(v) >= (2 if a in ("R", "R1") else 3) and len(set(v.values())) == 1: f[z, k] = next(iter(v.values())); return f[z, k]
        for i in EDGES.get(kind, ()):
            if k[PI[kind]] == "0" and KEYS[kind][i] != "w8": continue  # the prefetch pass has padding phrases of its own
            R = collections.Counter(); gpt.corner({q: v for q, v in d.items() if q != k}, kind, k, i, R)
            if len(R) > 1: f[z, k] = None; break
            if R: f[z, k] = next(iter(R)); break
        else: f[z, k] = None
    if f[z, k] is None and deep and K_G(kind) and k[0] > 1:
        D = {g: d.get((g,) + k[1:]) or derive(B, kind, (g,) + k[1:], e, 0) for g in range(2, 9) if g != k[0]}; return gpt.interp({g: v for g, v in D.items() if v is not None}, k[0])
    return f[z, k]
PI = {kd: next(i for i, a in enumerate(K) if a in ("p", "pa", "pb")) for kd, K in KEYS.items()}
K_G = lambda kind: KEYS[kind][0] == "G"
def getter(B, e, K=KEYS):
    mem = {}
    def get(kind, p, v):   # the phrase depends only on the class of the pass and of the block
        k = kind, pc(p, e["ho"]), 0 if v == 0 else 2 if v == e["V"] - 1 else 1
        if k not in mem: mem[k] = get_(kind, p, v)
        return mem[k]
    def get_(kind, p, v):
        f = feats(e, kind, p, v); k = tuple(f[a] for a in K[kind])
        q = B[kind].get(k) or (interp(B[kind], k) if K[kind][0] == "G" else None)
        x = val(q, e) if q else None
        if x is None and os.environ.get("ANALOG") != "0" and kind in EDGES: x = derive(B, kind, k, e)
        if x is not None: return x
        if q is None: raise KeyError(f"phrase {kind}")
        t, o = q; n = []
        for q in o:
            if q is None or q[0] == "?" and q[2] != e["c"]: raise KeyError(f"count {kind}")
            n.append(q[1] + e["c"] * dict(c=1).get(q[0], 3 if q[0] == "3" else 0) + (e["nsc"] if q[0] == "N" else 0))
        if any(x < 2 for x in n): raise KeyError(f"count {kind} < 2")
        return fill(t, n)
    return get
def gen(B, e):
    g = getter(B, e); return phc.compose(e, lambda k, p, v: g("cl", p, v) + g("ca", p, v) + g("cb", p, v) + g("cc", p, v) if k == "cell" else g(k, p, v))
def test(Z, H, F=5):
    C = collections.Counter(); ex = []
    for i in range(F):
        B, two = learn([z for z in Z if H(z[0]) % F != i])
        for e, _, _ in Z:
            if H(e) % F != i: continue
            try: g = gen(B, e)
            except KeyError as y: C[str(y)] += 1; continue
            ok = g == lp.tree(e["r"]["PROG"], e["r"]["L"][0xcc]); C["equal" if ok else "WRONG"] += 1; ok or ex.append((e["r"]["probe"], e["r"]["name"]) + tuple(e[k] for k in ("h", "w", "c", "o", "G", "R", "nsc", "fr")))
    return dict(C), ex
def load(k, s, fu): return [(z[0], z[1], split(z[2])) for z in pickle.load(open(f"{ML.xlib.H0}/data/phc_{k}{s}{fu}.pkl", "rb")) if z[1] == "equal" and not z[0]["ip"] and not z[0]["op"]]
if __name__ == "__main__":
    k, s, fu = map(int, sys.argv[1:4]); Z = load(k, s, fu); from gpt import md
    if "keys" in sys.argv:
        for kind in KEYS:  # which extra feature removes conflicts, which key part is needless
            def bad(K): _, t = learn(Z, {**{a: () for a in KEYS}, kind: K}); return t.get(kind, 0) + t.get(kind + " count", 0)
            K = list(KEYS[kind]); b = bad(K)
            for a in list(K):
                if bad([q for q in K if q != a]) <= b: K.remove(a)
            print("   minimal", kind, K, "classes", len(learn(Z, {**{a: () for a in KEYS}, kind: K})[0][kind])); al = [a for a in feats(Z[0][0], kind, 0, 0) if a not in K]; print(kind, "conflicts", b, "with one more", sorted((bad(K + [a]), a) for a in al)[:4] if b else "", "without", [(bad([q for q in K if q != a]), a) for a in K], flush=True)
        sys.exit()
    B, two = learn(Z); pickle.dump(B, open(f"{ML.xlib.H0}/data/pc_{k}{s}{fu}.pkl", "wb")); print("layers", len(Z), "book", {a: len(d) for a, d in B.items()}, "conflicts", two)
    for nm, H in (("class", lambda e: md(ML.key(e, "conv", k, s))), ("shape", lambda e: md([e[z] for z in "hwco"]))): print("hold-out by", nm, *test(Z, H)[:1], test(Z, H)[1][:3], flush=True)
