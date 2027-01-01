"""gpt.py: program generator, order r1, phrase book of loop trees. python gpt.py K S FU : hold-out over whole old classes / shapes. test = canonical tree equality with the stock program (outer loops opened)"""
import lnb as B, os, sys, collections, pickle, hashlib, mylib as ML, lp
from phr2 import flat, cy
def keys(e, r, v, q):
    ho, V, R, G = e["ho"], e["V"], e["R"], e["G"]; rl, vl, ql = r == ho - 1, v == V - 1, q == R - 1; h2 = e["h"] % 2; fr = e.get("fr") or 0
    return dict(load=(G, "f" if v == 0 else "l" if vl and v > 1 else "m"), iter=(G, r == 0, h2 if rl else 0, v == 0, e["w"] * 8 // B.LN % 16 if vl else 0, fr), tail=(G, e["nsc"], ql, vl, v == 0, r == 0), nxt=("e", h2) if rl else ("l" if r == ho - 2 and h2 else "m",))
def learn(Z):
    B = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for e, (pro, cells) in Z:
        B["pro"][0][pro] += 1; seen = set()
        for r, v, q, ld, it, tl, nx in cells:
            k = keys(e, r, v, q); s = tuple(k.items())
            if s in seen: continue
            seen.add(s); B["load"][k["load"]][ld] += 1; B["iter"][k["iter"]][it] += 1; B["tail"][k["tail"]][tl] += 1
            if v == e["V"] - 1 and q == e["R"] - 1: B["nxt"][k["nxt"]][nx] += 1
    return {a: {k: c.most_common(1)[0][0] for k, c in d.items()} for a, d in B.items()}, {a: sum(len(c) > 1 for c in d.values()) for a, d in B.items()}, B
def interp(d, G):
    """phrase of an unseen G: same tree at two or more other G > 1, loop counts linear in G"""
    P = sorted((g, p) for g, p in d.items() if g > 1)
    def tpl(p, c): return tuple(x if x[0] == "r" else ("l", c.append(x[1]) or 0, tpl(x[2], c)) for x in p)
    T = collections.defaultdict(list)
    for g, p in P: c = []; T[tpl(p, c)].append((g, c))
    for t, l in sorted(T.items(), key=lambda z: -len(z[1])):
        if len(l) < 2 or G < 2 or G < l[0][0]: continue
        (a, x), (b, y) = l[0], l[-1]; o = []
        for i in range(len(x)):
            s, r = divmod(y[i] - x[i], b - a)
            if r or any(c[i] != x[i] + s * (g - a) for g, c in l): break
            o.append(x[i] + s * (G - a))
        if len(o) < len(x) or any(z < 2 for z in o): continue
        it = iter(o); f = lambda p: tuple(z if z[0] == "r" else ("l", next(it), f(z[2])) for z in p); return f(t)
def tok(p):
    o = []
    for x in p: o += [x] if x[0] == "r" else [("(", x[1])] + tok(x[2]) + [(")",)]
    return o
def untok(s):
    st = [[]]; n = []
    for x in s:
        if x[0] == "(": st.append([]); n.append(x[1])
        elif x[0] == ")":
            if not n: return
            y = tuple(st.pop()); st[-1].append(("l", n.pop(), y))
        else: st[-1].append(x)
    return None if n else tuple(st[0])
def cut(a, c):
    i = 0
    while i < min(len(a), len(c)) and a[i] == c[i]: i += 1
    j = 0
    while j < min(len(a), len(c)) - i and a[-1 - j] == c[-1 - j]: j += 1
    return i, j
def swap(a, b, c):
    """a : b = c : ?  the place where c differs from a, put into b; it must be found there exactly once"""
    i, j = cut(a, c); m, n = list(a[i:len(a) - j]), list(c[i:len(c) - j])
    for l in range(0, 4):  # widen until the place is unique
        if i - l < 0 or not m and not l: continue
        x, y = a[i - l:i] + m + (a[len(a) - j:len(a) - j + l] if l else []), c[i - l:i] + n + (c[len(c) - j:len(c) - j + l] if l else [])
        h = [q for q in range(len(b) - len(x) + 1) if b[q:q + len(x)] == x]
        if len(h) == 1: return untok(b[:h[0]] + y + b[h[0] + len(x):])
        if not h: return
EDGE = dict(iter=(4,), tail=(1,))  # key place that is independent of the others: right edge w % 16, number of subclusters
def analog(d, a, k):
    """phrase of an unseen key from three seen ones (parallelogram over the edge place and the row / block flags); all that apply must agree"""
    R = collections.Counter()
    for e in EDGE[a]: corner(d, a, k, e, R)
    return next(iter(R)) if len(R) == 1 else None
def corner(d, a, k, e, R):
    for q, b in d.items():
        if q[e] == k[e] or q[:e] + q[e + 1:] != k[:e] + k[e + 1:] or a == "tail" and e == 1 and (min(q[1], 3) != min(k[1], 3)): continue
        for u, c in d.items():
            if u[e] != k[e] or u == k: continue
            z = d.get(u[:e] + (q[e],) + u[e + 1:])
            if z is None: continue
            p = swap(tok(z), tok(b), tok(c)) if z != c else b
            if p is not None: R[p] += 1
def store(d, k):
    """tail = store part (G, nsc) + end part (last round and block; first block, first row): each is taken from the keys that have it"""
    f = lambda q: q[2] and q[3]; S = collections.defaultdict(set); E = collections.defaultdict(set); g = k[2:] if f(k) else 0
    for q, p in d.items(): f(q) or S[q[:3]].add(p)
    for q, p in d.items():
        for s in S[q[:3]] if f(q) else (): p[:len(s)] == s and E[q[2:]].add(p[len(s):])
    if any(len(z) > 1 for z in [*S.values(), *E.values()]): return
    for q, p in d.items():
        if f(q) and not S[q[:3]]:
            for z in E[q[2:]]: p[-len(z):] == z and S[q[:3]].add(p[:-len(z)])
    G, n, l = k[:3]; s = next(iter(S[k[:3]]), None)
    if s is None: s = interp({a: next(iter(z)) for (a, b, c), z in S.items() if (b, c) == (n, l) and len(z) == 1}, G)
    if s is None and n > 2: s = interp({b: next(iter(z)) for (a, b, c), z in S.items() if (a, c) == (G, l) and b > 2 and len(z) == 1}, n)
    if s is None or g and len(E[g]) != 1: return
    return s + (next(iter(E[g])) if g else ())
def lk(B, a, k):
    if k in B[a]: return B[a][k]
    if (a, k) in B.setdefault("memo", {}): p = B["memo"][a, k]
    else:
        p = interp({q[0]: v for q, v in B[a].items() if q[1:] == k[1:]}, k[0]) if a in ("load", "iter", "tail") else None
        if p is None and a in EDGE and os.environ.get("ANALOG") != "0":
            p = store(B[a], k) if a == 'tail' else None; p = p or analog(B[a], a, k)
            if p is None and k[0] > 1:  # the same for the other G, then linear in G
                D = {g: B[a].get((g,) + k[1:]) or analog(B[a], a, (g,) + k[1:]) for g in range(2, 9) if g != k[0]}; p = interp({g: v for g, v in D.items() if v}, k[0])
        B["memo"][a, k] = p
    if p is None: raise KeyError(f"phrase {a}")
    return p
def close(B):
    """fill in every right edge phrase that follows from the known ones (three passes: derived phrases serve as corners too)"""
    import itertools; fr = {k[5] for k in B["iter"]}
    for _ in range(3):
        B.pop("memo", 0); N = {}
        for k in itertools.product(range(1, 9), (True, False), (0, 1), (True, False), range(16), fr):
            if k in B["iter"] or k[1] and k[2]: continue
            try: N[k] = lk(B, "iter", k)
            except KeyError: pass
        if not N: break
        B["iter"].update(N)
    B.pop("memo", 0); return B
def reps(L, f):
    o = ()
    for i, n in L: o += f(i) if n == 1 else (("l", n, f(i)),) if n > 1 else ()
    return o
def gen(B, e):
    ho, V, R, c = e["ho"], e["V"], e["R"], e["c"]
    def cell(r, v, q): k = keys(e, r, v, q); return lk(B, "load", k["load"]) + (("l", c, lk(B, "iter", k["iter"])),) + lk(B, "tail", k["tail"])
    def run(n, f, same):  # neighbours that are equal become one loop
        o = []; i = 0
        while i < n:
            j = i + 1; x = f(i)
            while j < n and same(i, j): j += 1
            o.append((x, j - i)); i = j
        m = []
        for x, k in o:
            if m and m[-1][0] == x: m[-1][1] += k
            else: m.append([x, k])
        return sum(((("l", k, x),) if k > 1 else x for x, k in m), ())
    def block(r, v):  # R rounds = one loop of R (its count is an operand), the words that end the block follow it
        if R == 1: return cell(r, v, 0)
        k = keys(e, r, v, 0); a = lk(B, "tail", k["tail"]); z = lk(B, "tail", keys(e, r, v, R - 1)["tail"])
        if z[:len(a)] != a: raise KeyError("round tail")
        return (("l", R, cell(r, v, 0)),) + z[len(a):]
    kv = lambda r: lambda i, j: all(keys(e, r, i, q) == keys(e, r, j, q) for q in range(R))
    def row(r): return run(V, lambda v: block(r, v), kv(r))
    pre = lambda r: () if r == 0 else lk(B, "nxt", keys(e, r - 1, 0, 0)["nxt"])
    return lk(B, "pro", 0) + run(ho, lambda r: pre(r) + row(r), lambda i, j: 0 < i and pre(i) == pre(j) and keys(e, i, V - 1, 0) == keys(e, j, V - 1, 0) and keys(e, i, 0, 0) == keys(e, j, 0, 0)) + lk(B, "nxt", keys(e, ho - 1, 0, 0)["nxt"])
def opened(t): return [x if x[0] != "it" else ("l",) + x[1:] for x in flat(t, 0)]
def test(Z, H, F=5):
    C = collections.Counter(); ex = []
    for i in range(F):
        B, am, _ = learn([z for z in Z if H(z[0]) % F != i]); os.environ.get('CLOSE') != '0' and close(B)
        for e, x in Z:
            if H(e) % F != i: continue
            try: g = gen(B, e)
            except KeyError as y: C[str(y)] += 1; continue
            ok = opened(g) == opened(lp.tree(e["r"]["PROG"], e["r"]["L"][0xcc])); C["equal" if ok else "WRONG"] += 1; ok or ex.append((e["r"]["probe"], e["r"]["name"], {k: e[k] for k in ("h", "w", "c", "o", "G", "R", "nsc")}))
    return C, am, ex
md = lambda x: int(hashlib.md5(repr(x).encode()).hexdigest(), 16)
if __name__ == "__main__":
    from multiprocessing import Pool
    k, s, fu = map(int, sys.argv[1:4]); Z = pickle.load((__import__("lzma").open if os.path.exists(f"{ML.xlib.H0}/data/ph2_{k}{s}{fu}.pkl.xz") else open)(f"{ML.xlib.H0}/data/ph2_{k}{s}{fu}.pkl.xz" if os.path.exists(f"{ML.xlib.H0}/data/ph2_{k}{s}{fu}.pkl.xz") else f"/dev/shm/hailo_layers/t/ph2_{k}{s}{fu}.pkl", "rb"))
    B, am, D = learn(Z); n0 = len(B["iter"]); close(B); print("iter phrases", n0, "closed to", len(B["iter"])); pickle.dump(B, open(f"{ML.xlib.H0}/data/pt_{k}{s}{fu}.pkl", "wb")); print("book", {a: len(d) for a, d in B.items()}, "keys with 2 forms", am, flush=True)
    for nm, H in (("class", lambda e: md(ML.key(e, "conv", k, s))), ("shape", lambda e: md([e[z] for z in "hwco"]))): C, am, ex = test(Z, H); print("hold-out by", nm, dict(C), ex[:5], flush=True)
