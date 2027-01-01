"""gp16.py: program generator for 16-bit convs, order r1. A cell first sums its input window over all channels (for the zero point of the weights), then loads and runs as the 8-bit cell:
 cell = SFIRST, (c - 1) x SREST, MID (sum store + load), c x ITER, TAIL"""
import gpt, phr2, lp, collections, keys1
from phr2 import flat, cy, direct
PW = phr2.PW; lk = gpt.lk
def keys(e, r, v, q):
    d = gpt.keys(e, r, v, q); i = d["iter"]; t = d["tail"]; V = e["V"]; vl = rr = v == V - 1; b = e.get("br") or 1; w = None
    if (e.get("fu") or 0) & 2:   # strip of a conv cut along the width: the padding flags belong to the picture, the end-of-row flag to the strip
        sp = e["sp"]
        l = v == 0 and sp == 0; rr = vl and sp == 2; i = i[:3] + (l, i[4] if rr else 0, i[5]); t = t[:4] + (l,) + t[5:]
        w = 0 if v == 0 or (sp == 1 and V == 2) else (0x38000 if e.get("s") == 2 else 0x500000) if sp == 0 and (V == 2 or not vl) else 0x18000
    s = i[1:] + ((rr, rr and v == 1),)
    return dict(sfirst=(1, *s), srest=(1, *s), mid=(e["G"], b, r == 0 and v == 0), iter=i, tail=t + (b,), nxt=d["nxt"], w0=w, sh=w is not None and vl and e["sp"] > 0 and e.get("s") == 2)
def short(p, on):
    """stride 2, strips after the first: a row ends one idle step earlier (0x18000, 7 x 0x38000 -> 7 x 0x18000); all 28 such stock strips"""
    if not on: return p
    a, b = ("r", 0, (0x18000, 0, 0)), ("l", 7, (("r", 0, (0x38000, 0, 0)),)); i = [i for i in range(len(p) - 1) if p[i] == a and p[i + 1] == b]
    if len(i) != 1: raise KeyError("strip: end of row")
    return p[:i[0]] + (("l", 7, (a,)),) + p[i[0] + 2:]
def word0(p, w): return p if w is None else (("r", p[0][1], (w,) + tuple(p[0][2][1:])),) + tuple(p[1:])   # first word of a cell: how the window moves on
NM = ("sfirst", "srest", "mid", "iter", "tail")
def cut(e):
    ho, V, R, c = e["ho"], e["V"], e["R"], e["c"]; N = ho * V * R
    if c < 3: return "few channels"
    if N > 3000: return "big"
    F = list(flat(lp.tree(e["r"]["PROG"], e["r"]["L"][0xcc]), c)); I = [i for i, x in enumerate(F) if x[0] == "it"]
    if len(I) != 2 * N: return "iteration loops"
    if any(F[i][1] != c - 1 for i in I[::2]) or any(F[i][1] != c for i in I[1::2]): return "count"
    S = []
    for i in I[::2]:
        n = 0; j = i; m = sum(map(cy, F[i][2]))
        while n < m: j -= 1; n += cy(F[j])
        if n != m: return "first sum step"
        S.append(j)
    Y = lambda x: x[0] == "r" and x[1] == 2; out = []
    for k in range(N):
        a, b = I[2 * k:2 * k + 2]; t = F[b + 1:S[k + 1] if k + 1 < N else len(F)]; r, v, q = k // (V * R), k // R % V, k % R; nx = ()
        if v == V - 1 and q == R - 1:
            y = [m for m, x in enumerate(t) if Y(x)]
            if len(y) != 1: return "row end"
            nx = tuple(t[y[0] + 2:]); t = t[:y[0] + 2]
        out.append((r, v, q, (tuple(F[S[k]:a]), F[a][2], tuple(F[a + 1:b]), F[b][2], tuple(t)), nx))
    return tuple(F[:S[0]]), out
def learn(Z):
    B = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for e, (pro, cells) in Z:
        B["pro"][0][pro] += 1; seen = set()
        for r, v, q, ph, nx in cells:
            k = keys(e, r, v, q); s = tuple(k.items())
            if s in seen: continue
            seen.add(s)
            for n, p in zip(NM, ph): B[n][k[n]][p] += 1
            if v == e["V"] - 1 and q == e["R"] - 1: B["nxt"][k["nxt"]][nx] += 1
    return {a: {k: c.most_common(1)[0][0] for k, c in d.items()} for a, d in B.items()}, {a: sum(len(c) > 1 for c in d.values()) for a, d in B.items()}, B
Z0, E1, A1 = ("r", 0, (0, 0, 0)), ("r", 0, (0x100000, 0xe0000001, 0x8020)), ("r", 0, (0x100000, 0xa0000001, 0x8060))   # MID ends with G x idle, G x E1, A1 when every bias is added once
rep = lambda n, x: x if n == 1 else (("l", n, x),) if n > 1 else ()
def bias(p, G, b):
    """MID for a bias that is added b times (bias feed repeat), from the phrase p for b = 1: the G bias words are read b times in a row, last time marked (0x6.., 0x2..), then the same for the second half.
    Same words as the stock phrases of all b > 1 (test: `gp16.py br`)"""
    e1 = rep(G, (Z0,)) + rep(G, (E1,)) + (A1,)
    if b == 1: return p
    if p[-len(e1):] != e1: raise KeyError("phrase mid: other end")
    r = lambda *w: ("r", 0, w); m = lambda x: rep(b - 2, (r(0, x, 0x8000 if x >> 28 == 0xe else 0x8040),))
    if b == 2: return p[:-len(e1)] + rep(G, (Z0, r(0, 0xe0000001, 0x8000))) + rep(G, (r(0x100000, 0x60000001, 0x8020), r(0, 0xa0000001, 0x8040))) + (r(0x100000, 0x20000001, 0x8020),)   # both stock layers with b = 2
    return p[:-len(e1)] + rep(G, (Z0,) + m(0xe0000001) + (r(0, 0x60000001, 0x8000),)) + rep(G, (r(0x100000, 0x60000001, 0x8020),) + m(0xa0000001) + (r(0, 0x20000001, 0x8000),)) + (r(0x100000, 0x20000001, 0x8020),)
def look(B, a, k):
    if k in B[a]: return B[a][k]
    if a == "tail":   # does not depend on the bias repeat (0 of 456 keys)
        if "tail1" not in B: B["tail1"] = {"tail": {q[:-1]: v for q, v in B[a].items()}}
        return lk(B["tail1"], "tail", k[:-1])
    if a in ("sfirst", "srest"): raise KeyError("phrase sum")
    if a == "mid":
        p = B[a].get((k[0], 1, k[2])) or gpt.interp({q[0]: v for q, v in B[a].items() if q[1:] == (1, k[2])}, k[0])
        if p is not None: p = bias(p, k[0], k[1])
    elif a == "iter": return lk(B, a, k)
    else: p = None
    if p is None: raise KeyError(f"phrase {a}")
    return p
def gen(B, e):
    ho, V, R, c = e["ho"], e["V"], e["R"], e["c"]
    if c < 3: raise KeyError("few channels")
    def cell(r, v, q): k = keys(e, r, v, q); return word0(look(B, "sfirst", k["sfirst"]), k["w0"]) + (("l", c - 1, look(B, "srest", k["srest"])),) + look(B, "mid", k["mid"]) + (("l", c, look(B, "iter", k["iter"])),) + short(look(B, "tail", k["tail"]), k["sh"])
    def run(n, f, same):
        o = []; i = 0
        while i < n:
            j = i + 1; x = f(i)
            while j < n and same(i, j): j += 1
            if o and o[-1][0] == x: o[-1][1] += j - i
            else: o.append([x, j - i])
            i = j
        return sum(((("l", k, x),) if k > 1 else x for x, k in o), ())
    def block(r, v):
        if R == 1: return cell(r, v, 0)
        a = look(B, "tail", keys(e, r, v, 0)["tail"]); z = look(B, "tail", keys(e, r, v, R - 1)["tail"])
        if keys(e, r, v, 0)["sh"]: raise KeyError("strip of stride 2 in several rounds")
        if z[:len(a)] != a: raise KeyError("round tail")
        return (("l", R, cell(r, v, 0)),) + z[len(a):]
    kv = lambda r: lambda i, j: keys(e, r, i, 0) == keys(e, r, j, 0) and keys(e, r, i, R - 1) == keys(e, r, j, R - 1)
    def two(r):
        """middle strip of two units: both blocks are the same and MUST be one loop of 2 (stock 408 / 408 rows). Written one behind the other the same instructions give wrong data (chip 2026-12-25): first word 0 of the second block relies on the loop"""
        if R > 1: raise KeyError("middle strip of two units in several rounds")
        ta, tz = (look(B, "tail", keys(e, r, v, 0)["tail"]) for v in (0, 1)); a, z = cell(r, 0, 0), cell(r, 1, 0)
        if s2 and keys(e, r, 1, 0)["sh"]: tz = short(tz, True)
        if tz[:len(ta)] != ta or gpt.opened(a + tz[len(ta):]) != gpt.opened(z): raise KeyError("middle strip of two units: blocks differ")
        return (("l", 2, a),) + tz[len(ta):]   # the end of the row comes after the loop
    s2 = e.get("s") == 2
    row = lambda r: two(r) if (e.get("fu") or 0) & 2 and e["sp"] == 1 and V == 2 else run(V, lambda v: block(r, v), kv(r)); pre = lambda r: () if r == 0 else look(B, "nxt", keys(e, r - 1, 0, 0)["nxt"])
    return look(B, "pro", 0) + run(ho, lambda r: pre(r) + row(r), lambda i, j: 0 < i and pre(i) == pre(j) and keys(e, i, V - 1, 0) == keys(e, j, V - 1, 0) and keys(e, i, 0, 0) == keys(e, j, 0, 0)) + look(B, "nxt", keys(e, ho - 1, 0, 0)["nxt"])
if __name__ == "__main__":
    import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; import canon as CN, keys1, hashlib
    for a in A:
        op, k, s, fu = a.split(":"); L = CN.fam(op, int(k), int(s), int(fu)); Z = [(e, cut(e)) for e in L]; print(a, collections.Counter(z if isinstance(z, str) else "ok" for _, z in Z)); Z = [z for z in Z if not isinstance(z[1], str)]; B, am, D = learn(Z); print("book", {n: len(d) for n, d in B.items()}, "two forms", am)
        for n in am:
            for q in [q for q, c in D[n].items() if len(c) > 1][:4]: print("  ", n, q, sorted(D[n][q].values()))
        H = lambda e: int(hashlib.md5(repr([e[z] for z in "hwco"]).encode()).hexdigest(), 16) % 5; C = collections.Counter(); ex = []
        for i in range(5):
            B = learn([z for z in Z if H(z[0]) != i])[0]
            for e, _ in Z:
                if H(e) != i: continue
                try: ok = gpt.opened(gen(B, e)) == gpt.opened(e["tree"])
                except KeyError as x: C[str(x)] += 1; continue
                C[ok] += 1; ok or ex.append([e[z] for z in ("h", "w", "c", "o", "G", "R", "nsc", "br")])
        print("hold-out", C, ex[:6])
