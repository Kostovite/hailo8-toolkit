"""soft.py: own writers for the four layers of a softmax over (groups of) channels, 8 bit, full rows: rmax = maximum, esub = exp(a - max), rsum = 1 / sum, smul = product with the one-channel factor. g = groups (heads), q = channels per group.
Address loops: word 39 of a read table = loops that only count (bit set) and do not move the address: this repeats one channel q times.    python soft.py test REGEX"""
import numpy as np, se, att
from se import up, r, lp, Z, HEAD, even, i0
OPS = ("rmax", "esub", "rsum", "smul"); J8 = lp(8, r(0x1000, 0, 0x40000)); A = r(0, 0, 0xa0); END = r(0x40000, 0, 0x80000); C1, C2 = r(0x8000, 0x80000800, 0x8812), r(0x8000, 0x80000800, 0x8802)
def dims(x): V = up(x.w, 8); c = x.o if x.op in ("esub", "smul") else x.c; return V, c, x.g, c // x.g
def rmax(x):
    V, c, g, q = dims(x); G = r(0, 0x10840000); S = r(0x200, 0x880000, 0x429); cell = (r(0x8000, 0x90980800, 0x8812), *lp(q - 2, r(0x8000, 0x90800800, 0x8812)), r(0x8000, 0x90840800, 0x8812), G, G, r(0, 0x10980000))
    body = (*lp(V - 1, Z, *cell), *((S,) if V > 1 else (Z,)), *cell)
    return (*HEAD, *lp(x.h, A, r(0, 0x800000, 0, 4), r(s=2), *lp(g, *body), S, END, Z, *J8, Z), Z)
def bz(x): b = np.unique(np.asarray((getattr(x, "P", None) or {}).get("bias", 0))); return b.tolist() if np.any(b) else []
def rsum(x):
    V, c, g, q = dims(x); one = (Z, r(0, 0x80000001, 0x8010), *lp(q - 1, C2), C2) if bz(x) else (Z, *lp(q - 1, C1), C2)   # the bias opens the sum
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 2), r(s=4), Z, *lp(V * g, *one), r(0x200, 0x10800000, 0x428), END, Z, *J8, Z), Z)
def esub(x):
    V, c, g, q = dims(x); D = r(0x88000, 0x80000800, 0xa800)
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, Z, C1, *lp(V * c - 1, D, r(0x8200, 0x90800800, 0x8c32)), D, r(0x200, 0x10800000, 0x429), END, Z, r(0xc0000, 0, 0x2000), *J8, Z), Z)
def full(x):
    """the product as worker dense's layer: both inputs with all channels"""
    import copy; y = copy.copy(x); y.op = "ew_mult"; y.c = x.o
    if se.bias(y): raise KeyError("softmax product with a zero point")
    return y
def tables(x, I, O):
    K = 0x1010001; V, c, g, q = dims(x); two = len(I) > 1
    o = {0: [0] * 50, 0xcc: [0] * 20, 0x120: [0] * 65, 0x8000: [0] * 44, 0xa000: [0] * 44, 0xd000: [0] * 39, 0xe000: [0] * 42}; H = o[0]; H[0] = H[1] = 1; H[5] = 2 ** len(I) - 1; H[9:17] = H[29:37] = [K] * 8; o[0x120][3] = 2; o[0x120][59] = 3871; o[0x120][62] = 0xff810 if x.op == "rsum" else 0xff800
    H[4] = int(not two); H[2] = 2048 if x.op in ("rsum", "smul") else 0; H[37:37 + len(I)] = [0 if x.op == "smul" else 2] * len(I); R = o[0x8000]; B = o[0xa000]; o[0xd000][1] = o[0xe000][1] = 4095; p = lambda t, k: [t.__setitem__(i, v) for i, v in k.items()]
    row = lambda b: {1: 4095, 9: b["S"] * (b["n"] - 1), 15: 2, 16: 2, 26: 1, 27: 1, 33: b["S"]}
    if x.op != "rsum" and x.op != "smul": o[0xb000] = [0, 4095] + [0] * 42
    if x.op in ("rmax", "rsum"): p(R, {**row(I[0]), 2: V * (q - 1), 3: V - 1, 4: (g - 1) * V * q, 26: V, 27: 1, 28: V * q})
    if x.op == "rsum": p(B, {**row(O[0]), 3: V - 1, 4: V * (g - 1), 28: V})
    if x.op == "rmax": p(R, {2: V * (g * q - 1), 4: 0, 28: V * g * q}); p(B, {**row(O[0]), 17: 2, 3: V * (g - 1), 4: V - 1, 27: V, 28: 1, 29: V * g})   # all groups of a strip, then the next strip
    if two:
        o[0x9000] = [0] * 44; p(B, {1: 4095, 2: V * c - 1, 9: O[0]["S"] * (O[0]["n"] - 1), 26: 1, 33: O[0]["S"]}); a, b = (R, o[0x9000]) if x.op == "smul" else (o[0x9000], R); one, all_ = (I[0], I[1]) if x.op == "smul" else (I[1], I[0])   # a = table of the one-channel input
        if x.op == "smul": p(a, {**row(one), 2: V - 1, 3: q - 1, 4: V * (g - 1), 28: V, 39: 3962}); p(b, {**row(all_), 2: V - 1, 4: V * (c - 1), 28: V, 39: 3962}); o[0x120][56] = 0x10010001
        else: p(a, {**row(one), 17: 2, 3: V - 1, 4: q - 1, 5: V * (g - 1), 26: V, 28: 1, 29: V, 39: 3956}); p(b, {**row(all_), 17: 2, 3: V - 1, 5: V * (c - 1), 26: V, 28: 1, 29: V, 39: 3956}); o[0xe000][0] = 1020
    return o
def units(x):
    import num; P = x.P; g = lambda k, d=0: i0(P[k]) if k in P and np.asarray(P[k]).size else d
    if x.op == "rmax": return dict(IA=[[0] * 6], APU=[[0, 5] + num.IDENT[2:]], SC=[[0x28004, 8, 0, 0, 0, 0, 0]], WT=[None])
    if x.op == "smul": return _u(full(x))
    k = np.asarray(P["kernel"]).reshape(-1).astype(int); sh = g("output_stage/mult_shift")
    b = bz(x)
    if b and (x.op != "rsum" or len(b) > 1 or abs(b[0]) > 127 or g("bias_feed_repeat", 1) != 1): raise KeyError("softmax with this bias")
    if sh != 1: raise KeyError(f"softmax with shift {sh}")
    if x.op == "rsum":
        if len(set(k.tolist())) != 1: raise KeyError("sum with different factors")
        return dict(IA=[[0, g("bias_factor") if b else 0, 0, 0, 0, 0]], APU=[num.lane(P)], SC=[[0x20000, k[0] & 255, 0, 0, 0, 0, 0]], WT=[bytes([b[0] & 255] * 8) if b else None])
    a, b = set(k[:x.o].tolist()), set(k[x.o:].tolist())
    if len(a) != 1 or len(b) != 1: raise KeyError("difference with a factor per channel")
    return dict(IA=[[0] * 6], APU=[num.lane(P)], SC=[[0x20000, a.pop() & 255, 0, 0, 0, 0, 0]], WT=[bytes(64)], WBLK=bytes([b.pop() & 255] * 8))
_t, _u = se.tables, se.units
if "rmax" not in se.OPS:
    se.OPS += OPS; se.TREE.update(rmax=rmax, rsum=rsum, esub=esub, smul=lambda x: se.ew_mult(full(x))); se.tables = lambda x, I, O: tables(x, I, O) if x.op in OPS else _t(x, I, O); se.units = lambda x: units(x) if x.op in OPS else _u(x)
def kind(ty, p, I, O):
    """own name of a layer of a softmax and its number of groups, or None"""
    f = (p.get("input_repeats") or [[1, 1, 1], [1, 1, 1]])
    if ty in ("reduce_max", "reduce_sum") and list(p.get("reduce_axes", [])) == [3]: return ("rmax" if ty == "reduce_max" else "rsum"), int(p.get("groups") or 1)
    if ty == "ew_sub" and list(f[0]) == [1, 1, 1] and list(f[1][:2]) == [1, 1] and f[1][2] > 1: return "esub", I[1][3]
    if ty == "ew_mult" and list(f[1]) == [1, 1, 1] and list(f[0][:2]) == [1, 1] and f[0][2] > 1: return "smul", I[0][3]
if __name__ == "__main__":
    import sys; a_ = sys.argv[1:]; sys.argv = sys.argv[:1]; import lds, obs, lfit, lp as LPM, enc, collections, num; from front import L_
    lds.D = obs.D; C = collections.Counter(); show = 4; CM = collections.Counter()
    GR = {q["probe"]: q["hn"]["input_shapes"][0][1:3] for q in lds.rows(a_[1] if len(a_) > 1 else ".*") if q["hn"] and q["name"] == "conv5"}   # tokens sit on the map behind the reshape
    for q in lds.rows(a_[1] if len(a_) > 1 else ".*"):
        h_ = q["hn"]; k = h_ and kind(h_["type"], h_.get("params", {}), h_["input_shapes"], h_["output_shapes"])
        if not k: continue
        h, w, c = h_["input_shapes"][0][1:]; ho, wo, o = h_["output_shapes"][0][1:]; g_ = GR.get(q["probe"]); h, w, ho, wo = (*g_, *g_) if g_ and h == 1 and g_[0] * g_[1] == w else (h, w, ho, wo); P = num.loadpar(f"{obs.D}/{q['probe']}/q.har").get(q["name"], {}); x = L_(name=q["name"], op=k[0], g=k[1], k=1, s=1, h=h, w=w, c=c, ho=ho, wo=wo, o=o, P=P)
        t = se.TREE[x.op](x); s = LPM.tree(q["PROG"], q["L"][0xcc]); ok = t == s; C[x.op, f"g{min(x.g, 2)}", "program", ok] += 1
        u = se.units(x); bd = [n for n in ("IA", "APU", "SC") if [list(z) for z in u[n]] != [list(z or []) for z in q[n]]]; C[x.op, "units", not bd] += 1
        try: I, O = lfit.bufs(q)
        except StopIteration: C[x.op, "buffers not read"] += 1; I = None
        bad = []
        if I and len({(b["n"], b["f"]) for b in O}) == 1:
            for b, a in zip(I, (0x8000, 0x9000)): b["S"] = q["L"][a][33]
            O[0]["S"] = q["L"][0xa000][33]; w_ = se.tables(x, I, O); bad = [(hex(a), i, u_, v) for a in {*w_, *q["L"]} - {0xcc} for i, (u_, v) in enumerate(zip(w_.get(a) or [0] * 65, q["L"].get(a) or [0] * 65)) if u_ != v and not (a == 0 and (i == 25 or 37 + len(I) <= i < 49)) and not (a in (0x8000, 0x9000) and i == 0)]; C[x.op, f"g{min(x.g, 2)}", "words", not bad] += 1
        if bad: CM[x.op, up(x.w, 8), tuple((a, i, u_, v) for a, i, u_, v in bad)[:9] if CM.total() < 8 else 0, x.g, q_ := x.c // x.g] += 1
        if (bad or bd or not ok) and show: show -= 1; bd and print("stock APU", q["APU"][0] and [hex(v) for v in q["APU"][0][:32]]); print(q["probe"], x, "g", x.g, "program", ok, bad[:10], bd)
    for z in sorted(C.items(), key=str): print(*z)
    for z in list(CM.items())[:14]: print('MIS', *z)
