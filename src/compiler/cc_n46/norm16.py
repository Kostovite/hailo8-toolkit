"""norm16.py: 16-bit layers of layer / group / instance norm: difference with a repeated second input (esub), square summed over groups of channels, product with a repeated first input (smul), mean over (groups of) channels.
esub: own program, address loops as at 8 bit with 4 pixels per word.   mred with rg = channels per sum, rp = how often one channel of the first input is used (extensions of worker dense's two-layer product).
mean over channels = 1x1 conv with the same numbers.    test:  python norm16.py REGEX (own program / words / unit contents against stock probes)"""
import numpy as np, se, soft
from se import up, r, lp, Z, HEAD, i0
A = r(0, 0, 0xa0); J8 = lp(8, r(0x1000, 0, 0x40000)); END = r(0x40000, 0, 0x80000)
w16 = lambda x: getattr(x, "bits", "") == "a16_w16_a16"
def esub(x):
    n = up(x.w, 4) * x.o; D = r(0x88000, 0xa0000800, 0xa840); E = r(0, 0xa0000001, 0x8042); F = r(0x8200, 0x90800800, 0x8c32)
    a, F = ((r(0x8000, 0xa0000800, 0x8a02),), (r(0x200, 0x10800000, 0x420), r(0x8000, 0xa0000800, 0x8a02))) if np.any((getattr(x, "P", None) or {}).get("bias", 0)) else ((r(0x8000, 0x80000800, 0x8812),), (F,))   # the bias (32 bit) comes with the first operand
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, Z, *a, D, *lp(n - 1, E, *F, D), E, r(0x200, 0x10800000, 0x429), END, Z, r(0xc0000, 0, 0x2000), *J8, Z), Z)
def mred(x):
    """n channels per sum: every channel brings its two zero-point terms, only the last one hands the four pixels over"""
    n = getattr(x, "rg", 1); C, W = x.o, up(x.w, 4); m = x.w - 4 * W + 4; za, zb = se.zero16(x)
    if n == 1: return _mred(x)
    if not (za and zb): raise KeyError("sum of squares without a zero point")
    P = r(0x108000, 0xa0000800, 0x8840); L = r(0, 0xa0000800, 0x8842); M = r(0, 0x80000801, 0x8800); K = r(0, 0, 0x200); e = r(0x200, 0x800000, 0x429); z = (r(0, 0x80000880, 0x8002), K, K, L, M, *lp(n - 1, P, L, M)); full = (Z, *z, *lp(4, P))
    t = lp(C * W, *full) + (e,) if m == 4 else lp(C, *lp(W - 1, *full), e if W > 1 else Z, *z, *{1: (P, *lp(3, e)), 2: lp(2, P, e), 3: (*lp(3, P), e)}[m]) + (r(0x200, 0, 1),)
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, *t, END, Z, r(0x800000), *J8, Z), Z)
def copy_(x):
    """every word once more: a second buffer for a second reader of the same data. Rows above 16,384 words: equal blocks, each ends with the last-word form, as in the stock joins (RULES 103.89)"""
    return (*HEAD, *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, Z, *__import__("w16").words(up(x.w, se.ln(x)) * up(x.o, se.ln(x)) * se.ln(x) - 1, r(0x8040, 0x90000800, 0x8832), r(0x8240, 0x90800800, 0x8c32)), r(0x8240, 0x90800800, 0x8c32), r(0x200, 0x800000, 0x420), END, Z, *J8, Z), Z)
def kind(ty, p, I, O):
    """own name of a layer and its number of groups, or None"""
    f = p.get("input_repeats") or [[1, 1, 1]] * 2; ax = list(p.get("reduce_axes", [])); one = int(p.get("height_groups") or 1) == 1
    if ty == "ew_sub" and I[0] == I[1] == O[0] and all(list(z) == [1, 1, 1] for z in f): return "esub", I[0][3]
    if ty == "reduce_mean" and ax == [3] and one: return "cmean", int(p.get("groups") or 1)
    if ty == "reduce_mean" and ax == [1, 2] and one and int(p.get("groups") or 1) == 1: return "gap", None
    if ty == "feature_multiplier" and p.get("feature_multiplier_type") == "square" and p.get("ew_mult_type") == "on_mac" and I[0][3] % O[0][3] == 0: return "sqsum", O[0][3]
def rewrite(x, clone):
    """layers of front.py -> layers with a writer, or None"""
    if x.op == "cmean":   # the mean is a 1x1 conv: kernel = one factor per channel, 0 for channels of other groups
        K = np.asarray(x.P["kernel"]).reshape(x.c // x.g, x.g); q = x.c // x.g; k = np.zeros((1, 1, x.c, x.g), K.dtype)
        for i in range(x.g): k[0, 0, i * q:i * q + q, i] = K[:, i]
        return [clone(x, op="conv", P=dict(x.P, kernel=k), g=None, groups=1)]
    if x.op == "sqsum":
        a = clone(x, name=x.name + "__c", op="copy", o=x.c, P={}, prm={}, qp={}); m = clone(x, name=x.name + "__m", op="mred", inp=[x.inp[0], a.name], cs=[x.c, x.c], rg=x.c // x.o)
        return [a, m, clone(x, op="mpost", c=x.o, inp=[m.name], cs=[x.o])]
    if x.op == "smul" and w16(x): m = clone(x, name=x.name + "__m", op="mred", c=x.o, rp=x.o // x.cs[0]); return [m, clone(x, op="mpost", c=x.o, inp=[m.name], cs=[x.o])]
def tables(x, I, O):
    if x.op == "copy":
        e = se.ln(x); n = up(x.w, e) * up(x.o, e) * e; b, d = I[0], O[0]; K = 0x1010001; H = [0] * 50; H[0] = H[1] = H[4] = H[5] = 1; H[9:17] = H[29:37] = [K] * 8; H[37] = 2; T = [0] * 65; T[3], T[59], T[62] = 2, 3871, 0xff810; t = lambda n, k: [k.get(i, 0) for i in range(n)]
        return {0: H, 0xcc: [0] * 20, 0x120: T, 0x8000: t(44, {1: 4095, 2: n - 1, 26: 1, 9: b["S"] * (b["n"] - 1), 33: b["S"]}), 0xa000: t(44, {1: 4095, 2: n - 1, 26: 1, 10: d["S"] * (d["n"] - 1), 22: 2, 34: d["S"]}), 0xd000: t(39, {1: 4095}), 0xe000: t(42, {1: 4095})}
    if x.op == "esub" and w16(x): import copy; y = copy.copy(x); y.w = 2 * x.w; o = _tab(y, I, O); return o   # 4 pixels per word: the words of an 8-bit map of twice the width
    n, q = getattr(x, "rg", 1), getattr(x, "rp", 1)
    if x.op != "mred" or n == q == 1: return _tab(x, I, O)
    import copy; y = copy.copy(x); y.c = x.o; o = _tab(y, I, O); W = up(x.w, 4); R, D = o[0x8000], o[0xd000]
    if n > 1: R[3], R[27], R[5], R[29] = W * (n - 1), W, n * W * (x.o - 1), n * W; D[2], D[26], D[3], D[27], D[4], D[28] = W * (n - 1), W, W - 1, 1, n * W * (x.o - 1), n * W
    if q > 1: R[3], R[27], R[4], R[28], R[5], R[29], R[39] = W - 1, 1, q - 1, 1, W * (x.o // q - 1), W, 3957   # third loop: counts only
    return o
def units(x):
    if x.op == "copy": import num; return dict(IA=[[4 * (se.ln(x) == 4), 0, 0, 0, 0, 0]], APU=[num.IDENT], SC=[[0x28004, 8, 0, 0, 0, 0, 0]], WT=[None])
    if x.op != "esub" or not w16(x): return _uni(x)
    import num; P = x.P; k = np.asarray(P["kernel"]).reshape(-1).astype(int); b = np.unique(np.asarray(P.get("bias", 0))); g = lambda k, d: i0(P[k]) if k in P else d; a, c = set(k[:x.o].tolist()), set(k[x.o:].tolist())
    if len(a) != 1 or len(c) != 1 or len(b) != 1: raise KeyError("difference with a factor per channel")
    if g("output_stage/mult_shift", 0) or g("zp_kernel", 0): raise KeyError("16-bit difference with a shift")
    return dict(IA=[[4, 0, 0, 0, 0, 0]], APU=[num.lane(P, 10, True)], SC=[[0x20001, a.pop() & 0xffff, 0, 0, 0, 0, 0]], WT=[(int(b[0]) * g("bias_factor", 1) * g("bias_feed_repeat", 1)).to_bytes(4, "little", signed=True) * 16], WBLK=(-c.pop() & 0xffff).to_bytes(2, "little") * 4)
_mred, _esub, _tab, _uni = se.TREE["mred"], se.TREE["esub"], se.tables, se.units
se.OPS += ("copy",); se.TREE.update(copy=copy_, mred=mred, esub=lambda x: esub(x) if w16(x) else _esub(x)); se.tables = tables; se.units = units
if __name__ == "__main__":
    import sys, re, json, collections; a_ = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, "lay"); import lds, lfit, obs, num, lp as LPM; from front import L_
    in_ = lambda t: next(z[2] for z in t if z[0] == "l" and z[1] != 16 or z[0] == "l" and len(z[2]) > 1)[4:][:-5]   # one row without its first and last steps: split layers count their rows differently
    C = collections.Counter(); B = collections.Counter()
    for q in lds.rows(a_[0]):
        n = q["name"]; k = "copy" if n.endswith("_shortcut") and "square" in n else "mred" if re.search(r"(square1|ew_mult1).*mult_reduce(_[sd]d\d)?$", n) and not n.startswith("sh_") else "esub" if (q["hn"] or {}).get("type") == "ew_sub" else None
        if not k or "PROG" not in q: continue
        LY_ = json.load(open(f"{obs.D}/{q['probe']}/m.hn.json"))["layers"]; b = n if n in lds.hnlayers(dict(hn=dict(layers=LY_))) else re.sub(r"_(shortcut|mult_reduce).*", "", n); v = LY_["m/" + b]; I_ = v["input_shapes"]; h, w, c = v["output_shapes"][0][1:]
        if b != n and k == "esub": continue
        if v.get("quantization_params", {}).get("precision_mode") not in ("a16_w16", "a16_w16_a16"): continue
        sq = "square" in n; P = num.par(q["probe"])[b]; x = L_(name=n, op=k, bits="a16_w16_a16", k=1, s=1, h=h, w=w, ho=h, wo=w, c=I_[0][3], o=c, g=I_[-1][3], P=P, rg=I_[0][3] // c if sq else 1, rp=1 if sq else c // I_[0][3])
        if k == "copy": x.o = x.c
        if k == "mred" and not sq: x.c = x.o
        s_ = LPM.tree(q["PROG"], q["L"][0xcc]); split = "_sd" in n or "_d" in n[-4:]; W = [w] if not split else range(1, w + 1); ok = False
        for w_ in W:
            for o_ in ([x.o] if "_d" not in n[-4:] or "_sd" in n[-4:] else range(1, x.o + 1)):
                y = L_(**dict(x.__dict__, w=w_, o=o_)); t_ = se.TREE[k](y); ok = ok or t_ == s_ or split and in_(t_) == in_(s_)
        C[k, "split" if split else "whole", "program", ok] += 1
        if not ok: B[k, q["probe"], n[-20:]] += 1
        u = se.units(x); bd = [(z, u[z], q[z]) for z in ("IA", "APU", "SC") if [list(t) for t in u[z]] != [list(t or []) for t in q[z]]]; bd += [("WT", u["WT"][0].hex()[:16], (q["WT"][0] or b"").hex()[:16])] if (u["WT"][0] or b"")[:16] != (q["WT"][0] or b"")[-16:] else []; bd += [("WB", u["WBLK"].hex(), [t and t[:8].hex() for t in q["wblk"]])] if "WBLK" in u and u["WBLK"][:8] not in [(t or b"")[:8] for t in q["wblk"]] else []
        C[k, "units", not bd] += 1
        if bd and C[k, "units", False] < 4: print(q["probe"], n[:12], bd, {z: np.unique(P[z])[:3] for z in P if "bias" in z or z == "kernel" or "zero" in z})
        if split: continue
        R = q["L"]; bf = lambda t, a=9: dict(S=t[a + 24] or 1, n=t[a] // (t[a + 24] or 1) + 1); I = [bf(R[0x8000])] + ([bf(R[0x9000])] if k == "esub" else [bf(R[0xd000])] if k == "mred" else []); O = [bf(R[0xa000], 10 if k == "copy" else 9)]
        w_ = se.tables(x, I, O); bad = [(hex(a), i, u_, v_) for a in {*w_, *q["L"]} - {0xcc} for i, (u_, v_) in enumerate(zip(w_.get(a) or [0] * 65, q["L"].get(a) or [0] * 65)) if u_ != v_ and not (a == 0 and (i == 25 or i >= 37)) and not (a in (0x8000, 0x9000) and i == 0)]; C[k, "words", not bad] += 1
        if bad and C[k, "words", False] < 4: print(q["probe"], n[:12], bad[:8])
    print(*sorted(C.items()), sep="\n"); print(list(B)[:8])
