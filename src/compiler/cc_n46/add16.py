"""add16.py: 16-bit add of two maps, calculated: the 8-bit add (add8.py) with 4 pixels per word and biases of 32 bits, two places of the bias store per channel, so its address steps once per 2 channels (RULES 103.137)"""
from se import r, lpl, lp, Z, up
from add8 import A, M, O, OC, OE, S
import add8, copy, os
ON = os.environ.get("OWN_ADD16", "0") == "1"   # off: exact, but the planner cannot cut this layer yet and loses its fastest plans on some nets (RULES 103.137)
def can(x, I, O_): return ON and x.op == "ew_add" and x.bits == "a16_w16_a16" and 4 <= x.o <= 512 and x.o % 4 == 0 and x.c == x.o and not any(b["p"] for b in (*I, *O_)) and not getattr(x, "tr", 0) and not getattr(x, "sd", None)
def tree(x):
    W, G = up(x.w, 4), x.o // 2; ch = lambda *e: (*lpl(W - 1, (A, M, O), (A, M, O)), A, M, *e); two = lambda *e: (*ch(OC), *ch(*e))
    return (Z, *lp(16, Z), *lp(x.h, r(0, 0, 0xa0, 4), Z, r(s=2), Z, *lp(G - 1, *two(S, OC)), *two(OE, S), r(0x40000, 0, 0x80000), Z, r(0xc0000, 0, 0x2000), *lp(8, r(0x1000, 0, 0x40000)), Z), Z)
def tables(x, I, O_):
    y = copy.copy(x); y.w = 2 * x.w; T = add8.tables(y, I, O_); T[0xe000] = {0: 1024 - 2 * x.o, 1: 4095, 2: 2 * x.o - 4, 26: 4}; return T
def lists(x, I, O):
    import kcol; T = tables(x, I, O); L = kcol.lists(T); L[0x9000] = [None] + [T[0x9000].get(j, 0) for j in range(1, 44)]; return L
def fields(x):
    """store: per 2 channels 64 bytes = bias a x 4, bias b x 4 (32 bit), 32 empty bytes; tensor block: per channel 4 x factor of map 1, 4 x factor of map 2 (16 bit)"""
    import num, numpy as np; P = x.P; g = lambda k, d: num.i0(P[k]) if k in P else d
    if g("output_stage/mult_shift", 0) or g("zp_kernel", 0): raise KeyError("16-bit add with a shift")
    b = np.broadcast_to(np.asarray(P.get("bias", 0)).reshape(-1).astype(np.int64) * g("bias_factor", 1) * g("bias_feed_repeat", 1), (x.o,)); k = np.broadcast_to(np.asarray(P["kernel"]).reshape(2, -1).astype(int), (2, x.o))
    if np.abs(b).max() >= 2 ** 31 or np.abs(k).max() > 32767: raise KeyError("16-bit add: a factor or bias is too large")
    B = np.zeros((x.o // 2, 4, 4), "<i4"); B[:, 0], B[:, 1] = b[0::2, None], b[1::2, None]
    return dict(IA=[[4, 0, 0, 0, 0, 0]], APU=[num.lane(P, 10, True)], SC=[[0x21001, 0, 0, 0, 0, 0, 0]], WT=[B.tobytes()], WBLK=np.repeat(k.T[:, :, None], 4, 2).astype("<i2").tobytes())
def fuse(T, clone):
    """join of two maps + 1x1 conv with a diagonal kernel = one add (the same whole-number sums); a layer that does not fit is taken apart again by the wish "unfuse" """
    import numpy as np
    for k, x in list(T.items()):
        a = T.get(x.inp[0]) if x.op == "conv" and len(x.inp) == 1 else None
        if a is None or a.op != "concat" or x.bits != "a16_w16_a16" or a.bits != x.bits or x.k != 1 or x.s != 1 or getattr(x, "geo", None) or getattr(x, "sd", None) or getattr(x, "tr", 0) or len(a.inp) != 2 or a.inp[0] == a.inp[1]: continue
        if list(a.cs) != [x.o, x.o] or x.c != 2 * x.o or not 4 <= x.o <= 512 or x.o % 4 or sum(a.name in y.inp for y in T.values()) != 1 or int(getattr(x, "groups", 1) or 1) != 1: continue
        z = int(np.asarray(x.P.get("zp_kernel", 0)).reshape(-1)[0]); K = np.asarray(x.P["kernel"]).astype(int).reshape(2, x.o, x.o) - z; i = np.arange(x.o)
        if int(np.asarray(x.P.get("output_stage/mult_shift", 0)).reshape(-1)[0]) or np.count_nonzero(K) != np.count_nonzero(K[:, i, i]): continue
        T[k] = clone(x, op="ew_add", inp=list(a.inp), cs=[x.o, x.o], c=x.o, geo=None, geo0=None, g=None, P=dict(x.P, kernel=K[:, i, i].reshape(-1), zp_kernel=np.array(0))); del T[a.name]
        if os.environ.get("ADD16LOG"): open(os.environ["ADD16LOG"], "a").write(f"{x.name} {x.w}x{x.h}x{x.o}\n")
    return T
