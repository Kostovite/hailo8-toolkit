"""layers.py: layer writers. options(layer, I, O, cons) -> list of (cycles, subclusters, variant) this library can write; content(layer, I, O, nsc, variant) -> position-free unit contents (LAYER_API.md)"""
import json, os, copy, hashlib, numpy as np, kcol, d2s, mkconv, mylib as ML, cont, num, functools, simp, w16, mover, lib2, conv16w, lnb as B
ROWS = 1024   # longest program tried (see STATE.md for the longest one proven on the chip)
from front import Unsupported
SIMPLE = {("dw", 5, 1), ("dw", 5, 2), ("dw", 7, 1), ("dw", 7, 2), ("resize", 1, 1), ("dw", 3, 1), ("dw", 3, 2), ("maxpool", 2, 2), ("maxpool", 3, 1), ("maxpool", 3, 2), ("concat", 1, 1), ("concatw", 1, 1), ("ew_add", 1, 1), ("activation", 1, 1)}   # own writers (simp.py)
_sc = cont.scword; cont.scword = lambda sh, G, od: 0x2f000 | (3 * G - 1) << 4 | (sh - 1) << 2 if od == "col" else _sc(sh, G, od)   # order col: three kernel rows of G groups are summed together
def sfam(x): return (x.op, 1, 2) if x.op == "maxpool" else (x.op, x.k, x.s)
def sspec(x, I, O, v): return simp.prep([dict(h=x.h, w=x.w, c=x.c, ho=x.ho, wo=x.wo, o=x.o, k=x.k, cs=x.cs, sd=getattr(x, "sd", None), od=v[0], I=[dict(b) for b in I], O=[dict(b) for b in O], r=None, **cont.qnum(x.P))])[0]
import wcol, l3, se, add8, add16, att, soft, mm, ia2, up16, up2, max2, mx3, dn16, dn16z, dw52, c16, c162, c72, cat16, cat8, c1, cr1
FAM = {("conv", 1, 1, 0), ("conv", 3, 1, 0), ("conv", 3, 2, 0), ("conv", 1, 1, 1), ("conv", 3, 1, 1), ("conv", 1, 1, 2), ("conv", 3, 1, 2), ("conv", 3, 2, 2), ("conv", 1, 1, 3), ("conv", 3, 1, 3)}
up = lambda a, b: -(-a // b)
def spec(x, I, O, n, v): return cont.spec(dict(h=x.h, w=x.w, c=x.c, ho=x.ho, wo=x.wo, o=x.o, nsc=n, sd=getattr(x, "sd", None)), [dict(b) for b in I], [dict(b) for b in O], v, x.k, x.P)
def wbytes(x, n, G):
    if kcol.mine(x): return kcol.full(x, n)[1]
    if B.LN == 4:
        if (getattr(x, "g", None) or {}).get("zpr"): return 2 * (4 * x.o * (x.g["kh"] * x.kw + 2))
        R = up(up(x.o, 4), n * G); return 2 * (4 * G * R * ((wcol.cin(x) * x.k * x.kw if wcol.mine(x) else x.c * x.k ** 2) + 1) + 4)
    if wcol.lanes(x): o1 = 8 * x.o; return up(16 * o1 + o1 * x.g["kh"] * x.kw, 64) * 64
    R = up(up(x.o, 8), n * G); o1 = 8 * G * R; wb = o1 * ((wcol.cin(x) * x.k + wcol.extra(x)) * x.kw if wcol.mine(x) else x.c * x.k ** 2); return up(16 * o1 + wb, 64) * 64
MAXB = int(os.environ.get("OWN_MAXB", 5))   # 8-bit weights: 32 KB blocks of one subcluster in L3 (chain, as stock does for 16 bit)
KEEPMIN = os.environ.get("OWN_KEEP", "1") == "1"
def less(S, b, G, R):
    """8-bit weights that need L3 blocks anyway: the unit keeps only what the same number of blocks cannot take (at least the biases). Everything in the units is copied again at every context switch, 3.6 us per KB (stock keeps only the biases there; RULES 103.214)"""
    return min(S, max(up(l3.head(G, R) + 128, 64) * 64, up(b - up(b - S, 0x8000) * 0x8000, 64) * 64)) if KEEPMIN else S
def l3room(x, n, v):
    """None = the weights fit into the subclusters; bytes kept in every subcluster (rest: one L3 block each, l3.py); False = not possible"""
    if x.op == "fc": b = se.fcbytes(x); return None if b <= 0x4000 else 0x4000 if b <= se.fcmax(x) else False
    if kcol.mine(x): return kcol.room(x, n)
    if x.op != "conv": return None
    if v[0] == "ia2": return None
    B.use(x.bits); od, G, dup = v; b = wbytes(x, n, G)
    if B.LN == 4:   # 16-bit weights: one round only, the last 16256 bytes stay (48 of 48 stock layers)
        if b <= l3.KEEP16: return None   # not 0x4000: a curve as activation takes the last 128 bytes of the memory (126 -> 63 channels, 16264 bytes: wrong with silu, exact with relu; RULES 102)
        return l3.KEEP16 if n * G >= up(x.o, 4) and b - l3.KEEP16 <= min(5, MAXB) * 0x8000 and len(x.inp) == 1 else False
    R = up(up(wcol.outs(x), 8), n * G)
    S = l3.room(x.wo, G, R) if od == "col" else 0x4000 - 128 * G * R * up(x.wo, 8) if od == "mid" else 0x4000   # order col keeps the partial sums of an output row beside the weights (0 exceptions in 4000 stock layers)
    if b <= S: return None
    if od == "mid":   # width pieces: the partial sums of one output row take 128 bytes per group, round and output strip, half of order col (220 of 220 stock layers, one L3 block each; RULES 103.208)
        return less(S, b, G, R) if getattr(x, "sd", None) and x.k == 3 and S > l3.head(G, R) + 64 and b - S <= 0x8000 and len(x.inp) == 1 and x.bits == "a8_w8_a8" else False
    return less(S, b, G, R) if S > l3.head(G, R) + 64 and b - S <= MAXB * 0x8000 and len(x.inp) == 1 and x.bits in ("a8_w8_a8", "a8_w8_a16") else False
def l3blocks(x, n, v):
    """L3 blocks (32 KB) behind every subcluster"""
    S = l3room(x, n, v); return (up(wbytes(x, n, v[1]) - S, 0x8000) if x.op != "fc" else 1) if S else 0
def stride(x, p, n, v):
    """distance of two rows (full) or strips (partial) the layer writes, in units of 8 bytes; v = weight variant or None"""
    B.use(x.bits); V = 1 if p else up(x.wo, B.LO)
    if x.op in att.OPS: return max(8, att.stride(x))
    if x.op in mm.OPS: return max(8, mm.stride(x))
    if se.pack(x): return se.even(up(x.o, se.ln(x)))
    if x.op == "mred": return up(x.o * x.wo, 4096) * 4096   # stock: a row of the products always starts a new memory block
    if x.op == "conv":
        od, G, dup = v; n_ = n // 2 if od == "ia2" else n
        return V * B.LN * n_ * G * up(up(x.o, B.LN), n_ * G)
    if x.op == "activation" and x.bits == "a8_w8_a16": return V * up(x.o, 8) * 8   # 8 -> 16 bit writes full groups of 8 channels (stock 60 of 60): with groups of 4 the empty end of a row wiped channels 1 .. 3 of the next one, from some frame on (RULES 102, 64)
    if x.bits != "a8_w8_a8": return V * (up(x.o, 4) * 4 if x.o > 4 else 8)
    if x.op in ("concat", "concatw", "ew_add"): return V * up(x.o, 8) * 8   # rows of a join are full groups of 8 apart: an even channel count (9, 12, 17, 33) is wrong from the second row on (RULES 102)
    e = x.o + x.o % 2 if x.o > 4 else 8; return max(8, V * e)   # a row between two layers has at least 8 words: 6 (one strip, 5 or 6 channels, maxpool / upscaling) is wrong from the second row on: a 1x1 reader keeps the last pair of words it fetched (RULES 103.160)
def variants(x):
    """all (cycles, nsc, variant) whose weights fit, any library"""
    B.use(x.bits)
    if x.op in mm.OPS:
        for n in mm.nscs(x): yield 1, n, ("x", 1, 0)
    elif x.op in se.OPS:
        if x.op != "fc" or l3room(x, 1, ("x", 1, 0)) is not False: yield 1, 1, ("x", 1, 0)
    elif kcol.mine(x):
        for n in range(1, 9):
            if n <= up(x.o, 8) and n == int(os.environ.get("KCOL_N", n)) and kcol.room(x, n) is not False: yield x.ho * up(x.wo, 8) * x.c * x.g["kh"] * x.g["kw"] * up(up(x.o, 8), n), n, ("col", 1, 0)
    elif wcol.mine(x): yield from wcol.variants(x, l3room)
    elif x.op == "conv" and B.LN == 4:
        for n in range(1, 5 if x.k == 1 else 9):   # stock 1x1: at most 4 subclusters; 8 with G = 6 gave wrong data on the chip
            for G in range(1, 9):
                R = up(up(x.o, 4), n * G)
                if G > 1 and n * G >= up(x.o, 4) + n or l3room(x, n, ("r1", G, 0)) is False: continue
                yield x.ho * up(x.wo, 4) * x.c * x.k ** 2 * (G + 1) * R, n, ("r1", G, 0)
    elif x.op == "conv":
        for n in range(1, 9):
            for G in range(1, 10 if x.k == 1 else 9):
                if G > 1 and n * G >= up(x.o, 8) + n: continue
                if getattr(x, "tr", 0) and n > 1 and (not mm.MMN or not mm.ANY and n != 4 or n * G != up(x.o, 8)): continue
                if wbytes(x, n, G) > 0x4000 + MAXB * 0x8000 or getattr(x, "tr", 0) and up(x.o, 8) % G: continue
                for od in ("r1",) if x.k == 1 else ("r1", "col", "mid") if x.s == 2 else ("r1", "col"):
                    if od == "col" and G * up(up(x.o, 8), n * G) * (2 * up(x.w, 8) + 1) > 124: continue   # partial sums of a strip row must fit (2048 words)
                    if l3room(x, n, (od, G, 0)) is False: continue
                    yield x.ho * up(x.wo, 8) * x.c * x.k ** 2 * G * up(up(x.o, 8), n * G), n, (od, G, 0)
        yield from ia2.variants(x, l3room)
        if _wcol_s2(x):
            xw = _as_wcol_s2(x)
            for cy, n, (_, G, _) in wcol.variants(xw, l3room):
                yield cy, n, ("wcol", G, 0)
    elif sfam(x)[0] == "dw":
        if up(x.c, 8) * 8 * 16 + 64 * up(x.k ** 2 * up(x.c, 8) * 8, 64) <= 0x4000: yield x.ho * up(x.wo, 8) * up(x.c, 8) * 8 * x.k ** 2, 1, ("col" if x.c <= 4 and x.k == 3 else "r1", 1, 0)
    elif x.op == "concatw": yield x.ho * up(x.wo, 8) * x.c, 1, ("x", 1, 0)
    else: yield x.ho * up(x.wo, 8) * sum(x.cs) * ({2: 4, 3: 15 * x.s}[x.k] if x.op == "maxpool" else 1), 1, ("x", 1, 0)
def _wcol_s2(x):
    return (os.environ.get("OWN_WCOL_S2", "1") != "0" and x.op == "conv" and x.bits == "a8_w8_a8"
            and x.k == 3 and x.kw == 3 and x.s == 2 and x.sw == 2 and len(x.inp) == 1
            and not getattr(x, "sd", None) and not getattr(x, "tr", 0) and not getattr(x, "gr", 0)
            and x.h == 2 * x.ho and x.w == 2 * x.wo)
def _as_wcol_s2(x):
    y = copy.copy(x); y.g = dict(kh=3, kw=3, dh=1, dw=1, pt=1, pb=1, pl=1, pr=1, re=1); return y
def family(x): return x.op, x.k, x.s, 2 * bool(getattr(x, "sd", None)) + int(len(x.inp) > 1)
def addblock(P):
    """weights block of an add: scale of input 0 and of input 1, 8 lanes each, per channel"""
    e = np.asarray(P["kernel"]).reshape(2, -1).astype(np.uint8); return b"".join(bytes([a] * 8 + [b] * 8) for a, b in e.T)
def _spec(x, I, O, n, v):
    if x.op != "conv": return sspec(x, I, O, v)
    e = spec(x, I, O, n, v)
    if n > 1 and v[0] == "col" and family(x) == ("conv", 3, 1, 3) and x.bits == "a8_w8_a8" and x.o % (8 * n * v[1]) == 0:   # the same layer with one unit per round (nunit.py)
        import copy; y = copy.copy(x); y.o = x.o // n; e["E1"] = _spec(y, I, O, 1, v); [e["E1"].setdefault(q, 0) for q in ML.FL]
    return e
def oneb(x): return x.op == "ew_add" and B.LO == 4   # 8 -> 16 bit add: one bias for all channels is written like a bias per channel (the short form is in no training file)
def _key(x): return sfam(x) + (2 if x.op == "dw" and getattr(x, "sd", None) else 0,) if x.op != "conv" else family(x)
def whole(x):
    """an add of 3, 5, 7 .. channels works on full groups of 8: its program steps the bias once per 4 channels and is the same for 3 and 8 channels, tables of the true channels do not fit to it (wrong on the chip, RULES 102). The channels behind the true ones get scale 0; nobody reads them"""
    if x.op != "ew_add" or x.o % 8 == 0 or x.bits != "a8_w8_a8": return x
    o = up(x.o, 8) * 8; q = x.o; y = copy.copy(x); P = dict(x.P)
    if "kernel" in P: k = np.asarray(P["kernel"]); k2 = np.zeros((2, o), k.dtype); k2[:, :q] = k.reshape(2, -1) if k.size == 2 * q else np.broadcast_to(k.reshape(2, 1), (2, q)); P["kernel"] = k2
    if "bias" in P and np.asarray(P["bias"]).size == q: b = np.asarray(P["bias"]).reshape(-1); P["bias"] = np.concatenate([b, np.full(o - q, b[-1], b.dtype)])   # the last value again: equal biases stay the short form
    y.o = y.c = o; y.cs = [o] * len(x.cs); y.P = P; return y
def ready(x, I, O, n, v, short=False):
    """(tree, tables) or KeyError(reason)"""
    B.use(x.bits); x = whole(x)
    if x.op == "dw" and v[0] == "col" and x.k == 3 and num.i0(x.P.get("zero_point_in", 0)): raise KeyError("depthwise in column order with a zero point: its program has no steps for the padding above and below")   # stock has them (map: 2,314 steps, ours 2,026); the calculated window (wcol.py) is right
    if x.op in ("conv", "dw") and x.k > 3 and not wcol.mine(x) and not c72.mine(x, v) and x.h < (max(x.g["pt"], x.g["pb"]) if kcol.mine(x) else (x.k - 1) // 2): raise KeyError("kernel reaches further than the map is high")   # upper and lower padding in one pass: no program for it, the chip waits for ever (7x7 on 2 rows; 3 rows and 5x5 on 2 rows are exact, RULES 102)
    if v[0] == "ia2":
        t, L = ia2.ready(x, I, O, n, v); return steps(t) if short else (t, L)
    if v[0] == "wcol":
        xw = _as_wcol_s2(x); v_ = ("kc", v[1], v[2])
        if not short: return wcol.ready(xw, I, O, n, v_)
        k = digest("wcol_s2", (x.h, x.w, x.ho, x.wo, x.c, x.o, x.bits, n, v_), any(b["p"] for b in I + O), I[0]["n"])
        if k not in MEMO:
            try: MEMO[k] = steps(wcol.ready(xw, I, O, n, v_)[0])
            except KeyError as e: MEMO[k] = KeyError(*e.args)
        if isinstance(MEMO[k], KeyError): raise KeyError(*MEMO[k].args)
        return MEMO[k]
    if x.op in mm.OPS:
        if x.bits != "a8_w8_a8": raise KeyError(f"precision {x.bits}")
        if any(b["p"] for b in I + O): raise KeyError("strips of a product")
        y = se.full(x); t = (mm.mmq if x.op == "mmq" else mm.mmv)(y, n); return steps(t) if short else (t, mm.tables(y, I, O, n))
    if x.op in se.OPS:   # own writers (se.py), full rows only
        if x.bits not in ("a8_w8_a8", "a16_w16_a16") and x.op != "rowsum": raise KeyError(f"precision {x.bits}")
        if x.op == "ew_mult" and x.bits != "a8_w8_a8": raise KeyError("16-bit product in one layer")
        if any(b["p"] for b in I + O): raise KeyError("strips of a 1 x 1 map, a broadcast or a product")
        y = se.full(x); t = se.TREE[x.op](y); return steps(t) if short else (t, se.tables(y, I, O))
    if kcol.mine(x):
        if not short: return kcol.ready(x, I, O, n, v)
        k = digest("kcol", (x.g, x.h, x.w, x.c, x.o, x.bits, n, v, bool(kcol.padv(x)), sorted((getattr(x, "sd", None) or {}).items())), any(b["p"] for b in I + O))   # the program does not depend on the rings
        if k not in MEMO:
            try: MEMO[k] = steps(kcol.ready(x, I, O, n, v)[0])
            except KeyError as e: MEMO[k] = KeyError(*e.args)
        if isinstance(MEMO[k], KeyError): raise KeyError(*MEMO[k].args)
        return MEMO[k]
    if wcol.mine(x):
        if not short: return wcol.ready(x, I, O, n, v)
        k = digest("wcol", (x.g, x.s, getattr(x, "gr", 0), x.h, x.w, x.ho, x.wo, x.c, x.o, x.bits, n, v), any(b["p"] for b in I + O), I[0]["n"])
        if k not in MEMO:
            try: MEMO[k] = steps(wcol.ready(x, I, O, n, v)[0])
            except KeyError as e: MEMO[k] = KeyError(*e.args)
        if isinstance(MEMO[k], KeyError): raise KeyError(*MEMO[k].args)
        return MEMO[k]
    if x.op == "ew_add" and x.bits == "a16_w16_a16" and add16.can(x, I, O): t = add16.tree(x); return steps(t) if short else (t, add16.lists(x, I, O))
    if x.op == "copy": t, L = mover.ready(x, I, O); return steps(t) if short else (t, L)
    if up2.mine(x) and not any(b["p"] for b in I + O): t, L = up2.ready(x, I, O); return steps(t) if short else (t, L)
    if dw52.mine(x) and n == 1 and not any(b["p"] for b in I + O): t, L = dw52.ready(x, I, O); return steps(t) if short else (t, L)
    if mx3.mine(x):
        if any(b["p"] for b in I + O): raise KeyError("maxpool 3x3: full rows")
        t, L = mx3.ready(x, I, O); return steps(t) if short else (t, L)
    if max2.mine(x) and not any(b["p"] for b in I + O): t, L = max2.ready(x, I, O); return steps(t) + late(x) if short else (t, L)
    if x.op == "activation" and x.bits == "a16_w16_a8" and not any(b["p"] for b in I + O): t, L = (dn16z if "zero_point_in" in x.P and num.i0(x.P["zero_point_in"]) else dn16).ready(x, I, O); return steps(t) if short else (t, L)
    if cat8.mine(x) and not any(b["p"] for b in I + O): t, L = cat8.ready(x, I, O); return steps(t) if short else (t, L)
    if cat16.mine(x) and not any(b["p"] for b in I + O): t, L = cat16.ready(x, I, O); return steps(t) if short else (t, L)
    if c1.mine(x, I, O, n, v):
        t, L = c1.ready(x, I, O, n, v); return steps(t) if short else (t, L)
    if c16.mine(x, v) and I[0]["p"] == O[0]["p"] == 0 and len(O) >= 1 and not any(b["p"] for b in O): t, L = c16.ready(x, I, O, n, v); return steps(t) if short else (t, L)
    if c162.mine(x, v) and I[0]["p"] == O[0]["p"] == 0 and len(O) >= 1 and not any(b["p"] for b in O): t, L = c162.ready(x, I, O, n, v); return steps(t) if short else (t, L)
    if c72.mine(x, v):
        if any(b["p"] for b in I + O): raise KeyError("16-bit 7x7: full rows only")
        t, L = c72.ready(x, I, O, n, v); return steps(t) if short else (t, L)
    if up16.mine(x): t, L = up16.ready(x, I, O); return steps(t) if short else (t, L)
    if x.op == "wmov": import mv; t, L = mv.ready(x, I, O); return steps(t) if short else (t, L)
    if x.op in ("wpix", "wwin"): t, L = w16.ready(x, I, O); return steps(t) if short else (t, L)
    if x.op == "d2s": t, L = d2s.ready(x, I, O); return steps(t) if short else (t, L)
    if x.op == "concatw" and I[0]["p"] | O[0]["p"]: raise KeyError("join along the width: only full rows")
    if getattr(x, "sd", None) and x.op == "conv" and x.k == 1 and up(x.o, 8) > n * v[1] and (x.s != 1 or O[0]["p"]): raise KeyError("piece along the width of a 1x1 conv in several rounds: only stride 1 with full rows out")
    if getattr(x, "sd", None) and (I[0]["p"] or B.BITS != "a8_w8_a8" and not (B.BITS == "a16_w16_a16" and x.op == "conv" and x.k == 3 and len(x.inp) == 1 and v[0] == "r1" and not O[0]["p"])): raise KeyError("piece along the width: only 8 bit, or a 16-bit 3x3 conv, and full rows as input")
    if x.bits != "a8_w8_a8" and x.op == "dw": raise KeyError("16 bit depthwise")
    if x.op == "activation" and x.o % 8 not in (0, 3): raise KeyError("precision change of a partial channel group")
    if (x.op, x.k, x.s) in SIMPLE and len(x.inp) == (2 if x.op in ("concat", "concatw", "ew_add") else 1):
        if x.op == "concat" and x.bits == "a8_w8_a8" and getattr(x, "tohost", False) and x.o % 8: raise KeyError("8-bit join with a partial last group as output of the net")
        if x.op == "concat" and x.cs[0] % 8: raise KeyError("concat whose first input is not a multiple of 8 channels")
        if len({bool(b["p"]) for b in I}) > 1 or x.op == "ew_add" and (I[0]["p"] or O[0]["p"]): raise KeyError("strips and full rows mixed")
        if x.op == "concat" and simp.second(I, O): raise KeyError("concat from full rows to strips")
    elif family(x) not in FAM: raise KeyError(f"no writer for {x.op} {x.k}x{x.k} stride {x.s}" + (" with a second input" if len(x.inp) > 1 else ""))
    od = v[0] if x.op in ("conv", "dw") else "x"; cls = CLS.get("_".join(map(str, _key(x) if len(_key(x)) > 3 else (*_key(x), 0))) + "." + x.bits)
    if cls is None or x.op == "conv" and not any(q.endswith(f" {int(bool(I[0]['p']))} {int(bool(O[0]['p']))}") and q.split()[0] == od for q in cls) or x.op != "conv" and not any(q.endswith(f" {int(bool(I[0]['p']))} {int(bool(O[0]['p']))}") for q in cls):
        raise KeyError("this order with these buffer forms (full rows / strips) is in no stock file")   # the program generator could write it, but e.g. 3x3 order r1 with strips out hangs
    if x.op == "conv" and len(I) > 1 and I[0]["p"] != I[1]["p"]: raise KeyError("fused add: one input in full rows, the other in strips")   # never seen in a stock file; hangs on the chip
    if x.op == "conv" and v[0] != "col" and (I[0]["p"] or O[0]["p"]) and l3room(x, n, v): raise KeyError("weights in L3 with strips as input")   # wrong (stride 2, strips in) or hanging (strips out) on the chip; stock files have only full rows here
    if not os.path.exists(lib2.path(*_key(x))): raise KeyError(f"no library for {x.op} {x.k}x{x.k} stride {x.s}" + (" with a second input" if len(x.inp) > 1 else ""))
    if getattr(x, "tr", 0) and O[0]["p"]: raise KeyError("pixel order: only full rows")
    e = _spec(x, I, O, n, v); [e.setdefault(f, 0) for f in ML.FL]; e.update(s=x.s) if B.LN == 4 and getattr(x, "sd", None) else 0; e.update(bz=1) if oneb(x) and e["bz"] == 2 else 0
    if getattr(x, "tr", 0): t, L = lib2.predict(lib2.lib(*_key(x)), e); mm.trconv(x, L, [], x.tr); return steps(t) if short else (t, L)
    if x.op == "ew_add" and x.bits == "a8_w8_a8" and x.o > 1024 and np.ptp(np.asarray(x.P.get("bias", 0)).astype(int)) > 0: raise KeyError("add with more than 1,024 channels and different biases: the bias store has 1,024 places")   # the library writes a program whose biases run over (wrong on the chip, RULES 103.115)
    if x.op == "ew_add" and add8.ON and add8.can(x, I, O):   # calculated where the library has no program (same words where it has one, map/addchk.py)
        try: lib2.predict(lib2.lib(*_key(x)), e)
        except KeyError: t = add8.tree(x); return steps(t) if short else (t, add8.lists(x, I, O))
    if (os.environ.get("OWN_CR1", "1") != "0" and x.op == "conv" and x.bits == "a8_w8_a8" and x.k in (3, 5, 7) and x.kw == x.k
            and x.s in (1, 2) and len(x.inp) == 1 and v[0] == "r1" and not any(b["p"] for b in I + O)
            and not I[0].get("host") and not getattr(x, "sd", None)):
        if os.environ.get("OWN_CR1") == "all":
            t, L = cr1.ready(x, I, O, n, v); return steps(t) if short else (t, L)
        try: lib2.predict(lib2.lib(*_key(x)), e)
        except KeyError:
            t, L = cr1.ready(x, I, O, n, v); return steps(t) if short else (t, L)
    if short: return _cost(_key(x), e)
    t, L = lib2.predict(lib2.lib(*_key(x)), e); rounds16(x, O, n, v, L); roundsw(x, n, v, L); rowstep(x, O, L); rowread(x, I, L); dwsums(x, n, v, L); return t, L
def dwsums(x, n, v, L):
    """depthwise 3x3, order col: the partial sums of the strips and channel groups lie 16 places apart, so the last one starts at 16 (strips x groups - 1): 18 of 18 stock layers (RULES 103.142). The learned word was 8 or 16 for 48: strips overwrote each other, a wrong picture without a message"""
    t = L.get(0xe000)
    if x.op == "conv" and B.LN == 8 and t and t[26] == 4 and (t[2] and t[2] % 8 != 4 or x.k == 3 and v[0] == "col" and getattr(x, "sd", None)): t[2] = 8 * v[1] * up(up(x.o, 8), n * v[1]) - 4   # last bias: whole groups of 8 channels x rounds (RULES 103.147). Between 8 and 16 channels the learned word was a straight line (8 for 12 channels, must be 12): 2 of 3 rows wrong
    if x.op == "dw" and v[0] == "col" and x.k == 3: L[0xe000][4], L[0xe000][28] = 16 * (up(x.wo, 8) * up(x.o, 8) - 1), 16
def rowread(x, I, L):
    """row distance of the tensors that are read, from the real buffer: every stock read table has a loop whose step is the row step of the layer that wrote the tensor (map: 5,964 connections, no exception). A learned table that took the row of the tensor instead
    (1x1 conv with a second input, piece along the width, source with every row in a block of its own: 64 for 4096) read the wrong rows from the second one on, without a message"""
    for j, b in enumerate(I[:2]):
        t = L.get(0x8000 + 0x1000 * j)
        if not t or b["p"] or b["n"] < 2 or x.h < 2 or b["S"] in t[26:38]: continue
        q = [7] if t[33] else [i for i in range(12) if t[26 + i] == b["u"] and t[2 + i] == (b["n"] - 1) * b["u"]]   # loop 7, where it exists, is the row loop (stock 2,940 of 2,940); the learned one had 3840 for 4096 (1x1 conv, 3-channel image) and 5 x 4096 for 1 x 12288
        if len(q) != 1: raise KeyError(f"row step of input {j}: no loop with the row distance {b['S']} of the buffer")
        t[2 + q[0]], t[26 + q[0]] = (b["n"] - 1) * b["S"], b["S"]
def rowstep(x, O, L):
    """row distance of the written tensor from its real buffer: the learned table of a join computes it from the channel count (66 for 65 channels, the buffer has 72; wrong from the second row on, RULES 102)"""
    t = L.get(0xa000); o = O[0]
    if t and x.op == "conv" and not o["p"] and o["n"] > 1 and len(t) > 35 and t[35] and t[35] != o["S"]:   # a conv keeps the row step in words 11 / 35 (RULES 103.94)
        if t[11] != (o["n"] - 1) * t[35]: raise KeyError(f"row step {t[35]} of the written rows is not the row distance {o['S']} of the buffer")
        t[11], t[35] = (o["n"] - 1) * o["S"], o["S"]; return
    if not t or o["p"] or o["n"] < 2 or not t[33] or t[33] == o["S"]: return
    if x.op in ("concat", "concatw", "ew_add") and t[9] % t[33] == 0: t[9], t[33] = (o["n"] - 1) * o["S"], o["S"]
    elif os.environ.get("ROWLOG"): open(os.environ["ROWLOG"], "a").write(f"{x.op} {x.k} {x.s} {x.bits} {(x.h, x.w, x.c, x.o)} word33 {t[33]} word9 {t[9]} buffer {o['S']} x {o['n']}\n")
def rounds16(x, O, n, v, L):
    """8-bit conv with 16-bit output in several rounds: loops 1 and 2 of the write table by formula. The learned words are wrong when the last 8 columns of a row hold 1, 3 or 5 (widths 9, 11, 13, 17, 21, 29 wrong on the chip); stock with one subcluster follows the formula at 9, 10, 11, 13, 17 (RULES 99)"""
    if x.op == "concat" and B.LN == 4 and not O[0]["p"] and x.cs[1] % 4 and L[0x9000][2] + 1 == up(x.wo, 4) * up(x.cs[1], 4) * 4: V = up(x.wo, 4); L[0x9000][2], L[0xa000][2] = V * x.cs[1] - 1, V * x.o - 1; return   # 16-bit join with a partial last group: the program moves the true channels, the learned tables counted groups of 4 (first row right, the rest wrong; RULES 102)
    if x.op == "concatw" and x.o % 8 and L[0xa000][29] == up(x.wo, 8): L[0xa000][5] = L[0xa000][29] * (x.o - 1); Wb = x.sd["Wb"]; L[0x8000][2], L[0x9000][2] = (up(x.wo, 8) - Wb) * x.o - 1, Wb * x.o - 1; return   # join along the width: the program goes over the true channels, the learned tables (one write, two read) over full groups of 8 (RULES 102)
    if x.op != "conv" or x.bits != "a8_w8_a16" or v[0] != "r1" or O[0]["p"]: return
    g = 8 * n * v[1]; R = up(up(x.o, 8), n * v[1]); V = up(x.wo, 4); t = L[0xa000]
    if R > 1: t[3], t[4], t[27], t[28] = (g - 1) * V, g * V * (R - 1), V, g * V
def roundsw(x, n, v, L):
    """1x1 conv cut along the width: loop bounds by formula. The stock samples of this form have one round only, so the learned words miss the number of rounds (chip: wrong at 2 rounds) and take o for the channels of one unit (RULES 99)"""
    if x.op == "conv" and x.k == 3 and x.bits == "a16_w16_a16" and getattr(x, "sd", None): L[0xd000][3], L[0xd000][29] = 9 * x.c * v[1] - 1, 9 * x.c * v[1]; return   # all 250 stock strips
    if x.op == "conv" and B.LN == 8 and getattr(x, "sd", None) and x.c % 8 and L[0x8000][27] == x.sd["WF"] and L[0x8000][3] == (up(x.c, 8) * 8 - 1) * x.sd["WF"]: L[0x8000][3] = (x.c - 1) * x.sd["WF"]   # channel loop of the read table ends at the true last channel, as in the uncut layer; all stock samples had multiples of 8 channels (RULES 102)
    if x.op != "conv" or x.k != 1 or x.s != 1 or not getattr(x, "sd", None): return
    g = 8 * n * v[1]; R = up(up(x.o, 8), n * v[1]); V = up(x.wo, 8); F = x.sd["WF"]
    L[0][2] = 2048 - 16 * v[1] * R; L[0][3] = L[0][4] = n - 1   # units - 1: the samples with a second input have one unit only
    L[0x8000][6] = L[0xa000][4] = V - 1; L[0xd000][3] = x.c * v[1] * R - 1; L[0xe000][2] = 8 * v[1] * R - 4
    if len(x.inp) > 1: t = L[0x9000]; t[3], t[4], t[5], t[27], t[28] = (g - 1) * F, g * F * (R - 1), V - 1, F, g * F
MEMO = {}
import store, ast; DISK = store.Store("cost")
CLS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/bufcls.json")))   # bufcls.py
TRY = os.environ.get("OWN_TRY", "").split(",")   # tests only: refused forms that are allowed
def digest(*a): return hashlib.blake2b(repr(a).encode(), digest_size=12).digest()   # short keys: the texts themselves took more than 20 GB in long searches (res_l_8)
def _cost(K, e):
    """clock cycles of the program (remembered: the searches ask for the same layer forms again and again)"""
    k = digest(B.BITS, K, sorted(e.items(), key=lambda z: z[0]))
    if k not in MEMO:
        t = DISK.get(k.hex())
        if t is None:
            try: MEMO[k] = steps(lib2.predict(lib2.lib(*K), e)[0]); DISK.put(k.hex(), repr(int(MEMO[k])))
            except KeyError as x: MEMO[k] = KeyError(*x.args); all(isinstance(a, str) for a in x.args) and DISK.put(k.hex(), repr(x.args))
        else: t = ast.literal_eval(t); MEMO[k] = KeyError(*t) if isinstance(t, tuple) else t
    if isinstance(MEMO[k], KeyError): raise KeyError(*MEMO[k].args)
    return MEMO[k]
def steps(t):
    """clock cycles of a program for one frame: every word one cycle, loops written out (400 MHz / steps of the slowest layer = frames per second on the chip). The first field of a word is a code, not a time: 2 = wait for a free output row, 4 = for an input row; it costs nothing when the row is there (RULES 325)"""
    if any(x[0] == "l" and x[1] > w16.TOP for x in t): raise KeyError(f"a loop of more than {w16.TOP} turns")   # the counter has 14 bits (RULES 102)
    return sum(1 if x[0] == "r" else x[1] * steps(x[2]) for x in t)
def late(x):
    """steps a program waits inside without a word for it: 16-bit maxpool 2x2, every read while the result of the pair of strips before leaves takes two steps (measured 87,480 / 350,533, this law 87,014 / 349,626; 8 bit has none; RULES 331)"""
    return x.ho * x.o * max(1, 4 * (up(x.wo, 4) - 1) + 1) if x.op == "maxpool" and x.k == 2 and x.bits == "a16_w16_a16" else 0
def cost(x, I, O, n, v):
    """(cycles, None) or (None, reason)"""
    try: return ready(x, I, O, n, v, True), None
    except KeyError as e: return None, str(e).strip("'")
def known(x, I, O, n, v):
    """None or the reason why the library has no contents for this layer in this mode"""
    try: ready(x, I, O, n, v, True); return None
    except KeyError as e: return str(e).strip("'")
AM = lambda: (8 if B.LO == 4 else 0) + (2 if B.LN == 4 else 0)   # mode of the activation unit: 8 = 16-bit result, 2 = wide sums
def content(x, I, O, n, v):
    if v[0] == "ia2": return ia2.content(whole(x), I, O, n, v)
    x = whole(x); t, L = ready(x, I, O, n, v); P = x.P
    steps(t)   # refuses loops that are too long
    if x.op in mm.OPS: import enc; p, lab, _ = enc.encode(t); L[0xcc] = lab + [0] * (20 - len(lab)); return dict(L=L, PROG=p, **mm.units(se.full(x), n))
    if x.op in se.OPS: _, p, lab = se.program(se.full(x)); L[0xcc] = lab + [0] * (20 - len(lab)); return dict(L=L, PROG=p, **se.units(se.full(x)))
    x0 = {}
    if getattr(x, "m", None): x0 = dict(x0=(x.m["x0"],)); L[0x8000][0] = x.m["x0"]
    if (x.op in ("conv", "dw") or x.op == "activation" and "wF" in (getattr(x, "sd", None) or {})) and getattr(x, "sd", None): x0 = dict(x0=(x.sd["x0"], x.sd["v0"])); L[0x8000][0] = x.sd["x0"]   # first strip of the piece
    p, lab, _ = lib2.encode(t); L[0xcc] = lab + [0] * (len(L[0xcc]) - len(lab)); q = dict(L=L, PROG=p, **x0)
    if x.op == "ew_add" and x.bits == "a16_w16_a16": return q | add16.fields(x)
    if x.op == "copy": return q | mover.fields()
    if x.op in ("wpix", "wwin", "wmov"): return q | w16.fields(x)
    if x.op == "conv":
        i0 = num.i0; sh = i0(P["output_stage/mult_shift"]); od, G, dup = v
        od_w = "kc" if od == "wcol" else od
        if B.LN == 4:
            zpr = bool((getattr(x, "g", None) or {}).get("zpr"))
            W = conv16w.wt16(*conv16w.params(P), n, G, rows=wcol.mine(x), zp_per_round=zpr)
            W3 = {}
            if l3room(x, n, v): W3 = dict(W3=[c for w in W for c in l3.chain(bytes(w))]); W = [bytes(w)[-l3.KEEP16:] for w in W]
            if max(map(len, W)) > 0x4000: raise KeyError("weights do not fit")
            return q | W3 | dict(IA=[[6 if (zpr and x.s == 2) else 4 if wcol.mine(x) else 22 if x.k == 7 else 6 if x.s == 2 else 4, i0(P["bias_factor"]), i0(P["zero_point_in"]), 0, 0, 0]], APU=[num.lane(P, 10, True)], SC=[[0x6b001 | (G - 1) << 4] + [0] * 6 if w else [0] * 7 for w in W], WT=W)
        W = num.wt("conv", P, n, od_w, G); fu = len(x.inp) > 1
        if getattr(x, "tr", 0): W = [mm.trweights(w, up(x.o, 8) * 8 // n) for w in W]
        S = l3room(x, n, v); W3 = {}
        if S:
            if not all(W): raise KeyError("weights in L3 with an empty subcluster")
            Z = [kcol.chain(bytes(w), l3.head(1, up(up(wcol.outs(x), 8), n)), S) for w in W] if kcol.mine(x) else [l3.cut(bytes(w), l3.head(G, up(up(wcol.outs(x), 8), n * G)), S) for w in W]; W = [a for a, _ in Z]; W3 = dict(W3=[q for _, b in Z for q in (b if kcol.mine(x) else l3.blocks(b))])
            for i in (6, 30): L[0xe000][i] = (0x4000 - S) // 16
            if not kcol.mine(x):   # weight steps served by the unit itself = bytes kept without the biases / 8 (7 of 7 pairs of stock files that differ only in mixed_mem; RULES 103.214)
                k2 = (S - l3.head(G, up(up(wcol.outs(x), 8), n * G))) // 8
                if os.environ.get("OWN_K2"): print("K2", x.name, v, "learned", L[0][2], "law", k2, flush=True)
                L[0][2] = k2
        elif not kcol.mine(x):   # start of the weights in the memory, from the real size: the learned word was wrong for width pieces with a second input and 8 groups or several rounds (bias and scale bytes not counted, RULES 99)
            for i in (6, 30): L[0xe000][i] = (0x4000 - max(map(len, W))) // 16
        if max(map(len, W)) > 0x4000: raise KeyError("weights do not fit")
        lane = num.lane(P, AM()); lane[42] = int(bool(x.qp.get("signed_output")))   # result -128 .. 127
        return q | W3 | dict(IA=[[16 if kcol.mine(x) and x.g["dw"] > 4 else 0, 1 << sh, i0(P["zero_point_in"]), 0, 0, 0]], APU=[lane], SC=[[0x2f000 | (x.g["kh"] - 1) << 4 | (sh - 1) << 2 if kcol.mine(x) else cont.scword(sh, (wcol.slid(x) or (G,))[0], od_w) | (0x10000 if getattr(x, "tr", 0) else 0), i0(P["elementwise_addition/input_factor"]) if fu else 0] + [0] * 5 if w else [0] * 7 for w in W], WT=W)
    q.update(IA=[[0] * 6], APU=[num.IDENT], SC=[[0x28004 if x.op in ("concat", "concatw") else 0x20014, 8, 0, 0, 0, 0, 0]], WT=[None])
    if x.op == "activation":
        k = num.i0(P["kernel"]); bz = np.asarray(P.get("bias", 0)).reshape(-1).astype("<i2"); zi = num.i0(P["zero_point_in"]) if "zero_point_in" in P else 0
        if B.LN == 4 and zi:   # (kernel x4, bias x4) for every 4 channels
            def fill(v):   # groups of 4 lanes; two channels take lanes 0 and 2 (stock, RULES 102)
                v = np.broadcast_to(np.asarray(v).reshape(-1), (x.o,)); v = np.concatenate([v[:-2], [v[-2], 0, v[-1]]]) if x.o % 4 == 2 else v; return np.pad(v, (0, -len(v) % 4))
            K = fill(np.asarray(P["kernel"]).reshape(-1).astype("<i2")); bz = fill(bz.astype(int)); bz = np.where(bz < 0, 0x8000 | -bz, bz).astype("<u2").view("<i2")   # sign and magnitude, as in 16-bit convs
            W = np.concatenate([K.reshape(-1, 4), bz.reshape(-1, 4)], 1)[::-1].astype("<i2").tobytes()   # last group first
            q.update(IA=[[4, num.i0(P["bias_factor"]), zi, 0, 0, 0]], APU=[num.lane(P, AM(), True)], SC=[[dn16.sc(x.w, x.o)] + [0] * 6], WT=[W]); return q
        if np.any(bz) or zi: raise KeyError("precision change with an offset")
        q.update(IA=[[4 if B.LN == 4 else 0] + [0] * 5], APU=[num.lane(P, AM(), B.LN == 4)], SC=[[dn16.sc(x.w, x.o) if B.LN == 4 else (0x28000 | min(x.o, 8) - 1 << 12) | (0x10 if x.w > 8 else 0), k & 0xffff] + [0] * 5]); return q
    if B.LN == 4:
        if x.op == "ew_add": raise KeyError("add of 16-bit inputs")
        q.update(IA=[[4, 0, 0, 0, 0, 0]]); q["SC"][0][:2] = [0x28004, 8] if x.op == "concat" else [0x20015, 0x20]
        if x.op == "resize": q.update(SC=[[0x39005, 0, 0, 0, 0, 0, 0]], WT=[bytes(4) + b"\x20\0" * 4 + bytes(4)])
        if x.op in ("maxpool", "resize"): q["APU"] = [[10] + num.IDENT[1:]]
    if x.op == "maxpool" and x.k == 3: q["APU"] = [[10 * (B.LN == 4), 4 * (x.s == 1)] + num.IDENT[2:]]; q["SC"] = [[(0x20014 if x.s == 1 else 0x120024) + (B.LN == 4), 32 if B.LN == 4 else 8, 0, 0, 0, 0, 0]]
    if x.op in ("resize", "d2s") and B.LN == 8: q.update(IA=[[1, 0, 0, 0, 0, 0]], SC=[[0x28004, 8, 0, 0, 0, 0, 0]])
    if x.op == "ew_add":
        bz = np.asarray(P.get("bias", 0)).reshape(-1); step = x.bits == "a8_w8_a8" and bool((L.get(0xe000) or [0] * 27)[26])   # the program steps the bias address: a value per channel, also when all are equal (add8.py)
        bz = np.repeat(bz, x.o) if (oneb(x) or step) and len(bz) == 1 else bz; C = up(len(bz), 8); bz = num.bias8(num.padto(bz, C * 8)) if np.ptp(bz.astype(int)) > 0 or oneb(x) and np.any(bz) or step else np.repeat(bz[:1].astype("<i2"), 8).tobytes() + bytes(48) if np.any(bz) else None   # zeros in front as in the stock files
        q.update(APU=[num.lane(P, AM())], SC=[[0x23000 if bz and (oneb(x) or step or np.ptp(np.asarray(P["bias"]).astype(int)) > 0) else 0x20000] + [0] * 6], WT=[bz], WBLK=addblock(P))
    if x.op == "dw": sh = num.i0(P["output_stage/mult_shift"]); q.update(IA=[[16 if x.k == 5 and x.s == 2 else 0, 1 << sh, num.i0(P["zero_point_in"]), 0, 0, 0]], APU=[num.lane(P)], SC=[[0x2f000 | (sh - 1) << 2 | (0x20 if v[0] == "col" else 0), 0, 0, 0, 0, 0, 0]], WT=num.wt("dw", P, 1, v[0]))
    return q
