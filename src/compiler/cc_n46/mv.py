"""mv.py: layers that only change the order of the data, 16 bit, calculated.  In: rows of h x w x c.
 cw    (h, w, c) -> (h, c, w)            one mover: the pixel-major rows of w16.wpix ARE the rows of the map with columns and channels exchanged
 hw    (h, w, c) -> (w, h, c)            two movers; the whole map waits in the buffer
 merge (h, w, c) -> (h / k, w k, c)      k rows become one
 split (h, w, c) -> (h k, w / k, c)      one row becomes k
 d2s   (h, w, a b c) -> (h a, w b, c)    channel order (a, b, c): any factors, also 1 x 3
The second mover (wmov) takes k rows, then gives g rows.  One cell = 4 words read and 4 written: output word i holds value i of the 4 words read (block of 4 x 4 values turned over).  WHAT is read is only the nest of loops in the read table, so every order is the same program."""
import w16
from w16 import r, lpn, DOT, START, ROW, NEW, IN, OUT, WAIT, up, SKIP, COM, ring
from front import Unsupported
KIND = "own_move"; BLOCKS = 20
def cells(n): return lpn(n, (DOT,) + lpn(3, (IN,)) + lpn(4, (OUT,))) + (SKIP, DOT, DOT, DOT)
def tree(x):
    k, g, n = x.m["k"], x.m["g"], up(x.wo, 4) * up(x.o, 4); G = r(0, 0x40000, 0, 0)
    if n > w16.TOP: raise KeyError("mover: row too long")
    out = lpn(g, (DOT, NEW, DOT) + cells(n) + WAIT + (DOT,))
    out += (DOT,)   # the word behind a loop runs at every turn: an empty one
    return START + lpn(k, (r(4, 0, 0, 0xa0), DOT, DOT, r(0, 0, 0, 0x80000))) + out + lpn(x.h // k - 1, lpn(k, (ROW, DOT, DOT, r(0, 0x40000, 0, 0x80000))) + out) + lpn(k, (DOT,)) + (G,)
def chain(nest):
    """nested loops, innermost first [(turns, step)] -> table words; every loop after the first starts when the one before it is through"""
    nest = [q for q in nest if q[0] > 1] or [(1, 0)]
    if len(nest) > 6: raise KeyError("mover: too many loops")
    t = {}
    for i, (n, s) in enumerate(nest): t.update({2 + i: (n - 1) * s, 26 + i: s, **({14 + i: 2} if i else {})})
    return t
def nest(x, S):
    m = x.m; q = m["q"]; W = m["w"]; k = m["k"]; g = m["g"]
    if m["kind"] == "hw": return [(k, S), (q, 1), (W, q)]
    if m["kind"] == "merge": return [(W, q), (k, S), (q, 1)]
    if m["kind"] == "split": return [(W // g, q), (q, 1), (g, W // g * q)]
    Q = q // (g * m["sw"]); return [(m["sw"], Q), (W, q), (Q, 1), (g, m["sw"] * Q)]   # d2s
def ready(x, I, O):
    import kcol
    if any(b["p"] for b in I + O): raise KeyError("mover: full rows")
    if I[0]["n"] % x.m["k"]: raise KeyError("mover: buffer is not a multiple of the rows taken together")
    V, C4 = up(x.wo, 4), up(x.o, 4); a = {1: 0xfff, **chain(nest(x, I[0]["S"])), **ring(I[0])}; b = {1: 0xfff, 2: 2 * V, 3: V, 4: V - 1, 5: 4 * V * (C4 - 1), 15: 2, 16: 2, 17: 2, 26: 2 * V, 27: V, 28: 1, 29: 4 * V, **ring(O[0])}; T = COM(O, a, b)
    if any(v > 0x1ffff or v < 0 for q in T.values() for v in q.values() if v != 0xff800 and v != 0xde811): raise KeyError("mover: table range")
    L = kcol.lists(T); del L[0xb000]; return tree(x), L
def front(x, p):
    if x.op != "format_conversion" or p.get("conversion_type") != KIND: return False
    x.op = "omove"; x.mv = dict(p["move"]); x.k = x.kw = x.s = x.sw = 1; return True
def rewrite(x, clone):
    v = x.mv; kind = v["kind"]; h, w, c = x.h, x.w, x.c; bad = lambda t: Unsupported(f"layer {x.name}: data mover {kind} {w}x{h}x{c}: {t}"); C4 = up(c, 4) * 4
    if x.bits != "a16_w16_a16": raise bad(f"precision {x.bits}")
    base = dict(P={}, prm={}, qp={}, groups=1, geo=None, g=None, sd=None, bits="a16_w16_a16", k=1, kw=1, s=1, sw=1, mv=None)
    if kind == "cw": return [clone(x, op="wpix", **{**base, "m": dict(zp=0, c=C4, pt=0, pb=0, pl=0, x0=0, need=c)})]
    k, g, sw = dict(hw=(up(h, 4) * 4, w, 1), merge=(v.get("k", 1), 1, 1), split=(1, v.get("k", 1), 1), d2s=(1, v.get("sh", 1), v.get("sw", 1)))[kind]
    if kind == "merge" and w * k % 4 or kind == "split" and (w % g or w // g % 4 and g > 1) or kind == "d2s" and w * sw % 4: raise bad("rows that are not whole groups of 4 columns")
    if kind == "d2s" and c // (g * sw) % 4: raise bad("channels that are not whole groups of 4")
    pb = k - h if kind == "hw" else 0; n = C4
    while kind != "d2s" and k > 1 and up(2 * k * up(w * n // 4, 4) * 4, 512) > BLOCKS and n > 8: n = up(n // 8, 2) * 4   # the buffer holds the rows twice: pieces of the channels
    if up(2 * k * up(w * n // 4, 4) * 4, 512) > BLOCKS and k > 1: raise bad("the map does not fit into a buffer twice")
    out = []; lv = []
    for i, a in enumerate(range(0, C4, n)):
        m = min(n, C4 - a); last = n == C4; wr = w * m // 4
        A = clone(x, name=f"{x.name}__p{i}", op="wpix", ho=h + pb, wo=4, o=wr, **{**base, "m": dict(zp=0, c=m, pt=0, pb=pb, pl=0, x0=a * up(w, 4), need=c)})
        B = clone(x, name=x.name if last else f"{x.name}__o{i}", op="wmov", inp=[A.name], cs=[wr], h=A.ho, w=4, c=wr, o=x.o if last else min(m, x.o - a), **{**base, "m": dict(kind=kind, k=k, g=g, sw=sw, q=m // 4, w=w, x0=0, zp=0)}); B.__dict__.pop("c0", None); out += [A, B]; lv.append(B)
    prev = lv[0]; Q = []; tot = lv[0].o
    if len(lv) == 1: return out
    for i in range(len(lv)):
        Q += out[2 * i:2 * i + 2]
        if i: y = lv[i]; prev = clone(x, name=x.name if i == len(lv) - 1 else f"{x.name}__c{i}", op="concat", inp=[prev.name, y.name], cs=[tot, y.o], c=tot, o=tot + y.o, h=x.ho, w=x.wo, **{**base, "m": None}); prev.__dict__.pop("c0", None); tot += y.o; Q.append(prev)
    return Q
