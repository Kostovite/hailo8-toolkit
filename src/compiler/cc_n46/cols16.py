"""cols16.py: a 16-bit conv on a map so wide that the rows it needs do not fit into the 22 blocks a unit reaches is computed in column strips (stock does the same with two strips over host memory, RULES 103.43).
source -> copy of the columns a strip needs (mover with a start strip, `crop`) -> the conv on the strip -> copy without the border columns -> one shared buffer.
Only after the net was refused as it is (owncc.compile), so nothing that worked before changes."""
import contextlib
up = lambda a, b: -(-a // b); BLK = 4096; ON = False; REACH = 22
def span(x, i):
    d = (getattr(x, "geo", None) or (0, (1, 1)))[1][i]; return d * ((x.k, x.kw)[i] - 1) + 1
def blocks(x, V): return up((span(x, 0) + x.s) * V * up(x.c, 4) * 4, BLK)
def can(x): return x.op == "conv" and x.bits == "a16_w16_a16" and (x.k > 1 or x.kw > 1) and int(getattr(x, "groups", 1) or 1) == 1 and len(x.inp) == 1 and x.s == x.sw and up(x.w, x.s) == x.wo and not getattr(x, "sd", None) and not getattr(x, "strip", 0)
def margin(x): return up(up(span(x, 1), 4), x.s) * x.s   # strips on both sides, a multiple of the stride: the strip starts on an output pixel
def cut(x):
    """[(first input strip, end, first output strip, end)] or None when the layer fits or no cut does"""
    V, Vo, m = up(x.w, 4), up(x.wo, 4), margin(x)
    if blocks(x, V) <= REACH: return None
    for p in range(2, 7):
        a = up(Vo, p); q = [(max(v * x.s - m, 0), min((v + a) * x.s + m, V), v, min(v + a, Vo)) for v in range(0, Vo, a)]
        if max(blocks(x, hi - lo) for lo, hi, _, _ in q) <= REACH: return q
    return None
def helps(net): return not ON and any(can(x) and cut(x) for x in net.L.values())
@contextlib.contextmanager
def on():
    global ON; old = ON; ON = True
    try: yield
    finally: ON = old
def rewrite(x, src, clone, mover, glued):
    out = []; lv = []
    def crop(a, name, lo, hi):
        c = mover(a, name); F = up(a.wo, 4); w = min(hi * 4, a.wo) - lo * 4; c.w = c.wo = w
        if (lo, hi) != (0, F): c.crop = (lo, F)
        return c
    for i, (lo, hi, v0, v1) in enumerate(cut(x)):
        u = crop(src, f"{x.name}__u{i}", lo, hi); y = clone(x, name=f"{x.name}__y{i}", inp=[u.name], w=u.wo, wo=up(u.wo, x.s), strip=1); z = crop(y, f"{x.name}__z{i}", v0 - lo // x.s, v1 - lo // x.s); out += [u, y, z]; lv.append(z)
    g = glued(x, lv, "w"); g = clone(g, name=x.name + "__b"); return out + [g, mover(g, x.name)]   # an exact copy behind the shared buffer: any number of readers
