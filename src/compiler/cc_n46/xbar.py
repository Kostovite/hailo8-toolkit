"""xbar.py: the crossbar block 0xe00000 (mux selects of one cluster) computed from units and wires only.
emit(U, ED) -> {address: value}; U = {kind: set of units}, ED = {(A, B, edge type 4 letters): [(a, b)]}. Everything not listed is a constant (CONST)."""
from wire import *
def seq(v, n): return ring(sorted(set(v)), n)
def apu_base(m): return (src("APU", "M", m)[-1] - 3) % 20
def emit(U, ED, why=None):
    w = {0xe00b84: 1, **{0xe00b88 + 4 * i: 0x7f for i in range(256)}}; q = collections.defaultdict(lambda: collections.defaultdict(list)); r = collections.defaultdict(lambda: collections.defaultdict(list))
    for (A, B, t), v in ED.items():
        for a, b in v: q[A, B, t][b].append(a); r[A, B, t][a].append(b)
    I = lambda A, B, b, t="READ": q[A, B, t].get(b, []); O = lambda A, B, a, t="READ": r[A, B, t].get(a, [])
    first = lambda ms: [m for m in ms if (m - 1) % 128 not in ms or ((m - 1) % 128, m) not in ED.get(("M", "M", "READ"), [])]
    # triggers: every connection of a layer has a signal number (inputs first, then outputs); a unit listens to the signal of the unit at the other end
    con = collections.defaultdict(list)
    for t in ("in", "out"):
        for (A, B, z), v in ED.items():
            if z == "TRIG": [con[(B, b) if t == "in" else (A, a)].append((A, a, B, b)) for a, b in v]
    con = {k: ([x for x in dict.fromkeys(v) if (x[2], x[3]) == k] + [x for x in dict.fromkeys(v) if (x[0], x[1]) == k]) for k, v in con.items()}
    code = lambda x: x
    def sig(k, x): j = con[k].index(x); return 0x80 + 8 * k[1] + j if k[0] == "L" else (0x40 if k[0] == "IN" else 0) + 8 * k[1] + j
    TR = {k: [sig((x[0], x[1]) if (x[2], x[3]) == k else (x[2], x[3]), x) for x in v] for k, v in con.items()}
    for ia in U["IA"]:
        w[0xe00734 + 4 * ia] = r["L", "IA", "LAYE"][I("L", "IA", ia, "LAYE")[0]].index(ia); w[0xe00904 + 4 * ia] = 0x100 | rank("L", "IA", I("L", "IA", ia, "LAYE")[0], ia); ms = first(I("M", "IA", ia)); w[0xe00004 + 4 * ia] = 0x100 | min(rank("M", "IA", m, ia) for m in ms) if ms else 0
    for ap in U["APU"]:
        ms = sorted(first(O("APU", "M", ap))); base = round(6.4 * ap - 12)
        for j, m in enumerate(ms[:4]): w[0xe00084 + 16 * ap + 4 * j] = 0x100 | (m - base) % 128
        for j, s in enumerate(I("SC", "APU", ap)): w[0xe001c4 + 32 * ap + 4 * j] = (s - src("SC", "APU", ap)[0]) % 64
        w[0xe008b4 + 4 * ap] = 0x100 | rank("L", "APU", I("L", "APU", ap, "LAYE")[0], ap)
    for i in U["IN"]:
        for j, m in enumerate(sorted(first(O("IN", "M", i)))): w[0xe00544 + 16 * i + 4 * j] = 0x100 | (m - (16 * i - 16)) % 128
    for o in U["OUT"]:
        ms = first(I("M", "OUT", o)); w[0xe005c4 + 4 * o] = (ms[0] - (16 * o - 16)) % 128 if ms else 0
    for l in U["L"]:
        p = TR.get(("L", l), []); [w.__setitem__(0xe00b88 + 32 * l + 4 * j, code(x)) for j, x in enumerate(p)]
    for k, b in (("IN", 0xe00d88), ("OUT", 0xe00e88)):
        for u in U[k]: [w.__setitem__(b + 32 * u + 4 * j, code(x)) for j, x in enumerate(TR.get((k, u), []))]
    for s in U["SC"]:
        for j, x in enumerate(dict.fromkeys(q["L", "SC", "LAYE"][s])): w[0xe005e4 + 4 * s] = r["L", "SC", "LAYE"][x].index(s)
        for x in I("IA", "SC", s): w[0xe00f8c + 4 * s] = rank("IA", "SC", x, s)
        for x in O("SC", "M", s, "WEIG")[:1]: w[0xe00444 + 4 * s] = rrank("SC", "M", s, x)
        w[0xe007b4 + 4 * s] = 0x100 | rank("L", "SC", I("L", "SC", s, "LAYE")[0], s)
    for m in range(128):
        v = 0x3c000000
        if m in U["M"]:
            v = 0; l = O("M", "L", m); lw = I("L", "M", m); a = I("APU", "M", m); i = I("IN", "M", m); o = O("M", "OUT", m); wt = I("L", "M", m, "WEIG")
            if l: v |= rrank("M", "L", m, l[0])
            if lw: v |= rank("L", "M", lw[0], m) << 8
            if a: v |= (a[0] - apu_base(m)) % 20 << 20
            if i: x = (i[0] - (m - 8) // 16) % 8; v |= 0x10000000 | x << 24 | x << 16
            if o: v |= 0x8000000 | (o[0] - (m - 8) // 16) % 8 << 12
            if wt: sc = I("SC", "M", m, "WEIG"); v = (0x34000000 if not (lw or i) else v | 0x4000000) | rank("L", "M", wt[0], m) << 4   # a buffer that is read as weights (second factor of a 16-bit product) keeps its writer
        w[0xe00984 + 4 * m] = v
    return w
