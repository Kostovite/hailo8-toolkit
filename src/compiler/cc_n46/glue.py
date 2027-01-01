"""glue.py: join without a layer. The pieces of a tensor (parts along the width or along the channels, also the inputs of a concat) are written into neighbouring 32 KiB blocks in such a layout that the reader's
address generator sees ONE tensor: address = x * sx + ch * sc + row * sr (words of 8 bytes), every piece starts on a block border. Writer: table 0xa000, reader: 0x8000 / 0x9000 (12 loops each: last offset, mode, step; RULES 86).
The reader waits for all pieces: mask of input connections in table 0 word 5."""
import math
up = lambda a, b: -(-a // b)
BLK = 4096; M17 = 1 << 17
class No(KeyError): pass
sg = lambda v: v - M17 if v & 0x10000 else v
import functools, json, os
def space(p, r):
    """fewest blocks per piece for which p pieces and r common readers can be placed with all their wires, or None (table data/space.json = sp_space.py, full wiring of a cluster: at most 6 pieces per reader)"""
    F = _space(); return next((lo for lo in range(1, 24 // p + 1) if F.get(f"{p},{min(r, 4)},{lo}") == "ok"), None) if p > 1 else 1
COPIES = {2: {1: 11, 2: 7, 3: 5, 4: 1}, 3: {1: 7, 2: 4, 3: 2}, 4: {1: 5, 2: 2, 3: 1}}   # copies -> pieces -> most blocks of one piece (turbo/lab/map/reachlaw.py)
def copies(p, b):
    """most readers in the cluster of the writers when p pieces of b blocks are read together: a memory block has ONE reading controller, so every reader needs a copy, and the output unit of a piece must reach its blocks in all copies (22 blocks). RULES 103.107"""
    return max((c for c, t in COPIES.items() if b <= t.get(p, 0)), default=1)
@functools.lru_cache(1)
def _space(): return json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/space.json")))
def layout(axis, offs, unit, need, C, V, lo=1):
    """offs = all first strips (axis w) or first channels (axis c) of pieces, unit = words of one row of one strip / one channel, need = rows -> dict(sx, sc, sr, n)"""
    g = math.gcd(*offs) or 1 << 12; z = [0] + sorted(set(offs)); d = min(b - a for a, b in zip(z, z[1:])) if offs else 1
    for q in range(1, 4097):
        s = BLK * q // g
        if BLK * q % g == 0 and s >= need * unit and s * d >= lo * BLK: return dict(axis=axis, s=s, sx=s if axis == "w" else 1, sc=1 if axis == "w" else s, sr=unit, n=min(255, s // unit), C=C, V=V)
        if s > 16 * BLK: break
    raise No("piece does not fit into the blocks")
def remap(t, V, S, L, x0=0, c0=0, size=None):
    """address table of a full-rows buffer with V words per channel and S words per row -> the layout L; x0 / c0 = first strip / channel of the block the table starts in; size = channels of a writer whose neighbour block belongs to another piece"""
    t = [0 if z is None else z for z in t]; o = list(t); done = set()
    def unit(v):
        if v == 0: return 0, 0, 0
        if v % S == 0: return 0, 0, v // S
        if v % V == 0: return 0, v // V, 0
        if abs(v) < V: return v, 0, 0
        raise No(f"address step {v} mixes strips and channels")
    f = lambda u: u[0] * L["sx"] + u[1] * L["sc"] + u[2] * L["sr"]
    def put(i, n, u):
        w = f(u); o[2 + i] = n * w & M17 - 1; o[26 + i] = w & M17 - 1
        if not -(M17 >> 1) <= n * w < M17: raise No("address range")   # last offsets have 17 bits without a sign (RULES 102.55, 103.108)
        if size and u[1] * n >= size: raise No("piece writes padding channels behind its block")
    for i in range(12):
        la, st = sg(t[2 + i]), sg(t[26 + i])
        if i in done: continue
        if la < 0 < st: la += M17
        if la == 0: o[2 + i] = o[26 + i] = 0; continue
        if st == 0 or la % st: raise No(f"address loop {i}: last {la} step {st}")
        u = unit(st); n = la // st
        if i == 0 and (la, st) == (2, 1) and not t[14]: put(i, 2, (1, 0, 0)); continue   # three neighbouring strips: always there in read tables
        if u[0] and abs(u[0]) * n >= V and V > 1 and L["sc"] == V * L["sx"]: put(i, n, u); continue   # strips and channels stand in one straight run in the new layout too: the loop stays one loop, only the rows are further apart
        if u[0] and abs(u[0]) * n >= V and V > 1:   # one loop over strips and channels -> two loops, the second one takes the carry
            if u[0] != 1 or (n + 1) % V or i == 11 or t[3 + i] or t[15 + i] not in (0, 2): raise No(f"address loop {i} runs over strips and channels")
            put(i, V - 1, (1, 0, 0)); put(i + 1, (n + 1) // V - 1, (0, 1, 0)); o[15 + i] = 2; done.add(i + 1); continue
        put(i, n, u)
    s = sg(t[0])
    if s < 0: o[0] = ((s - x0) * L["sx"] - c0 * L["sc"]) & M17 - 1; return o   # maxpool 3x3 starts one strip in front of the map (-1)
    o[0] = ((s % V - x0) * L["sx"] + (s // V - c0) * L["sc"]) & M17 - 1; return o
