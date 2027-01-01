"""asm.py: assemble the memory image of ONE cluster from (a) the placed graph of the cluster (units and wires) and (b) position-free unit contents. No template.
 disasm(oracle blocks, U, ED) -> contents;  image(U, ED, contents) -> [(slot offset, bytes)] + sequencer bitmaps
contents = {("L", l): {block offset: words}, ("LPROG", l): bytes, ("IN"|"OUT", i): {offset: words}, ("IA", i): 6 words, ("APU", a): 43 words, ("SC", s): 7 words, ("WT", s): bytes right aligned at 0xc000}"""
import struct, collections, os; import xbar
ORD_SC = lambda s: (s % 4, s // 4)     # order of subclusters inside interleaved writes
P = lambda w: struct.pack(f"<{len(w)}I", *w); W = lambda b: list(struct.unpack(f"<{len(b) // 4}I", b[:len(b) // 4 * 4]))
XCONST = {0xe011c0: 0x60, 0xe011c8: 0x60, 0xe01260: 0xffff, 0xe01270: 0xffff, 0xe012b0: 2**32 - 1, 0xe012b4: 2**32 - 1, 0xe012b8: 2**32 - 1, 0xe012bc: 2**32 - 1}   # the only constant non-zero words of the crossbar block; the same in every one of the oracle clusters (test: asmt.py)
SPLITFIX = os.environ.get('OWN_SPLITFIX', '1') == '1'   # 0 = the old fault (for tests only)
ALIGN = int(os.environ.get('OWN_ALIGN', '0')); LEND = 0xc000; SINGLE = int(os.environ.get('OWN_SINGLE', '1'))   # 1: weights of every subcluster in blocks of their own. The interleaved stream (0) gave wrong weights in one subcluster on the chip (res_s_8: 55 lanes starting at 3 different steps; same file with single blocks exact)
def par(n, t, d):
    """block header: bit 31 of the destination makes the parity of the 8 bytes odd"""
    h = n | t << 13; return struct.pack("<II", h, d | (0 if (bin(h).count("1") + bin(d).count("1")) & 1 else 1 << 31))
def weights(wt):
    """interleaved weight stream of the clusters' subclusters: a lane joins at the 4 KiB step below its first byte"""
    A = {s: LEND - len(b) for s, b in wt.items()}; A = {s: a // 64 * 64 if 0 else a for s, a in A.items()}; st = {s: a >> 12 for s, a in A.items()}; lo = min(A.values()); out = []; order = sorted(wt, key=ORD_SC); pos = []
    a = lo
    while a < LEND:
        for s in order:
            if a >> 12 >= st[s]: out.append(wt[s][a - A[s]:a - A[s] + 4] if a >= A[s] else b"\0\0\0\0"); pos.append((s << 16) | a)
        a += 4
    return b"".join(out), pos, {s: st[s] - 8 for s in wt}
def chunks(B, slots=None):
    """blocks [(lane kind, destination or list of destinations per word, data)] -> 32 KiB chunks for the L3 blocks `slots`. header type field = 16 * L3 block of the NEXT header + 8 (jump, on the last header of a chunk) + lane kind"""
    out = []; cur = b""; last = None; slots = slots or range(1, 100); at = lambda: slots[len(out)]
    def close(final=False):
        nonlocal cur, last
        h, d = struct.unpack_from("<II", cur, last); n, t = h & 0x1fff, h >> 13 & 7; cur = cur[:last] + par(n, t | 8 | 16 * slots[len(out) + (not final)], d & 0x7fffffff) + cur[last + 8:]; out.append(cur); cur = b""; last = None
    for t, d, x in B:
        i = 0; n = len(x) // 4
        if t & 7 in (1, 2, 4) and not isinstance(d, list) and SPLITFIX:   # interleaved write (one word per lane in turn): never cut, the rest would need another address and lane
            if 8 + 4 * n > 0x8000: raise ValueError("interleaved write larger than one block")
            if len(cur) + 8 + 4 * n > 0x8000: close()
        while i < n:
            room = (0x8000 - len(cur) - 8) // 4
            if room < 1: close(); continue
            m = min(n - i, room, 8190); dd = d[i] if isinstance(d, list) else d + 4 * i
            if ALIGN and i + m < n and t & 7 == 0 and not isinstance(d, list) and d < 0x400000 and d & 0xffff >= 0x8000:   # weight memory: a split only between whole rows
                m -= (dd + 4 * m) % ALIGN // 4
                if m <= 0: close(); continue
            last = len(cur); cur += par(m, t & 7 | 16 * at(), dd) + x[4 * i:4 * i + 4 * m]; cur += bytes(-len(cur) % 8); i += m   # a full chunk is closed by the next write only: closed here, an image that ends exactly at 32 KiB pointed to a next chunk that does not exist (old memory was read as contents: the chip hung, RULES 100)
    if cur: close(True)
    return out
LB = [0x8000, 0x9000, 0xa000, 0xb000, 0, 0xcc, 0x120, 0xe000, 0xd000]
def image(U, ED, X, order=None, slots=None):
    x = xbar.emit(U, ED); hi = {**{0xe00000 + 4 * i: 0 for i in range(1124)}, **x}; B = [(16, 0xe00000, P([hi[0xe00000 + 4 * i] for i in range(1124)])), (16, 0xe01194, P([0]))]
    B += [(16, 0xe0119c, P([XCONST.get(0xe0119c + 4 * i, 0) for i in range(75)])), (16, 0xe01308, P([0] * 11))]
    il = lambda us, k: [w for r in zip(*[X.get((k, u)) or [0] * dict(APU=43, IA=6, SC=7)[k] for u in us]) for w in r]
    ap = sorted(U["APU"]); ia = sorted(U["IA"]); sc = sorted(U["SC"], key=ORD_SC); wt = {s: X["WT", s] for s in U["SC"] if X.get(("WT", s))}
    lt = lambda us, t: t if len(us) > 1 else 16
    if any(X.get(("APU", u)) for u in ap): B.append((lt(ap, 18), 0xc00000 | ap[0] << 16, P(il(ap, "APU"))))
    if ia: B.append((lt(ia, 20), 0x400000 | ia[0] << 15, P(il(ia, "IA"))))
    l2 = {}
    if len(wt) == 1 or SINGLE: [B.append((16, s0 << 16 | LEND - len(b0), b0)) for s0, b0 in wt.items()]
    elif wt: s, pos, l2 = weights(wt); B.append((19, pos, s))
    if sc: B.append((lt(sc, 17), sc[0] << 16, P(il(sc, "SC"))))
    for l in (order or sorted(U["L"])):
        b = 0x800000 | l << 17; B.append((16, b | 0x10000, X["LPROG", l])); B += [(16, b | k, P(X["L", l][k])) for k in LB if k in X["L", l]]
    for k, b in (("OUT", 0xb00000), ("IN", 0xa00000)):
        for u in sorted(U[k]): B += [(16, b | u << 16 | j, P(X[k, u][j])) for j in (0x8000, 0)]
    B.append((16, 0xe012a0, P([0x1ebaab]))); bm = lambda us: sum(1 << u for u in us); ww = sum(v << 2 * s for s, v in l2.items())
    return chunks(B, slots), dict(apu=bm(ap), ia=bm(ia), sc=bm(sc), l2=bm(l2), l2w=[ww >> 32 * i & 0xffffffff for i in range(4)])
def disasm(B, U):
    X = {}
    def flat(bl): return bl
    wd = collections.defaultdict(dict); prog = {}
    for t, d, b in B:
        if 0x800000 <= d < 0xa00000:
            l, a = d - 0x800000 >> 17, d & 0x1ffff
            if a >= 0x10000: X["LPROG", l] = X.get(("LPROG", l), b"") + b
            else: X.setdefault(("L", l), {})[a] = W(b)
        elif d >> 20 in (0xa, 0xb): X.setdefault(("IN" if d >> 20 == 0xa else "OUT", d >> 16 & 15), {})[d & 0xffff] = W(b)
        elif 0xc00000 <= d < 0xe00000: us = sorted(U["APU"]); w = W(b); [X.__setitem__(("APU", u), w[i::len(us)]) for i, u in enumerate(us)]
        elif d >> 20 == 4: us = sorted(U["IA"]); w = W(b); [X.__setitem__(("IA", u), w[i::len(us)]) for i, u in enumerate(us)]
        elif d < 0x400000 and d & 0xffff < 0x8000: us = sorted(U["SC"], key=ORD_SC); w = W(b); [X.__setitem__(("SC", u), w[i::len(us)]) for i, u in enumerate(us)]
    return X
