"""enc.py: loop tree (nodes of lp.py) -> program bytes + label table 0xcc. Only row forms seen in stock programs are used:
 a loop has a row on its own level; one row closes at most two levels, and then it is a one-row loop, or all own rows of the inner loop carry bit 26 (lp.py);
 a call row closes nothing. compress(): folds repeats. encode(tree, limit): shares repeated pieces as subroutines while the program is longer than limit. check: lp.tree(encode(t)) has the hash of t."""
import struct, collections, sys, os
import random, functools, lp; from ecc import ecc
MAXROW, MAXLAB, MAXLEV = 1024, 16, 7   # 1024 rows = program memory of a controller (chip, RULES 103.105)
isr = lambda x: x[0] != "l"
NOLOOP = {(0x200, 0x10800000, 0x429), (8, 0, 0x220)}  # words that stock programs repeat as separate rows and never as a one-row loop; the store pulse 0x200 in a one-row loop gives wrong results on the chip (12-23)
MAXE = 7   # loops that may end on one row = all levels (chip, RULES 103.110)
one = lambda b: len(b) == 1 and b[0][0] == "r" and b[0][2] in NOLOOP
VETO = os.environ.get("VETO", "").split(",")
hs = lambda b: any(y[1] if y[0] == "r" else hs(y[2]) for y in b)  # holds a sync row
def ban(b, n):
    """this loop must stay written out"""
    return one(b) and n < 4 or "sync" in VETO and len(b) > 1 and n < 4 and hs(b) or "dot" in VETO and len(b) == 1 and b[0] == ("r", 0, (0, 0, 0)) and n < 4
def nrows(t): return sum(1 if isr(x) else nrows(x[2]) for x in t)
def fold(t):
    """bottom up: loops of 1 open, loop of loop multiplies, neighbours that repeat are merged"""
    out = []
    for x in t:
        if x[0] == "l":
            b = fold(x[2]); n = x[1]
            if n == 0 or not b: continue
            if n == 1 or ban(b, n): out += b * n; continue
            if len(b) == 1 and b[0][0] == "l": x = ("l", n * b[0][1], b[0][2])
            else: x = ("l", n, b)
        out.append(x)
    ch = True
    while ch:
        ch = False; i = 0
        while i < len(out):
            x = out[i]
            if x[0] == "l":
                b = x[2]; m = len(b)
                if i >= m and tuple(out[i - m:i]) == b: out[i - m:i + 1] = [("l", x[1] + 1, b)]; ch = True; i = max(0, i - m); continue
                if tuple(out[i + 1:i + 1 + m]) == b: out[i:i + 1 + m] = [("l", x[1] + 1, b)]; ch = True; continue
                if i + 1 < len(out) and out[i + 1][0] == "l" and out[i + 1][2] == b: out[i:i + 2] = [("l", x[1] + out[i + 1][1], b)]; ch = True; continue
            i += 1
        for m in range(1, min(len(out) // 2, 40) + 1):
            i = 0
            while i + 2 * m <= len(out):
                if out[i] == out[i + m] and out[i:i + m] == out[i + m:i + 2 * m] and not (m == 1 and out[i][0] == "l"):
                    k = 2
                    while out[i + k * m:i + (k + 1) * m] == out[i:i + m]: k += 1
                    if ban(tuple(out[i:i + m]), k): i += 1; continue
                    out[i:i + k * m] = [("l", k, tuple(out[i:i + m]))]; ch = True
                i += 1
    return tuple(out)
def compress(t):
    while True:
        u = fold(t)
        if u == t: return t
        t = u
def peel_last(x): return (() if x[1] < 2 else (("l", x[1] - 1, x[2]),) if x[1] > 2 else x[2]) + x[2]
def head(t):
    """row 0 of a program is a plain row in every stock program: open one turn of a loop that starts there"""
    return head(t[0][2] + ((("l", t[0][1] - 1, t[0][2]),) if t[0][1] > 2 else t[0][2]) + t[1:]) if t[0][0] == "l" else t
def fix(t, top=True):
    """make every loop encodable"""
    out = []
    for x in t:
        if x[0] == "l":
            n, b = x[1], fix(x[2], False)
            while True:
                if len(b) == 1 and b[0][0] == "l": n *= b[0][1]; b = b[0][2]; continue
                if not any(isr(y) for y in b):  # no row on the own level: open one turn of the cheapest inner loop
                    i = min(range(len(b)), key=lambda i: (nrows(b[i][2]), i)); b = fix(b[:i] + peel_last(b[i]) + b[i + 1:], False); continue
                break
            assert n <= 32768; x = ("l", n, b)
        out.append(x)
    return tuple(out)
def emit(t, lev, rows):
    for x in t:
        if x[0] != "l": rows.append(dict(c=lev, L=0, B=0, n=1, E=0, a=0, x=x)); continue
        s = len(rows); emit(x[2], lev + 1, rows); rows[s]["L"] = 1; f = next(r for r in rows[s:] if r["c"] == lev + 1); assert not f["B"]; f["B"] = 1; f["n"] = x[1]; rows[-1]["E"] += 1
        assert lev < MAXLEV
def shared(t, nl, cap=190):
    """best repeated piece S + z after two plain rows a, b"""
    C = collections.defaultdict(list)
    def walk(b, path):
        for i, x in enumerate(b):
            if x[0] == "l": walk(x[2], path + (i,))
            if i + 3 < len(b) and (i or not path) and b[i][0] == "r" and b[i + 1][0] == "r" and b[i + 1][1] == 0:
                m = 0
                for j in range(i + 2, len(b) - 1):
                    m += 1 if isr(b[j]) else nrows(b[j][2])
                    if m > cap: break
                    if b[j][0] == "c" or b[j][0] == "l" and has_call(b[j]): break
                    if b[j][0] == "r":
                        z = b[j + 1]; z = z if z[0] == "r" else z[2][0] if z[0] == "l" and len(z[2]) == 1 and z[2][0][0] == "r" else None
                        if z: C[b[i + 2:j + 1], z[2]].append((path, i, j))
    walk(t, ()); best = []
    for (S, z), u in C.items():
        n = nrows(S); v = []
        for p in u:  # no overlaps in one list
            if not any(q[0] == p[0] and p[1] <= q[2] + 1 and q[1] <= p[2] + 1 for q in v): v.append(p)
        g = (len(v) - 1) * n - 1
        if g > 3: best.append((g, S, z, v))
    return sorted(best, key=lambda q: -q[0])
def has_call(x): return x[0] == "c" or x[0] == "l" and any(map(has_call, x[2]))
def replace(t, path, uses, lab, z):
    """uses in the list at this path"""
    here = {i: j for p, i, j in uses if p == path}; out = []; i = 0
    while i < len(t):
        x = t[i]
        if i in here:
            j = here[i]; b = t[i + 1]; y = t[j + 1]; out.append(("c", x[1], x[2], lab)); out.append(("r", y[1], b[2]) if y[0] == "r" else ("l", y[1], (("r", y[2][0][1], b[2]),))); i = j + 2; continue
        out.append(("l", x[1], replace(x[2], path + (i,), uses, lab, z)) if x[0] == "l" else x); i += 1
    return tuple(out)
def pack(w0, d, w1or=0):
    b = struct.pack("<4I", w0, d[0] | w1or, d[1], d[2])[:15]; return b + bytes([ecc(b)])
def rowbytes(r, ret=0):
    x = r["x"]; w = x[1] | r["c"] << 4 | r["L"] << 8 | r["B"] << 10 | r["n"] - 1 << 11 | (r["E"] > 0) << 9 | r["a"] << 26 | ret << 28
    return pack(w | (1 << 27 | (x[3] & 7) << 29 if x[0] == "c" else 0), x[2], x[3] >> 3 if x[0] == "c" else 0)
def lin(t, end=0):
    rows = []; emit(t, 0, rows); rows[-1]["E"] += end   # end of the program = one more end (also on the row that closes a last loop)
    for i, r in enumerate(rows):
        if r["x"][0] == "c": assert not r["E"] and not r["L"]
        if r["E"] > MAXE: raise KeyError("too many loops end on one row")
        for q in range(r["E"] - 1):   # the end of loop level c - q is also the end of the loop around it: bit 26 on ALL own rows of the inner loop (read from stock programs: the rows of a loop carry it, whatever lies between them)
            c = r["c"] - q; j = i
            while 1:
                if rows[j]["c"] == c: assert rows[j]["x"][0] != "c"; rows[j]["a"] = 1
                if rows[j]["c"] == c and rows[j]["B"]: break
                j -= 1
    return rows
@functools.lru_cache(4096)   # the same programs are written again for every try of a placement
def encode(t, limit=300):
    """the shortest of several searches: the longest shared piece first, or only pieces up to a cap (longest piece in a stock program: 197 rows; a piece of 380 rows gives wrong data on the chip, 12-23)"""
    o = None; e = None
    for cap in eval(os.environ.get("CAPS", "(190, 120, 80, 50, 30, 20)")):
        try: r = encode_(t, limit, cap)
        except KeyError as x: e = x; continue
        if o is None or r[2] < o[2]: o = r
        if o[2] <= limit: break
    if o is None or o[2] > 480:   # greedy choice misled: repeat with weighted random orders (fixed seeds, deterministic)
        for k in range(1, 25):
            try: r = encode_(t, limit, (50, 120, 30)[k % 3], k)
            except (KeyError, AssertionError) as x: e = x; continue
            if o is None or r[2] < o[2]: o = r
            if o[2] <= 450: break
    if o is None: raise e
    return o
def encode_(t, limit, cap, seed=0):
    """-> (PROG bytes, 20 labels, rows)"""
    t0 = t; t = fix(t); subs = []
    while nrows(t) + sum(nrows(S) + 1 for S, _ in subs) + 1 > limit and len(subs) < MAXLAB:
        cand = shared(t, len(subs), cap)
        if seed: rnd = random.Random(seed * 100 + len(subs)); cand = sorted(cand, key=lambda q: -q[0] * (1 + rnd.random() * (1 + seed % 3)))
        for _, S, z, uses in cand[:40]:
            u = replace(t, (), uses, len(subs), z)
            try: lin(u)
            except AssertionError: continue
            t = u; subs.append((S, z)); break
        else: break
    rows = lin(t, 1); out = [rowbytes(r) for r in rows] + [pack(0 if subs else 0x200, (0, 0, 0))]; lab = [0] * 20
    for k, (S, z) in enumerate(subs):
        lab[k] = len(out); s = lin(S); assert s[-1]["c"] == 0; out += [rowbytes(r, int(r is s[-1])) for r in s] + [pack(1 << 28 if k == len(subs) - 1 else 0, z)]
    if lp.tree(b"".join(out), lab) != t0: raise KeyError("loop form the encoder cannot write")  # loop counts are operands: nothing may be folded or opened
    if len(out) > MAXROW: raise KeyError(f"program too long {len(out)}")
    return b"".join(out), lab, len(out)
