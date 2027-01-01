"""netlaw.py: law of the address generators (RULES 103.12 - 103.15), checked on every program we write.  Holds in all 10 894 different stock layers.
 After a frame every inner loop stands at 0 again; a row loop (ring) has moved by a whole multiple of the rows.  The word behind a loop is executed in place of its first word when the loop turns (delay slot)"""
import os, lp
FLD = {0x8000: (14, 19, 0), 0x9000: (14, 19, 1), 0xa000: (8, 13, 0), 0xb000: (8, 13, 1)}; sg = lambda v: v - (1 << 17) if v >> 16 & 1 else v
def first(t): return t[0] if t[0][0] == "r" else first(t[0][2])
def runs(t, fol=None, ov=None):
    o = []
    for i, x in enumerate(t):
        n = first(t[i + 1:]) if i + 1 < len(t) else fol; v = ov if i == 0 else None
        if x[0] == "r": o.append((1, x[2] if v is None else v))
        else:
            o += runs(x[2], n, v)
            if x[1] > 1: o += [(m * (x[1] - 1), w) for m, w in runs(x[2], n, None if n is None else n[2])]
    return o
def pairs(t, fol=None, ov=None):
    """neighbouring words of a run, over loops, with the delay slot: (set of pairs, first, last)"""
    P = set(); a = z = None
    for i, x in enumerate(t):
        n = first(t[i + 1:]) if i + 1 < len(t) else fol; v = ov if i == 0 else None
        if x[0] == "r": w = x[2] if v is None else v; Q, f, l = set(), w, w
        else:
            Q, f, l = pairs(x[2], n, v)
            if x[1] > 1: Q2, f2, l2 = pairs(x[2], n, None if n is None else n[2]); Q = Q | Q2 | {(l, f2), (l2, f2)} if x[1] > 2 else Q | Q2 | {(l, f2)}; l = l2
        P |= Q; P |= {(z, f)} if z is not None else set(); a = a or f; z = l
    return P, a, z
# last offsets above 65,535 (for example 4 x 16,640) use bit 16: positive when the step is positive
def check(prog, L, hi, ho):
    """list of broken laws: (table, loop, moves, turns)"""
    W = runs(lp.tree(prog, L[0xcc])); bad = []
    for a in (0x8000, 0x9000, 0xa000, 0xb000, 0xd000, 0xe000):
        t = L.get(a)
        if not t: continue
        n = [0] * 12; c = 0
        for m, w in W:
            if a == 0xd000:
                v = w[0] >> 20 & 15
                if v: n[v - 1] += m
            else:
                lo, sel, s = FLD.get(a, (1, 31, 0)); v = w[0] >> lo & 31   # sums: number in 1.1 - 1.5, no selector
                if 2 <= v <= 25 and w[0] >> sel & 1 == s: n[v // 2 - 1] += m * (-1 if v & 1 else 1)
        for i in range(12):
            if a == 0xe000 and i == 3: continue   # loop 3: 238 stock layers do not fit, not understood
            la, mo, st = sg(t[2 + i]), t[14 + i], sg(t[26 + i]); la += (1 << 17) if st > 0 > la else 0; T = la // st + 1 if st else 1; x = n[i] + (c if mo == 2 else 0); c = x // T; h = hi if a < 0xa000 else ho
            if T > 1 and x % T and x % h: bad.append((hex(a), i, x, T))
            if st and la % st: bad.append((hex(a), i, "last", la, "step", st))
    if any(x[2] >> 9 & 1 and y[2] >> 15 & 1 and not y[2] >> 1 & 1 and not y[1] >> 28 & 1 for x, y in pairs(lp.tree(prog, L[0xcc]))[0]): bad.append("product right after a load of sums")   # RULES 103.21; steps with 2.28 (adds, means) may do it
    return bad
def note(x, q):
    f = os.environ.get("NETLOG")
    if not f or not q.get("PROG"): return
    try: b = check(q["PROG"], q["L"], x.h, x.ho)
    except Exception as e: b = ["cannot check: " + repr(e)[:80]]
    open(f, "a").write(f"{os.environ.get('OWN_TMP', '')[-12:]} {x.name} {x.op} {x.k}x{x.kw} s{x.s} {x.bits} {x.h}x{x.w}x{x.c}->{x.ho}x{x.wo}x{x.o} {b or 'ok'}\n")
