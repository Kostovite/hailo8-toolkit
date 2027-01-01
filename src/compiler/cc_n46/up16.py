"""up16.py: 8 -> 16 bit conversion ("activation" with 8-bit input, 16-bit output), whole layer by formula from stock files (lab/rules/up16chk.py compares every sample).
Outer loop: pairs of strips (16 columns; the last one may be a single strip), inner loop: groups of 8 channels.  A group = 8 reads, then the stores of its halves (4 columns).
The two empty words in front of a pair are a loop of two turns, not two words: written out, the first strip of every pair is a race behind a slow layer (RULES 102).
A partial group (r = channels % 8) reads r words, fills up with 7 - r stores without data and one marker word (r = 7: one store), and its results go out behind marker words."""
from w16 import r, DOT, lpn, START, ROW, up
import kcol
WAIT = lpn(8, (r(0, 0x1000, 0, 0x40000),)); RD = r(2, 0, 0xa0000880, 0x8032); RD2 = r(2, 0x8000, 0x80000800, 0x882a); WR = r(0, 0x8000, 0x80000800, 0x882b); ST = r(0, 0x200, 0x10800000, 0x42b)
END = r(0, 0x200, 0x10000000, 2); MORE = r(0, 0x200, 0x10000000, 0x402); A = r(0, 0, 0, 2); B = r(0, 0, 0, 3)
RD0 = r(0, 0, 0xa0000880, 0x8032); LAST = (r(2, 0, 0, 0x22), RD2); WL = r(0, 0x8000, 0x80000000, 0x802b); NX = r(0, 0x600, 0, 0x22); NY = r(0, 0x600, 0, 0x2b); NZ = r(0, 0, 0, 0x2b)
def group(form, half, q, small, close=True):
    """form: 2 = pair of strips, 1 = the only strip, 0 = single strip behind pairs; half: the last strip has 4 columns or fewer; q: channels of the group; small: layer with fewer than 8 channels"""
    n = q if small else 8; w = WL if form == 0 else WR; rd = lpn(q, {2: (RD, RD2), 1: (RD,), 0: LAST}[form]); st = (w, ST)
    if q < 8 and not small: st = (B, ST); rd += (w,) if q == 7 else lpn(7 - q, (w,)) + (B,)
    return rd + lpn(n, st) + (lpn(n, (MORE, ST)) if form == 2 else ()) + ((END if half else MORE,) if close else ()) + (((NX,) if not small else lpn(n - 1, (NY,)) + (NZ if n > 1 else NY,)) if form == 0 else ())
def tree(h, w, c):
    """loops exactly as stock: when a loop turns, the first empty word of the next turn is replaced by the word behind the loop, so a loop written out is another program (RULES 102)"""
    V = up(w, 8); small = c < 8; half = 0 < w % 8 <= 4; G = up(c, 8); P = []
    for p in range(0, V, 2):
        form = 2 if p + 1 < V else 1 if V == 1 else 0; last = p + 2 >= V; body = []
        for g in range(G):
            q = min(8, c - 8 * g); part = q < 8 and not small
            gap = ((RD0,) if small else (A, RD0)) if form == 0 else (lpn(2, (DOT,)) if c == 1 else (DOT, RD0) if small else lpn(2, (A,)) if part else lpn(2, (DOT,))) if form == 2 else ((A,) if part else (DOT,))
            if form == 2 and half and last and p: gap = lpn(2, (MORE,)) if c == 1 else (MORE, RD0) if small else lpn(2, (A,))   # half a strip at the end behind other pairs
            body.append(gap + group(form, half and last, q, small, form != 2 or not small))
        P.append(body)
    def runs(L):
        o = []
        for x in L:
            if o and o[-1][1] == x: o[-1][0] += 1
            else: o.append([1, x])
        return tuple(y for n, x in o for y in (lpn(n, x) if n > 1 else x))
    if c % 8 and not small: row = runs([runs(b) for b in P])
    else: row = runs([u for b in P for u in b])
    if small and V > 1: row = close(P, half, V)
    return START + (r(0, 0, 0, 0xa0),) + lpn(h, (ROW, DOT) + row + ((A,) if not small else ()) + (r(0, 0x40000, 0, 0x80000), DOT) + WAIT + (DOT,)) + (DOT, DOT)
def close(P, half, V):
    """layers of 1 .. 7 channels: the closing word stands behind the loop over the pairs, not in it"""
    n = V // 2; pairs = P[:n]; tail = P[n:]; o = []
    for b in pairs:
        if o and o[-1][1] == b[0]: o[-1][0] += 1
        else: o.append([1, b[0]])
    row = tuple(y for m, x in o for y in (lpn(m, x) if m > 1 else x)); row += (END if half and not tail else MORE,)
    return row + (tail[0][0] if tail else ())
def tables(w, c, I, O):
    V = up(w, 8); H = up(w, 4); G = up(c, 8); R = lambda b: {9: (b["n"] - 1) * b["S"], 33: b["S"]}; t = V > 1
    return {0: {0: 1, 1: 1, 4: 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800},
            0x8000: {1: 0xfff, 2: int(t), 3: V * (c - 1), 4: 2 * (up(V, 2) - 1), 15: 2, 16: 2, 26: 1, 27: V, 28: 2 if t else 1, **R(I[0])},
            0xa000: {1: 0xfff, 2: 1, 3: (min(c, 8) - 1) * H, 4: 2 if t else 0, 5: 8 * H * (G - 1), 6: 4 * (up(V, 2) - 1), 15: 2, 16: 2, 17: 2, 18: 2, 26: 1, 27: H, 28: 2, 29: 8 * H, 30: 4 if t else 2, **R(O[0])}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff}, 0xe000: {1: 0xfff}}
def mine(x): return x.op == "activation" and x.bits == "a8_w8_a16"
def ready(x, I, O):
    if any(b["p"] for b in I + O): raise KeyError("8 -> 16 bit: full rows")
    return tree(x.h, x.w, x.o), kcol.lists(tables(x.w, x.o, I, O))
