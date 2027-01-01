"""lp.py: the control program read correctly.
 word 0 = sequencing: 0-3 sync, 4-7 LEVEL of the row (0 = no loop), 8 L = every level between the current depth and the row's level starts HERE,
 9 E = the loop ends after this row, 26 X (on all rows of a loop) = its end is also the end of the loop around it, 10 B = first row that lies on its own level: bits 11-25 (repeats - 1) belong to THAT level (its start may be rows earlier),
 27 call, 28 return, 29-31 (+ word 1 bit 0 = 8) label number (rows in table 0xcc). words 1-3 = data (control bits of the units).
 CALL at row j: data(j), data(j+1) [its sequencing word waits], rows label .. RET row, data(RET row + 1) with the sequencing word of j+1, then j+2.  Levels inside a subroutine count from 0.
 nodes: ("r", sync, (w1, w2, w3)) | ("l", n, (nodes))"""
import struct, sys
sys.setrecursionlimit(10000)
def rowsof(p): return [struct.unpack("<4I", p[i:i + 15] + b"\0") for i in range(0, len(p), 16)]
class Bad(Exception): pass
END = []
def sect(R, a, lab, sub):
    """rows from a until return (exclusive of its delay row) / program end -> (nodes, row after the return)"""
    st = [[]]; ns = []; fl = []; j = a; over = None
    while j < len(R):
        w = R[j]; d = w if over is None else over; over = None; c = w[0] >> 4 & 15; L = w[0] >> 8 & 1; B = w[0] >> 10 & 1; n = (w[0] >> 11 & 0x7fff) + 1; E = (w[0] >> 9 & 1) + (w[0] >> 26 & 1); call = w[0] >> 27 & 1; ret = w[0] >> 28 & 1; fin = False
        if L:
            if c <= len(ns): raise Bad(f"row {j}: load at open level {c} depth {len(ns)}")
            while len(ns) < c: st.append([]); ns.append(None); fl.append(False)
        if c != len(ns): raise Bad(f"row {j}: level {c} depth {len(ns)}")
        if B:
            if not ns or ns[-1] is not None: raise Bad(f"row {j}: count without a new level")
            ns[-1] = n
        elif n != 1: raise Bad(f"row {j}: count without B")
        nx = R[j + 1] if j + 1 < len(R) else None; X = w[0] >> 26 & 1; E = w[0] >> 9 & 1
        if ns: fl[-1] = fl[-1] or bool(X)   # bit 26 on the rows of a loop: the end of this loop is also the end of the loop around it (chains over several levels)
        st[-1].append(("r", w[0] & 15, (d[1] & ~1, d[2], d[3])))
        if call:
            if E: raise Bad(f"row {j}: call and end")
            s = nx; st[-1].append(("r", 0, (s[1] & ~1, s[2], s[3]))); b, over = sect(R, lab[(w[0] >> 29) + 8 * (w[1] & 1)], lab, 1); st[-1].extend(b)
        go = E
        while go:
            if not ns: fin = True; break  # end of the endless main loop
            b = st.pop(); k = ns.pop(); go = fl.pop()
            if k is None: raise Bad(f"row {j}: loop without count")
            st[-1].append(("l", k, tuple(b)))
        if ret or fin: break
        j += 1
    if ns: raise Bad("open loops")
    if j >= len(R): raise Bad("no end")
    if sub and not ret or not sub and not fin: raise Bad("end")
    if fin: END.append((j, len(R)))
    return (st[0], R[j + 1]) if sub else st[0]
def tree(prog, lab): return tuple(sect(rowsof(prog), 0, lab, 0))
def ex(t):
    out = []
    for x in t: out += [x[1:]] if x[0] == "r" else ex(x[2]) * x[1]
    return out
def cyc(t): return sum(1 if x[0] == "r" else x[1] * cyc(x[2]) for x in t)
