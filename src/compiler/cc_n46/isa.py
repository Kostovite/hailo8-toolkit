"""control program = nested loops of rows. word 0: bits 0-3 sync flags, 4-7 counter number (0 = none), 8 load flag, 9 = loop ends here, 10 = loop begins here, 11-25 repeats - 1, 26 = one more loop ends here, 27-31 + words 1-3 (120 bits) = control bits held for one cycle.
parse(rows) -> tree [('row', fields) | ('loop', n, body)] ; expand(tree, cut) -> per-cycle list ; stats by python isa.py CASE [unit]"""
import struct, collections
M0 = 0x7f << 4 | 0x7fff << 11 | 1 << 26
def fields(r): a = struct.unpack("<4I", r[:15] + b"\0"); return dict(n=(a[0] >> 11 & 0x7fff) + 1, ctr=a[0] >> 4 & 15, sync=a[0] & 15, load=a[0] >> 8 & 1, end=a[0] >> 9 & 1, beg=a[0] >> 10 & 1, end2=a[0] >> 26 & 1, sig=(a[0] >> 27, a[1], a[2], a[3]))
def parse(rows):
    st = [[]]; ns = []; warn = []
    for j, r in enumerate(rows):
        f = fields(r) if isinstance(r, bytes) else r; f["j"] = j
        if f["beg"]: st.append([]); ns.append((f["n"], f["ctr"], j))
        st[-1].append(("row", f))
        for _ in range(f["end"] + f["end2"]):
            if not ns: warn.append(("end without begin", j)); break
            b = st.pop(); n, c, j0 = ns.pop(); st[-1].append(("loop", n, b, c))
    if ns: warn.append(("open loops", ns))
    return st[0], warn
def cycles(t): return sum(1 if x[0] == "row" else x[1] * cycles(x[2]) for x in t)
def expand(t, cap=None):
    out = []
    for x in t:
        if x[0] == "row": out.append(x[1])
        else:
            b = expand(x[2]); 
            for _ in range(x[1]): out += b
    return out
def show(t, ind=0):
    for x in t:
        if x[0] == "row": f = x[1]; print(" " * ind + f"{f['j']:3d} s{f['sync']:x} c{f['ctr']} L{f['load']} n{f['n']:<4d}" + "%02x %08x %08x %06x" % f["sig"])
        else: print(" " * ind + f"LOOP x{x[1]} (counter {x[3]}) body {cycles(x[2])} cycles"); show(x[2], ind + 4)
if __name__ == "__main__":
    import sys, fam; from fam import *
    for c in sys.argv[1].split(";"):
        f = fam.rd(c); print("##", c)
        for i, R in f["P"].items():
            d = f["sig"][0][i][1]
            if len(sys.argv) > 2 and d != int(sys.argv[2], 16): continue
            t, w = parse(R); print("unit", hex(d), "rows", len(R), "cycles", cycles(t), "warn", w); show(t)
