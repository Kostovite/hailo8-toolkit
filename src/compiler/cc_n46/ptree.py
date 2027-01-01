"""ptree.py OP K S F "FILTER" [max]: programs of the classes as loop trees (rows with counters, words 1-3)"""
import sys; A = sys.argv[1:]; import mkconv, mylib as ML, simp, collections; from pcls import tmpl, cnts
op, k, s, fu = A[0], *map(int, A[1:4]); L = ML.fam(op, k, s, fu) if op == "conv" else simp.fam(op, k, s); T = collections.OrderedDict()
for e in L:
    if eval(A[4], {}, e): T.setdefault(tmpl(e["r"]["PROG"]), []).append(e)
for t, l in list(T.items())[:int(A[5]) if len(A) > 5 else 3]:
    e = l[0]; c = cnts(e["r"]["PROG"]); print("====", len(l), "layers; rows", len(t), {f: e[f] for f in ("h", "w", "c", "o", "nsc", "var", "ip", "op", "W", "V", "G", "R", "Wc", "wr") if f in e}, "0xcc", [x for x in e["r"]["L"][0xcc] if x]); d = 0
    for i, r in enumerate(t):
        w = r[0]; b = w >> 10 & 1; en = w >> 9 & 1; print(f"{i:3d} {'  ' * d}{'[' if b else ' '}{'L' if w >> 8 & 1 else ' '} c{w >> 4 & 15} s{w & 15:x} x{c[i] + 1 if b or en else c[i]} {']' if en else ''}{']]' if w >> 26 & 1 else ''} op{w >> 27:x} {r[1]:08x} {r[2]:08x} {r[3]:06x}"); d += b - en - (w >> 26 & 1); d = max(d, 0)
