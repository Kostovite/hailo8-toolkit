"""chk.py OP K S "word expr" "own expr" : mismatching samples. L = tables, e = numbers"""
from lib import *
S = samples_of(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "f" in sys.argv[6:]); b = collections.OrderedDict(); n = 0
for e, q, I, O, r in S:
    E = dict(e, L=r["L"], e=e, I=I, O=O, r=r, q=q); x, y = eval(sys.argv[4], E), eval(sys.argv[5], E)
    if x != y: n += 1; b.setdefault((tuple(e[z] for z in "hwco") + (e["nsc"], e.get("G"), e.get("R"), mode(I, O), tuple(i["n"] for i in I), tuple(o["n"] for o in O)), x, y), (r["probe"], r["name"], r["hn"]["input"]))
print("samples", len(S), "wrong", n); [print("  ", k, v) for k, v in list(b.items())[::max(1, len(b) // 6)][:7]]
