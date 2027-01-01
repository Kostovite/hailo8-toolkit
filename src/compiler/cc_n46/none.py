"""none.py OP K S [f]: words of a family without a formula, with example values"""
from lib import *
SHOW = "show" in sys.argv
S = samples_of(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "f" in sys.argv[4:]); u = {}; S = [u.setdefault(repr((e, r["PROG"])), (e, q, I, O, r)) for e, q, I, O, r in S if repr((e, r["PROG"])) not in u]; M = train(S); print("samples", len(S), "templates", len(M["tpl"]), "key", M["key"], M["amb"])
nm = lambda e: tuple(e[z] for z in "hwco") + (e["nsc"], e.get("G"), e.get("R"))
for a, v in M["L"].items():
    for j, f in enumerate(v or []):
        if f is None: y = [s[4]["L"][a][j] for s in S]; print("L", hex(a), j, len(set(y)), SHOW and [(nm(s[0]), mode(s[2], s[3]), hex(t)) for s, t in list(zip(S, y))[::max(1, len(S) // 7)]])
n = 0
for i, t in M["tpl"].items():
    b = [j for j, f in enumerate(t["c"]) if f is None]
    if b and n < 6: n += 1; L = [s for s in S if tmpl(s[4]["PROG"]) == t["t"]]; print("T", i, len(t["t"]), "n", t["n"], "counters without formula", b[:12], [(nm(s[0]), mode(s[2], s[3]), cnts(s[4]["PROG"])[b[0]]) for s in L[:9]])
print("templates with all counters", sum(None not in t["c"] for t in M["tpl"].values()), "label sets", collections.Counter(len(t["cc"]) for t in M["tpl"].values()))
