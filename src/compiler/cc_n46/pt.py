"""pt.py OP K S "FILTER" [n]: programs as loop trees"""
from pcls import *; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../owncc_layers")); import isa
def tree(p): return isa.parse([p[i:i + 16] for i in range(0, len(p), 16)])
if __name__ == "__main__":
    n = 0
    for d, I, O, r in data(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), refresh=False):
        if not eval(sys.argv[4], dict(d, I=I, O=O, mode=mode(I, O))): continue
        t, w = tree(r["PROG"]); print("##", r["probe"], r["name"], "h%(h)d w%(w)d c%(c)d o%(o)d ns%(nsc)d" % d, mode(I, O), [i["n"] for i in I], [i["n"] for i in O], "cycles", isa.cycles(t), w); isa.show(t); print("cc", [x for x in r["L"][0xcc]]); n += 1
        if n >= int(sys.argv[5] if len(sys.argv) > 5 else 1): break
