"""pt2.py OP K S FILTER [n]: loop trees with every distinct signal word as a letter; runs of equal letters shortened"""
from pcls import *; from vari import variants; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../owncc_layers")); import isa
from lib import samples_of
def comp(t, N):
    out = []
    for x in t:
        if x[0] == "row":
            f = x[1]; s = "." if not any(f["sig"]) else N.setdefault(f["sig"], chr(65 + len(N)) if len(N) < 26 else "z%d" % (len(N) - 25)); s += "'%d" % f["sync"] if f["sync"] else ""
        else: b = comp(x[2], N); s = f"{x[1]}({b})"
        if out and out[-1][0] == s: out[-1][1] += 1
        else: out.append([s, 1])
    return " ".join(s if n == 1 else f"{s}*{n}" for s, n in out)
def tree(p): return isa.parse([p[i:i + 16] for i in range(0, len(p), 16)])[0]
if __name__ == "__main__":
    n = 0; N = {}
    for e, q, I, O, r in samples_of(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "f" in sys.argv[6:]):
        if not eval(sys.argv[4], dict(e, I=I, O=O, mode=mode(I, O))): continue
        t = tree(r["PROG"]); print("##", r["probe"], r["name"], {z: e.get(z) for z in ("h", "w", "c", "o", "nsc", "G", "R")}, e["var"], mode(I, O), "cyc", isa.cycles(t)); print(comp(t, N)); n += 1
        if n >= int(sys.argv[5] if len(sys.argv) > 5 else 1): break
    print({v: "%02x %08x %08x %06x" % k for k, v in N.items()})
