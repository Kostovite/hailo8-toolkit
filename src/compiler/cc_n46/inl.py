"""inl.py: program -> per-cycle stream with subroutine calls resolved. stream = list of (sync, 122 signal bits without call codes)"""
import collections; from pcls import *; sys.path.append(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../owncc_layers")); import isa
sys.setrecursionlimit(10000)
def fl(p): return [isa.fields(p[i:i + 16]) for i in range(0, len(p), 16)]
WARN = collections.Counter()
class Loops:
    """loop levels of the sequencer. L bit = a new level starts at this row; counter number k above the open depth d opens all levels d+1..k here (loops that start together); the count field belongs to level k. The counts of the other levels are given later by rows with the begin bit but no L bit"""
    def __init__(s, base=0): s.st = [[]]; s.n = []; s.base = base
    def start(s, f):
        k = f["ctr"] - s.base
        if f["load"]:
            if k <= len(s.n): WARN["L but level already open"] += 1
            while len(s.n) < k: s.st.append([]); s.n.append(None)
        if f["beg"]:
            if not 0 < k <= len(s.n): WARN["count for a closed level"] += 1; return
            if s.n[k - 1] is not None: WARN["second count"] += 1
            s.n[k - 1] = f["n"]
        if k != len(s.n): WARN["counter is not the open depth"] += 1
    def stop(s, f):
        for _ in range(f["end"] + (f["end2"] if f["end"] else 0)):
            if not s.n: return
            b = s.st.pop(); n = s.n.pop()
            if n is None: WARN["loop without count"] += 1; n = 1
            s.st[-1].append(("loop", n, b))
def tree_from(R, a, labels, depth=0, base=0):
    """tree of rows from a until the return / end"""
    S = Loops(base); j = a
    while j < len(R):
        f = R[j]; S.start(f); op = f["sig"][0]; cl = (op >> 2) + 8 * (f["sig"][1] & 1); S.st[-1].append(("row", f["sync"], (0, f["sig"][1] & ~1) + tuple(f["sig"][2:])))
        if op & 3 == 1: S.st[-1].extend(tree_from(R, labels[cl], labels, depth + 1, base + len(S.n)))
        S.stop(f)
        if op == 2: break
        j += 1
    if S.n: WARN["open at the end"] += 1
    return S.st[0]
def mainlen(R): return next(j for j, f in enumerate(R) if f["sig"][0] == 2) + 1 if False else len(R)
def expand(t):
    out = []
    for x in t:
        if x[0] == "row": out.append(x[1:])
        else: out += expand(x[2]) * x[1]
    return out
def prog_tree(r):
    R = fl(r["PROG"]); return tree_from(R, 0, r["L"][0xcc])
class Names(dict):
    def __call__(s, g): return "." if not any(g) else s.setdefault(g, chr(65 + len(s)) if len(s) < 26 else chr(97 + len(s) - 26) if len(s) < 52 else "{%d}" % len(s))
def comp(t, N):
    out = []
    for x in t:
        s = N(x[2]) + (f"'{x[1]}" if x[1] else "") if x[0] == "row" else f"{x[1]}({comp(x[2], N)})"
        if out and out[-1][0] == s: out[-1][1] += 1
        else: out.append([s, 1])
    return " ".join(s if n == 1 else f"{s}*{n}" for s, n in out)
if __name__ == "__main__":
    from lib import samples_of
    n = 0; N = Names()
    for e, q, I, O, r in samples_of(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "f" in sys.argv[6:]):
        if not eval(sys.argv[4], dict(e, I=I, O=O, r=r, mode=mode(I, O))): continue
        t = prog_tree(r); print("##", r["probe"], r["name"], {z: e.get(z) for z in ("h", "w", "c", "o", "nsc", "G", "R")}, e["var"], mode(I, O), "cyc", len(expand(t))); print(comp(t, N)); n += 1
        if n >= int(sys.argv[5] if len(sys.argv) > 5 else 1): break
    print("\n".join("%s %08x %08x %06x" % ((v,) + k[1:]) for k, v in N.items()))
