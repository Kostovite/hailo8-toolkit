"""norm.py: canonical loop trees of programs. nodes: ("r", sync, sig) or ("l", n, (nodes)). Hailo's peeled / rotated / shared loops become one form; encode() writes a tree as an own program
(no subroutines): counter number = depth, L bit on every loop start"""
from inl import *; import struct
sys.path.insert(0, "../../hefre/onefac")
def conv_(t): return tuple(("r",) + x[1:] if x[0] == "row" else ("l", x[1], conv_(x[2])) for x in t)
def simp(t):
    """one bottom-up pass"""
    out = []
    for x in t:
        if x[0] == "l":
            b = simp(x[2]); n = x[1]
            if n == 0 or not b: continue
            if len(b) == 1 and b[0][0] == "l": x = ("l", n * b[0][1], b[0][2])
            elif n == 1: out.extend(b); continue
            else: x = ("l", n, b)
        out.append(x)
    ch = True
    while ch:
        ch = False; i = 0
        while i < len(out):
            x = out[i]
            if x[0] == "l":
                n, b = x[1], x[2]; m = len(b)
                if tuple(out[i - m:i]) == b and i >= m: out[i - m:i + 1] = [("l", n + 1, b)]; ch = True; i = max(0, i - m); continue
                if tuple(out[i + 1:i + 1 + m]) == b: out[i:i + 1 + m] = [("l", n + 1, b)]; ch = True; continue
                if i + 1 < len(out) and out[i + 1][0] == "l" and out[i + 1][2] == b: out[i:i + 2] = [("l", n + out[i + 1][1], b)]; ch = True; continue
                if i and out[i - 1] == b[-1] and m > 1: out[i - 1:i + 1] = [("l", n, (b[-1],) + b[:-1]), b[-1]]; ch = True; i -= 1; continue
                # partial merge: x^k as loop element next to it: a(x) ... handled by single-row loops
                if i and m > 1 and b[-1][0] == "l" and out[i - 1][0] == "l" and out[i - 1][2] == b[-1][2] and out[i - 1][1] > b[-1][1]:
                    d = out[i - 1][1] - b[-1][1]; out[i - 1:i + 1] = [("l", d, b[-1][2])] + [b[-1], x]; ch = True; continue
            i += 1
        if ch: continue
        # tandem repeats
        for m in range(1, len(out) // 2 + 1):
            i = 0
            while i + 2 * m <= len(out):
                if out[i:i + m] == out[i + m:i + 2 * m] and not (m == 1 and out[i][0] == "l"):
                    k = 2
                    while out[i + k * m:i + (k + 1) * m] == out[i:i + m]: k += 1
                    out[i:i + k * m] = [("l", k, tuple(out[i:i + m]))]; ch = True
                i += 1
            if ch: break
    return tuple(out)
def norm(t):
    for _ in range(30):
        u = simp(t)
        if u == t: return t
        t = u
    return t
def ex(t):
    out = []
    for x in t: out += [x[1:]] if x[0] == "r" else ex(x[2]) * x[1]
    return out
def main(r):
    """canonical tree of the main program (up to its end), the two end rows removed"""
    R = fl(r["PROG"]); lab = [x for x in r["L"][0xcc]]; op = {(f["sig"][0] >> 2) + 8 * (f["sig"][1] & 1) for f in R if f["sig"][0] & 3 == 1}; e = min([lab[o] for o in op] + [len(R)]); return norm(conv_(tree_from(R[:len(R)], 0, lab, 0) if not op else cut(R, e, lab)))
def cut(R, e, lab):
    S = Loops()
    for j in range(e):
        f = R[j]; S.start(f); o = f["sig"][0]; S.st[-1].append(("row", f["sync"], (0, f["sig"][1] & ~1) + tuple(f["sig"][2:])))
        if o & 3 == 1: S.st[-1].extend(tree_from(R, lab[(o >> 2) + 8 * (f["sig"][1] & 1)], lab, 1, len(S.n)))
        S.stop(f)
    return S.st[0]
def show(t, N):
    return " ".join((N(x[2]) + (f"'{x[1]}" if x[1] else "")) if x[0] == "r" else f"{x[1]}({show(x[2], N)})" for x in t)
def tpl(t, c=None):
    """-> (template without counts, counts)"""
    c = [] if c is None else c; o = []
    for x in t:
        if x[0] == "r": o.append(x)
        else: c.append(x[1]); o.append(("l", tpl(x[2], c)[0]))
    return tuple(o), c
def nrows(t): return sum(1 if x[0] == "r" else nrows(x[2]) for x in t)
def depth(t): return max([0] + [1 + depth(x[2]) for x in t if x[0] == "l"])
if __name__ == "__main__":
    from lib import samples_of
    for fam in (sys.argv[1:] or ["conv 1 1", "conv 3 1", "conv 3 2", "dw 3 1", "maxpool 1 2", "avgpool 1 2", "ew_add 1 1", "concat 1 1"]):
        a = fam.split(); T = collections.Counter(); T0 = set(); mr = md = 0
        for e, q, I, O, r in samples_of(a[0], int(a[1]), int(a[2]), len(a) > 3):
            t = main(r); T[tpl(t)[0]] += 1; T0.add(tmpl(r["PROG"])); mr = max(mr, nrows(t)); md = max(md, depth(t))
        print(fam, "templates before", len(T0), "after", len(T), "most rows", mr, "depth", md, [n for _, n in T.most_common(8)], flush=True)
