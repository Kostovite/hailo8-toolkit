"""phc.py K S FU: order col as loop trees. Program = passes 0 .. ho+1 of V x R cells, a cell ends with the word (8,0,0).
 parts(e) -> {(kind, pass, v): nodes}: head(p) before the first cell, cell(p, v), tail(p) after the last cell; compose(parts) -> tree. own-phrase test: compose(parts(e)) == stock tree"""
import sys, collections, pickle, mylib as ML, lp
from multiprocessing import Pool
JW = (8, 0, 0); DOT = ("r", 0, (0, 0, 0)); isj = lambda x: x[0] == "r" and x[2] == JW
def has(x): return isj(x) or x[0] == "l" and any(map(has, x[2]))
def fl(t):
    o = []
    for x in t: o += fl(x[2]) * x[1] if x[0] == "l" and has(x) else [x]
    return o
def segs(t):
    o = [[]]
    for x in fl(t): o[-1].append(x); isj(x) and o.append([])
    return [tuple(z) for z in o]
class No(Exception): pass
def parts(e, t):
    V, R, ho = e["V"], e["R"], e["ho"]; NP = ho + 2; n = V * R
    if NP * n > 60000: raise No("big")
    S = segs(t); D = {}
    if len(S) != NP * n + 1: raise No("cells %+d" % (len(S) - 1 - NP * n) if V * R == 1 else "cells x%.2f" % ((len(S) - 1) / n / NP))
    tail = lambda s: next((i for i, x in enumerate(s) if x[0] == "r" and x[1] & 4), None)
    for p in range(NP):
        X = S[p * n:(p + 1) * n]; edge = p in (0, NP - 1)
        if p == NP - 1:  # flush: everything before its first cell still belongs to the last row
            if n > 1: i = len(X[0]) - len(X[1])
            else: u = D["tail", max(1, p - 2), 0]; i = len(u) if X[0][:len(u)] == u else 0
            D["tail", p - 1, 0] = X[0][:i]; X[0] = X[0][i:]
        elif p: i = tail(X[0]); i = 0 if i is None else i; D["tail", p - 1, 0] = X[0][:i]; X[0] = X[0][i:]
        for v in range(V):
            if R > 1: c = X[v * R + 1]
            elif v: c = X[v] if edge else X[v][1:]
            elif edge and V > 1: c = X[1]
            elif edge: c = X[0]
            else:  # one round, first block: the row start stands before the 2 G idle / store loop (or is the first two rows)
                i = next((i for i, x in enumerate(X[0]) if x[0] == "l"), 0); i = i if i and len(X[0][i][2]) == 1 and X[0][i][1] == 2 * e["G"] and not any(y[0] == "r" and y[2][0] >> 21 & 1 for y in X[0][:i]) else 2; c = X[0][i:]
            D["cell", p, v] = c
            if any(X[v * R + q] != c for q in range(1, R)): raise No("rounds differ")
            l = X[v * R]; 
            if l[len(l) - len(c):] != c: raise No("lead")
            l = l[:len(l) - len(c)]
            if v == 0: D["head", p, 0] = l
            elif l != (() if edge else (DOT,)): raise No("block lead")
    D["tail", NP - 1, 0] = S[-1]; return D
def runs(L):
    o = []
    for x in L:
        if o and o[-1][0] == x: o[-1][1] += 1
        else: o.append([x, 1])
    return sum((x if k == 1 else (("l", k, x),) for x, k in o), ())
def compose(e, get):
    V, R, ho = e["V"], e["R"], e["ho"]; NP = ho + 2; lpn = lambda n, x: x if n == 1 else (("l", n, x),); rows = []
    for p in range(NP):
        C = [get("cell", p, v) for v in range(V)]; h, t = get("head", p, 0), get("tail", p, 0)
        if p in (0, NP - 1) and len(set(C)) == 1: b = lpn(V * R, C[0])
        elif p in (0, NP - 1): b = runs([lpn(R, c) for c in C])
        else: b = runs([lpn(R, c) + (DOT,) for c in C[:-1]]) + lpn(R, C[-1])
        rows.append(h + b + t)
    return runs(rows)
def job(L):
    o = []
    for e in L:
        t = lp.tree(e["r"]["PROG"], e["r"]["L"][0xcc])
        try: D = parts(e, t); g = compose(e, lambda *k: D[k]); r = "equal" if g == t else "flat equal" if segs(g) == segs(t) else "WRONG"
        except No as x: D, r = None, str(x)
        if D:  # one of each pass / block class
            NP, V = e["ho"] + 2, e["V"]; D = {k: x for k, x in D.items() if (k[1] < 3 or k[1] > NP - 4) and (k[2] < 3 or k[2] > V - 3)}
        o.append((e["r"]["probe"], e["r"]["name"], r, D))
    return o
def layers(k, s, fu, od="col"):
    L = [e for h in (False, True) for e in ML.fam("conv", k, s, fu, hold=h)]; L = [e for e in L if e["od"] == od]
    for e in L: e["r"] = {a: e["r"][a] for a in ("PROG", "L", "probe", "name")}
    return L
if __name__ == "__main__":
    k, s, fu = map(int, sys.argv[1:4]); L = layers(k, s, fu)
    with Pool(12) as p: Z = [z for q in p.imap_unordered(job, [L[i::60] for i in range(60)]) for z in q]
    M = {(e["r"]["probe"], e["r"]["name"]): e for e in L}; C = collections.Counter(z[2] for z in Z); print(len(L), C.most_common(14)); f = f"{ML.xlib.H0}/data/phc_{k}{s}{fu}.pkl"; pickle.dump([(M[a, b], r, D) for a, b, r, D in Z if D], open(f, "wb"), 4)
    for q, _ in C.most_common(7):
        if q != "equal": l = [z for z in Z if z[2] == q]; print(q, [(z[0], z[1]) + tuple(M[z[0], z[1]][f] for f in ("G", "R", "V", "c", "w", "ho", "nsc", "ip", "op")) for z in l[:3]])
