"""arcs.py: can the pieces of one glued buffer and its readers stand in ONE cluster?  Counted, no solver (RULES 103.245).
A cluster is a ring; every unit reaches a short arc of the next kind: 16 subclusters <- output unit -> 22-23 blocks; block -> 6 aligners -> 16 subclusters each. The pieces of a glued buffer lie side by side, so their output units
are neighbours and all pieces TOGETHER get at most 26 .. 39 subclusters of the 64 (4 pieces of 2 blocks: 29). Every reader has a copy of the buffer: its aligner reaches all blocks of that copy, every output unit its part of all copies.
Necessary conditions only (controllers, ports and weights are not counted): False = proven impossible."""
import os, sys, functools, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../probe/place"))
N = dict(B=128, S=64, A=20, I=32)
@functools.lru_cache(1)
def tabs():
    import importlib.util as iu; z = iu.spec_from_file_location("place_legal", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../probe/place/legal.py")); L = iu.module_from_spec(z); z.loader.exec_module(L)
    w = lambda a, b: L.W[L.TAB[a, b]]; m = lambda q, n: [sum(1 << y for y in {b for a, b in q if a == i}) for i in range(n)]
    return dict(BA=m([(b, a) for a, b in w("APU", "MEMORY")], 128), AS=m([(b, a) for a, b in w("SUBCLUSTER", "APU")], 20), BI=m(w("MEMORY", "IALIGNER"), 128), IS=m(w("IALIGNER", "SUBCLUSTER"), 32), BP=m([(b, a) for a, b in w("INPUT", "MEMORY")], 128))
bits = lambda v: [i for i in range(v.bit_length()) if v >> i & 1]
def hall(U, a, n):
    """U = [(union of the reached units, units needed)] of all subsets so far; one more layer that reaches a and needs n -> new list or None"""
    R = [(u | a, k + n) for u, k in U]
    return None if any(u.bit_count() < k for u, k in R) else U + R
class Long(Exception): pass
STEPS = 40000
AND = lambda q, z=-1: functools.reduce(lambda a, c: a & c, q, z)
@functools.lru_cache(None)
def reach(n):
    """for the first block of n neighbouring blocks: output units, input ports, aligners that reach all n of them"""
    T = tabs(); return [[AND(T[k][s + i] for i in range(n)) for s in range(N["B"] - n + 1)] for k in ("BA", "BP", "BI")]
@functools.lru_cache(None)
def wide_(k, m): T = tabs()[k]; return functools.reduce(lambda a, c: a | c, [T[i] for i in bits(m)], 0)
@functools.lru_cache(None)
def fits(w, b, R):
    """w = units of every piece (writer) of the buffer: 0 = not looked at, -1 = comes from another cluster through an input port of its own (24 blocks wide, one port writes at most two copies); b = blocks of every piece;
    R = ((units of a reader, (pieces it reads, neighbours, in order)), ...): every reader has a copy of its pieces, side by side.  True = possible, or not decided within STEPS"""
    left = [STEPS]; T = tabs(); K = [i for i in range(len(w)) if w[i] > 0]; F = [i for i in range(len(w)) if w[i] < 0]; size = [sum(b[i] for i in P) for _, P in R]; off = [{i: sum(b[z] for z in P if z < i) for i in P} for _, P in R]; use = {i: [j for j, (_, P) in enumerate(R) if i in P] for i in (*K, *F)}
    order = sorted(range(len(R)), key=lambda j: -size[j])
    def tick():
        left[0] -= 1
        if left[0] < 0: raise Long
    def go(k, A, I, U, busy, ibusy):
        tick()
        if k < len(K): i = K[k]; return any((V := hall(U, T["AS"][a], w[i])) is not None and go(k + 1, A, I, V, busy | 1 << a, ibusy) for a in bits(A[i] & ~busy))
        j = k - len(K)
        if j == len(R): return True
        return any((V := hall(U, T["IS"][a], R[j][0])) is not None and go(k + 1, A, I, V, busy, ibusy | 1 << a) for a in bits(I[j] & ~ibusy))
    def ports(D, k=0, busy=0):
        if k == len(D): return True
        return any(ports(D, k + 1, busy | 1 << p) for p in bits(D[k] & ~busy))
    def put(k, at, A, D):
        """the copies one after the other; stops as soon as an output unit or a port cannot reach its part of all copies"""
        tick()
        if k == len(order): return (any(len(use[i]) > 2 for i in F) or ports([D[i] for i in F])) and go(0, A, {j: reach(size[j])[2][at[j]] for j in at}, [(0, 0)], 0, 0)
        j = order[k]; P = R[j][1]
        for x in range(N["B"] - size[j] + 1):
            if not reach(size[j])[2][x] or any(x < at[z] + size[z] and at[z] < x + size[j] for z in at): continue
            A2, D2 = dict(A), dict(D); ok = True
            for i in P:
                if i in A2: A2[i] &= reach(b[i])[0][x + off[j][i]]; ok = ok and A2[i]
                elif i in D2:
                    q = reach(b[i])[1][x + off[j][i]]; D2[i] = D2[i] & q if len(use[i]) < 3 else q; ok = ok and D2[i]
                if not ok: break
            if ok:   # units that all output units (aligners) still possible reach together: too few for any set of layers = no need to go on
                U = [(0, 0)]; at2 = {**at, j: x}
                for i in K:
                    if A2[i] != -1 and U: U = hall(U, wide_("AS", A2[i]), w[i])
                for z, y in at2.items():
                    if U: U = hall(U, wide_("IS", reach(size[z])[2][y]), R[z][0])
                ok = U is not None
            if ok and put(k + 1, {**at, j: x}, A2, D2): return True
        return False
    try: return put(0, {}, {i: -1 for i in K}, {i: -1 for i in F})
    except Long: return True
def groups(P, Q, most=600):
    """P = [(piece, units, blocks)] in the order of the buffer, Q = [(reader, units, (numbers of its pieces))] -> [(smallest set of pieces and readers that can never stand in one cluster, pieces that must be elsewhere for that)]"""
    bad = []; n = 0; J = []
    for j in range(1, min(3, len(Q)) + 1):
        for r in itertools.combinations(range(len(Q)), j):   # readers that share a piece
            if j == 1 or all(any(set(Q[a][2]) & set(Q[c][2]) for c in r if c != a) for a in r): J.append((r, sorted({i for a in r for i in Q[a][2]})))
    for r, w in sorted(((r, w) for r, A in J for k in range(1, len(A) + 1) for w in itertools.combinations(A, k)), key=lambda z: len(z[0]) + len(z[1])):
        s = {P[i][0] for i in w} | {Q[a][0] for a in r}; A = sorted({i for a in r for i in Q[a][2]}); rest = [i for i in A if i not in w]
        if any(z <= s and not s & f for z, f in bad): continue
        n += 1
        if n > most: break
        nr = {i: x for x, i in enumerate(A)}; u = tuple(sorted((Q[a][1], tuple(nr[i] for i in Q[a][2])) for a in r)); g = lambda far: fits(tuple(P[i][1] if i in w else far for i in A), tuple(P[i][2] for i in A), u)
        if not g(0): bad.append((s, set()))
        elif len(rest) in (1, 2) and not g(-1): bad.append((s, {P[i][0] for i in rest}))
    return bad
