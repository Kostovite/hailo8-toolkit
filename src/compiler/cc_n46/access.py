"""acc.py: memory accesses of a compiled context: per ring stores of the writer + fetches of the reader, against the steps of the slowest layer. import and call acc(q, mode, var)"""
import collections
def bits(t):
    """counts per frame of the bits of the third program word"""
    C=collections.Counter()
    def f(t,m):
        for x in t:
            if x[0]=='l': f(x[2],m*x[1])
            else:
                w=x[2][2]
                for b in (10,11,12,13):
                    if w>>b&1: C[b]+=m
    f(t,1); return C
def acc(s, mode, var):
    import layers as LY
    P={}; R=[]; S={}
    for k in var:
        x=s.L[k]; I,O=s.bufs(k,mode,var); t,L=LY.ready(x,I,O,*var[k]); P[k]=bits(t); S[k]=LY.steps(t)+LY.late(x)
    for a in var:
        for (k,j),b in zip(s.cons[a], s.ring(a,mode,var)):
            y=s.net.L[k]
            if y.op=='output_layer' or k not in P: continue
            x=s.L[a]; e=4 if x.bits.endswith('a16') else 8; st=x.ho*-(-x.wo//e)*-(-x.o//e)*e; f=P[k][11 if j==0 else 13]; g=a in s.comp; parts=1
            if g:
                h=s.comp[a]; w=s.glue[s.L[k].inp[j]] if s.L[k].inp[j] in s.glue else None; n=len(s.parts(k,j)) if w else 1; f=f/max(n,1); parts=n
            R.append((st+f,st,int(f),a,k,'rows',b['n'],'blocks',b.get('q',b['b']),'S',b['S'],'steps',S[a],S[k],'pieces',parts))
    return sorted(R,key=lambda r:-r[0]),S

import wcol
BLK = 4096
APCAP = int(__import__("os").environ.get("OWN_APCAP", "4"))
APART = float(__import__("os").environ.get("OWN_APART", ".5"))
def tight(s, mode, var):
    """rings with packed rows: [(accesses per frame, writer, reader)], largest first. LAW (RULES 103.240): one 32 KB block serves one access per step. A ring runs full (writer faster) or empty (reader faster), so the two always stand in
    neighbouring rows, packed rows share a block, and a frame lasts stores + fetches, whatever the size of the ring (2 .. 13 blocks measured: the same). A block for each row takes the limit away (1x1, 80 channels: 1,569 -> 2,041 pictures/s with the same 2 blocks)"""
    Q = []; A = acc(s, mode, var)[0]; F = collections.Counter()
    for r in A: F[r[3]] += r[2]
    for r in A:
        a, k = r[3], r[4]
        if a in s.comp or s.L[a].op == "input_layer" or a in getattr(s, "thru", ()): continue
        b = next(b for (q, j), b in zip(s.cons[a], s.ring(a, mode, var)) if q == k)
        if b["p"] or b["f"] == "row": continue
        Q.append((r[0], a, k, r[1] + F[a]))   # last: with the fetches of ALL readers: a word is written into every copy in the same step, so all copies must be free (invres_s_8: 3,214 -> 4,217); an upper bound, readers may fetch in the same step
    return Q
def stall(s, mode, var, T=None):
    """{layer: own steps + 1/2 stores x chance that the block of a reader is busy}. LAW (RULES 103.246): a store that meets a fetch waits, and the program of the writer with it; a layer with time to spare takes that up, the slowest one gets longer.
    Rows in blocks of their own never meet (unet_s_8: 385,000 -> 365,400 steps, law 389,100; det_s_8 137,277, law 137,739; hard_shuffle_8 124,408, law 125,297)"""
    # A reader of 8 rows at a time (row lanes) stands a whole group of rows behind its writer: no waiting seen on the chip (invres_s_8 conv5: law 89,364, chip at most 76,757; rows aligned to blocks change nothing; RULES 308)
    A, S = acc(s, mode, var); F = collections.defaultdict(list); w = {}; T = T or max(S.values(), default=1); R = {}; BK = {}
    for r in A:
        b = next((b for (q, j), b in zip(s.cons[r[3]], s.ring(r[3], mode, var)) if q == r[4]), None); w[r[3]] = r[1]
        if b and b["f"] != "row": F[r[3]].append((r[2], max(0, 1 - b["S"] / BLK) * (.1 if r[4] in s.net.L and wcol.lanes(s.net.L[r[4]]) else 1)))   # the reader follows one row behind: same block for all but one of the BLK / S rows in it
    for r in A: BK[r[3]] = min(BK.get(r[3], 99), r[8])
    for a in S:
        t = S[a]
        for _ in range(4):
            p = 1
            for f, q in F.get(a, ()): z = min(.6, f / max(T, S[a])); p *= 1 - min(1, .87 * q * z / (1 - z))   # RULES 261: share of the time in one block (derived, chip .751 / .874 for 3/4 / 7/8) x queue z / (1 - z) x .87 (measured)
            t = S[a] + w.get(a, 0) * (1 - p)
        # a writer with time to spare and a ring of two blocks or more: every meeting throws it back a little, until it stands in another block than its readers; there it is faster again. It settles between the two and costs the net nothing (RULES 328)
        o = max((S[k] for k in S if k != a), default=0)
        if BK.get(a, 1) > 1 and S[a] < o: t = max(S[a], min(t, o))
        R[a] = t + burst(s, mode, var, a, t, A) * (S[a] >= .9 * T)
    return R
def burst(s, mode, var, a, T, A):
    """steps a depthwise writer waits for 1x1 readers with ONE group when the rows of the ring SHARE memory blocks: such a reader fetches in every step, c steps in a row, and leaves no free access. The writer wants to store every d steps, so it
    meets a burst after d / 2 on average and waits for the rest: c - d / 2 steps of c (c^2 / 2 d when it stores less than once per burst). Nothing fitted; readers with more groups leave room; rows in blocks of their own never meet (RULES 323)"""
    x = s.L[a]; e = 0.
    if x.op != "dw": return 0
    for r in A:
        k = r[4]
        if r[3] != a or r[10] >= BLK or k not in var or k not in s.L or s.L[k].op != "conv" or s.L[k].k != 1 or s.L[k].bits[:2] != "a8" or len(s.L[k].inp) != 1 or tuple(var[k][1][:2]) != ("r1", 1): continue
        c = s.L[k].c; d = T / max(1, r[1]); e = max(e, r[2] * (1 - d / 2 / c if d <= c else c / 2 / d))
    return e
def inring(s, mode, var):
    """(steps, input, reader): the ring the PC writes. One block serves one access per step (RULES 103.240), so rows that share a block last stores + fetches of the reader, also behind two joined ports (RULES 320).
    Measured: uncut 1x1 readers 1.004 - 1.012 of it on 9 shapes, width pieces (every copy is read by one piece only) .757 / .807 against .75 / .79"""
    import layers as LY
    best = 0, None, None
    for a, x in s.L.items():
        if x.op != "input_layer" or a in s.comp or a in getattr(s, "thru", ()): continue
        for (k, j), b in zip(s.cons[a], s.ring(a, mode, var)):
            if k not in var or b["p"] or b["f"] == "row" or 2 * b["S"] > BLK: continue   # a row of more than half a block: writer and reader are mostly in different blocks
            I, O = s.bufs(k, mode, var); t, _ = LY.ready(s.L[k], I, O, *var[k]); f = bits(t)[11 if j == 0 else 13]; st = x.ho * -(-x.wo // 8) * x.o   # the PC sends the real channels only (3 of a picture)
            if f and st + f > best[0]: best = st + f, a, k
    return best
def writes(s, a, mode, var):
    import layers as LY
    return all(LY.cost(s.L[k], *s.bufs(k, mode, var), *var[k])[1] is None for k in {a, *(k for k, _ in s.cons[a])} if k in var)
def room(s, mode, var, cheap=True):
    """s.apart = writers whose rows get blocks of their own, s.more = {writer: rows more}, for the rings whose accesses take longer than the slowest layer; a copy for every reader must stay within the reach of the output unit (22 blocks)"""
    T = s.bottleneck[1]; s.more = {}; s.apart = set(); seen = set()
    late = {a for a, t in stall(s, mode, var).items() if t > T * 1.004}   # nearly the slowest layer and in the way of its readers
    for c, a, k, c2 in sorted(tight(s, mode, var), key=lambda z: -z[3]):
        if cheap and APART and a not in seen and a not in late and c2 > T * APART and max(z["need"] for z in s.ring(a, mode, var)) * -(-s.ring(a, mode, var)[0]["S"] // BLK) * len(s.cons[a]) <= APCAP:   # two or four blocks: cheap, always (RULES 305)
            s.apart.add(a); seen.add(a)
            if not writes(s, a, mode, var): s.apart.discard(a)
            continue
        if c2 <= T and a not in late or a in seen: continue
        seen.add(a); b = s.ring(a, mode, var)[0]; S = b["S"]; r = len(s.cons[a]); up = lambda x: -(-x // BLK)
        need = max(z["need"] for z in s.ring(a, mode, var))
        if need * up(S) * r <= (22 if a in late else 16):
            s.apart.add(a)
            if writes(s, a, mode, var): continue
            s.apart.discard(a)
        if c <= T: seen.discard(a); continue
        m = up(S and BLK * BLK // S)
        if up((b["need"] + m) * S) * r <= 22: s.more[a] = m
def worst(s, mode, var):
    """slowest ring that still shares blocks; one that got a block more is not counted (its two ends can settle apart)"""
    return next((z for z in tight(s, mode, var) if z[1] not in s.more), None)
