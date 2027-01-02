"""owncc.py compile IN.har OUT.hef | check IN.har      our own Hailo-8 compiler core: one context, any number of clusters (see INTERFACE.md)
steps: read (front.py) -> buffer mode of every layer output -> subclusters and weight layout -> clusters -> buffers -> placement (placer.py) -> crossbar + unit contents (xbar.py, layers.py) -> file (hefnew.py)"""
import access
import re, sys, os, json, time, math, subprocess, collections, struct, hashlib, threading, concurrent.futures as cf; ARGV = sys.argv[:]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "lay"), HERE]
import front, layers as LY, numpy as np; from front import Unsupported
import se, soft, mm, itertools, hefnew, asm, ioblk, io16, legal, part, glue
OR = os.environ.get("OWN_ORTOOLS_PY") or next((p for p in [os.path.join(HERE, "../../ortools_env/bin/python"), "/mnt/storage/lib_project/models/Hailo_model/hailo_re/ortools_env/bin/python"] if os.path.exists(p)), sys.executable)
H8PLACER = os.path.realpath(os.path.join(HERE, "../../../build/h8placer"))
up = lambda a, b: -(-a // b); BLK = 4096; BLK2 = int(os.environ.get("OWN_BLK2", 0))
PORT = json.load(open(HERE + "/data/ports.json"))
OLDCR = os.environ.get("OWN_OLDCR") == "1"   # tests: the credit order before 2026-12-25 evening
CRD = {}   # tests only: credits taken from a connection {(producer, consumer): n}
NOW = {"add", "ew_add", "concat", "concatw", "maxpool", "resize", "d2s", "wpix", "wwin", "wmov", "copy"}   # layers without weights start with 2 credits on their inputs
MODES = [(False, "cons"), (True, "cons"), (False, "row"), (True, "row")]
def hold(x, L=None, p=False, j=0, nsc=1):
    """rows (strips when partial) of an input ring which the consumer gives back only in the next frame; L = its tables.
    stock: full rows 0 when the line store of table 0xe000 is used, else k (5610/5610 at 3x3); strips 4 with the double window (0x8000[7]), else min(3, W) (1318/1318)"""
    if x is not None and x.op in mm.OPS and j == 1: return (up(x.h, nsc) * nsc if x.op == "mmq" else x.h) - 1   # the whole map is given back with its last use
    if x is None or x.op in ("output_layer", "ew_add", "concat", "concatw", "resize", "d2s", "wpix", "copy", *se.OPS): return 0
    if x.op == "wwin": return (x.m["kh"] - 1) * x.m["dh"] + 1
    if x.op == "wmov": return x.m["k"]
    if x.op == "activation": return 1
    if x.op in ("maxpool", "avgpool"): return x.k if x.op == "maxpool" else 2
    if x.k == 1 and not wcol.mine(x): return 0
    if wcol.mine(x): return wcol.reach(x) + spare(x)
    if L is None: return x.k
    if p: return 4 if L.get(0x8000, [0] * 8)[7] else min(x.k, up(x.w, 8))
    return 0 if L.get(0xe000, [0] * 28)[27] else x.k
def spare(x):
    """rows at the bottom of the picture that no window reads (1x1 stride 2 with an even height, 3x3 stride 4, "valid" windows).  The program takes all rows in front of its last output row, so it must hold these back too: otherwise the row it still reads is already free, and the next picture overwrites it as soon as the ring is full (1 frame exact, 300 frames wrong; RULES 103.145)"""
    if wcol.lanes(x): return max(0, x.h - (x.s * (x.ho - wcol.lanes(x)) - x.g["pt"] + wcol.reach(x)))   # the last block starts that many rows higher
    return max(0, x.h - (x.s * (x.ho - 1) - x.g["pt"] + wcol.reach(x)))
def rows_min(x, p, W):
    """smallest ring (rows, or strips when partial) with which consumer x runs at speed"""
    if x is None or x.op == "output_layer": return 2
    if x.op == "maxpool" and x.k == 3 and not p: return 5 + x.s
    if x.op in ("maxpool", "avgpool"): return 5 if not p else 2 * W + 4
    if x.op == "wwin": return (x.m["kh"] - 1) * x.m["dh"] + x.m["s"] + 3
    if x.op == "wmov": return 2 * x.m["k"] + 2 * (x.m["k"] == 1)
    if x.op == "kpool": return 4
    if x.op == "activation" and not p and ACT3: return 3   # gives a row back only after the next one: with 2 rows its writer has credit for one, the two take turns (RULES 266)
    if x.k == 1 and not wcol.mine(x): return 2 if not p else 4
    q = (wcol.reach(x) + spare(x) if wcol.mine(x) else x.k) + x.s + 2 + int(os.environ.get("OWN_ROWS", "0")); return q if not p else q * W + 3
ACT3 = os.environ.get("OWN_ACT3", "1") != "0"
cols = lambda x: 4 if x.bits.endswith("a16") else 8   # columns in one 8-byte word
import fastmemo, contextlib, netlaw, wcol, cols16, l3reach
def law(x, q, I=None):
    """row waits (header bit 4) of a program.  Full rows in, one group of inputs: EXACTLY the rows of the input (7,974 of 7,974 stock programs, RULES 103.123); strips: a whole number of times the rows.  Otherwise the layer waits for a row that never comes = the chip hangs"""
    if not q.get("PROG") or x.op in mm.OPS: return
    import lp; w_ = x.op == "wpix"   # wpix (own mover) waits once more before the empty rows on top: a wait only tests, the give-back (3.19) uses the row up (RULES 103.165), so there the give-backs are counted
    f = lambda t: sum((x_[2][2] >> 19 & 1 if w_ else x_[1] >> 2 & 1) if x_[0] == "r" else x_[1] * f(x_[2]) for x_ in t); n = f(lp.tree(q["PROG"], q["L"][0xcc])); H = q["L"].get(0) or [0] * 7
    if I and not any(b["p"] for b in I) and not H[6]: bad = n != x.h
    else: bad = x.op in ("conv", "dw", "maxpool", "avgpool", "resize", "d2s", "concat", "ew_add", "ew_mult", "activation") and n % x.h
    if bad: raise Unsupported(f"layer {x.name} ({x.op} {x.k}x{x.kw} stride {x.s}, {x.w}x{x.h}): the program waits for {n} rows, the input has {x.h}")
def border(x, q):
    """header word 2 = border in the 16 KB store: below it fixed weights, from it on data of the running program (RULES 103.127).  A weight read at or above it is wrong; only weights in a tensor block (W3 / WBLK) may go past"""
    L = q["L"]; D = L.get(0xd000); h = (L.get(0) or [0] * 3)[2]
    if x.op not in ("conv", "dw") or not D or not h or q.get("W3") or any(q.get("WBLK") or []): return
    sg = lambda v: (v or 0) - (1 << 17) if (v or 0) >> 16 & 1 else v or 0; l = [(sg(D[2 + i]), D[14 + i] or 0, sg(D[26 + i])) for i in range(12)]
    if (D[0] or 0) + sum(max(0, a) for a, _, c in l if c) < h: return   # all loops at their end still fit
    import lp; o = [0] * 12; top = 0
    def move(i):
        if o[i] != l[i][0]: o[i] += l[i][2]; return
        o[i] = 0; j = next((j for j in range(i + 1, 12) if l[j][1]), None)
        if j is not None and l[j][1] == 2: move(j)
    for w in lp.ex(lp.tree(q["PROG"], L[0xcc])):
        w1, _, w3 = w[-1]
        if w3 & 3: top = max(top, (D[0] or 0) + sum(o))
        if w1 >> 20 & 7: move((w1 >> 20 & 7) - 1)
    if top >= h: raise Unsupported(f"layer {x.name} ({x.op} {x.k}x{x.kw}): weights up to place {top}, the store is reserved for sums from place {h} on")
SRV = {}
def ask(Q):
    """partition from parter.py, one waiting process per process of ours"""
    for _ in range(2):
        p = SRV.get(os.getpid())
        if p is None or p.poll() is not None: SRV.clear(); p = SRV[os.getpid()] = subprocess.Popen(["nice", OR, HERE + "/parter.py", "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try: p.stdin.write(json.dumps(Q) + "\n"); p.stdin.flush(); l = p.stdout.readline(); return json.loads(l)
        except (OSError, ValueError): p.kill(); SRV.clear()
    return None
def tojoin(c, why):
    """glued tensors of c that need joining layers because of the refusal `why`"""
    G_ = getattr(c, "glue", None) or {}; w = set(re.findall(r"[\w/.]+", why)); q = {g for g, x in G_.items() if g in w or w & set(x.inp)}
    if q and "readers (at most" in why: n = lambda g: sum(g in y.inp for y in c.net.L.values()); return {max(sorted(q), key=n)}   # one after the other: a joining layer costs a controller, and those run out first
    if q and ("more than 22 blocks" in why or "do not reach" in why):   # look at the other glued tensors at once, not one new start per tensor
        for g in G_:
            try: c.glay(g, {})
            except Unsupported as e2: q |= {y for y, x in G_.items() if y == g or set(x.inp) & set(re.findall(r"[\w/.]+", str(e2)))}
    return q
QUICK = 0   # 1: any partition will do (planner of contexts, big.py)
twin = lambda x: getattr(x, "twin", False)   # legal.halves: two read tables on one buffer, one signal
coff = lambda x, j: getattr(x, "c0", {}).get(j)   # first channel of input j that a piece reads out of a larger tensor
import arcs, store; KEPT = store.Store("place")
KEEPIMG = False   # resident.py writes the loading images again in other blocks
PLACED = {}   # cluster problem -> answer of the placement solver (large nets only)
def learn(s, *caps):
    """unit limits for the split into clusters, one after the other; the same limits again (at most 12 times) when a cluster had no legal placement: its group of layers is then forbidden (part.split, bad)"""
    for cap in caps:
        for _ in range(60 if s.glue else 12):
            s.again = False; yield cap
            if not s.again: break
def planner():
    """plan.py of this folder (ownquant has a module of the same name)"""
    import importlib.util as iu; m = sys.modules.get("owncc_plan")
    if m is None: z = iu.spec_from_file_location("owncc_plan", HERE + "/plan.py"); m = iu.module_from_spec(z); sys.modules["owncc_plan"] = m; z.loader.exec_module(m)
    return m
KEEP1 = ()
@__import__("functools").lru_cache(1)
def orders():
    """all 2,520 ways to put 8 clusters into the 4 hubs (the place inside a hub does not matter for the lanes)"""
    R = []
    for a in itertools.combinations(range(8), 2):
        x = [c for c in range(8) if c not in a]
        for b in itertools.combinations(x, 2):
            y = [c for c in x if c not in b]
            for c in itertools.combinations(y, 2): R.append([*a, *b, *c, *(z for z in y if z not in c)])
    return R
def lanes(nets, tries=None):
    """places for the clusters such that the lanes between the hubs suffice, else ValueError. The hubs are a ONE-WAY ring h -> h - 1: a stream to the next higher hub takes three links. A stream loads every link up to its last destination, so the loads are
    counted for all orders and the one with the most room left is taken: a refusal is a proof for these clusters (RULES 103.241)"""
    cl = lambda z: z[0] == "C"; best = None; F = {}; hub0 = lambda z: 1 if z[0] == "H" else z[1] if z[0] in "SP" else z[1] % 4 if len(z) > 1 else 0
    for q in orders():
        at = [0] * 8
        for i, c in enumerate(q): at[c] = i // 2
        u = [0] * 4
        for a, b in nets:
            h = at[a[1]] if cl(a) else hub0(a)
            for k in range(max(((h - (at[z[1]] if cl(z) else hub0(z))) % 4 for z in b), default=0)): u[(h - k) % 4] += 1
        v = max(x - n for x, n in zip(u, ioblk.LANES)), sum(u)
        if best is None or v < best[0]: best = v, q
    p = {c: i for i, c in enumerate(best[1])}
    if best[0][0] > 0: raise ValueError(f"no free lane: every order of the clusters lacks {best[0][0]} or more")
    mv = lambda z: ("C", p[z[1]], z[2]) if z[0] == "C" else z; ioblk.route([(mv(a), [mv(z) for z in b]) for a, b in nets]); return p
def chn(y, e): return y.o if wcol.lanes(y) else up(y.o, e) * e   # channels a piece takes up in a joined tensor: row lanes write single channels, all other programs groups of 8 (4)
def chw(y): return y.wo if y.op == "mred" else up(y.wo, cols(y))   # words from one channel to the next; a 16-bit product stores 4 words per group of 4 values (RULES 264)
BADMAX = int(os.environ.get("OWN_BADMAX", 12))   # refused groups kept for the next division
WIDEIN = os.environ.get("OWN_WIDEIN", "1") != "0"   # the picture through two joined ports (RULES 278)
def wsteps(y): return 2 * y.ho * chw(y) * y.o * (2 if y.bits.endswith("a16") and cols(y) == 8 else 1)   # steps of the wire between two clusters
def rtab(x, j): return 0xd000 if x.op == "mred" and j == 1 else 0x8000 + 0x1000 * j   # read table of input j: the second factor of a 16-bit product comes through the weight port
REFINE = os.environ.get("OWN_REFINE", "1") == "1"
PAIRS = int(os.environ.get("OWN_PAIRS", 12))
PAIR = os.environ.get("OWN_PAIR", "1") == "1"
SLACK = float(os.environ.get("OWN_SLACK", "0"))
class Leaf(Exception): """streams heavier than a port with many readers: copies with 2 or 3 readers each first (RULES 305)"""
class C:
    pair = False; nodiv = 0   # big.py divides without compile_ (RULES 310)
    def __init__(s, net, log=None, want=None):
        s.net0 = net; s.net00 = getattr(s, 'net00', net); s.want = dict(want or {}); s.asked = getattr(s, 'asked', bool(s.want)); net = s.legal2(net); s.net = net; s.L = collections.OrderedDict((k, x) for k, x in net.L.items() if x.op not in ("output_layer", "glue")); s.log = log or (lambda *a: None); s.why = list(net.why); s.cons = collections.defaultdict(list)
        for k, x in net.L.items():
            for j, a in enumerate(x.inp):
                if x.op != "glue" and not (j and twin(x)): s.cons[a].append((k, j))
        s.glue = {k: x for k, x in net.L.items() if x.op == "glue"}; s.leaf = {a: k for k, x in s.glue.items() for a in x.inp}; s.lays = {}; s.comp = {}
        for g, x in s.glue.items():   # tensors that share a piece share the layout
            J = [g]; [J.extend(z for z in s.comp[a] if z not in J) for a in x.inp if a in s.comp]
            for h in J: s.comp.update({z: J for z in [h, *s.glue[h].inp]})   # glued tensors: the readers of the tensor read its pieces
        for g, x in s.glue.items():
            for i, a in enumerate(x.inp): s.cons[a] = s.cons[a] + [(k, j) for k, j in s.cons[g] if i in s.parts(k, j)]
        for a in s.leaf:
            if len(s.cons[a]) > 4: s.why.append(f"piece {a} has {len(s.cons[a])} readers (at most 4)")
            if not s.cons[a]: s.why.append(f"piece {a} is read by nobody (its columns are cut away)")
        s.wthru = {x.inp[1] for x in net.L.values() if x.op in mm.OPS}; s.thru = set(s.wthru); s.l4edges = {}; s.l4_portals = []   # maps used as weights always come through an input port
        s.mc = getattr(net, "mc", None)   # part of a net with several contexts (mc.py): dict(ins={input: stream}, outs={output: (stream, to host?)}); all data in 8-column form
        s.mi = not s.mc and len(net.inputs) > 1; s.part = bool(s.mc)   # mi: a whole net with several inputs from the PC, every input on a stream of its own, written like a file with one context (RULES 322); part: one context of several
        if s.part: s.lag(); return
        if not net.inputs: s.why.append("no input")
        if s.mi and len(net.inputs) + len(net.outputs) > 16: s.why.append(f"{len(net.inputs)} inputs and {len(net.outputs)} outputs (at most 16 streams together)")
        if len(net.outputs) > 15: s.why.append(f"{len(net.outputs)} outputs (at most 15: the chip has 16 streams per context, inputs and outputs together)")
        if len({net.L[a].inp[0] for a in net.outputs}) != len(net.outputs): s.why.append("one layer feeds two outputs")
        if s.mi and not s.why:
            import mc; I, O = mc.streams([net])[0]; s.mc = dict(ins=I, outs=O)
        s.lag()
    def legal2(s, net):
        try: return s.legalize(net)
        except Unsupported:
            if s.asked or not wcol.helps(net): raise
            with wcol.every(): net = s.legalize(net)
            s.calc = True; return net
    def legalize(s, net):
        """legal.run; a net whose glued form is refused is written with joining layers"""
        s.joined = False
        try: return legal.run(front.L_(**net.__dict__), s.want)
        except Unsupported as e:
            if not legal.GLUE: raise
            first = e
        legal.GLUE = False
        try: net = legal.run(front.L_(**net.__dict__), s.want); s.joined = True; return net
        except Unsupported as e: raise Unsupported(f"{first} (without shared buffers: {e})")   # the first refusal is the reason; the second one alone sent the search for a fault to the wrong layer
        finally: legal.GLUE = True
    def pieces(s, P):
        """pieces per row of the stream that feeds port P (1 = whole rows)"""
        import mc
        if P["t"] != "IN" or not P["net"] or P["net"][0] != "S": return 1
        x = s.net.L[P["a"]]; w = 4 if x.bits.endswith("a16") else 8; return mc.pieces(-(-x.wo // w) * 8 * mc.group(x))
    def parts(s, k, j):
        """numbers of the pieces of glued input j which layer k reads"""
        x = s.net.L[k]; g = s.net.L[x.inp[j]]; sd = getattr(x, "sd", None) or {}; O = s.offs(g) + [1 << 30]; n = len(g.inp)
        if g.axis == "c": o_ = coff(x, j); a, b = (o_, o_ + x.cs[j]) if o_ is not None else (0, 1 << 29)
        elif "x0" in sd and j == 0: a = sd["x0"]; b = sd.get("xe") or sd["v0"] * x.s + up(x.w, cols(x)) + (x.k > 1)   # xe: input and output have words of different width
        elif "x0" in sd: a = sd["v0"]; b = a + up(x.wo, cols(x))
        else: a, b = 0, 1 << 29
        return [i for i in range(n) if O[i] < b and O[i + 1] > a]
    def offs(s, g):
        """first strip / channel of every piece of glued tensor g"""
        z = [s.net.L[a] for a in g.inp]; z = [up(y.wo, cols(g)) if g.axis == "w" else chn(y, cols(g)) for y in z]; return [sum(z[:i]) for i in range(len(z))]
    def glay(s, a, var):
        """common layout of all pieces that are read together with a (a = piece or glued tensor), directly or over other tensors"""
        J = s.comp[a]; P = list(dict.fromkeys(p for g in J for p in s.glue[g].inp)); x = s.glue[J[0]]; e = cols(x); W = up(x.wo, e); y = lambda p: s.net.L[p]; WC = max(chw(y(p)) for p in P) if x.axis == "c" else W; X_ = max(getattr(s, "blk", {}).get(g, 0) for g in J); key = (J[0], tuple(var.get(p, (1, ("r1", 1, 0))) for p in P), X_)
        if key in s.lays: return s.lays[key]
        if x.axis == "w" and any(getattr(y(p), "ctx", False) and up(y(p).wo, e) > 1 for p in P): raise Unsupported(f"glued tensor {J[0]}: pieces along the width come over a context border")   # the stream brings strip after strip of one channel, the port writes runs of neighbouring words (its first step is 1 in 10,293 of 10,293 stock ports), but in this layout neighbours are channels: every value in a wrong place. Pieces of one strip and pieces by channels are exact
        C = max(LY.stride(y(p), False, *var.get(p, (1, ("r1", 1, 0)))) // (chw(y(p)) if x.axis == "c" else up(y(p).wo, e)) for p in P); need = 0
        for p in P:
            for k, j in s.cons[p]:
                z = y(k); d = s.extra.get((k, j), 0) if (k, j) in s.extra else 0; g = z.inp[j]; d += s.extra.get((g, s.glue[g].inp.index(p)), 0) if g in s.glue else 0
                need = max(need, rows_min(z, False, W) + (hold(z) if z.op == 'activation' else 0), 3 + d + (z.k if z.op in ("conv", "dw") else 1) if d else 0)
        # an activation holds one row back: with 2 rows its writer has credit for one, the two take turns, a row lasts writer + reader (pan_l_mix 25.4 M instead of 17.6 M steps, RULES 103.156)
        U = [(g, s.parts(k, j)) for g in J for k, j in s.cons[g]]; p = max((len(u) for _, u in U), default=1); r = max((sum(q == g and i in u and len(u) == p for q, u in U) for g, w in U for i in w), default=1); lo = (glue.space(p, max(r, 1)) or glue.space(p, 1) or 1) if p > 1 else 1   # r = most readers that share one piece
        L_ = max(wcol.lanes(y(p_)) for p_ in P)
        if L_: need = max(need, max((rows_min(y(k), False, W) for p_ in P for k, j in s.cons[p_]), default=2)) + L_; need = max(2 * L_, up(need, L_) * L_)   # pieces that write groups of rows
        if p > 4 and r > 1: raise Unsupported(f"glued tensor {J[0]}: {r} readers of {p} pieces, the output units do not reach {r} copies")   # 5 or more pieces: writers and readers in one cluster, glue.copies(5, 1) = 1
        try:
            L = glue.layout(x.axis, [o for g in J for o in s.offs(s.glue[g]) if o], C if x.axis == "w" else WC, need, C, WC, lo)
            for _ in range(X_): L = glue.layout(x.axis, [o for g in J for o in s.offs(s.glue[g]) if o], C if x.axis == "w" else WC, L["n"] + 1, C, WC, lo)   # deeper by whole steps of the layout (rowsim.tune, RULES 329)
        except glue.No as er: raise Unsupported(f"glued tensor {J[0]}: {er.args[0]}")
        if L_: L = dict(L, n=L["n"] // L_ * L_)
        for g in J:
            for k, j in s.cons[g]:
                if sum(s.blocks(s.glue[g].inp[i], L) for i in s.parts(k, j)) > 22: raise Unsupported(f"glued tensor {g}: more than 22 blocks")
        s.lays[key] = L; return L
    def blocks(s, p, L):
        x = s.net.L[p]; e = cols(x); return up((up(x.wo, e) if L["axis"] == "w" else chn(x, e)) * L["s"], BLK)
    def lag(s):
        """image rows of the source needed before the first output row, and how many rows of delay every join edge has to store. Several sources (contexts): a source waits by itself, so only the differences between paths from the SAME source count"""
        s.extra = {}; s.skip = getattr(s, "skip", 1.)
        for z in s.net.inputs:
            t = {z: 0}; st = {z: 1.}
            for k, x in s.net.L.items():
                I = [(j, a) for j, a in enumerate(x.inp) if a in t]
                if not I: continue
                T = {j: t[a] for j, a in I}
                if x.op in mm.OPS and 1 in T: T[1] += (x.h - 1) * st[x.inp[1]]   # needs the whole second map
                m = max(T.values()); a0 = I[0][1]
                for j, a in I:
                    if m > T[j] and not (x.op in mm.OPS and j == 1): s.extra[k, j] = max(s.extra.get((k, j), 0), math.ceil((m - T[j]) / st[a]) + 1); s.extra[a, k, j] = s.extra[k, j]
                if x.op in ("rmax", "rsum"): t[k] = m + st[a0]; st[k] = st[a0]; continue   # a row comes out when the whole row was read
                if x.op == "gap": t[k] = m + x.h * st[a0]; st[k] = st[a0] * x.h; continue
                a = x.inp[next(j for j, _ in I if T[j] == m)]; t[k] = m + (wcol.reach(x) - 1 - x.g["pt"] if wcol.mine(x) else x.k - 1 - max(x.k - x.s, 0) // 2 if x.op in ("conv", "dw", "maxpool", "avgpool", "kpool") else (x.m["kh"] - 1) * x.m["dh"] + 1 if x.op == "wwin" else x.m["k"] - 1 if x.op == "wmov" else -x.m["pt"] if x.op == "wpix" else getattr(x, "wait", 0)) * st[a] + (st[a] if x.op in ("maxpool", "avgpool") else 0); st[k] = st[a0] * x.h / x.ho
        for k, x in s.net.L.items():   # relays share the delay of their skip connection: every ring of the chain holds the same part (RULES 326)
            if getattr(x, "relay", (1,))[0]: continue
            c = [x]
            while len(c) < x.relay[1]: c.append(next(y for y in s.net.L.values() if getattr(y, "relay", None) and y.inp[0] == c[-1].name))
            for (q, j) in [e for e in s.extra if len(e) == 2 and s.net.L[e[0]].inp[e[1]] == c[-1].name]:
                m = math.ceil(s.extra[q, j] / (len(c) + 1)) + 1; s.extra[q, j] = s.extra[c[-1].name, q, j] = m
                for y in c: s.extra[y.name, 0] = s.extra[y.inp[0], y.name, 0] = max(m, s.extra.get((y.name, 0), 0))
    # ---- buffers
    def deep(s, k, j, y, p, W, z): return 3 + (int(s.extra[k, j] * z) + (wcol.reach(y) if wcol.mine(y) else y.k if y.op in ("conv", "dw") else 1)) * (W if p else 1)
    def edge(s, a, k, j, mode, var, nsc_y=1):
        """buffer description of edge a -> input j of layer k"""
        x = s.net.L[a]; y = s.net.L[k]; p, f = mode; host = x.op == "input_layer" and not getattr(x, "ctx", False); LO = 4 if x.bits.endswith("a16") and not host else 8; W = up(x.wo, LO); cc = x.o if host else up(x.o, LO) * LO; u = x.o * x.wo if x.op == "mred" else (1 if p else W) * cc if not se.pack(x) else up(x.o, se.ln(x))
        q8 = getattr(x, 'pk', False) or getattr(y, 'mem', False) and se.pack(x)
        if q8: u = up(u, 8) * 8   # packed map between contexts: at least 64 bytes and a multiple of it (32 and 48 bytes per frame hang)
        if y.op in mm.OPS and j == 1:   # whole frames, at least two, tight rows (per SC when nsc_y > 1)
            S_full = LY.stride(x, False, *var)
            if nsc_y == 1:
                b = up(2 * y.h * S_full, BLK); n = min(255, BLK * b // S_full) // y.h * y.h; return dict(n=n, p=False, f="cons", b=b, u=u, S=S_full, host=host, need=2 * y.h)
            if y.op == "mmq":
                R = up(y.h, nsc_y); S = S_full; b_sc = up(2 * R * S, BLK); b = nsc_y * b_sc; n = min(255 // nsc_y, BLK * b_sc // S) // R * R
                return dict(n=n, p=False, f="cons", b=b, b_sc=b_sc, nsc=nsc_y, u=u, S=S, host=host, need=2 * R)
            S = S_full // nsc_y; b_sc = up(2 * y.h * S, BLK); b = nsc_y * b_sc; n = min(255, BLK * b_sc // S) // y.h * y.h
            return dict(n=n, p=False, f="cons", b=b, b_sc=b_sc, nsc=nsc_y, u=u, S=S, host=host, need=2 * y.h)
        if host: S = max(u + u % 2, 8 if hasattr(x, "ctx") else 0)   # a border tensor that also goes to the host has raw rows: with 6 words between two rows a few values are wrong after many frames (5 or 6 channels, one strip; 3 channels too when forced to 6); 8, 10, 12 exact. The cause is not known; images with 6 words are exact (24,000 frames)
        else: S = LY.stride(x, p, *var)
        if getattr(x, 'pk', False): S = max(S, u)
        if not p and not host and (getattr(x, 'ctx', False) or any(getattr(s.net.L[z], 'mem', False) for z, _ in s.cons[a])): S = max(S, u)   # a tensor that crosses a context border: rows at least as far apart as the port moves words (RULES 103.94)
        if not p and not host and not se.pack(x):   # a reader that takes full groups of 8 channels needs rows as far apart (writer pool, dw .. with 5 or 6 channels: distance W x 6); every reader of the buffer sees the same distance (RULES 103.144)
            q = max((W * (-(-z.cs[i] // 8) * 8 if getattr(z, 'gr', 0) else z.cs[i]) for z, i in ((s.net.L[b], i) for b, i in s.cons[a]) if getattr(z, 'c8', None) or getattr(z, 'gr', 0)), default=0)
            if q > S and x.op != "conv" and q <= u: S = q
        if not p and not host and not se.pack(x) and (getattr(y, 'c8', None) or getattr(y, 'gr', 0)) and S < W * (-(-y.cs[j] // 8) * 8 if getattr(y, 'gr', 0) else y.cs[j]): raise Unsupported(f'layer {k} reads {y.cs[j]} channels of {a}, whose rows are only {S} words apart')
        if os.environ.get("OWN_ROWF") and re.fullmatch(os.environ["OWN_ROWF"], a) and not p: f = "row"   # tests: every row starts at a 32 KB block of its own
        if a in getattr(s, "apart", ()) and not p: f = "row"   # writer and reader always stand in neighbouring rows: a block for each row, else they take turns (access.py, RULES 103.240)
        n = max(rows_min(y, p, W), s.deep(k, j, y, p, W, 1.) if (k, j) in s.extra else 0)
        if wcol.lanes(y) and not p and os.environ.get('OWN_LROOM', '1') != '0':   # a block of rows is given back all at once: without room for the next block its writer stands still while this layer calculates (RULES 103.235); no more than one output unit can reach with a copy for every reader, else the tensor leaves through a port
            m = n + wcol.lanes(y) * y.s; q = 22 // max(1, len(s.cons[a])) * BLK // S; n = m if 2 * x.ho * W * cc <= next(iter(wcol.variants(y, None)), (0,))[0] else max(n, min(m, q))   # (a port that is faster than this reader costs nothing)
        n += int(os.environ.get('OWN_EX', 0)) * (W if p else 1)
        n += getattr(s, 'more', {}).get(a, 0) * (not p)   # room for the writer in a block of its own (access.py, RULES 103.240)
        if os.environ.get('OWN_EXT'): n += int(dict(z.split(':') for z in os.environ['OWN_EXT'].split(',')).get(a, 0))   # tests: more rows for the ring of one tensor
        if (k, j) in s.extra and s.skip > 1 and y.name not in KEEP1:   # deeper than the bare delay, as far as the buffer stays within reach (22 blocks): every edge for itself. The bare delay is slow (unet_s_16) and, behind a layer that goes out through a port, WRONG (dense_l_mix conv1, RULES 101)
            q = max(n, s.deep(k, j, y, p, W, s.skip)); z = max(BLK, up(S, BLK) * BLK) if f == "row" else S
            while q > n and up(q * z, BLK) > 22: q -= 1
            n = q
        if os.environ.get("OWN_L4P", "0") != "0" and (k, j) in s.extra and not p and not host and a not in s.comp and a not in s.glue and y.op not in mm.OPS and not se.pack(x):
            z = max(BLK, up(S, BLK) * BLK) if f == "row" else S
            l4_min = int(os.environ.get("OWN_L4P_MIN", "6"))
            N_l4 = min(max(n + 4, 8), max(s.deep(k, j, y, p, W, 1.) + 4, 8))
            nb_need = max(1, -(-(N_l4 * u) // 16384))
            if up(n * z, BLK) >= l4_min and nb_need <= 4 and (N_l4 - 1) * u < 65536:
                use_e0 = (not s.mc and hefnew.single(s.outs())) or (s.mc and any(v[2] for v in s.mc["outs"].values()))
                res_engs = ({0} if use_e0 else set()) | set(getattr(s, "l4_used_engs", ()) or ())
                l4_cap = min(6, max(0, 8 - len(res_engs)))
                if (a, k, j) in s.l4edges or (len(s.l4edges) < l4_cap and sum(max(1, -(-(v[0] * v[1]) // 16384)) for v in s.l4edges.values()) + nb_need <= 24):
                    s.l4edges[a, k, j] = (N_l4, u)
                    n = rows_min(y, p, W)
        if (y.op in ("conv", "dw") and y.k > 1 or y.op == "wwin") and not p:   # very wide maps: fewer rows than for full speed, only when the ring would pass the reach of the units (22 blocks); k + s rows still work, slower (RULES 102)
            z = max(BLK, up(S, BLK) * BLK) if f == "row" else S; lo = max((y.m["kh"] - 1) * y.m["dh"] + 1 + y.m["s"] if y.op == "wwin" else (wcol.reach(y) if wcol.mine(y) else y.k) + y.s, s.deep(k, j, y, p, W, 1.) if (k, j) in s.extra else 0)
            while n > lo and up(n * z, BLK) > 22: n -= 1
        x_ = getattr(s, 'blk', {}).get(a, 0) + (int(dict(z.split(':') for z in os.environ['OWN_BLK'].split(',')).get(a, 0)) if os.environ.get('OWN_BLK') else 0)   # whole blocks more (rowsim.tune; OWN_BLK = tests)
        if BLK2 and not p and not host and f != "row" and S >= BLK2 and up(n * S, BLK) == 1: x_ = max(x_, 1)   # a busy ring in ONE 32 KB block is slower than the same ring in two (RULES 276)
        if x_ and not p: n = min(255, BLK * (up(n * S, BLK) + x_) // S) if f != "row" else n + x_
        if f == "row": S = max(BLK, up(S, BLK) * BLK); b = n * (S // BLK); N = n
        else: b = up(n * S, BLK); N = min(255, BLK * b // S); N = 2 * y.m["k"] if y.op == "wmov" and y.m["k"] > 1 else N   # rows taken together must lie side by side: the ring holds a whole number of groups
        return dict(n=N, p=p, f=f, b=b, u=u, S=S, host=host, need=n)
    def bufs(s, k, mode, var):
        """(input buffers, output buffers) of layer k as the layer writer wants them; all outputs get the size of the largest"""
        x = s.L[k]; I = [s.ring(a, mode, var)[next(i for i, (q, jj) in enumerate(s.cons[a]) if (q, jj) == (k, 0 if twin(x) else j))] for j, a in enumerate(x.inp)]; O = [dict(b, to=q) for b, (q, _) in zip(s.ring(k, mode, var), s.cons[k])]
        for j, a in enumerate(x.inp):
            if a in s.comp and coff(x, j) is None and not I[j]["p"]:   # glued along the width, a piece writes padding channels: the read table counts the channels of the tensor itself, the common layout gives the row distance
                e = cols(s.net.L[a]); z = up(s.net.L[a].wo, e) * up(s.net.L[a].o, e) * e
                if s.glay(a, var)["axis"] == "w" and z < I[j]["S"]: I[j] = dict(I[j], u=z, S=z)
            if getattr(x, "crop", None) and j == 0: z = up(x.w, 4) * up(x.c, 4) * 4; I[j] = dict(I[j], u=z, S=z, real=I[j]["S"])   # some columns of a wider tensor (cols16.py)
            if coff(x, j) is not None: e = cols(s.net.L[a]); z = (1 if I[j]["p"] else up(s.net.L[a].wo, e)) * up(x.cs[j], e) * e; I[j] = dict(I[j], u=z, **({} if I[j]["p"] else dict(S=z, real=I[j]["S"])))   # tables are written for a source of its own width, emit puts the real row stride in
        return I, [dict(b, to=q["to"]) for b, q in zip([s.small(k, mode, var)] * len(O), O)] if k in s.thru else O
    thru = set()   # layers whose output always goes through an output port: every reader gets a receive ring of its own size (stock does the same behind the long branch of a squeeze-excite block)
    def small(s, a, mode, var):
        """output buffer of a layer in s.thru: two rows"""
        x = s.L[a]; b = dict(s.edge(a, *s.cons[a][0], mode[a], var.get(a, (1, ("r1", 1, 0))))); n = rows_min(None, 0, 0); S = b["S"]
        if b["f"] == "row": return dict(b, n=n, b=n * (S // BLK), need=n)
        q = up(n * S, BLK); return dict(b, n=min(255, BLK * q // S), b=q, need=n)
    def over(s, mode, var):
        """layers with several readers whose rings (all as long as the longest) have more than 22 blocks together: the output unit does not reach them, whatever the placement. They go out through an output port: short output buffer, every reader has a ring of its own length"""
        return {a for a, x in s.L.items() if x.op != "input_layer" and a not in s.comp and len(s.cons[a]) > 1 and sum(b["b"] for b in s.ring(a, mode, var)) > 22}
    def uneven(s, mode, var):
        """layers with several readers whose rings differ by two blocks or more"""
        q = {a: [s.edge(a, k, j, mode[a], var[a])["b"] for k, j in s.cons[a]] for a, x in s.L.items() if x.op != "input_layer" and a not in s.comp and len(s.cons[a]) > 1}; return {a for a, b in q.items() if max(b) - min(b) > 1}
    def ring(s, a, mode, var):
        if a in s.comp:
            # a piece that comes over a context border: rows as far apart as the port moves words, as in edge() (RULES 103.94); 8 bit with 5 or 6 channels in the last group was wrong
            L = s.glay(a, var); x = s.net.L[a]; W = up(x.wo, cols(x)); S = W * (L["C"] if x.axis == "w" else up(x.o, cols(x)) * cols(x)) if a in s.glue else max(LY.stride(x, False, *var.get(a, (1, ("r1", 1, 0)))), W * up(x.o, cols(x)) * cols(x) if getattr(x, "ctx", False) else 0); return [dict(n=L["n"], p=False, f="cons", b=up(L["n"] * S, BLK), u=S, S=S, host=False, need=L["n"], q=s.blocks(a, L) if a not in s.glue else 0) for _ in s.cons[a]]
        R = [s.edge(a, k, j, mode[a], var.get(a, (1, ("r1", 1, 0))), var.get(k, (1, ("x", 1, 0)))[0]) for k, j in s.cons[a]]
        if a in s.thru: return R
        m = max(R, key=lambda b: b["b"] * 1000 + b["n"])
        if wcol.lanes(s.L[a]):   # 8 rows are written at once: a whole number of groups, room for the reader's rows and the next group
            L_ = wcol.lanes(s.L[a]); q = max(2 * L_, up(max(b["need"] for b in R) + L_, L_) * L_); m = dict(m, n=q, b=q * (m["S"] // BLK) if m["f"] == "row" else up(q * m["S"], BLK))
        return [dict(b, n=m["n"], b=m["b"]) for b in R]
    # ---- choices
    @fastmemo.options
    def options(s, k, mode, var):
        """[(cycles, nsc, variant)] the library can write, best per number of subclusters"""
        x = s.L[k]; I, O = s.bufs(k, mode, {**var, k: (1, ("r1", 1, 0))}); best = {}; bad = collections.Counter(); key = (k, tuple((b["p"], b["f"], b["n"] > 1) for b in I), mode[k])
        if key in s.memo: return s.memo[key]
        if any(b["n"] == 255 and b["need"] > 255 for b in I + O) or any(b["b"] > 24 for b in I) or any(b["b"] > 23 for b in O):   # wiring: one aligner / input port reaches 24 blocks in a row, an activation unit 23
            r = [], "a buffer would need too much memory"; s.memo[key] = r; return r
        for cy, n, v in sorted(LY.variants(x), key=lambda z: (z[1], z[0])):
            if any(q[0] <= cy for m, q in best.items() if m <= n): continue   # cy = lower bound
            I, O = s.bufs(k, mode, {**var, k: (n, v)}); c, w = LY.cost(x, I, O, n, v)
            if not w and x.op == "conv" and I and O and k not in s.comp and x.inp[0] not in s.comp and (nb := LY.l3blocks(x, n, v)): w = l3reach.why(n, nb, I[0]["b"], min(b["b"] for b in O))   # weight blocks + rings beyond the reach of the units: never a legal placement, whatever else stands there -> other form or pieces (legal.ways) instead of a long search
            if not w and x.op == "conv" and k in s.leaf and s.glue[s.leaf[k]].axis == "c" and LY.stride(x, False, n, v) // up(x.wo, cols(x)) > up(x.o, cols(x)) * cols(x): w = "units x groups write more channels than the piece has, into the block of the next piece"   # RULES 239
            if w: bad[w] += 1
            elif not any(q[0] <= c for m, q in best.items() if m <= n): best[n] = (c, n, v)
        r = [best[n] for n in sorted(best)], ("; ".join(z for z, _ in bad.most_common(3)) if bad else "its weights do not fit into 8 subclusters"); s.memo[key] = r; return r
    wn = .2   # price of a subcluster in the choice of the buffer mode
    def modes(s):
        """modes_ with a retry: a layer the library cannot write is replaced by another exact form (legal.ways)"""
        for _ in range(60):
            try: return s.modes_()
            except Unsupported as e:
                k = getattr(e, "layer", None); x = s.net.L.get(k); w = legal.ways(x) if x else []; now = s.want.get(k)
                if x and "__" in k and k not in s.want and k.split("__")[0] in s.net0.L and isinstance(s.want.get(k.split("__")[0], 1), int) and x.op == "conv" and len(x.inp) == 1 and k.split("__")[1][0] == "s": k = k.split("__")[0]; w = legal.ways(s.net0.L[k]); now = s.want.get(k, max(int(a.split("__s")[1]) for a in s.net.L if a.startswith(k + "__s")) + 1)
                w = [z for z in w if now is None or isinstance(z, int) and isinstance(now, int) and z > now or isinstance(z, str) and isinstance(now, str) and z.startswith("cut") and (not now.startswith("cut") or int(z[3:]) > int(now[3:]))]
                kb = (k or "").split("__")[0]; nb = s.want.get(kb)   # an unfused conv the library cannot write: more pieces
                if isinstance(nb, str) and nb.startswith("unfuse") and s.net0.L[kb].op == "conv" and x.op == "conv":
                    p = int(nb[6:] or 1) * 2; k = kb; w = [f"unfuse{p}"] if p <= 32 and s.net0.L[kb].o // p >= 8 else []
                if x and x.op == "conv" and re.search(r"__[ifrdp]\d*__s\d+$", k):   # piece of a copy layer: more pieces
                    kp = k.rsplit("__s", 1)[0]; np_ = sum(z.startswith(kp + "__s") for z in s.net.L); p = max(s.want.get(kp, 1) if isinstance(s.want.get(kp, 1), int) else 1, np_); k = kp; w = [z for z in (2, 3, 4, 6, 8, 12, 16, 24, 32) if z > p]
                b0 = (k or "").split("__")[0]; y = s.net0.L.get(b0)
                if not w and y is not None and y.op in ("conv", "dw") and (getattr(y, "geo", None) or getattr(y, "geo0", None)) and y.s == y.sw in (1, 2) and not s.want.get(b0 + ":calc") and not str(s.want.get(b0, '')).startswith('lane'):   # no learned program fits (stock has none for outputs of one row at stride 2): this layer is calculated (RULES 103.122)
                    s.log(f"layer {b0}: calculated window ({str(e)[:240]})"); s.__init__(s.net0, s.log, {**{a: z for a, z in s.want.items() if a.split("__")[0].split(":")[0] != b0}, b0 + ":calc": 1})
                    if s.why: raise Unsupported("; ".join(s.why))
                    continue
                if not w: raise
                s.__init__(s.net0, s.log, {**s.want, k: w[0]})
                if s.why: raise Unsupported("; ".join(s.why))
        raise Unsupported("no writable form of the net found")
    def modes_(s):
        """buffer mode of every layer output such that the library can write every layer (backtracking in layer order)"""
        K = list(s.L); G = {k: k for k in [*K, *s.glue]}; root = lambda k: k if G[k] == k else root(G[k]); full = set()
        for k, x in s.L.items():   # all inputs of a layer have the same mode; some must be full rows
            for a in x.inp[1:]: G[root(a)] = root(x.inp[0])
        for k, x in s.L.items():
            if x.op == "input_layer" or any(s.net.L[q].op in ("output_layer", "ew_add", *se.OPS) for q, _ in s.cons[k]): full.add(root(k))
        mode = {g: (False, "cons") for g in s.glue}; var = {}; s.memo = {}; s.sigs = {}; s.ar_ = {}; best = [0, None]; cnt = [0]; lim = [400]; dom = {k: list(MODES) for k in K} | {k: [(False, "cons")] for k in [*s.glue, *s.leaf]}
        R_ = {k: root(k) for k in G}; same = collections.defaultdict(list); [same[R_[a]].append((n, a)) for n, a in enumerate(K)]; gl = {R_[g] for g in s.glue}
        def rec(i):
            cnt[0] += 1
            if i == len(K): return True
            if cnt[0] > lim[0]: return False
            k = K[i]; x = s.L[k]; C_ = []; why = None
            for m in dom[k]:
                if m[0] and (R_[k] in full or R_[k] in gl) or any(n < i and a in mode and mode[a][0] != m[0] for n, a in same[R_[k]]): continue   # strips go neither to the host nor into an add (never in stock files, wrong on the chip)
                mode[k] = m
                if x.op == "input_layer":
                    if not m[0]: C_.append((MODES.index(m), m))   # the host always sends full rows (strips time out on the chip)
                    continue
                o, w = s.options(k, mode, var); why = why or w
                if o: C_.append((min(z[0] * (1 + z[1] * s.wn) for z in o) * (1 + .05 * MODES.index(m)), m))
            if not C_ and i >= best[0]: best[:] = [i, f"layer {k} ({x.op} {x.k}x{x.k} stride {x.s}, {x.h}x{x.w}x{x.c} -> {x.o}): {why}"]
            for _, m in sorted(C_, key=lambda z: z[0]):
                mode[k] = m
                if rec(i + 1): return True
            mode.pop(k, None); return False   # (glued tensors keep their fixed mode)
        def narrow():
            """arc consistency: a mode of a buffer stays only while every layer around it can be written with some modes of its other buffers. Returns the layer that has nothing left, or None"""
            for k in K:
                if root(k) in full: dom[k] = [m for m in dom[k] if not m[0]]
            ok = {}; ch = True
            def can(k, mi, mo):
                q = (k, mi, mo)
                if q not in ok: M = dict(zip(s.L[k].inp, mi)); M[k] = mo; o, w = s.options(k, M, var); ok[q] = bool(o); (o or why_.setdefault(k, w))
                return ok[q]
            why_ = {}
            while ch:
                ch = False
                for k in K:
                    x = s.L[k]
                    if x.op == "input_layer": continue
                    inp = list(dict.fromkeys(x.inp)); C_ = [c for c in itertools.product(*[dom[a] for a in inp]) if len({m[0] for m in c}) == 1]; use = {a: set() for a in inp}; left = []
                    for mo in dom[k]:
                        g = [c for c in C_ if can(k, c, mo)]
                        if g: left.append(mo); [use[a].add(m) for c in g for a, m in zip(inp, c)]
                    for a, z in [(k, left)] + [(a, [m for m in dom[a] if m in use[a]]) for a in inp]:
                        if len(z) < len(dom[a]): dom[a] = z; ch = True
                        if not z: return k, why_.get(k)
            return None
        found = rec(0)
        if not found:   # the quick search ran out of steps, or stopped at a layer that only suffers from an earlier choice
            z = narrow()
            if z: x = s.L[z[0]]; best[:] = [K.index(z[0]), f"layer {z[0]} ({x.op} {x.k}x{x.k} stride {x.s}, {x.h}x{x.w}x{x.c} -> {x.o}): {z[1]}"]
            else: mode.clear(); mode.update({g: (False, "cons") for g in s.glue}); best[:] = [0, None]; cnt[0] = 0; lim[0] = 20000; found = rec(0)
        if not found and best[1]:   # with a full rows -> full rows form of every layer the net always has a solution: the layer to rewrite is one without that form, not the one where the search stopped
            FF = [m for m in MODES if not m[0]]; lack = []; why_ = {}
            for k in K:
                x = s.L[k]
                if x.op == "input_layer": continue
                r = [s.options(k, {**{a: mi for a in x.inp}, k: mo}, var) for mi in FF for mo in FF]
                if not any(o for o, _ in r): lack.append(k); why_[k] = r[0][1]
            k = K[best[0]]
            if lack and k not in lack:
                near = [z for z in lack if z in s.L[k].inp or k in s.L[z].inp or set(s.L[z].inp) & set(s.L[k].inp)]; z = (near or lack)[-1]; x = s.L[z]; best[:] = [K.index(z), f"layer {z} ({x.op} {x.k}x{x.k} stride {x.s}, {x.h}x{x.w}x{x.c} -> {x.o}): {why_[z]}"]
        if not found: e = Unsupported(best[1] or "no buffer mode found"); e.layer = K[best[0]] if best[1] else None; raise e
        return mode
    def alloc(s, mode, budget):
        """subclusters: start with the cheapest legal layout, speed up the slowest layer while the budget lasts"""
        s.sigs = {}; s.ar_ = {}
        opt = {k: s.options(k, mode, {})[0] for k, x in s.L.items() if x.op != "input_layer"}; cur = {k: 0 for k in opt}
        while 1:
            used = sum(opt[k][i][1] for k, i in cur.items()); w = max(cur, key=lambda k: opt[k][cur[k]][0]); s.bottleneck = w, opt[w][cur[w]][0]
            if cur[w] + 1 >= len(opt[w]) or used - opt[w][cur[w]][1] + opt[w][cur[w] + 1][1] > budget: break
            cur[w] += 1
        if SLACK:   # a layer that waits for a memory block loses nothing while it has time to spare (RULES 305): the others stay clearly below the slowest one
            T = s.bottleneck[1]
            for w in sorted(cur, key=lambda k: -opt[k][cur[k]][0]):
                i = cur[w]
                if opt[w][i][0] > SLACK * T and i + 1 < len(opt[w]) and used - opt[w][i][1] + opt[w][i + 1][1] <= budget: used += opt[w][i + 1][1] - opt[w][i][1]; cur[w] += 1
        return {k: opt[k][i][1:] for k, i in cur.items()}
    # ---- graph
    def graph(s, mode, var, cl):
        """units and wires per cluster. nodes[c] = [(type, key)], edges[c] = [(a, b, kind)]"""
        N = collections.defaultdict(list); E = collections.defaultdict(list); s.nets = []; s.ports = []
        def node(c, t, key): N[c].append((t, key)); return len(N[c]) - 1
        unit = {}
        for k, x in s.L.items():
            if x.op == "input_layer": continue
            c = cl[k]; n = var[k][0]; nia = 2 if var[k][1][0] == "ia2" else 1; u = dict(L=node(c, "LAYER", k), IA=[node(c, "IALIGNER", (k, i)) for i in range(nia)], APU=[node(c, "APU", (k, 0))], SC=[node(c, "SUBCLUSTER", (k, i)) for i in range(n)]); unit[k] = u
            if x.op in ("ew_add", "esub"):
                if 16 * up(x.o, 8) * 8 > 0x8000: raise Unsupported(f"layer {k}: add with more than 2048 channels")
                u["WB"] = node(c, "MEMORY", ("wb", k)); E[c] += [(u["L"], u["WB"], "WEIG"), (u["SC"][0], u["WB"], "WEIG")]
            if LY.l3room(x, *var[k]):   # overflow weights: one block per subcluster
                nb = LY.l3blocks(x, *var[k]); u["W3"] = [node(c, "MEMORY", ("w3", k, i)) for i in range(n * nb)]; W3 = u["W3"]; E[c] += [(u["SC"][i // nb], m, "WEIG") for i, m in enumerate(W3)] + [(u["L"], m, "WEIG") for m in W3] + [(W3[i], W3[i + 1], "WEIG") for i in range(len(W3) - 1) if (i + 1) % nb]
            E[c] += [(u["L"], a, "LAYE") for a in u["IA"] + u["APU"] + u["SC"]] + [(u["IA"][i // (n // len(u["IA"]))], a, "READ") for i, a in enumerate(u["SC"])] + [(a, u["APU"][0], "READ") for a in u["SC"]]
        s.gm = collections.defaultdict(list)   # reader input -> blocks of the pieces of a glued tensor
        def mem(c, key, b):
            b, q = (b.get("q", b["b"]), "q" in b); m = [node(c, "MEMORY", key + (i,)) for i in range(b)]
            E[c].extend((p, r, "READ") for p, r in zip(m, m[1:]))
            if q: s.gm[key[2:]].append((s.net.L[key[1]].name, m))
            return m
        s.unit = unit; s.conin = collections.defaultdict(list); s.conout = collections.defaultdict(list); npt = collections.Counter()
        def feed(c, m, k, j):
            u = unit[k]
            if s.L[k].op in mm.OPS and j == 1:
                nb = len(m) // len(u["SC"])
                E[c].extend([(u["L"], z, "WEIG") for z in m] + [(u["SC"][i // nb], z, "WEIG") for i, z in enumerate(m)] + [(m[i], m[i + 1], "WEIG") for i in range(len(m) - 1) if (i + 1) % nb]); return
            if s.L[k].op == "mred" and j == 1: E[c].extend([(z, q, "WEIG") for q in m for z in [u["L"]] + u["SC"]] + [(p, q, "WEIG") for p, q in zip(m, m[1:])]); return   # second factor of a 16-bit product: read through the weight port
            E[c].extend([(q, z, "READ") for q in m for z in [u["L"]] + u["IA"]])
        for a, x in s.L.items():
            R = s.ring(a, mode, var); src = None; outp = {}
            for (k, j), b in zip(s.cons[a], R):
                y = s.net.L[k]; tc = None if y.op == "output_layer" else cl[k]; h = hold(y, j=j)
                if x.op == "input_layer":
                    if src and s.ports[src[0]]["cl"] == tc and len(s.ports[src[0]]["to"]) < 2: pi = src[0]
                    else: pi = len(s.ports); src = (pi,); s.ports.append(dict(t="IN", cl=tc, node=node(tc, "INPUT", pi), a=a, to=[], b=b, net=("S", s.mc["ins"][a] % 4, 0x22 + s.mc["ins"][a] // 4) if s.mc else ("H", 0), cr=255)); npt[tc] += 1
                    P = s.ports[pi]; m = mem(tc, ("in", a, k, j), b); E[tc].extend((P["node"], q, "READ") for q in m); E[tc].append((P["node"], unit[k]["L"], "TRIG")); feed(tc, m, k, j); P["to"].append((k, j)); P["cr"] = min(P["cr"], b["n"] - h); s.conin[k].append((j, m[0])); continue
                c = cl[a]; u = unit[a]
                if tc == c and a not in s.thru: m = mem(c, ("buf", a, k, j), b); E[c].extend([(z, q, "READ") for q in m for z in [u["L"]] + u["APU"]]); E[c].append((u["L"], unit[k]["L"], "TRIG")); feed(c, m, k, j); s.conout[a].append((b["n"], m[0], "L", k, b["p"])); s.conin[k].append((j, m[0])); continue
                # other cluster or host: buffer -> output port -> hub -> input port -> buffer
                ob = s.small(a, mode, var) if a in s.thru else b
                if "o" not in outp: m = mem(c, ("out", a, None), ob); po = node(c, "OUTPUT", len(s.ports)); outp["o"] = len(s.ports); s.ports.append(dict(t="OUT", cl=c, node=po, a=a, b=ob, dst=[], host=False)); E[c].extend([(z, q, "READ") for q in m for z in [u["L"]] + u["APU"]] + [(q, po, "READ") for q in m]); E[c].append((u["L"], po, "TRIG")); s.conout[a].append((ob["n"], m[0], "OUT"))
                P = s.ports[outp["o"]]
                if tc is None: P["host"] = P["host"] or not (s.mc and not s.mc["outs"][k][1]); P["dst"].append(("F" if s.mc["outs"][k][2] else ("D", s.mc["outs"][k][0])) if s.mc else "F" if hefnew.single(s.outs()) else s.outnet(k)); continue   # one port for the host and for a later context: it moves the channel count the host gets, both file headers say so (mc.cut, raw). The last destination decided before: 13 channels = 64 words moved, 52 in the header, the stream stood still
                l4_tag = s.l4edges.get((a, k, j))
                pi = next((i for i in P["dst"] if isinstance(i, int) and s.ports[i]["cl"] == tc and len(s.ports[i]["to"]) < 2 and s.ports[i]["b"]["n"] == b["n"] and b.get("nsc", 1) == 1 and s.ports[i]["b"].get("nsc", 1) == 1 and s.ports[i].get("l4") == l4_tag and l4_tag is None), None)
                if pi is None: pi = len(s.ports); s.ports.append(dict(t="IN", cl=tc, node=node(tc, "INPUT", pi), a=a, to=[], b=b, net=None, cr=255, l4=l4_tag)); P["dst"].append(pi)
                Q = s.ports[pi]; m = mem(tc, ("in", a, k, j), b); E[tc].extend((Q["node"], q, "READ") for q in m); E[tc].append((Q["node"], unit[k]["L"], "TRIG")); feed(tc, m, k, j); Q["to"].append((k, j)); Q["cr"] = min(Q["cr"], b["n"] - h); s.conin[k].append((j, m[0]))
        for (k, j), z in ((q, z) for q, z in s.gm.items() if q[0] is not None and s.L[q[0]].inp[q[1]] in s.glue):   # pieces of a glued tensor lie one behind the other
            o = s.glue[s.L[k].inp[j]].inp; z = sorted(z, key=lambda v: o.index(v[0])); E[cl[k]].extend((a[1][-1], b[1][0], "READ") for a, b in zip(z, z[1:])); s.conin[k] = [v for v in s.conin[k] if v[0] != j] + [(j, z[0][1][0])]
            if [v[0] for v in z] != [o[i] for i in s.parts(k, j)]: raise Unsupported(f"layer {k}: pieces of its input are missing")
        for k, x in s.L.items():
            if twin(x): s.conin[k] = [(0, s.conin[k][0][1]), (1, s.conin[k][0][1])]
        return N, E
    def farhold(s, a, CT):
        """rows of the output port's ring which must stay free: the most any reader in another cluster holds back (dws_s_8 conv1__w1: 0..2 rows fewer wrong from frame 4 on, 3 = k and more exact)"""
        return max([hold(s.L[k], CT[k]["L"], P["b"]["p"], j) for P in s.ports if P["t"] == "IN" and P["a"] == a for k, j in P["to"]], default=0)
    def outs(s): return [(2 if s.net.L[a].bits.endswith("a16") else 1, s.net.L[a].o, hefnew.rowbytes(dict(shape=(s.net.L[a].ho, s.net.L[a].wo, s.net.L[a].o), bytes=2 if s.net.L[a].bits.endswith("a16") else 1)) > 0xffff) for a in s.net.outputs]
    def outnet(s, k):
        k, f = hefnew.plan(s.outs(), s.net.L[s.net.inputs[0]].o)[s.net.outputs.index(k)]; return ("P", *f) if isinstance(f, (tuple, list)) else ("F" if f else "D", k)
    def place(s, N, E, seconds=60, workers=8, seed=1, fix=None):
        Q = {}
        if os.environ.get("OWN_MFIX"):   # tests: units by hand, {"buf/conv1/conv2/0/0": block, "SUBCLUSTER/conv1/0": unit}
            z = json.loads(os.environ["OWN_MFIX"]); fix = {c: {i: v for i, (t, k) in enumerate(N[c]) for r, v in z.items() if r in ("/".join(map(str, k)) if isinstance(k, tuple) else str(k), t + "/" + ("/".join(map(str, k)) if isinstance(k, tuple) else str(k)))} for c in N}
        for c in N:
            g = [[z for z in s.unit[k]["SC"]] for k in s.unit if s.cl[k] == c]; Q[c] = dict(nodes=[t for t, _ in N[c]], edges=sorted({(a, b) for a, b, _ in E[c]}), order=g, fix=(fix or {}).get(c, {}))
        if os.environ.get("OWN_WIDE", "1") != "0" and not s.mc and hasattr(s, "bottleneck"):
            W_ = {}
            for P in s.ports:
                y = s.L.get(P["a"])
                if y is None or (y.op == "input_layer" or P.get("host")) and not (WIDEIN and y.op == "input_layer" and P["t"] == "IN") or P["cl"] not in Q or P["t"] == "OUT" and any(not isinstance(d, int) for d in P["dst"]): continue
                if wsteps(y) > s.bottleneck[1] * 1.005: Q[P["cl"]].setdefault("lone", []).append(P["node"]); W_[P["cl"], P["node"]] = wsteps(y)
            for c in Q:
                if Q[c].get("lone"): Q[c]["lone"].sort(key=lambda i: -W_[c, i])   # heaviest first
        done = {}; big_ = getattr(s, "tries", 0)
        if big_:   # large nets: a cluster that was solved before is not solved again
            key = {c: json.dumps([q["nodes"], q["edges"], q["order"]] + ([q["lone"]] if q.get("lone") else [])) for c, q in Q.items()}
            for c in sorted(Q, key=lambda c: PLACED.get(key[c], (1,))[0] is not None):   # known impossible ones first
                if key[c] in PLACED:
                    v, w = PLACED[key[c]]
                    if v is None: e = Unsupported(f"cluster {c}: {w}"); e.cluster = c; raise e
                    done[c] = v
            Q = {c: q for c, q in Q.items() if c not in done}
            if not Q: return done
        # every cluster in its OWN process: the solver library destroys its memory when it solves one model after the other (12 of 24 runs crashed, 0 of 100 alone; RULES 103.154)
        order = sorted(Q, key=lambda c: (-len(Q[c]["nodes"]), str(c))); live = {}; stop = threading.Event()
        def solve(c):
            if Q[c].get("lone"):   # heavy streams with free neighbour ports first (RULES 265); without that wish if it does not fit
                while Q[c].get("lone"):
                    t_=time.time(); r = solve_(c)
                    s.log('LONE cluster',c,[N[c][i][1] for i in Q[c]['lone']],r[1] or 'placed',round(time.time()-t_,1),'s ports',sum(t in ('OUTPUT',) for t in Q[c]['nodes']),sum(t in ('INPUT',) for t in Q[c]['nodes']))
                    if r[0] is not None or stop.is_set(): return r
                    Q[c] = {**Q[c], "lone": Q[c]["lone"][:-1]}   # the lightest one goes without
                Q[c] = {k: v for k, v in Q[c].items() if k != "lone"}
            return solve_(c)
        def solve_(c):
            """answer of one cluster: a question has one answer (fixed start value, limit in solver steps), so it is kept for the next plan and the next compile (store.py)"""
            for sd in (seed,) * 4 + (seed + 1, seed + 2):   # a crash says nothing about the hardware: the same question again
                if stop.is_set(): return None, "skipped"
                q = json.dumps(dict(clusters={c: Q[c]}, seconds=seconds, workers=workers, seed=sd)); h = hashlib.blake2b(json.dumps([Q[c], seconds, workers, sd]).encode(), digest_size=16).hexdigest(); t = KEPT.get(h)
                if t: return tuple(json.loads(t))
                if os.environ.get("OWN_CPP_PLACER", "1") != "0" and "costw" not in Q[c] and os.path.exists(H8PLACER):
                    p = live[c] = subprocess.Popen([H8PLACER, HERE + "/wiring_hailo8.json", "--budget-ms", os.environ.get("OWN_PMS", "2500"), "--threads", "4"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); o, _ = p.communicate(q)
                    if not p.returncode and o.strip():
                        r = json.loads(o)[str(c)]
                        if r[0] is not None:
                            KEPT.put(h, json.dumps(r)); return tuple(r)
                        if r[1] == "no legal placement" or os.environ.get("OWN_PROVE", "0") != "1": KEPT.put(h, json.dumps(r)); return tuple(r)   # every solvable question so far took the C++ search under 5 ms of its 1,500; OWN_PROVE=1 asks CP-SAT for the proof, 10 to 20 s each
                t = time.time(); p = live[c] = subprocess.Popen(["nice", OR, HERE + "/placer.py"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); o, e = p.communicate(q)
                if not p.returncode:
                    r = json.loads(o)[str(c)]
                    if time.time() - t < 30 * seconds: KEPT.put(h, json.dumps(r))   # not when the clock, not the step limit, may have ended it
                    return tuple(r)
                if stop.is_set(): return None, "skipped"
                s.log(f"placement solver stopped with code {p.returncode} (cluster {c}, start value {sd})")
            raise RuntimeError("the placement solver crashed: " + e[-200:].strip())
        R_ = {}; bad = False
        with cf.ThreadPoolExecutor(max(1, int(os.environ.get("OWN_PLACE", 4)))) as pool:   # clusters do not depend on each other: several at a time; judged in the old order (fullest first, nothing more after the first failure)
            F = {c: pool.submit(solve, c) for c in order}
            try:
                for c in order:
                    R_[str(c)] = (None, "skipped") if bad else F[c].result()
                    if R_[str(c)][0] is None and not bad: bad = True; stop.set(); [f.cancel() for f in F.values()]; [p.kill() for p in list(live.values()) if p.poll() is None]
            except BaseException: stop.set(); [f.cancel() for f in F.values()]; [p.kill() for p in list(live.values()) if p.poll() is None]; raise
        R_ = {str(c): R_[str(c)] for c in sorted(Q, key=lambda c: (R_[str(c)][1] == "skipped", int(c)))}; out = dict(done)
        if big_: PLACED.update({key[int(c)]: z for c, z in R_.items() if z[1] != "skipped"})
        for c, (v, w) in R_.items():
            if v is None and w != "skipped": e = Unsupported(f"cluster {c}: {w}"); e.cluster = int(c); raise e
            out[int(c)] = v
        return out
    # ---- contents
    def emit(s, N, E, PL, mode, var, bad=None):
        T = dict(LAYER="L", IALIGNER="IA", APU="APU", SUBCLUSTER="SC", MEMORY="M", INPUT="IN", OUTPUT="OUT"); K = {}; s.map = {}
        CT = {}
        for k in s.unit:
            s.now = k; I, O = s.bufs(k, mode, var); x = s.L[k]; q = CT[k] = LY.content(x, I, O, *var[k])
            law(x, q, I); border(x, q); netlaw.note(x, q)
            for j, a in enumerate(x.inp):   # glued input: the read table sees the common layout of the pieces
                if q["L"].get(0x8000 + 0x1000 * j) and q["L"][0x8000 + 0x1000 * j][0] is None and "x0" in q: q["L"][0x8000 + 0x1000 * j][0] = q["x0"][j]   # conv with a second input: its start words come separately
                cr = getattr(x, "crop", None) if j == 0 else None
                if cr and a not in s.comp: t = 0x8000; q["L"][t] = glue.remap(q["L"][t], up(x.w, 4), I[j]["S"], dict(sx=1, sc=cr[1], sr=I[j]["real"]), x0=-cr[0])
                elif cr: G = s.glay(a, var); q["L"][0x8000] = glue.remap(q["L"][0x8000], up(x.w, 4), I[j]["S"], G, x0=-cr[0])
                elif a in s.comp:
                    G = s.glay(a, var); n0 = s.offs(s.glue[a])[s.parts(k, j)[0]] if a in s.glue else 0; t = rtab(x, j); q["L"][t] = glue.remap(q["L"][t], G["V"], I[j]["S"], G, x0=n0 if G["axis"] == "w" else 0, c0=(n0 if G["axis"] == "c" else 0) - (coff(x, j) or 0))
                elif coff(x, j) is not None:
                    t = rtab(x, j); W = chw(s.net.L[a])
                    if I[j].get("real", I[j]["S"]) != I[j]["S"]: q["L"][t] = glue.remap(q["L"][t], W, I[j]["S"], dict(sx=1, sc=W, sr=I[j]["real"]))
                    q["L"][t][0] = (q["L"][t][0] or 0) + coff(x, j) * (1 if I[j]["p"] else W) & 0x1ffff
                else: continue
                if x.op == "mred": continue
                z = [q["L"][0x8000 + 0x1000 * i][0] or 0 for i in range(len(x.inp))]
                if len(z) > 1: q["x0"] = tuple(z[i] if i == j else v for i, v in enumerate(q.get("x0", (0, 0))))
            if k in s.leaf: G = s.glay(k, var); q["L"][0xa000] = glue.remap(q["L"][0xa000], chw(x) if G["axis"] == "c" else up(x.wo, cols(x)), O[0]["S"], G, size=chn(x, cols(x)) if G["axis"] == "c" else None)
        for k in s.unit:
            x = s.L[k]; n = var[k][0]
            if x.op == "mmq" and n > 1 and (pad := up(x.h, n) * n - x.h) > 0:
                mm.pad_k(CT[x.inp[1]], pad)
        for c in N:
            ix = PL[c]; ty = [T[t] for t, _ in N[c]]; U = {k: set() for k in T.values()}; [U[t].add(i) for t, i in zip(ty, ix)]; ED = collections.defaultdict(list)
            for a, b, kd in E[c]:
                e = (ix[a], ix[b]); z = ED[ty[a], ty[b], kd]
                if e not in z: z.append(e)
            X = {}; wb = {}
            for k, u in s.unit.items():
                if s.cl[k] != c: continue
                s.now = k; x = s.L[k]; n, v = var[k]; q = CT[k]; l = ix[u["L"]]; t = {a: [0 if z is None else z for z in w] for a, w in q["L"].items()}; tw = twin(x); nin = 1 if tw else sum(len(s.parts(k, j)) if a in s.glue else 1 for j, a in enumerate(x.inp)); s.map[k] = (c, l)
                cr = [0] * 50; H = t[0]
                if x.op in NOW: H[37:37 + nin] = [I_["n"] for I_ in s.bufs(k, mode, var)[0]][:nin] if x.op in ("resize", "d2s") and nin == len(x.inp) and os.environ.get("OLD37") != "1" else [2] * nin   # stock: resize and depth to space have the rows of their input ring here (449 of 449), pooling and add 2. With 2 a ring that comes from another cluster was overwritten as soon as it was full (RULES 103.87)
                # credits in the order of the crossbar's connection list: other layers first, then the output port
                # (xbar.emit numbers them by the kind of wire that comes first in the cluster: normally layers, but the port when the first layer of the cluster sends through a port. The words were swapped then: a 3x3 reader lost its held rows, dense_l_mix wrong, RULES 101)
                wo = list(dict.fromkeys((B_, b) for (A, B_, z), v in ED.items() if z == "TRIG" and A == "L" for a, b in v if a == l)); me = lambda z: ("L", ix[s.unit[z[3]]["L"]]) if z[2] == "L" else ("OUT", next(ix[P["node"]] for P in s.ports if P["t"] == "OUT" and P["a"] == k))
                co = sorted([z for z in s.conout[k] if z[2] == "L"] + [z for z in s.conout[k] if z[2] == "OUT"], key=lambda z: wo.index(me(z)))
                if OLDCR: co = [z for z in co if z[2] == "L"] + [z for z in co if z[2] == "OUT"]
                elif co and co != [z for z in s.conout[k] if z[2] == "L"] + [z for z in s.conout[k] if z[2] == "OUT"]: s.log(f"credits of {k}: order {[z[2:4] for z in co]}")
                H[25] = sum(1 << nin + j for j in range(len(co)))   # one bit per connection: several consumers behind ONE output port are one connection
                for j, z in enumerate(co): H[37 + nin + j] = z[0] - (hold(s.L[z[3]], CT[z[3]]["L"], z[4]) if z[2] == "L" else 0 if k in s.thru else s.farhold(k, CT)) - CRD.get((k, z[3] if len(z) > 3 else ""), 0) - (wcol.lanes(s.L[k]) - 1 if wcol.lanes(s.L[k]) else 0)   # row lanes write 8 rows at once and a wait only tests for ONE free row (RULES 169): with 7 credits less, one credit = 8 free rows
                if any(H[37 + nin + j] < 1 for j in range(len(co))): raise Unsupported(f"layer {k}: output ring shorter than the rows its reader holds back")   # 0 = the chip waits for ever, below 0 = no such word
                if os.environ.get("HDR") and x.op in ("concat", "maxpool"): print("HDR", k, x.op, nin, len(co), [(i, hex(w)) for i, w in enumerate(H[:48]) if w], file=sys.stderr)
                if nin > len(x.inp): H[5] = (1 << nin) - 1
                if tw: H[5] = 1   # one signal wire between two controllers: a layer that reads one buffer through two read tables waits for ONE signal
                os.environ.get('CONN_LOG') and open(os.environ['CONN_LOG'], 'a').write(f'{k} {x.op} {nin} {len(s.conout[k])}\n')
                if nin + len(s.conout[k]) > 8: raise Unsupported(f"layer {k}: more than 8 connections")
                for P in s.ports:   # an input that comes in p pieces per row gives p marks per row: this reader waits for and uses p marks (word 9 + number of the connection; stock 1040004 for p = 4)
                    if s.pieces(P) > 1 and any(z == k for z, _ in P["to"]):
                        con = list(dict.fromkeys((A, a) for (A, B_, z), v in ED.items() if z == "TRIG" and B_ == "L" for a, b in v if b == l)); w = 9 + con.index(("IN", ix[P["node"]])); p_ = s.pieces(P); H[w] = H[w] & 0xff000000 | (H[w] >> 16 & 255) * p_ << 16 | (H[w] & 0xffff) * p_
                if x.op in mm.OPS:   # which trigger belongs to the data and which to the weights
                    con = list(dict.fromkeys((A, a) for (A, B_, z), v in ED.items() if z == "TRIG" and B_ == "L" for a, b in v if b == l)); pn = [next(ix[P["node"]] if P["t"] == "IN" else None for P in s.ports if P["t"] == "IN" and P["cl"] == c and (k, j) in P["to"]) if any((k, j) in P["to"] for P in s.ports if P["t"] == "IN") else None for j in (0, 1)]
                    q1 = con.index(("IN", pn[1])); H[5], H[6] = 1 << 1 - q1, 1 << q1; assert len(con) == 2
                elif len(x.inp) > 1 and x.op != "mred":
                    import xbar; ia = ix[u["IA"][0]]; M = {j: ix[m] for j, m in s.conin[k]}; rk = {j: xbar.rank("M", "IA", m, ia) for j, m in M.items()}; lo = min(rk.values()); w = q.get("offwords", (0,))
                    for j, a in enumerate((0x8000, 0x9000)[:max(nin, 1 + tw)]):
                        for z in w: t[a][z] = (rk[j] - lo) * 0x1000 + (q["x0"][j] if z == 0 and "x0" in q else 0)
                if nin > 1 and H[6] and x.op not in mm.OPS:   # conv with a second input waits for each input on its own: word 5 = signal bit of the first input, word 6 = of the second (signal numbers: order of the trigger wires, as in xbar.emit)
                    sg = [(A, a_) for (A, B, z), e in ED.items() if z == "TRIG" and B == "L" for a_, b_ in e if b_ == l]; at = [{next((A, a_) for (A, m_, z), e in ED.items() if m_ == "M" and z == "READ" and A in ("IN", "L") for a_, b_ in e if b_ == w) for w in ([ix[m[0]] for _, m in s.gm[k, j]] if s.gm.get((k, j)) else [M[j]])} for j in (0, 1)]; H[5], H[6] = [sum(1 << sg.index(z) for z in q_) for q_ in at]   # a glued input: the bits of all its pieces
                X["L", l] = t; X["LPROG", l] = q["PROG"]
                if "WB" in u: wb[ix[u["WB"]]] = q["WBLK"]
                if "W3" in u: wb.update({ix[m]: w for m, w in zip(u["W3"], q["W3"])})   # (stock numbers the subclusters by their L3 block; the crossbar tables of the edge order take care of any order)
                for a, w in zip(u["IA"], q["IA"]): X["IA", ix[a]] = w
                for a, w in zip(u["APU"], q["APU"]): X["APU", ix[a]] = w
                if any(b and len(b) > 16384 for b in q["WT"]): raise Unsupported(f"layer {k}: {max(len(b or b'') for b in q['WT'])} bytes of weights and biases in one unit, its store has 16,384")   # hardware (RULES 103.115)
                sl = max(max((w[0] >> 4 & 63) + 1, (w[0] >> 20 & 15) + 1) for w in q["SC"] if w)
                if sl > 9: raise Unsupported(f"layer {k}: a cycle of {sl} sums, a unit has 9 places for sums")   # hardware (RULES 103.119): the counter runs to 16, places 10-16 read as 0
                for a, w, b in zip(u["SC"], q["SC"], q["WT"]): X["SC", ix[a]] = w; X["WT", ix[a]] = b
            for i, P in enumerate(s.ports):
                if P["cl"] != c: continue
                b = P["b"]; x = s.net.L[P["a"]]; t = {int(a): list(w) for a, w in PORT[P["t"]].items()}; u = b["u"] if not P.get("host") else (1 if b["p"] else up(x.wo, 4 if x.bits.endswith("a16") else 8)) * x.o; d = t[0x8000]; u = u if P.get('host') or b.get('nsc', 1) > 1 or os.environ.get('OLDU') == '1' else min(u, b['S'])   # stock: a port never moves more than one row distance (10,295 of 10,295). A longer piece writes into the next place of the receiving ring, which holds an unread row as soon as the ring is full (RULES 103.87)
                if u > b['S'] and 'q' not in b and b.get('nsc', 1) == 1 and os.environ.get('OLDU') != '1': raise Unsupported(f"{P['a']}: a port row of {u} words is longer than the row distance {b['S']}")
                d[2] = u - 1; d[17] = u; d[18] = b["S"]; d[4] = b["S"] * (b["n"] - 1)
                if "q" in b: G = s.glay(P["a"], var); V = up(x.wo, cols(x)); cc = b["S"] // V; i, o = ((cc, 1), (V, G["sx"])) if G["axis"] == "w" else ((V, 1), (cc, G["sc"])); d[2] = i[0] - 1; d[3] = (o[0] - 1) * o[1]; d[17] = o[1]; d[4] = G["sr"] * (b["n"] - 1); d[18] = G["sr"]
                if P["t"] == "IN": t[0][2] = 2 ** len(P["to"]) * 1 - 1 if len(P["to"]) > 1 else 1; z = [b["n"] - hold(s.L[k], CT[k]["L"], b["p"], j, var[k][0]) for k, j in P["to"]]; t[0][11:19] = (z + [z[-1]] * 8)[:8]   # one credit word per consumer, in the order of the trigger edges (stock 60/60)
                if P["t"] == "IN" and b.get("nsc", 1) > 1:
                    yk = P["to"][0][0]; y = s.L[yk]; nsc = b["nsc"]; B_ = b["b_sc"] * BLK; d[10] = d[11] = d[12] = 2; d[16] = 1
                    if y.op == "mmq":
                        d[2] = u - 1; d[3] = 0; d[4] = (nsc - 1) * B_; d[5] = (b["n"] - 1) * b["S"]; d[17] = u; d[18] = B_; d[19] = b["S"]
                        cr = b["n"] * nsc - hold(y, CT[yk]["L"], False, 1, nsc); t[0][11:19] = [cr] * 8
                    else:
                        P_all = up(y.o // y.g, 8); P_sc = P_all // nsc; npg = u // P_all
                        d[2] = P_sc - 1; d[3] = (nsc - 1) * B_; d[4] = (npg - 1) * P_sc; d[5] = (b["n"] - 1) * b["S"]; d[17] = B_; d[18] = P_sc; d[19] = b["S"]
                        cr = b["n"] - hold(y, CT[yk]["L"], False, 1, nsc); t[0][11:19] = [cr] * 8
                p_ = s.pieces(P)   # a stream from memory with rows above 65535 bytes: p pieces per row, each with its own end mark: p marks per row, credits counted in pieces, one more loop (stock 8/8, chip 2026-12-25)
                if p_ > 1:
                    if "q" in b or d[3] or u % p_: raise Unsupported(f"{P['a']}: rows above 65535 bytes into a glued input")
                    w = u // p_; d[2] = w - 1; d[3] = (p_ - 1) * w; d[17] = w; t[0][3:3 + len(P["to"])] = [p_ << 24 | 0x10001] * len(P["to"]); t[0][11:19] = [z_ * p_ for z_ in t[0][11:19]]
                X[P["t"], ix[P["node"]]] = t
            if bad and c in bad: bad[c](X, U, ED)
            free = [m for m in range(128) if m not in wb]; ch, sq = asm.image(U, ED, X, sorted(U["L"]), free[1:]); K[c] = dict(chunks=ch, start=free[0], slots=free[1:], extra=wb, sq=sq, lcu=sorted(U["L"]), used=sorted(U["M"]))
            if KEEPIMG: K[c]["img"] = U, ED, X
        nets = [(n, [("C", P["cl"], PL[P["cl"]][P["node"]]) for P in s.ports if P["t"] == "IN" and P["net"] == n]) for n in dict.fromkeys(P["net"] for P in s.ports if P["t"] == "IN" and P["net"])]
        s.l4_reqs = {}
        for P in s.ports:
            if P["t"] == "OUT":
                src_ep = ("C", P["cl"], PL[P["cl"]][P["node"]])
                dsts = []
                for d in P["dst"]:
                    ep = ("F",) if d == "F" else d if isinstance(d, tuple) else ("C", s.ports[d]["cl"], PL[s.ports[d]["cl"]][s.ports[d]["node"]])
                    dsts.append(ep)
                    if isinstance(d, int) and s.ports[d].get("l4"):
                        s.l4_reqs[src_ep, ep] = s.ports[d]["l4"]
                nets.append((src_ep, dsts))
        return K, nets
    def conflict(s, N, E, c):
        """(layers, writers that stood elsewhere, proven): the smallest group of the layers of cluster c without a legal placement (corefind.py), else all its layers"""
        K = [k for k in s.unit if s.cl[k] == c]; lay = {i: k for k in K for z in ("L", "SC", "APU", "IA") for i in (s.unit[k][z] if isinstance(s.unit[k][z], (list, tuple)) else [s.unit[k][z]])}; r = None
        if s.glue and len(K) > 1:
            q = dict(nodes=[t for t, _ in N], edges=sorted({(a, b) for a, b, _ in E}), order=[list(s.unit[k]["SC"]) for k in K], lay=lay); h = hashlib.blake2b(json.dumps(["core", q["nodes"], q["edges"], q["order"], sorted(lay.items())]).encode(), digest_size=16).hexdigest(); t = KEPT.get(h)
            if t: r = json.loads(t)
            else:
                p = subprocess.run(["nice", OR, HERE + "/corefind.py"], input=json.dumps(q), capture_output=True, text=True); r = json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else None
                if p.returncode: s.log(f'corefind.py failed: {p.stderr.strip()[-200:]}')   # it was missing in the toolkit for a while and nobody saw it
                KEPT.put(h, json.dumps(r))
        if not r: return set(K), set(), False
        ids = {i for i, k in lay.items() if k in r}; far = {N[b][1][1] for a, b, _ in E if a in ids or b in ids for b in (a, b) if N[b][0] == "MEMORY" and N[b][1][0] == "in"}; return set(r), far & set(s.cl), True
    def near(s, var):
        """[[readers, pieces, most readers next to all the pieces]] of every glued tensor (glue.copies)"""
        D = {}
        for g, x in s.glue.items():
            for k, j in s.cons[g]:
                if s.net.L[k].op != "output_layer": D.setdefault((s.comp[g][0], tuple(x.inp[i] for i in s.parts(k, j))), []).append(k)
        return [[R, list(P), c] for (g, P), R in D.items() if len(R) > (c := glue.copies(len(P), up(sum(s.blocks(p, s.glay(g, var)) for p in P), len(P))))]   # mean of the pieces: with the smallest one (a narrow last piece) 2 readers of 3 + 3 + 3 + 1 blocks looked possible
    def arcs(s, var):
        """groups of pieces and readers of one glued buffer that can never stand in one cluster (arcs.py: counted from the wiring, no solver)"""
        R = []
        for g, x in s.glue.items():
            P = x.inp; Q = [(k, var[k][0], tuple(s.parts(k, j))) for k, j in s.cons[g] if s.net.L[k].op != "output_layer"]
            if len(P) > 1 and Q and all(p in var for p in P): L = s.glay(g, var); R += [(z, far, True) for z, far in arcs.groups([(p, var[p][0], s.blocks(p, L)) for p in P], Q)]
        return R
    def clusters(s, var, mode, cap, bad=()):
        K = [k for k, x in s.L.items() if x.op != "input_layer"]; blk = {a: max((b.get("q", b["b"]) for b in s.ring(a, mode, var)), default=0) for a in s.L}; host = s.net.inputs
        cons = {a: [None if s.net.L[k].op == "output_layer" else k for k, _ in s.cons[a]] for a in s.L}
        ex = {k: int(s.L[k].op in ("ew_add", "esub")) or var[k][0] * LY.l3blocks(s.L[k], *var[k]) for k in K}; thru = {a: (s.small(a, mode, var)["b"], {k: b["b"] for (k, _), b in zip(s.cons[a], s.ring(a, mode, var))}) for a in s.thru}
        if len(K) > 8 * cap["L"] or sum(var[k][0] for k in K) > 8 * cap["SC"]: return None
        # a port between two clusters moves one word of 8 bytes in 2 steps (chip: 256x256x128 crossing 189.9 FPS, 190.7 calculated): a tensor of more than T / 2 words is a hidden slowest layer when it crosses
        T_ = s.bottleneck[1] if hasattr(s, "bottleneck") else 0; heavy = {} if os.environ.get("OWN_LINK", "1") == "0" else {a: 2 * w for a, x in s.L.items() if x.op != "input_layer" and a not in s.thru and (w := x.ho * chw(x) * x.o) * 2 > T_ * 1.005 and any(k is not None for k in cons[a])}
        s.hvy = {re.sub(r"__f\d+$", "", a) for a in heavy if a not in s.comp}
        if getattr(s, "fewfirst", False):
            tot = lambda r: sum(k_ is not None and not re.fullmatch(re.escape(r) + r"__f\d+", str(k_)) for y in list(s.cons) if y == r or re.fullmatch(re.escape(r) + r"__f\d+", y) for k_, _ in s.cons[y])
            H = {r: 2 if tot(r) <= 4 else 3 for r in s.hvy if r in s.L and r not in s.comp and tot(r) > 2 and r + ":leaf" not in s.want}
            if H: raise Leaf("heavy streams with many readers", H, sorted(legal.NOGLUE))
        def exact(hv=(), pair=False):   # any assignment (parter.py), not only cuts of the layer order
            Q = dict(quick=QUICK, pair=pair, more=(getattr(s, "pair", 0) + 1) % 3 if pair else 0, **({"seconds": 3} if QUICK else {}), K=K, sc={k: var[k][0] for k in K}, extra=ex, blk=blk, cons=cons, host=list(host), cap=cap, groups=[[k, [s.net.L[a].inp[i] for i in s.parts(k, j)]] for k in K for j, a in enumerate(s.L[k].inp) if a in s.glue], near=s.near(var), thru=thru, heavy=sorted(hv), big=sorted(heavy), bigw=(24, 12)[getattr(s, "pair", 0) % 2], seed=max(getattr(s, "pair", 0), int(os.environ.get("OWN_SEED", 1))), bad=[[sorted(b[0]), sorted(b[1]), b[2]] for b in bad])
            if getattr(s, "tries", 0) and not pair: Q.setdefault("seconds", 4)
            r = ask(Q); s.unans = 0 if r else getattr(s, "unans", 0) + 1
            if s.unans >= 8 and getattr(s, "tries", 0): raise Unsupported("no division into clusters found")   # a planned form: the next plan is better than the same question with other limits
            return r and {k: part.ORDER[c] for k, c in r.items()}
        free = s.glue or any(str(z).endswith(":join") for z in s.want or ())   # all tensors joined: nothing glued, but the same heavy streams (RULES 314)
        if free:   # the heaviest tensors stay in one cluster, the lightest give way first (RULES 267)
            hv = sorted(heavy, key=lambda a: -heavy[a]); n = len(hv)
            if s.pair:   # every heavy stream that crosses with two ports at both ends; several divisions, the lanes between the hubs are counted only after the placement
                if not n or s.nodiv >= 3: return None   # three in a row without an answer: this allocation has none
                r = exact(pair=True); s.nodiv = 0 if r else s.nodiv + 1; return r
            for m in dict.fromkeys([n, 3 * n // 4, n // 2, n // 4, 1] if n else []):
                if m and (r := exact(hv[:m])): s.log("heavy tensors kept in one cluster", m, "of", n, hv[:m][-3:]); return r
        if free and (r := exact()): return r   # pieces read side by side; first without a heavy crossing
        r = part.split(K, {k: var[k][0] for k in K}, cons, blk, ex, host, cap, thru=thru, bad=[set(b[0]) for b in bad], words={a: 40 for a in heavy})
        if r is None and not s.glue and not bad and len(K) > 64: r = exact()   # a nearly full chip: the cut along the layer order wastes controllers at every cluster border
        return r
    def widen(s, K, nets):
        """heavy streams through two joined ports where the neighbour ports and lanes are free, the clusters in the best order for that. -> (clusters, nets, words per picture of the heaviest stream that stays single)"""
        ioblk.HEAVY[:] = []
        O_ = [P for P in s.ports if P["t"] == "OUT"]; T0 = s.bottleneck[1]; wire = lambda P: wsteps(s.L[P["a"]]); Z_ = sorted(((wire(P), n[0], P) for P, n in zip(O_, nets[len(nets) - len(O_):]) if wire(P) > T0 * 1.005 and not (os.environ.get("OWN_NOWIDE") and re.fullmatch(os.environ["OWN_NOWIDE"], P["a"]))), key=lambda z: -z[0])
        if WIDEIN: Z_ = sorted(Z_ + [(wsteps(s.L[P["a"]]), n[0], P) for P, n in ((next(P for P in s.ports if P["t"] == "IN" and s.L[P["a"]].op == "input_layer"), n) for n in nets if n[0][0] == "H") if wsteps(s.L[P["a"]]) > T0 * 1.005], key=lambda z: -z[0])
        def left(m):   # the slowest stream that stays single when cluster c stands at place m[c]
            f_ = lambda z: ("C", m[z[1]], z[2]) if z[0] == "C" else z; ioblk.HEAVY[:] = [f_(z[1]) for z in Z_]
            try: ioblk.route([(f_(a), [f_(z) for z in b]) for a, b in nets])
            except ValueError: return 1 << 60, 1 << 60
            q = [z[0] for z in Z_ if f_(z[1]) not in ioblk.WIDE]; return max(q, default=0), sum(q)
        best_ = left({c: c for c in range(8)}), {c: c for c in range(8)}
        if best_[0][0] > T0:   # lanes between the hubs are short: another order of the clusters
            for q in orders():
                m = {c: i for i, c in enumerate(q)}; v = left(m)
                if v < best_[0]: best_ = v, m
                if v[0] <= T0: break
            m = best_[1]; f_ = lambda z: ("C", m[z[1]], z[2]) if z[0] == "C" else z; nets = [(f_(a), [f_(z) for z in b]) for a, b in nets]; K = {m[c]: z for c, z in K.items()}; s.cl = {k: m[c] for k, c in s.cl.items()}; Z_ = [(w, f_(n), P) for w, n, P in Z_]
        ioblk.HEAVY[:] = [z[1] for z in Z_]
        try: ioblk.route(nets)
        except ValueError: ioblk.HEAVY[:] = []; Z_ = [(w, None, P) for w, n, P in Z_]; ioblk.route(nets)   # two lanes per heavy stream leave none for another wire: all single (fpn_s_16)
        ioblk.HEAVY[:] = [z[1] for z in Z_ if z[1] in ioblk.WIDE]
        for w_, n_, P in Z_: P["wide"] = n_ in ioblk.WIDE; s.log(f"wire of {P['a']}: {w_} steps", "two joined ports" if P["wide"] else "single port: " + ioblk.WHY.get(n_, "?") + f" {n_} -> " + str(next((b for a_, b in nets if a_ == n_), "")))
        return K, nets, max((w_ for w_, n_, P in Z_ if n_ not in ioblk.WIDE), default=0)
    def compile(s, out, *a, **k):
        """compile_all; a net with 16-bit windows that finds no room is tried once more with those windows calculated (wcol.py): one layer each instead of two movers + 1x1 convs, slower for small maps, but they fit (RULES 103.82)"""
        calc = getattr(s, "calc", False)
        try:
            with wcol.every() if calc else contextlib.nullcontext(): return s.compile_all(out, *a, **k)
        except Unsupported as e:
            if s.part or s.asked or getattr(s, "tries", 0) or a or k: raise
            w, z = wcol.helps(s.net00), cols16.helps(s.net00)   # calculated windows; column strips with and without them
            for f in ([(wcol.every,)] if w and not calc else []) + ([(cols16.on, wcol.every)] if w and z else []) + ([(cols16.on,)] if z else []):
                try:
                    with f[0](), (f[1]() if len(f) > 1 else contextlib.nullcontext()): return type(s)(s.net00, s.log).compile_all(out)
                except Unsupported: pass
            raise e
    def compile_all(s, out, *a, plan=None, strict=False, **k):
        """writes the HEF or raises Unsupported (nothing else for a net that is not covered). A net without wishes is planned first (plan.py: form and units of every layer; OWN_PLAN=0 = the plain form). A net that finds no room: big.py (more pieces, several contexts)"""
        if (plan if plan is not None else os.environ.get("OWN_PLAN", "1") == "1") and not s.want and not a and not k and not s.part:
            PL = planner()
            i = PL.fast(s.net0, out, s.log, C=type(s))
            if i: return i
        try:
            if os.environ.get("OWN_BIG") == "2" and not s.part and not getattr(s, "tries", 0) and not s.want: raise Unsupported("does not fit (not tried, OWN_BIG=2)")
            return s.fit(out, *a, strict=strict, **k)
        except Unsupported as e:
            import big
            if s.part or getattr(s, "tries", 0) or s.asked or os.environ.get("OWN_BIG") == "0" or not big.ROOM.search(str(e)): raise
            why = str(e)
        return big.compile(s.net00, out, why, s.log)
    def fit(s, out, *a, strict=False, **k):
        """fit_; when the slowest thing is a buffer whose writer waits for too many readers (RULES 305), again with fewer readers per copy (4 -> 3 -> 2): each reader then has room for a block per row. The faster file stays"""
        if s.part or a or not REFINE: return s.fit_(out, *a, strict=strict, **k)
        cy = lambda z: z["bottleneck"][1]; c = s; q = f"{out}.leaf"; w0 = dict(s.want or {}); tr = getattr(s, "tries", 0); first = None
        def make(w): d = type(s)(s.net0, s.log, w); d.tries = tr; return d
        s.fewfirst = True   # clusters() raises Leaf when streams heavier than a port have many readers
        try: i = s.fit_(out, strict=strict, **k)
        except Leaf as e:
            s.log(f"few readers per copy: {e.args[1]}"); c = make({**w0, **{g + ":join": 1 for g in e.args[2]}, **{r + ":leaf": n for r, n in e.args[1].items()}})
            try: i = c.fit_(out, strict=strict, **k)
            except (Unsupported, KeyError, RuntimeError, AssertionError) as x: s.log(f"few readers per copy: {str(x)[:90]}"); c = make(w0); i = c.fit_(out, strict=strict, **k)
        def again(c, i, leaf, text):
            try: d = make({**(c.want or {}), **{g + ":join": 1 for g in i.get("joined", ())}, **{r + ":leaf": n for r, n in leaf.items()}}); j = d.fit_(q, strict=strict, **k)
            except (Unsupported, KeyError, RuntimeError, AssertionError) as e: s.log(f"{text}: {str(e)[:80]}"); return None
            s.log(f"{text}: {cy(i)} -> {cy(j)} steps"); return (d, j) if cy(j) < cy(i) and not os.replace(q, out) else None
        readers = lambda c, r: max((len(c.cons[y]) for y in c.cons if y == r or re.fullmatch(re.escape(r) + r"__f\d+", y)), default=0)
        for _ in range(3):
            m = re.fullmatch(r"(.+?)(?:__f\d+)? \(stores\)", str(i["bottleneck"][0])); r = m and m[1]
            if not r or r not in c.L or r in c.comp or r in s.net.inputs: break
            n = min(int((c.want or {}).get(r + ":leaf", legal.FAN)), readers(c, r)) - 1
            if n < 2 or not (z := again(c, i, {r: n}, f"{r}: at most {n} readers per copy")): break
            c, i = z
        if os.path.exists(q): os.remove(q)
        return i
    def fit_(s, out, *a, strict=False, **k):
        """one context, layers as they are"""
        J = legal.joins(s.want or {}); legal.NOGLUE.clear(); legal.NOGLUE.update(J); first = None; seen = set(); on = legal.GLUE
        try:
            if s.joined: legal.GLUE = False
            while True:
                try: i = s.compile_(out, *a, **k); return dict(i, joined=sorted(legal.NOGLUE)) if isinstance(i, dict) else i
                except (KeyError, Unsupported) as e:
                    if os.environ.get("OWN_TB"): import traceback; traceback.print_exc()
                    why = f"layer {getattr(s, 'now', '?')}: {str(e).strip(chr(39))}" if isinstance(e, KeyError) else str(e)
                state = (why, legal.GLUE, tuple(sorted(legal.NOGLUE)), tuple(sorted(s.glue)))
                if state in seen: raise Unsupported(first)   # the same failure with nothing changed: some glued tensors (window pieces) stay glued whatever is asked, this went on for ever
                seen.add(state); first = first or why; q = tojoin(s, why)
                if strict and (not q or legal.NOGLUE - J): raise Unsupported(first)   # a planned form: the next plan is better than joining layers everywhere
                if not s.glue: raise Unsupported(why if legal.NOGLUE or not legal.GLUE else first)
                if q and len(legal.NOGLUE) < 40 and os.environ.get("OWN_GLUE_PART", "1") == "1": legal.NOGLUE.update(q)   # this tensor gets joining layers again
                else: legal.GLUE = False   # all of them
                s.log(f"joining layers again: {sorted(q) or 'all'} ({why[:80]})"); s.__init__(s.net0, s.log, s.want)
        finally: legal.GLUE = on
    def xlog(s, var, mode):
        import layers as LY
        R = []
        for i, P in enumerate(s.ports):
            if P["t"] != "OUT": continue
            x = s.L[P["a"]]; w = 4 if x.bits.endswith("a16") else 8; n = x.ho * -(-x.wo // w) * x.o; R.append((2 * n, n, P["a"], P["cl"], [s.ports[d]["cl"] if isinstance(d, int) else d for d in P["dst"]]))
        for i, P in enumerate(s.ports):
            if P["t"] == "IN" and s.L[P["a"]].op == "input_layer": x = s.L[P["a"]]; n = x.ho * -(-x.wo // 8) * x.o; R.append((2 * n, n, P["a"], "host", [P["cl"]]))
        for r in sorted(R, key=lambda r: -r[0])[:12]: print("XPORT steps at 1 word / 2 steps", r[0], "words", r[1], r[2], r[3], "->", r[4], flush=True)
        V = sorted(((LY.cost(s.L[k], *s.bufs(k, mode, var), *v)[0] or 0, k, v) for k, v in var.items()), reverse=True)[:6]; print("XLAYER", V, flush=True)
    def compile_(s, out, seconds=60, seed=1, bad=None, budget=None):
        t0 = time.time()
        if s.why: raise Unsupported("; ".join(s.why))
        why = "the net does not fit into 8 clusters"
        if sum(x.op != "input_layer" for x in s.L.values()) > 8 * 16: raise Unsupported(why)   # one layer unit per layer, 16 per cluster: no need to search
        mode = s.modes(); t1 = t0; last = set(); tried_ = set()
        s.thru = set(s.wthru); tried = 0; s.wasown = os.environ.get('OWN_OWNBLK', '1') == '0'
        SK = [float(z) for z in os.environ.get("OWN_SKIP", "1.5,1").split(",")] if s.extra else [1.]   # depth of the short branch before a join: 1 = the delay by rows, too little at full speed (unet_s_16 on the chip: 164 FPS, with 1.5: 262 = the slowest layer)
        for bud, far, s.skip, own in [(b, f, z, o) for f in (0, 1) for b in ([budget] if budget else (400, 340, 280, 230, 190, 150, 120, 90, 60, 30)) for z in SK for o in ((1, 2, 0) if os.environ.get('OWN_OWNBLK', '1') != '0' else (0,))]:   # own: 1 = blocks of their own for every cheap ring too, 2 = only where the slowest layers wait (a cluster may have no place for all of them: hard_se_global_8), 0 = none
            s.more = {}; s.apart = set(); s.blk = {}; s.thru = set(s.wthru); s.l4edges = {}; var = s.alloc(mode, bud)
            s.thru = s.wthru | s.over(mode, var) | {a for a, _, _ in s.l4edges}; near = set(s.thru)
            if far: s.thru = near | s.uneven(mode, var)
            if own:
                access.room(s, mode, var, own == 1)
                if os.environ.get('OWN_TUNE', '1') != '0': __import__('rowsim').tune(s, mode, var)
            elif not s.wasown: continue   # no ring needs it: the same question as before
            s.wasown = own and bool(s.more or s.apart or s.blk)
            if (repr(var), repr(sorted(s.thru)), s.skip, repr((s.more, sorted(s.apart), s.blk))) in last or far and s.thru == near: continue
            last.add((repr(var), repr(sorted(s.thru)), s.skip, repr((s.more, sorted(s.apart), s.blk)))); PL = None; bad_ = s.arcs(var) if s.glue and os.environ.get('OWN_ARCS', '1') != '0' else []
            if bad_: s.log(f'  {len(bad_)} groups that cannot share a cluster, e.g.', sorted(bad_[0][0]))
            hin = [y for y in s.L.values() if y.op == "input_layer"]; hv_ = WIDEIN and not s.mc and hin and hasattr(s, 'bottleneck') and max(map(wsteps, hin)) > s.bottleneck[1] * 1.005
            s.nodiv = 0
            trys = itertools.chain(((dict(part.CAP), q) for q in range(1, PAIRS + 1)) if PAIR and (s.glue or any(str(z).endswith(":join") for z in s.want or ())) and not QUICK and not s.part and repr(var) not in tried_ and not tried_.add(repr(var)) else (), ((c_, 0) for c_ in (z for c_ in learn(s, part.CAP, dict(part.CAP, SC=52, M=104), dict(part.CAP, L=14, SC=44, M=88, IN=7, OUT=7), dict(part.CAP, L=12, SC=38, M=76, IN=6, OUT=6), dict(part.CAP, L=10, SC=32, M=64, IN=5, OUT=5)) for z in ([dict(c_, HOSTIN=2)] if hv_ else []) + [c_])))
            for cap, s.pair in trys:
                try:
                    s.cl = s.clusters(var, mode, cap, bad_)
                    if s.cl is None: continue
                    if os.environ.get("OWN_FCL"): s.cl = {**s.cl, **{k: v for r, v in json.loads(os.environ["OWN_FCL"]).items() for k in s.cl if re.fullmatch(r, k)}}   # tests: clusters by hand
                    N, E = s.graph(mode, var, s.cl); t1 = time.time(); tried += s.skip == SK[-1]
                except Unsupported:
                    if s.skip == SK[-1]: raise
                    break   # too deep for a buffer: the smaller depth is next
                if tried > (getattr(s, "tries", 0) or 1e9): raise Unsupported(why)
                try:
                    PL = s.place(N, E, min(seconds, 20) if not os.environ.get("OWN_PLACESEC") else int(os.environ["OWN_PLACESEC"]), seed=seed); cl0 = dict(s.cl)
                    def _apply_l4(nets_, mv_):
                        if not getattr(s, "l4_reqs", None): return nets_, []
                        import l4p
                        reqs_ = {(mv_(a), mv_(b)): v for (a, b), v in s.l4_reqs.items()}
                        use_e0 = (not s.mc and hefnew.single(s.outs())) or (s.mc and any(v[2] for v in s.mc["outs"].values()))
                        ue = ({0} if use_e0 else set()) | set(getattr(s, "l4_used_engs", ()) or ())
                        nn, lp_ = l4p.apply_nets(nets_, reqs_, used_engs=ue, used_banks={2} if use_e0 else ())
                        if nn is None: raise ValueError("no L4 portal banks/engines left")
                        return nn, lp_
                    for perm in ([0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2], [0, 2, 1, 3], [1, 0, 3, 2], [3, 2, 1, 0], [0, 3, 2, 1]):   # pairs of clusters (hubs) in another order when the lanes between the hubs run out
                        K, nets = s.emit(N, E, PL, mode, var, bad); g = lambda c: 2 * perm[c // 2] + c % 2; mv = lambda z: ("C", g(z[1]), z[2]) if z[0] == "C" else z
                        nets = [(mv(a), [mv(z) for z in b]) for a, b in nets]
                        try:
                            nets, s.l4_portals = _apply_l4(nets, mv)
                            ioblk.route(nets)
                        except ValueError as e: err = e; continue
                        K = {g(c): z for c, z in K.items()}; s.cl = {k: g(c) for k, c in s.cl.items()}; break
                    else:
                        K, nets = s.emit(N, E, PL, mode, var, bad); g = lanes(nets); mv = lambda z: ("C", g[z[1]], z[2]) if z[0] == "C" else z   # any cluster may stand anywhere
                        nets = [(mv(a), [mv(z) for z in b]) for a, b in nets]
                        nets, s.l4_portals = _apply_l4(nets, mv)
                        ioblk.route(nets)
                        K = {g[c]: z for c, z in K.items()}; s.cl = {k: g[c] for k, c in s.cl.items()}
                    if s.pair and os.environ.get("OWN_WIDE", "1") != "0" and not getattr(s, "l4_portals", None) and (w_ := s.widen(K, nets)[2]) > 1.06 * s.bottleneck[1]: raise ValueError(f"a heavy stream keeps one port: {w_} steps")
                    break
                except (Unsupported, ValueError) as e:
                    why = str(e); PL = None; s.log(f"  budget {bud}, {len(set(s.cl.values()))} clusters refused: {why[:160]}")
                    if getattr(e, "cluster", None) is not None and getattr(s, "tries", 0):
                        cf_ = s.conflict(N[e.cluster], E[e.cluster], e.cluster)
                        if cf_ not in bad_ and len(bad_) < BADMAX: bad_.append(cf_); s.again = True; tried -= cf_[2] and s.skip == SK[-1]
                        s.log(f"  budget {bud}: {why} {sorted(cf_[0])[:3]}.. ({len(cf_[0])} layers{', smallest group' if cf_[2] else ''})")
            if PL: break
        else: raise Unsupported(why)
        t2 = time.time()
        if os.environ.get("OWN_XLOG"):
            s.xlog(var, mode)
            try:
                sys.path.insert(0, "/dev/shm/hailo_swarm/lab/agents/speed2"); import acc; A, S_ = acc.acc(s, mode, var); print("XACC slowest layer", max(S_.values()), flush=True)
                for r in A[:int(os.environ.get("XN", 14))]: print("XACC", r, flush=True)
            except Exception as e: print("XACC failed", repr(e)[:200])
            if os.environ["OWN_XLOG"] == "2": print("PLACE", {c: [(t[:3], k if isinstance(k, (str, int)) else "/".join(map(str, k)), i) for (t, k), i in zip(N[c], PL[c])] for c in N}, flush=True)
        ioblk.HEAVY[:] = []
        if os.environ.get("OWN_WIDE", "1") != "0" and not s.mc and not getattr(s, "l4_portals", None):   # heavy streams through two joined ports, where the neighbour ports are free
            K, nets, w1_ = s.widen(K, nets)
            if w1_ > s.bottleneck[1] * 1.005: s.bottleneck = "heaviest single port (wire)", w1_   # also the picture itself on its way from the host (res_t_8: 37,632 steps, chip 37,707)
        if os.environ.get("OWN_LINK", "1") != "0":   # a wire between two clusters can be slower than every layer (8 bytes in 2 steps): the estimate says so, the planner compares true speeds (RULES 103.236)
            for P in s.ports:
                if P["t"] == "OUT" and s.L[P["a"]].op != "input_layer" and (w := wsteps(s.L[P["a"]]) // (2 if P.get("wide") else 1)) > s.bottleneck[1]: s.log(f"wire of {P['a']} between clusters: {w} steps"); s.bottleneck = P["a"] + " (wire)", w
        if os.environ.get("OWN_OWNBLK", "1") != "0" and (w := access.worst(s, mode, var)) and w[0] > s.bottleneck[1]: s.log(f"memory block of {w[1]}, read by {w[2]}: {w[0]} accesses"); s.bottleneck = w[1] + " (memory block)", w[0]
        if not s.mc and (w := access.inring(s, mode, var))[0] > s.bottleneck[1]: s.bottleneck = f"{w[1]} read by {w[2]} (memory block)", w[0]
        if os.environ.get("OWN_SIMDUMP"):   # placement for the whole-chip simulation (RULES 342)
            import pickle; mp_ = {cl0[k]: s.cl[k] for k in cl0}
            with open(os.environ["OWN_SIMDUMP"], "wb") as f_: pickle.dump(dict(N={c: [tuple(z) for z in v] for c, v in N.items()}, E={c: list(v) for c, v in E.items()}, PL={c: list(v) for c, v in PL.items()}, move=mp_, ports=[{k: P.get(k) for k in ("t", "cl", "node", "a", "dst", "to", "host", "wide")} for P in s.ports]), f_)
        st_ = access.stall(s, mode, var)
        if (w := max(((v_, k) for k, v_ in st_.items()), default=(0, 0)))[0] > s.bottleneck[1]: s.bottleneck = w[1] + " (stores)", round(w[0])
        if not s.mc:   # a result on its way to the PC: 1.0262 x words + 16.5 steps per row, measured on 8 shapes (RULES 318); the picture coming in reaches the full port
            for a in {s.net.L[o].inp[0] for o in s.net.outputs}:
                if a in s.L and not any(P["a"] == a and P.get("wide") for P in s.ports) and (w := round(wsteps(s.L[a]) * 1.0262 + 16.5 * s.L[a].ho)) > s.bottleneck[1]: s.bottleneck = a + " (to the PC)", w
        s.info = dict(layers=len(var), clusters=len(N), sc=sum(v[0] for v in var.values()), bottleneck=s.bottleneck, est_fps=round(400e6 / max(1, s.bottleneck[1])))
        if s.part:
            if os.environ.get("OWN_STAY", "1") == "1": import resident; resident.note(s, K, N, E, PL, mode, var, cl0)
            return K, nets
        if s.mi: import mc, mchef; I, O = s.mc['ins'], s.mc['outs']; mchef.make(s.net.name, [mc.desc(s.net, [s.net], [(I, O)], 0, s, K, nets)], out)
        i = s.net.L[s.net.inputs[0]]; f = lambda x, e: dict(name=x.full, shape=(x.ho, x.wo, x.o) if e else (x.h, x.w, x.c), scale=front.steps(x.P["layer_params/" + ("output" if e else "input") + "_scales"]), zp=int(round(front.scal(x.P["layer_params/" + ("output" if e else "input") + "_zero_points"]))), orig=x.orig)
        slow_ = sorted(k for k, v_ in st_.items() if v_ > .97 * s.bottleneck[1])
        if not s.mi: hefnew.make(dict(name=s.net.name, inp=f(i, 1), outs=[dict(f(o, 0), bytes=2 if o.bits.endswith("a16") else 1, name=s.net.L[o.inp[0]].full) for o in (s.net.L[a] for a in s.net.outputs)], clusters=K, nets=nets, l4=getattr(s, "l4_portals", [])), out)
        s.info = dict(layers=len(var), clusters=len(N), sc=sum(v[0] for v in var.values()), bottleneck=s.bottleneck, slow=slow_, est_fps=round(400e6 / max(1, s.bottleneck[1])), t_choose=round(t1 - t0, 1), t_place=round(t2 - t1, 1), t_all=round(time.time() - t0, 1), var={k: (v, mode[k]) for k, v in var.items()}); return s.info
def can_compile(har):
    """(True, []) or (False, [reasons])"""
    try:
        c = C(front.load(har))
        if c.why: return False, c.why
        c.modes(); return True, []
    except Unsupported as e: return False, [str(e)]
if __name__ == "__main__":
    sys.argv = ARGV
    if sys.argv[1] == "check": print(*can_compile(sys.argv[2]))
    else: print(json.dumps(C(front.load(sys.argv[2]), log=lambda *a: print(*a, file=sys.stderr, flush=True)).compile(sys.argv[3])))
