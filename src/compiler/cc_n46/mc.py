"""mc.py: nets with several contexts.   python mc.py IN.har OUT.hef "conv1,conv2|conv3"  = given cut (first layers of a part are enough: "|conv3")
cut(net, parts) -> sub nets with the tensors between them; compile(har, out, parts) -> info"""
import sys, os, json, collections, time; ARGV = list(sys.argv)
import owncc, front, legal, hefnew, mchef; from front import Unsupported, L_
import se
SOUT = (0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 13, 9, 5, 1); SIN = (1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12)   # stream numbers, in the order they are used (inputs enter at hub k mod 4, outputs leave there)
def cut(net, part):
    """part = {layer: context}, contexts in run order -> [sub net]. Input / output layers of the net follow their neighbours. Tensors that cross a border get an input layer (same name, ctx = True) in every reading part and one output layer in the producing part"""
    n = max(part.values()) + 1; L = net.L; at = dict(part); nets = []; host_in = set(net.inputs)
    readers = collections.defaultdict(list); [readers[a].append(k) for k, x in L.items() for a in x.inp]
    for k, x in L.items():
        if x.op in ("input_layer", "output_layer"): continue
        for a in x.inp:
            if a not in host_in and at[a] > at[k]: raise Unsupported(f"cut: {k} runs before its input {a}")
    for i in range(n):
        N = collections.OrderedDict(); mine = [k for k in L if at.get(k) == i]; ins = []; outs = []
        for a in dict.fromkeys(a for k in mine for a in L[k].inp):
            if a in host_in: N[a] = legal.clone(L[a]); ins.append(a)
            elif at[a] < i:
                if L[a].bits.endswith("a16") and L[a].o % 4 and any(L[k].op == "output_layer" for k in readers[a]): raise Unsupported(f"tensor {a}: 16 bit, {L[a].o} channels, to the host and over a context border: one port cannot move {L[a].o} channels for the host and full groups of 4 for the border")
                y = L[a]; raw = y.bits[-3:] != "a16" and any(L[k].op == "output_layer" for k in readers[a])   # a tensor that also goes to the host leaves with its own channel count
                N[a] = L_(name=a, full=y.full, op="input_layer", h=y.ho, w=y.wo, c=y.o, ho=y.ho, wo=y.wo, o=y.o, k=1, kw=1, s=1, sw=1, inp=[], out=[], cs=[], P={}, act=None, orig=y.orig, pad=None, qp={}, prm={}, groups=1, bits=y.bits, ctx=not raw, raw=raw, pk=se.pack(y)); ins.append(a)
        for k in mine: N[k] = legal.clone(L[k])
        for k in mine:
            for q in readers[k]:
                if L[q].op == "output_layer": N[q] = legal.clone(L[q]); outs.append(q)
            if any(at.get(q, i) != i for q in readers[k]):
                x = L[k]; o = f"{k}__mem"; N[o] = L_(name=o, full=o, op="output_layer", h=x.ho, w=x.wo, c=x.o, ho=x.ho, wo=x.wo, o=x.o, k=1, kw=1, s=1, sw=1, inp=[k], out=[], cs=[x.o], P={}, act=None, orig=o, pad=None, qp={}, prm={}, groups=1, bits=x.bits, mem=True); outs.append(o)
        nets.append(L_(name=net.name, L=N, why=[], inputs=ins, outputs=outs, hosts=getattr(net, 'hosts', (len(net.inputs), len(net.outputs)))))
    return nets
def shp(x, raw):
    """(h, w, c) of a tensor in the external memory: 8 channels in one word (packed 1 x 1 map) count as 8 columns of one channel"""
    if se.pack(x): z = se.ln(x); return x.ho, z, -(-x.o // z // 8) * 8
    return x.ho, x.wo, x.o if raw else group(x)
def group(x):
    """channels a port moves over a context border: full groups of one word = 4 channels at 16 bit, 8 at 8 bit. Stream, port and row distance must agree, else the stream waits for ever (16 bit, 4 / 12 / 20 .. channels, case 381; RULES 103.94)"""
    e = 4 if x.bits.endswith("a16") else 8; return -(-x.o // e) * e
def pieces(q):
    """a row of q bytes between two contexts travels as p equal pieces of at most 65535 bytes, p a power of 2 (stock 12 files; frame register, file header and the input port that receives it hold the same p)"""
    p = 1
    while q // p > 0xffff: p *= 2
    return p
def streams(nets):
    """stream numbers of every part: {input: k}, {output layer: (k, to host?, converter?)}; host streams are never used twice in the file"""
    busy = set(); R = []
    hosts = {(i, a) for i, n in enumerate(nets) for a in n.inputs if not hasattr(n.L[a], "ctx")} | {(i, a) for i, n in enumerate(nets) for a in n.outputs if not hasattr(n.L[a], "mem")}
    fix = {}; w16 = lambda n, a: n.L[a].bits.endswith("a16")
    for i, n in enumerate(nets):
        for a in n.inputs:
            if (i, a) in hosts: k = next(k for k in SIN if k not in busy); busy.add(k); fix[i, a] = k
    H16 = [(i, a) for i, n in enumerate(nets) for a in n.outputs if (i, a) in hosts and w16(n, a)]; lone = len(H16) == 1 and nets[H16[0][0]].L[H16[0][1]].o % 8 == 0 and -(-nets[H16[0][0]].L[H16[0][1]].wo // 4) * 8 * nets[H16[0][0]].L[H16[0][1]].o <= 0xffff   # one 16-bit host output: converter of hub 0 (with inputs on hubs 2 / 3 the second word set data/io_hub23.json, mchef.regs); several: straight to the host in 8-byte strips (as hefnew.plan)
    for i, n in enumerate(nets):
        q = [a for a in n.outputs if (i, a) in hosts]; c16 = [a for a in q if w16(n, a)]
        if lone: [(busy.add(0), fix.__setitem__((i, a), 0)) for a in c16]
        else: c16 = []
        for a in q:
            if a not in c16: k = next((k for k in SOUT if k not in busy), None); fix[i, a] = k; busy.add(k)
            if fix[i, a] is None: raise Unsupported("too many host outputs")
    for i, n in enumerate(nets):
        use = {k for (j, _), k in fix.items() if j == i}; I = {}; O = {}
        for a in n.outputs:
            if (i, a) in fix: O[a] = (fix[i, a], True, lone and w16(n, a)); continue
            k = next((k for k in SOUT if k not in use and k != 0), None) if any(v[2] for v in O.values()) else next((k for k in SOUT if k not in use), None)
            if k is None: raise Unsupported(f"context {i}: more than 16 streams")
            use.add(k); O[a] = (k, False, False)
        for a in n.inputs:
            k = fix[i, a] if (i, a) in fix else next((k for k in SIN if k not in use), None)
            if k is None: raise Unsupported(f"context {i}: more than 16 streams")
            use.add(k); I[a] = k
        hi, ho = getattr(n, "hosts", (0, 0)); mi, mo = (sum((i, a) not in fix for a in z) for z in (n.inputs, n.outputs))   # the runtime keeps the channels of ALL host streams of the file, one more carries the configuration: 16 per direction (fpn_l_8: "Failed to get available channel_index")
        if mi + hi + 1 > 16 or mo + ho > 16: raise Unsupported(f"context {i}: more than 16 streams ({mi} + {hi} + 1 in, {mo} + {ho} out)")
        for a in (*n.inputs, *n.outputs):   # the frame register of a stream holds the bytes of a row in 16 bits ; longer rows between contexts travel in pieces, see pieces() and the input port in owncc.py
            x = n.L[a]; w = 4 if w16(n, a) else 8; q = -(-x.wo // w) * 8 * ((-(-x.o // 8) * 8) if (i, a) in fix else group(x))
            if (i, a) in fix and a in n.outputs and pieces(q) * x.ho > 0xffff: raise Unsupported(f"output {a} has {x.ho} rows of {q} bytes, too many pieces for a stream")   # long rows to the host go in pieces too (hefnew.pieces)
            if (i, a) in fix and a in n.inputs and q > 0xffff: raise Unsupported(f"input {a} has rows of {q} bytes, a stream takes 65535")
            if (i, a) not in fix and pieces(q) * x.ho > 0xffff: raise Unsupported(f"context {i}: tensor {a} has {x.ho} rows of {q} bytes, too many pieces for a stream")
        R.append((I, O))
    return R
def desc(net, nets, S, i, C, K, ne):
    """one context for mchef.make: clusters, connections, streams in and out with their shapes and scales"""
    f = front.scal; n = nets[i]; I, O = S[i]
    q = lambda x, e: dict(scale=front.steps(x.P["layer_params/" + e + "_scales"]), zp=int(round(f(x.P["layer_params/" + e + "_zero_points"]))), orig=x.orig)
    ins = []; outs = []
    for a, k in I.items():
        x = n.L[a]; ctx = hasattr(x, "ctx"); e = dict(name=x.full if not ctx else f"{net.name}/{a}__to_{i}", stream=k, shape=shp(x, not ctx or x.raw), bytes=2 if x.bits.endswith("a16") else 1, host=not ctx)
        if getattr(x, "park", None): e["peers"] = [(0, O[x.park + "__mem"][0])]; e["rows"] = x.rows; e["name"] = f"{net.name}/{x.park}__parked"
        elif ctx: e["peers"] = [(j, S[j][1][a + "__mem"][0]) for j in range(i) if a + "__mem" in S[j][1]]
        else: e.update(q(x, "output"))
        ins.append(e)
    for a, (k, host, conv) in O.items():
        y = n.L[a]; x = n.L[y.inp[0]]; raw = host or any(getattr(m.L.get(x.name), "raw", False) for m in nets[i + 1:]); e = dict(name=x.full if host else f"{net.name}/{x.name}", stream=k, shape=shp(x, raw), bytes=2 if x.bits.endswith("a16") else 1, host=host, conv=conv)
        if host: e.update(q(y, "input"), rank=net.outputs.index(a))
        elif getattr(y, "park", None): e["peers"] = [(0, I[y.park])]; e["rows"] = y.rows
        else: e["peers"] = [(j, S[j][0][x.name]) for j in range(i + 1, len(nets)) if x.name in S[j][0]]
        outs.append(e)
    return dict(clusters=K, nets=ne, ins=ins, outs=outs, l4=getattr(C, "l4_portals", []))
def build(net, nets, out, want={}, mk=None, **kw):
    S = streams(nets); X = []; info = []; f = front.scal; l4_used = set()
    for i, (n, (I, O)) in enumerate(zip(nets, S)):
        n.mc = dict(ins=I, outs=O); C = (mk or owncc.C)(n, want={k: v for k, v in want.items() if k.split("__")[0] in {z.split("__")[0] for z in n.L}})
        C.net.mc = n.mc; C.l4_used_engs = set(l4_used)
        try: K, ne = C.compile(None, **kw)
        except Unsupported as e: e.args = (f"context {i}: {e}",) + e.args[1:]; e.ctx = i; raise
        info.append(C.info)
        l4_used.update(p["eng"] for p in getattr(C, "l4_portals", []))
        X.append(desc(net, nets, S, i, C, K, ne))
    if os.environ.get("OWN_STAY", "1") == "1": import resident; resident.run(X)
    mchef.make(net.name, X, out); return info
def given(net, text):
    """"|conv3|conv5" -> {layer: context}: a new context starts at the named layers"""
    first = [p.split(",")[0].strip() for p in text.split("|")][1:]; c = 0; P = {}
    for k, x in net.L.items():
        if x.op in ("input_layer", "output_layer"): continue
        if k in first or any(k.startswith(z + "__") and z not in P and not any(q.startswith(z + "__") for q in P) for z in first): c += 1
        P[k] = c
    return P
def compile(har, out, text, want={}, **kw):
    net = front.load(har)
    if net.why: raise Unsupported("; ".join(net.why))
    net = legal.run(L_(**net.__dict__), dict(want)); return build(net, cut(net, given(net, text)), out, want, **kw)
if __name__ == "__main__": print(json.dumps(compile(ARGV[1], ARGV[2], ARGV[3])))
