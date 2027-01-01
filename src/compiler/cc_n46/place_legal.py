"""independent placement checker for one Hailo-8 context.  why(N, E) -> list of violated rules ([] = legal).
N = [{t, ix, layer, cl (0..7, -1 = I/O cluster)}], E = [(edge type, i, j)] as in units.U(...).ctx.   python legal.py NAME... checks real placements.
split_why(nodes, edges, x) checks a node -> cluster assignment: nodes = {i: dict(lcu, sc, mem_in = input + weight blocks, mem_out, portal = [blocks of each L4-portal stream], in_blocks = blocks of its input buffer)}, edges = [(a, b)], x = {i: cluster or None}."""
import sys, os, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); W = {}
for t in json.load(open(os.path.join(HERE, "wiring_hailo8.json"))): W[t["id"]] = {(a, b) for a, b in t["rows"]}
TAB = {("INPUT", "LAYER"): 1, ("INPUT", "MEMORY"): 0, ("LAYER", "APU"): 5, ("LAYER", "IALIGNER"): 4, ("LAYER", "MEMORY"): 7, ("LAYER", "OUTPUT"): 14, ("LAYER", "SUBCLUSTER"): 6, ("MEMORY", "IALIGNER"): 2, ("MEMORY", "LAYER"): 3,
       ("MEMORY", "OUTPUT"): 15, ("SUBCLUSTER", "APU"): 11, ("APU", "MEMORY"): 10, ("IALIGNER", "SUBCLUSTER"): 9, ("SUBCLUSTER", "MEMORY"): 12, ("MEMORY", "MEMORY"): 13, ("LAYER", "LAYER"): 8}
PP = {(t["a"], t["b"]): {tuple(r) for r in t["rows"]} for t in json.load(open(os.path.join(HERE, "pp_tables.json")))}
SIZE = dict(LAYER=16, IALIGNER=32, APU=20, SUBCLUSTER=64, MEMORY=128, INPUT=8, OUTPUT=8, PP_INPUT=8, PP_OUTPUT=8, PP_RESHAPE=8, PP_AGGREGATOR=8, PP_MEMORY=28, SYSINPUT=16, SYSOUTPUT=16, HUB_PORT=64)
LK = {p: (((p // 16, (p // 16 + 1) % 4) if p % 16 < 8 else ((p // 16 + 1) % 4, p // 16)) if p < 48 else ((3, 0) if p < 54 else (0, 3))) for p in range(60)}
def hub(x):
    """hub (ring position 0..3) a unit is attached to: cluster c -> c // 2, I/O-cluster port p -> p // 2, PCIe port s -> s % 4"""
    if x["t"].startswith("SYS"): return x["ix"] % 4
    if x["t"] in ("PP_INPUT", "PP_OUTPUT"): return x["ix"] // 2
    return x["cl"] // 2
def why(N, E, routes=True):
    v = []; use = collections.defaultdict(list); nm = lambda i: f"{N[i]['t']}{N[i]['ix']}@{N[i]['cl']}"
    for i, x in enumerate(N):
        if not 0 <= x["ix"] < SIZE.get(x["t"], 10**6): v.append(f"range: {nm(i)}")
        use[x["cl"], "SYS" if x["t"].startswith("SYS") else x["t"], x["ix"]].append(i)
    sysm = {b: "in" for t, a, b in E if N[a]["t"] == "SYSINPUT" and N[b]["t"] == "PP_MEMORY"}; sysm.update({a: "out" for t, a, b in E if N[b]["t"] == "SYSOUTPUT" and N[a]["t"] == "PP_MEMORY"})
    pair = lambda q: all(i in sysm for i in q)  # memories of PCIe ports are fixed by the port number and may be shared among PCIe ports, never with other data
    v += [f"unit used twice: {nm(q[0])}" for k, q in use.items() if len(q) > 1 and k[1] != "HUB_PORT" and not pair(q)]
    per = collections.Counter((x["cl"], x["layer"], x["t"]) for x in N if x["cl"] >= 0)
    v += [f"layer too wide: {k} x {q}" for k, q in per.items() if q > {"SUBCLUSTER": 8, "IALIGNER": 2, "APU": 2, "LAYER": 1}.get(k[2], 999)]
    trig = collections.Counter(); ax = collections.defaultdict(list)
    for t, a, b in set(E):
        k = (N[a]["t"], N[b]["t"]); p = (N[a]["ix"], N[b]["ix"])
        if t == "AXIS": ax[a].append(b)
        if t == "AXIS" and k not in PP: continue
        if k in PP:
            if p not in PP[k]: v.append(f"I/O reach: {nm(a)} -> {nm(b)}")
        elif k in TAB:
            if N[a]["cl"] != N[b]["cl"]: v.append(f"wire leaves the cluster: {nm(a)} -> {nm(b)}")
            elif k == ("MEMORY", "MEMORY"):
                if p[1] != p[0] + 1: v.append(f"buffer blocks not consecutive: {nm(a)} -> {nm(b)}")
            elif p not in W[TAB[k]]: v.append(f"reach: {nm(a)} -> {nm(b)}")
        if k == ("INPUT", "LAYER") and t == "TRIGGER": trig[a] += 1
    v += [f"input port feeds {q} layers (max 2): {nm(i)}" for i, q in trig.items() if q > 2]
    if routes:
        src = collections.defaultdict(set); lk = collections.Counter()
        for i, x in enumerate(N):
            if x["t"] not in ("OUTPUT", "PP_OUTPUT", "SYSINPUT"): continue
            st = [(i, hub(x))]
            while st:
                j, h = st.pop()
                for q in ax[j]:
                    y = N[q]
                    if y["t"] == "PP_MEMORY": continue
                    if y["t"] == "HUB_PORT":
                        src[y["ix"]].add(i)
                        if y["ix"] not in LK or LK[y["ix"]][0] != h: v.append(f"route: {nm(q)} does not start at hub {h}")
                        else: st.append((q, LK[y["ix"]][1]))
                    elif hub(y) != h: v.append(f"route of {nm(i)} ends at hub {h}, consumer {nm(q)} is on hub {hub(y)}")
        v += [f"hub port {p} carries {len(s)} streams" for p, s in src.items() if len(s) > 1]
    return v
def route_ok(streams, cap=(8, 8, 8, 6)):
    """can all inter-cluster streams [(hub from, hub to)] (one per output port -> input port pair) be routed? Each picks one of the two ring directions; link h -> h+1 carries cap[h] streams per direction (the 3-0 link 6)"""
    from ortools.sat.python import cp_model
    M = cp_model.CpModel(); L = collections.defaultdict(list)
    for (a, b), q in collections.Counter(s for s in streams if s[0] != s[1]).items():
        k = M.NewIntVar(0, q, ""); h = a
        while h != b: L[h, "+"].append(k); h = (h + 1) % 4
        h = a
        while h != b: h = (h - 1) % 4; L[h, "-"].append(q - k)
    for (h, d), v in L.items(): M.Add(sum(v) <= cap[h])
    s = cp_model.CpSolver(); s.parameters.num_workers = 1; return s.Solve(M) in (cp_model.OPTIMAL, cp_model.FEASIBLE)
def split_why(nodes, edges, x, lim=dict(lcu=16, sc=64, mem=128, ib=8, ob=8), share=lambda a: True):
    """edges to a node missing in `nodes` = boundary. x[i] = None: not in a cluster"""
    v = []; suc = collections.defaultdict(set); pre = collections.defaultdict(set)
    for a, b in edges: suc[a].add(b); pre[b].add(a)
    for k in range(8):
        I = [i for i in nodes if x.get(i) == k]; ext = {i for i in I if any(x.get(j) != k for j in suc[i])}; inn = collections.Counter(a for i in I for a in pre[i] if x.get(a) != k)
        s = dict(lcu=sum(nodes[i]["lcu"] for i in I), sc=sum(nodes[i]["sc"] for i in I), mem=sum(nodes[i]["mem_in"] for i in I) + sum(nodes[i]["mem_out"] for i in ext) + sum(sum(nodes[i].get("portal", [])) for i in I), ob=len(ext) + sum(len(nodes[i].get("portal", [])) for i in I), ib=sum((q + 1) // 2 if share(a) else q for a, q in inn.items()))
        v += [f"cluster {k}: {q} {s[q]} > {lim[q]}" for q in s if s[q] > lim[q]]
        for i in I:  # every consumer in the cluster gets its own copy of the buffer; the producer's APU reaches 22-23 L3 blocks
            c = sum(nodes[b].get("in_blocks", 0) for b in suc[i] if x.get(b) == k)
            if c > 23: v.append(f"cluster {k}: node {i} would write {c} L3 blocks (max 23)")
    for i in nodes:
        q = sum(x.get(a) != x.get(i) or x.get(i) is None for a in pre[i])
        if len(pre[i]) >= 4 and q > 3: v.append(f"node {i}: {q} of {len(pre[i])} inputs from outside its cluster (max 3)")
    for i in suc:
        q = sum(x.get(b) != x.get(i) or x.get(i) is None for b in suc[i])
        if q > 4: v.append(f"node {i}: {q} consumers outside its cluster (max 4)")
    return v
if __name__ == "__main__":
    from units import U; ok = tot = 0
    for n in sys.argv[1:]:
        for ci, (N, E) in enumerate(U(n).ctx):
            r = why(N, E); tot += 1; ok += not r
            if r: print(n, ci, len(r), r[:5])
    print("legal", ok, "of", tot)
