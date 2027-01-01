"""flow.py: does the net run through with its buffers? Row by row: a layer makes output row r when the input rows it needs are there and every output ring has room. -> None or the layers that wait for ever.
rings of layers in other clusters exist twice (behind the producer and in front of the consumer)."""
def need(x, r):
    """last input row (from 0) that output row r needs; first input row still needed for it"""
    if x.op in ("conv", "dw", "avgpool", "maxpool") and x.k > 1 or x.op == "maxpool":
        if x.op == "maxpool" or x.op == "avgpool": return min(x.h - 1, r * x.s + x.s - 1), r * x.s
        return min(x.h - 1, r * x.s + x.k // 2 + (x.k > 1)), max(0, r * x.s - x.k // 2)
    if x.op == "wpix": q = min(max(r - x.m["pt"], 0), x.h - 1); return (q if r < x.m["pt"] + x.h else x.h - 1), q
    if x.op == "wwin": return r * x.s + (x.m["kh"] - 1) * x.m["dh"] if x.s == x.m["s"] else r * x.m["s"] + (x.m["kh"] - 1) * x.m["dh"], r * x.m["s"]
    if x.op == "wmov": q = r // x.m["g"] * x.m["k"]; return q + x.m["k"] - 1, q
    if x.op == "resize": q = x.h * r // x.ho; return min(x.h - 1, q + 1) if x.h < x.ho else q, q
    q = r * x.s if x.s > 1 else r; return min(x.h - 1, q), q
def run(L, rings, frames=2):
    """L = {name: layer}, rings = {(producer, consumer, input number): rows}"""
    N = [k for k, x in L.items() if x.op != "output_layer"]; done = {k: 0 for k in N}; tot = {k: L[k].ho * frames for k in N}; cons = {k: [] for k in N}
    for (a, k, j), n in rings.items():
        if L[k].op != "output_layer": cons[a].append((k, j, n))
    def second(x, j): return x.op == "conv" and j == 1
    def lo(k, j, a):
        """first row of producer a that consumer k (input j) still needs"""
        x = L[k]; f, r = divmod(done[k], x.ho); return f * L[a].ho + (r if second(x, j) else need(x, r)[1])
    work = True; todo = set(N)
    while todo:
        k = todo.pop(); x = L[k]; go = False
        while done[k] < tot[k]:
            f, r = divmod(done[k], x.ho); ok = True
            for j, a in enumerate(x.inp):
                q = r if second(x, j) else need(x, r)[0]
                if done[a] < f * L[a].ho + q + 1: ok = False; break
            if ok: ok = all(done[k] - lo(c, j, k) < n for c, j, n in cons[k])
            if not ok: break
            done[k] += 1; go = True
        if go: todo |= {c for c, _, _ in cons[k]} | {a for a in x.inp if a in done}
    return [k for k in N if done[k] < tot[k]] or None
