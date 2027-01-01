"""speed.py: more frames per second: the slowest layer is split into more pieces (by output channels, exact) as long as the net still fits into the chip.
fast(har, out, log) -> info   python speed.py IN.har OUT.hef     estimate = 400 MHz / cycles of the slowest layer"""
import sys, os, json, re, time; ARGV = list(sys.argv)
import owncc, front, part, layers as LY; from front import Unsupported
BUD = (400, 340, 280, 230, 190, 150, 120, 90, 60, 30)
def look(net, want, wn):
    c = owncc.C(net, want=want); c.wn = wn; c.want0 = dict(want)
    if c.why: raise Unsupported("; ".join(c.why))
    m = c.modes()
    for b in BUD:
        v = c.alloc(m, b)
        if c.clusters(v, m, dict(part.CAP, SC=52, M=104)): return c, m, c.bottleneck, sum(z[0] for z in v.values()), b, v
    raise Unsupported("does not fit into 8 clusters")
def more(c, k, nv):
    """ways to split layer k further, best first: pieces along the image width (when all outputs are already computed at once), groups of outputs, channel cuts"""
    n_, v = nv; x = c.net.L[k]; b = re.sub(r"__s\d+$", "", k); w = c.want.get(b); par = max(n_ * v[1], 1); R = []
    W = lambda z: int(-(-z // 8)); r = re.sub(r"__s\d+$", "", re.sub(r"__w\d+(__s\d+)?$", "", k)); w0 = c.want0.get(r)
    if x.op in ("conv", "dw") and x.k in (1, 3) and (LY.B.use(x.bits) or os.path.exists)(LY.lib2.path(x.op, x.k, x.s, 2 + (len(x.inp) > 1))) and x.bits == "a8_w8_a8" and (w0 is None or isinstance(w0, int) or w0[0] == "w"):
        n = int(w0[1:]) if isinstance(w0, str) else 1; V = W(sum(z.wo for a, z in c.net.L.items() if re.fullmatch(re.escape(r) + r"__w\d+", a)) or x.wo)
        R += [(r, f"w{p}") for p in (2, 3, 4, 6, 8, 12, 16) if p <= V and -(-V // p) < -(-V // n)][:3]
    S = []
    if x.op in ("conv", "fc") and ("__s" in k or x.o > 8) and not isinstance(w, str):
        n = max(w or 1, sum(bool(re.fullmatch(re.escape(b) + r"__s\d+", z)) for z in c.net.L)); o = sum(z.o for a, z in c.net.L.items() if a == b or re.fullmatch(re.escape(b) + r"__s\d+", a) and z.op in ("conv", "fc"))
        S = [(b, p) for p in (2, 3, 4, 6, 8, 12, 16, 24, 32) if n < p <= max(o, x.o) // 8][:2]
    R = R + S if x.op == "dw" or W(x.o) <= par else S + R      # width pieces first once all outputs are computed at once
    if x.op in ("dw", "maxpool", "avgpool"):
        b = re.sub(r"__g\d+$", "", k); w = c.want.get(b); n = int(w[3:]) if isinstance(w, str) and w.startswith("cut") else 1; o = sum(z.o for a, z in c.net.L.items() if a == b or re.fullmatch(re.escape(b) + r"__g\d+", a))
        if (w is None or str(w).startswith("cut")) and x.k < 7 and 2 * n <= o // 8: R.append((b, f"cut{2 * n}"))
    if x.op == "gap": b = re.sub(r"__g\d+$", "", k); w = c.want.get(b); n = int(w[3:]) if w else 1; R = [(b, f"cut{p}") for p in (2, 3, 4, 6, 8) if n < p <= -(-c.net0.L[b].o // 8)] if b in c.net0.L else []
    if w == "dense" and b != r: R = []; b, w = r, None; n = int(w0[1:]) if isinstance(w0, str) and w0[0] == "w" else 1; R = [(r, f"w{p}") for p in (2, 3, 4, 6, 8) if p > n and n > 1][:3]
    elif w == "dense": R = [(b, z) for z in ("w2", "cut2", "cut4", "cut8", "w3") if z[0] == "w" or int(z[3:]) <= x.o // 8]      # a depthwise layer that was written as a dense one
    return R
def search(net, log=lambda *a: None, rounds=60):
    """greedy: split the slowest layer; a split that is refused or does not fit is taken back and the next way is tried"""
    S = []
    for wn in (.2, .02):
        want = {}; ban = set(); prev = None
        for r in range(rounds):
            try: c, m, (k, cy), sc, b, vv = look(net, want, wn)
            except Unsupported as e:
                log("back", prev and prev[1], str(e)[:90])
                if not prev: break
                want, q = prev; ban.add(q)
            else:
                want = {**c.want, **{a: z for a, z in want.items() if isinstance(z, str) and z[0] == "w"}}; S.append((cy, sc, wn, want)); good = (c, k, vv[k], want); log(wn, r, k, c.net.L[k].op, cy, sc, b)
            c, k, nv, want = good; q = next((q for q in more(c, k, nv) if q not in ban), None)
            if not q: break
            log("try", q); prev = (want, q); want = {**want, q[0]: q[1]}
    return sorted(S, key=lambda z: z[:2])
def fast(har, out, log=lambda *a: None, tries=4):
    net = front.load(har); t = time.time(); S = search(net, log); err = Unsupported("no form found"); n = 0; last = None
    for cy, sc, wn, want in S:
        if last and cy > .97 * last: continue
        last = cy; n += 1
        if n > tries: break
        try: c = owncc.C(net, want=want); c.wn = wn; i = c.compile(out); i["search"] = round(time.time() - t, 1); i["want"] = {k: v for k, v in want.items()}; return i
        except Unsupported as e: err = e; log("placing", cy, str(e)[:90])
    return owncc.C(net).compile(out)
if __name__ == "__main__": print(json.dumps({k: v for k, v in fast(ARGV[1], ARGV[2], lambda *a: print(*a, file=sys.stderr)).items() if k != "var"}))
