"""lfit.py OP K S : formulas for the words of the L tables, per discrete buffer mode. prints words with no formula"""
from feat import *; import lnb as B
def bufs(r):
    """input buffers [(rows, partial, fmt, blocks, unit words)] in connection order, output buffers in block order"""
    h = r["hn"]; I = []; O = []
    rows_ = lambda src, dst, side: next(((int(p[2 + 0]) if side == 0 else int(p[-2])), p[-1]) for p in (b.split(", ") for b in r["buf"]) if p[0] in (src, f"auto_reshape_from_{src}_to_{dst}") and p[1] == dst)
    for j, src in enumerate(h["input"]):
        s = src.split("/")[-1]; n, m = rows_(s, r["name"], 1); sh = h["input_shapes"][j]; bl = r["inp"][j][1] if j < len(r["inp"]) else 0; pr = m == "PARTIAL_ROW"; host = "input" in s
        cc = sh[3] if host else up(sh[3], B.LI); u = cc if pr else -(-sh[2] // B.LI) * cc; fmt = "row" if bl > 1 and bl == n else "cons"; I.append(dict(n=n, p=pr, f=fmt, b=bl, u=u, S=0x1000 if fmt == "row" or n == 1 else up(u, 2), host=host))
    for g in sorted(r["out"]):
        b = [p for p in (b.split(", ") for b in r["buf"]) if p[0] == r["name"] and (p[1] in g[2] or g[2] == ["OUT"])]
        n, pr = int(b[0][2]), b[0][-1] == "PARTIAL_ROW"; sh = h["output_shapes"][0]; cc = up(sh[3], B.LO); u = cc if pr else -(-sh[2] // B.LO) * cc; fmt = "row" if g[1] > 1 and g[1] == n else "cons"; O.append(dict(n=n, p=pr, f=fmt, b=g[1], u=u, S=0x1000 if fmt == "row" or n == 1 else u, to=b[0][1]))
    return I, O
def feats(r):
    d = base(r); I, O = bufs(r); d.update(U=I[0]["u"], n=I[0]["n"], T=I[0]["S"], V=O[0]["u"], m=O[0]["n"], X=O[0]["S"]); return d, I, O
def mode(I, O): return "in:" + "+".join(f"{'P' if i['p'] else 'F'}{i['f'][0]}" for i in I) + " out:" + "+".join(f"{'P' if i['p'] else 'F'}{i['f'][0]}" for i in O)
if __name__ == "__main__":
    op, k, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); extra = sys.argv[4] if len(sys.argv) > 4 else "True"; G = collections.defaultdict(list); err = 0
    for r in rows():
        if not r["hn"] or r["hn"]["type"] != op: continue
        try: d, I, O = feats(r)
        except Exception as e: err += 1; continue
        if (d["k"], d["s"]) != (k, s) or len(I) > 1 and op in ("conv", "dw"): continue
        d["fused"] = 0; keys = dict(d, W8=-(-d["w"] // 8), O8=-(-d["o"] // 8), C8=-(-d["c"] // 8))
        if not eval(extra, dict(keys)): continue
        G["all"].append((d, I, O, r))
    print(op, k, s, "samples", len(G["all"]), "err", err, collections.Counter(mode(I, O) for d, I, O, r in G["all"])); L = G["all"]
    key = sys.argv[5] if len(sys.argv) > 5 else "0"; H = collections.defaultdict(list)
    for d, I, O, r in L: H[eval(key, dict(d, I=I, O=O, r=r))].append((d, I, O, r))
    for kk, L in sorted(H.items(), key=str):
        print("== mode", key, "=", kk, len(L), "distinct shapes", len({(d['h'], d['w'], d['c'], d['o']) for d, *_ in L})); TT = [terms(d) for d, *_ in L]
        for t in sorted({t for *_, r in L for t in r["L"]}):
            n = max(len(r["L"].get(t, [])) for *_, r in L); lin = []
            for i in range(n):
                v = [r["L"].get(t, [0] * n)[i] for *_, r in L]
                if len(set(v)) == 1:
                    if v[0] and v[0] != 0x1010001: lin.append(f"{i}={v[0]:x}")
                    continue
                f = find(list(zip(TT, v)), neg=(1024, 2048, 4096), consts=range(-300, 301)); lin.append(f"{i}: {f[0] if f else '???' + str([(d['w'], d['c'], d['o'], hex(x)) for (d, *_), x in list(zip(L, v))[:5]])}{'  |' + f[1] if len(f) > 1 else ''}")
            print("  ", hex(t), " ; ".join(lin))
