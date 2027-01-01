"""reloc.py NAME SEED OUT [bad]: take an oracle HEF, give every unit of its clusters a NEW random legal place (own placement, OR-tools in a child process), rebuild all placement words with xbar.py / asm.py.
bad = one crossbar select word wrong (control)"""
from asmt import *; import xbar, asm, hefw, subprocess, random
OR = os.path.join(HERE, "../../ortools_env/bin/python")
def newplace(name, seed):
    if seed == 0:   # identity: the oracle place itself
        return {c: {i: x["ix"] for i, x in enumerate(obs(name)["N"]) if x["cl"] == c} for c in {x["cl"] for x in obs(name)["N"] if x["cl"] >= 0}}
    r = subprocess.run([OR, "-c", f"import sys; sys.path.insert(0,{HERE!r}); import mkplace as m, json; u=m.U({name!r}); N,E=u.ctx[0]; print(json.dumps({{c: m.place(N,E,c,{seed}, fixio=True) for c in sorted({{x['cl'] for x in N if x['cl']>=0}})}}))"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-300:]; return {int(c): {int(i): v for i, v in d.items()} for c, d in json.loads(r.stdout).items()}
def offwords(L):
    """where a two-input layer keeps the base offsets of its inputs: word 0, or words 2 and 26 (second concat form)"""
    return (2, 26) if not (L[0x8000][0] or L[0x9000][0]) and max(L[0x8000][26], L[0x9000][26]) >= 0x1000 else (0,)
def main(name, seed, out, bad=False):
    f = f"{D}/{name}/m.hef"; hef, ver, _, bo = hefw.load(f); raw = open(f, "rb").read(); o = obs(name); PL = newplace(name, seed); K = {}; moved = 0
    for nm, c, w, U, ED, B, _ in samples(name):
        sq = seqact(o, c); M = mem(B, U["SC"], sq); X = asm.disasm(B, U); X.update({("WT", s): b for s, b in wt_of(M).items()}); P = PL[c]; N = o["N"]; mp = {(S[N[i]["t"]], N[i]["ix"]): v for i, v in P.items()}
        moved += sum(N[i]["ix"] != v for i, v in P.items()); U2 = {k: {mp[k, u] for u in v} for k, v in U.items()}; ED2 = collections.defaultdict(list)
        for (A, Bk, t), v in ED.items(): ED2[A, Bk, t] = [(mp[A, a], mp[Bk, b]) for a, b in v]
        X2 = {}
        for k, v in X.items(): kd = {"LPROG": "L", "WT": "SC"}.get(k[0], k[0]); X2[k[0], mp[kd, k[1]]] = v
        # base offset of a second input buffer: (first block of the input - lowest block seen by the aligner) * 0x1000
        for l in U["L"]:
            if 0x9000 not in X["L", l]: continue
            inp = [b for b, a in ED["M", "L", "READ"] if a == l]; ia = [b for a, b in ED["L", "IA", "LAYE"] if a == l][0]; rk = lambda m, i: xbar.rank("M", "IA", m, i); base = min(rk(m, ia) for m in inp); st = [t for t in (0x8000, 0x9000)]
            W0 = offwords(X["L", l]); src0 = {t: next(m for m in inp if (rk(m, ia) - base) * 0x1000 == X["L", l][t][W0[0]]) for t in st}; l2, ia2 = mp["L", l], mp["IA", ia]; b2 = min(rk(mp["M", m], ia2) for m in inp)
            q = {a: list(v) for a, v in X2["L", l2].items()}; [q[t].__setitem__(z, (rk(mp["M", src0[t]], ia2) - b2) * 0x1000) for t in st for z in W0]; X2["L", l2] = q
        used = set(U2["M"]); wb = {mp["M", m // 0x8000]: d for m, d in o["other"][c].items() if m % 0x8000 == 0}; order = sorted(U2["L"])
        free = [m for m in range(128) if m not in wb]; ch, sq2 = asm.image(U2, ED2, X2, order, free[1:])
        if bad:   # control: wrong select of one busy crossbar register
            x = bytearray(ch[0]); ia = sorted(U2["IA"])[0]; p = 8 + 4 + 4 * ia; x[p] ^= 1; ch[0] = bytes(x)
        K[c] = dict(chunks=ch, start=free[0], slots=free[1:], extra=wb, sq=sq2, lcu={l: mp["L", l] for l in U["L"]})
    hefw.write(raw, hef, bo, K, None, out); print("MADE", out, "clusters", len(K), "units moved", moved, "of", sum(len(p) for p in PL.values()))
if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), sys.argv[3], len(sys.argv) > 4)
