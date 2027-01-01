"""owncc/lib.py (learned library: template key + counters + word formulas) run on my probes together with the core agent's probes; nothing in owncc is edited.
 python xlib.py test OP K S [f] | python xlib.py var"""
import sys, os, re, pickle, collections; import rows as RW
H0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../owncc_layers"); LW = "/dev/shm/hailo_layers/w"; CO = "/dev/shm/hailo_swarm/m2"
import lds, num, vari, pcls, keyf, lfit, feat
_R = None
def allrows(rx=".*", refresh=False):
    """my rows first, then the core agent's (read only copy of his cache)"""
    global _R
    if _R is None:
        A = dict(pickle.load(open(RW.RP, "rb"))); B = pickle.load(open(CO + "/lds.pkl", "rb")) if os.path.exists(CO + "/lds.pkl") else {}; B.update({k: v for k, v in pickle.load(open(os.environ["STRIPS"], "rb")).items() if not isinstance(v, str)} if os.environ.get("STRIPS") else {}); global _ALL; _ALL = [r for n, v in {**B, **A}.items() for r in v if not (r['hn'] and r.get('L') and len(r['L'].get(0xa000) or [0] * 36) < 36)]; [_l3(r) for r in _ALL]; _R = [r for r in _ALL if not (r["hn"] and _bits(r["hn"]) != BITS[0])]
        if os.environ.get("OWN_SD"): import sdrow; Z = sdrow.rows([r for r in _ALL if re.match(".?.?sd|.se|s[tp]_", r["probe"])]); Z = [r for r in Z if not r.get("wblk") or any(r["wblk"])]; [_l3(r) for r in Z]; _ALL = Z + [r for r in _ALL if r["probe"].startswith("wsd") and r["name"] not in {q["name"] for q in Z if q["probe"] == r["probe"]}]; _R = [r for r in Z if _bits(r["hn"]) == BITS[0]]
    return [r for r in _R if re.fullmatch(rx, r["probe"])]
def _l3(r):
    """conv with overflow weights in L3: the two start words as if all weights were in the subcluster (l3.py), so that such layers train the same library"""
    if r["hn"] and r["hn"]["type"] == "conv" and any(r.get("wblk") or []) and r["L"] and not r.get("l3") and __import__("lnb").LN != 4:
        r["l3"] = 1; S = len(r["WT"][0]); m = max(len(b) for b in r["wblk"] if b); L = r["L"][0xe000]; L[6] = L[30] = (0x4000 - S - m) // 16
def everyrow():
    allrows(); return _ALL
_bits = lambda h: h.get("quantization_params", {}).get("precision_mode", "a8_w8_a8"); BITS = [os.environ.get("BITS", "a8_w8_a8")]
for m in (lds, num, vari, pcls, keyf, lfit, feat): m.rows = allrows
par0 = num.functools.lru_cache(6)(lambda probe: num.loadpar(next(p for p in (f"{LW}/out/{probe}/q.har", f"{CO}/p/{probe}/q.har") if os.path.exists(p))))
import sdrow as SDR; _p0 = par0; par0 = num.functools.lru_cache(6)(lambda probe: SDR.Par(_p0(probe))); num.par = vari.par = par0; vari.VP = CO + "/variants_lay.pkl"   # own cache: never write into the folder of the layer agent
_ws = num.wsteps
def wsteps(K, rs, order="r1"):
    """'mid' = two passes, each over all rounds: middle kernel row, then the two outer rows interleaved"""
    if order != "mid": return _ws(K, rs, order)
    kh, kw, ci, co = K.shape; g8 = 8 * max(g + 1 for r in rs for g in r); K = num.np.pad(K, ((0, 0),) * 3 + ((0, max(g8 - co, 0)),)); out = []
    for ys in ((1,), (0, 2)):
        for r in reversed(rs):
            if r: G = [8 * g + l for g in reversed(r) for l in num.LN]; st = [(y, x, i) for i in range(ci - 1, -1, -1) for x in range(kw - 1, -1, -1) for y in ys]; y, x, i = num.np.array(st).T; out.append(K[y, x, i][:, G].reshape(-1))
    return num.np.concatenate(out)
num.wsteps = vari.wsteps = wsteps
if __name__ == "__main__":
    if sys.argv[1] == "var":
        if "again" in sys.argv: V = {k: v for k, v in pickle.load(open(vari.VP, "rb")).items() if v and not isinstance(v, str)}; pickle.dump(V, open(vari.VP, "wb"))
        V = vari.variants(); C = collections.defaultdict(collections.Counter)
        for r in allrows():
            if r["hn"] and r["hn"]["type"] in ("conv", "dw"): b = feat.base(r); v = V[r["probe"], r["name"]]; C[r["hn"]["type"], b["k"], b["s"], len(r["hn"]["input"])][v if not v or isinstance(v, str) else (v[0], v[2])] += 1
        for k, v in C.items(): print(k, dict(v))
    else: import lib; s = open(num.HERE + "/lib.py").read(); s = s[s.index('if __name__ == "__main__":'):]; exec(compile(s, "lib_main", "exec"), {**lib.__dict__, "__name__": "__main__"})
