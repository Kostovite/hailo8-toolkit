"""keys1.py: phrase keys of the generator (gpt.py) for stride 1; stride 2 keeps gpt.keys"""
import lnb as B, gpt; _k = gpt.keys
def keys(e, r, v, q):
    d = _k(e, r, v, q)
    if e["ho"] != e["h"]: return d
    rl, vl = r == e["ho"] - 1, v == e["V"] - 1; d["load"] += (e["nsc"] > 1,); d["iter"] = (e["G"], r == 0, rl, v == 0, (e["w"] % B.LN * 8 // B.LN or 8) if vl else 0, e.get("fr") or 0); d["nxt"] = ("e",) if rl else ("l" if r == e["ho"] - 2 else "m",); return d
gpt.keys = keys
