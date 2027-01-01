"""obsd.py PROBE..: every layer of a probe with its buffers, non-zero table words and loop tree (reading aid)"""
import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, "lay")
import lds, lp
def show(t, d=0):
    for x in t:
        if x[0] == "r": print("   " + "  " * d + f"{x[1]:3d} {x[2][0]:08x} {x[2][1]:08x} {x[2][2]:08x}" if len(x) > 2 and isinstance(x[2], tuple) else "   " + "  " * d + repr(x))
        else: print("   " + "  " * d + f"loop {x[1]}"); show(x[2], d + 1)
for a in A:
    n, _, f = a.partition("/")
    for r in lds.one(n):
        if f and r["name"] not in f.split(","): continue
        if not r["hn"]: print("--", n, r["name"], r.get("port"), r["inp"], r["out"], r.get("nb")); continue
        h = r["hn"]; print("=====", n, r["name"], h["type"], h["input_shapes"], h["output_shapes"][0], "nsc", r["nsc"], "in", r["inp"], "out", r["out"]); print("  buf", [b for b in r["buf"] if r["name"] in b])
        for k, v in sorted(r["L"].items()): print(f"  {k:5x}", {i: hex(w) if w > 4096 else w for i, w in enumerate(v) if w})
        print("  IA", r["IA"]); print("  APU", [[hex(v) for v in a] if a else a for a in r["APU"]]); print("  SC", [[hex(v) for v in a] if a else a for a in r["SC"]]); print("  WT", [w and (len(w), w[:64].hex(), w[-64:].hex()) for w in r["WT"]]); print("  WBLK", [w and (len(w), w[:64].hex()) for w in r["wblk"]])
        try: show(lp.tree(r["PROG"], r["L"][0xcc]))
        except Exception as e: print("  tree:", repr(e)[:200])
