"""show.py regex: per layer, shapes + buffers + non-zero words of every table"""
from asmt import *
def lay(o, c, U, B): return asm.disasm(B, U)
if __name__ == "__main__":
    for nm, c, w, U, ED, B, o in samples(sys.argv[1]):
        X = asm.disasm(B, U); print("##", nm, c, o["spec"], o["buf"])
        for l, d in layers(o, c).items():
            n = o["nm"][l]; print("  ", n, dict(d))
            for k, v in X.items():
                if k[0] in ("L", "IN", "OUT") and k[1] in d.get(k[0], []):
                    for a, q in sorted(v.items()): print("      ", k[0], hex(a), " ".join(f"{i}:{x:x}" for i, x in enumerate(q) if x and not (x == 0x01010001)))
                if k[0] in ("IA", "SC") and k[1] in d.get(k[0], []): print("      ", k[0], " ".join(f"{i}:{x:x}" for i, x in enumerate(v) if x))
            for q in d.get("L", []): p = X["LPROG", q]; print("       PROG", len(p) // 16)
