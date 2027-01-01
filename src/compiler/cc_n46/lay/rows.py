"""per-layer position-free contents of my probes, through owncc/lds.py (read only): rows(regex) -> list of dicts (probe, name, hn, inp, out, L, PROG, IA, APU, SC, WT, ...), cached in data/rows.pkl"""
import sys, os, re, pickle, warnings
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../owncc_layers"); W = os.environ.get("LCW", "/dev/shm/hailo_layers/w"); os.environ["OWNCC_P"] = W + "/out"; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]   # this copy, not turbo/owncc
import obs as _o; _o.C = W + "/obs"; os.makedirs(_o.C, exist_ok=True)
import lds; lds.LP = HERE + "/data/rows_raw.pkl"; lds.D = W + "/out"
import xb1; from lds import *
LW = os.environ.get("LCW", "/dev/shm/hailo_layers/w"); RP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../owncc_layers/data/rows.pkl")
_dis = asm.disasm
def disasm(B, U):
    """lane blocks (APU, IA, SC) that were cut at a 32 KiB chunk edge are joined again before they are split over the units"""
    out = []; i = 0; B = list(B)
    while i < len(B):
        t, d, b = B[i]; n = 43 * len(U["APU"]) if 0xc00000 <= d < 0xe00000 else 6 * len(U["IA"]) if d >> 20 == 4 else 7 * len(U["SC"]) if d < 0x400000 and d & 0xffff < 0x8000 else 0; i += 1
        while n and len(b) < 4 * n and i < len(B) and B[i][1] >> 20 == d >> 20 and t & 7: b = bytes(b) + bytes(B[i][2]); i += 1
        out.append((t, d, b))
    return _dis(out, U)
asm.disasm = disasm
def safe(n):
    try: r = one(n)
    except Exception as e: import traceback; return n, [], traceback.format_exc()[-300:]
    q = f"{_o.C}/{n}.pkl"; os.path.exists(q) and os.remove(q)
    return n, r, None
def rows(rx=".*", refresh=True):
    C = pickle.load(open(RP, "rb")) if os.path.exists(RP) else {}; D = LW + "/out"; new = [n for n in sorted(os.listdir(D)) if n not in C and os.path.exists(f"{D}/{n}/graph.pb") and os.path.exists(f"{D}/{n}/ok")] if refresh and os.path.isdir(D) else []
    if new:
        from multiprocessing import Pool
        with Pool(8) as p:
            for n, r, e in p.imap(safe, new, chunksize=2): (C.__setitem__(n, r) if not e else print("ERR", n, e))
        t = RP + f".{os.getpid()}"; pickle.dump(C, open(t, "wb"), 4); os.replace(t, RP)
    return [r for n, v in C.items() if re.fullmatch(rx, n) for r in v]
if __name__ == "__main__":
    R = rows(sys.argv[1] if len(sys.argv) > 1 else ".*"); print(len(R), "layers", collections.Counter((r["hn"] or {}).get("type", r.get("port", "?")) for r in R).most_common())
    for r in R[:int(sys.argv[2]) if len(sys.argv) > 2 else 0]: print("##", r["probe"], r["name"], {k: (v if len(str(v)) < 200 else type(v).__name__ + str(len(v))) for k, v in r.items() if k not in ("probe", "name", "hn", "L")}); print("   ", {hex(a): " ".join(f"{i}:{x:x}" for i, x in enumerate(q) if x and x != 0x1010001) for a, q in sorted((r.get("L") or {}).items())})
