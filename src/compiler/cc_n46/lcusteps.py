"""lcusteps.py FILE.hef: every layer unit of any HEF (stock or own): clock cycles per frame of its program and its outer loops, slowest first"""
import sys, os, collections; A = sys.argv[1:]; import struct, owncc, lp, layers as LY, obs
from ccwdec import records
def programs(f):
    im = collections.OrderedDict(); cl = {}; R = {}
    for r in records(f):
        a = r["addr"]
        if 0x11000000 <= a < 0x20000000: im.setdefault(a, []).append(r["data"])
    for a, q in im.items(): cl.setdefault((a - 0x11000000) >> 25, {})[(a - 0x11000000) & 0x1ffffff] = b"".join(q)
    for c, d in cl.items():
        h0 = [k for k, v in d.items() if k % 0x8000 == 0x7fc0 and len(v) == 64]
        if len(h0) != 1: print("cluster", c, "start?", len(h0)); continue
        o = h0[0] + 64; end = False; d[0x7fc0] = d.pop(h0[0])
        out = []
        while o in d and not end:
            for t, x, b in obs.blocks(d.pop(o))[0]:
                end = x == 0xe012a0; pt = t & 7
                if out and out[-1][3] and x == out[-1][1] + len(out[-1][2]) and not pt: out[-1][2] += b; out[-1][3] = bool(t & 8)
                else: out.append([16 | pt, x, bytearray(b), bool(t & 8)])
            o += 0x8000
        for _, x, b, _ in out:
            z = obs.lcu(x)
            if z: l, q = z; R.setdefault((c, l), {})[q] = bytes(b)
    return R
def loops(t, d=0):
    r = []
    for x in t:
        if x[0] != "r": r.append(f"{x[1]}*({loops(x[2], d + 1)})" if d < 5 else "..")
    return " ".join(r)
if __name__ == "__main__":
    Z = []; R = programs(A[0])
    for (c, l), q in R.items():
        p = b"".join(q[k] for k in sorted(q) if k >= 0x10000); lab = obs.W(q.get(0xcc, b""))
        try: t = lp.tree(p, lab + [0] * (20 - len(lab))); Z.append((LY.steps(t), c, l, loops(t)))
        except Exception as e: Z.append((0, c, l, "not read: " + repr(e)[:80]))
    Z.sort(reverse=True); print(A[0].split("/")[-1], len(Z), "units, slowest", Z[0][0], "->", round(400e6 / max(1, Z[0][0]), 1), "FPS")
    for z in Z[:int(A[1]) if len(A) > 1 else 40]: print(*z[:3], z[3][:110])
