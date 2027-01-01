"""iol.py: learned I/O block (host side format converters, frame registers, routing) for one input + one output"""
from iov import *; from lib import Fit, ev, amb, findkey; import hashlib
def nums(I, O, cl):
    d = {}
    for p, (h, w, c) in (("i", I), ("o", O)):
        W8 = -(-w // 8); C8 = -(-c // 8); u = W8 * c; d.update({p + "h": h, p + "w": w, p + "c": c, p + "W8": W8, p + "C8": C8, p + "c8": 8 * C8, p + "u": u, p + "u8": W8 * 8 * C8, p + "wc": w * c, p + "8wc": 8 * W8 * c, p + "8wc8": 64 * W8 * C8, p + "wc8": w * 8 * C8, p + "hwc": h << 16 | w * c, p + "h8wc": h << 16 | 8 * W8 * c, p + "h8wc8": h << 16 | 64 * W8 * C8, p + "hwc8": h << 16 | w * 8 * C8, p + "(W8-1)c": (W8 - 1) * c, p + "(W8-1)c8": (W8 - 1) * 8 * C8, p + "u-W8": u - W8, p + "7c8/8": 7 * C8, p + "ue": u + u % 2, p + "u8-W8": W8 * 8 * C8 - W8, p + "c-1": c - 1, p + "(c-1)W8": (c - 1) * W8, p + "u4": -(-u // 4) * 4, p + "u4b": -(-w * c // 32)})
    return d
def disc(I, O, cl):
    q = {"cl": cl, "hub": cl // 2}
    for p, (h, w, c) in (("i", I), ("o", O)):
        for m in (2, 4, 8): q[f"{p}w%{m}"] = w % m; q[f"{p}c%{m}"] = c % m; q[f"{p}h%{m}"] = h % m
        u8 = -(-w // 8) * -(-c // 8) * 8
        for t in (1, 2, 3, 4): q[f"{p}W8<{t+1}"] = min(-(-w // 8), t + 1); q[f"{p}C8<{t+1}"] = min(-(-c // 8), t + 1); q[f"{p}c<{t+1}"] = min(c, t + 1)
        q[f"{p}wc%8"] = w * c % 8; q[f"{p}wc%32"] = w * c % 32 > 0
        for r in range(1, 9): q[f"{p}rows<{r}"] = 4096 // u8 < r; q[f"{p}h*u>{r}k"] = h * u8 > 4096 * r; q[f"{p}h<{4*r}"] = h < 4 * r
    a, b = ([x[0] * -(-x[1] // 8) * -(-x[2] // 8) * 8, x[1] * x[2]] for x in (I, O)); q["i>o"] = a[0] > b[0]; q["iu>ou"] = a[1] > b[1]
    return q
class One(Fit): pass
def terms_(d): return dict(d)
import lib; 
class IOFit(Fit):
    def __init__(s, D, Q): f = lib.tvec; lib.tvec = terms_; Fit.__init__(s, D, Q); lib.tvec = f
def data():
    S = []
    for v in pickle.load(open("/dev/shm/hailo_swarm/m2/ios.pkl", "rb")): I, O = v["I"][0][1:], v["O"][0][1:]; S.append((nums(I, O, 0), disc(I, O, v["cls"][0]), v))
    u = {}; return [u.setdefault((str(v["I"]), str(v["O"]), v["cls"][0]), (d, q, v)) for d, q, v in S if (str(v["I"]), str(v["O"]), v["cls"][0]) not in u]
if __name__ == "__main__":
    S = data(); print("distinct", len(S)); X = [(q, tuple(v["order"])) for d, q, v in S]; F, b = findkey(X, maxn=5); print("pattern key", F, b)
    G = amb(X, F)[2]; print([(k, dict(collections.Counter({len(a) if len(a) != 17 else hex(a[6]): n for a, n in v.items()}))) for k, v in G.items()][:12])
    for pat in {t for _, t in X}:
        A = [s for s in S if tuple(s[2]["order"]) == pat]; f = IOFit([s[0] for s in A], [s[1] for s in A]); al = sorted(A[0][2]["R"]); bad = []; txt = {}
        for a in al:
            y = [s[2]["R"].get(a, 0) for s in A]
            if len(set(y)) > 1:
                w = f.word(y)
                if w is None: bad.append((hex(a), len(set(y))))
                else: txt[hex(a)] = w
        print("PATTERN", len(pat), hex(pat[6]) if len(pat) == 17 else "", "n", len(A), "words with formula", len(txt), "without", bad[:40], len(bad)); print("   ", [(a, w) for a, w in txt.items() if w[0] == "f"][:40])
