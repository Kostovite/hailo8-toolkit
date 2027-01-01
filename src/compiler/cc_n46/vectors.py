"""vectors.py OUT_DIR NAME=HAR ..: test vectors for a port: every call of the parts is recorded with its input and its output (coding of export.py)
parts: encode (layer program tree -> bytes, labels, rows), crossbar (units, wires -> words), image (units, wires, contents -> chunks, bitmaps), place (graph -> places), hef (net description -> file bytes).
Each net is compiled twice; the two files must be the same."""
import sys, os, json, gzip, copy, hashlib; ARGV = list(sys.argv)
import owncc, front, asm, xbar, hefnew, lib2; from export import enc, dec
class PL:
    """the placer runs as a child process: stdin and stdout text are the vector"""
    run = staticmethod(lambda cmd, input=None, **k: REAL(cmd, input=input, **k))
REAL = owncc.subprocess.run
REC = {}; ON = [False]
def wrap(mod, name, part, cap):
    f = getattr(mod, name)
    def g(*a, **k):
        if not ON[0] or len(REC.setdefault(part, [])) >= cap: return f(*a, **k)
        if part == "place": r = f(*a, **k); REC[part].append((json.loads(k["input"]), json.loads(r.stdout))); return r
        i = copy.deepcopy((a, k)); r = f(*a, **k)
        out = r
        if part == "hef": out = open(a[1], "rb").read(); i = ((i[0][0],) + ("OUT",) + tuple(i[0][2:]), i[1])
        REC[part].append((i, copy.deepcopy(out))); return r
    for m in [mod] + [m for m in sys.modules.values() if m is not mod and getattr(m, name, None) is f]: setattr(m, name, g)
if __name__ == "__main__":
    o = ARGV[1]; os.makedirs(o, exist_ok=True)
    for x in ((lib2.enc, "encode", "encode", 40), (xbar, "emit", "crossbar", 8), (asm, "image", "image", 4), (PL, "run", "place", 4), (hefnew, "make", "hef", 1)): wrap(*x)
    owncc.subprocess = type("S", (), dict(run=staticmethod(PL.run)))
    for a in ARGV[2:]:
        n, h = a.split("="); REC.clear(); H = []
        for r in (1, 0):
            ON[0] = bool(r); t = f"/dev/shm/hailo_swarm/m2/vec_{n}.hef"; owncc.C(front.load(h)).compile(t); H.append(hashlib.sha256(open(t, "rb").read()).hexdigest()); os.remove(t)
        c = {}
        for p, L in REC.items():
            try: s = json.dumps([dict(input=enc(i), output=enc(r)) for i, r in L], separators=(",", ":"))
            except Exception as e: c[p] = "FAIL " + repr(e)[:150]; continue
            open(f"{o}/{n}.{p}.json.gz", "wb").write(gzip.compress(s.encode(), 6, mtime=0)); c[p] = len(L)
        print(n, "same file twice:", H[0] == H[1], c)
