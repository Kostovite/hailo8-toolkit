"""mover.py: exact copy of a 16-bit tensor, one word per clock cycle (stock: layers sh_from_X_to_Y). A 1x1 conv that copies needs about 10 x more cycles (RULES 101).
Program and tables by formula: 72 of 74 stock layers byte for byte (the other two write two buffers at once: not used). op = "copy", bits a16_w16_a16, one input, full rows."""
import json, os, copy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); up = lambda a, b: -(-a // b); T_ = None
def tpl():
    global T_
    if T_ is None: T_ = json.load(open(HERE + "/data/mover16.json"))
    return T_
def words(x): return up(x.wo, 4) * x.o
def tree(h, u):
    r = lambda n, *w: ("r", n, w); z = r(0, 0, 0, 0)
    return (z, ("l", 16, (z,)), ("l", h, (r(4, 0, 0, 0xa0), z, r(2, 0, 0, 0), z, z, ("l", u - 1, (r(0, 0x8040, 0x90000800, 0x8832),)), r(0, 0x8240, 0x90800800, 0x8c32), r(0, 0x200, 0x800000, 0x420), r(0, 0x40000, 0, 0x80000), z, ("l", 8, (r(0, 0x1000, 0, 0x40000),)), z)), z)
def ready(x, I, O):
    if x.bits != "a16_w16_a16": raise KeyError("mover: only 16 bit")
    if I[0]["p"] or O[0]["p"]: raise KeyError("mover: only full rows")
    u = words(x)
    if u < 3 or u > 8192: raise KeyError("mover: row size never seen")
    L = {int(a, 16): list(t) for a, t in tpl()["L"].items()}; a, b = L[0x8000], L[0xa000]
    a[2] = u - 1; a[9] = (I[0]["n"] - 1) * I[0]["S"]; a[33] = I[0]["S"]; b[2] = u - 1; b[10] = (O[0]["n"] - 1) * O[0]["S"]; b[34] = O[0]["S"]
    return tree(x.ho, u), L
def fields(): t = tpl(); return cp.deepcopy(dict(IA=t["IA"], APU=t["APU"], SC=t["SC"], WT=[b""]))
