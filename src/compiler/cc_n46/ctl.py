"""ctl.py WHAT HAR ...: control = one program word (or offset) changed on purpose; the chip must then give wrong output. WHAT = fuse (word of the second input, gp81), mac (first multiply step takes the wrong select bit, gp81 / gph), g11 (the same in a 16-bit 1x1). Only data words, no store words: a missing store would leave the chip waiting"""
import sys; A = sys.argv[1:]; W = A.pop(0); import lib2, gp81, gp11, gph
cnt = [0]; done = [0]
def ch(t, a, b):
    if t[0] == "l": return ("l", t[1], tuple(ch(z, a, b) for z in t[2]))
    if tuple(t[2]) == a and not done[0]: done[0] = 1; cnt[0] += 1; return ("r", t[1], b)
    return t
MAC = ((0x210000, 0x80000800, 0x8820), (0x200000, 0x80000800, 0x8820)); S = dict(fuse=((0x88000, 0, 0xa02b), (0x88000, 0, 0xa00b)), mac=MAC, g11=MAC)[W]
def wrap(m):
    g = m.gen
    def f(*a): done[0] = 0; return tuple(ch(z, *S) for z in g(*a))
    m.gen = f
for m in {"g11": [gp11], "fuse": [gp81], "mac": [gp81, gph]}[W]: wrap(m)
sys.argv = ["go.py"] + A; exec(open("go.py").read()); print("words changed", cnt[0])
