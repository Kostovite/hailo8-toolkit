"""joinw.py: program of the join along the image width, 8 bit, full rows, written from the sizes. Per row: all channels of the left piece (Wa strips), then all channels of the right piece (Wb strips); a piece of one strip has one word,
a wider one W - 1 words "next strip" and one "last strip, next channel". Stock 329 of 329 (RULES 103.207)"""
r = lambda w, a, b, c: ("r", w, (a, b, c)); Z = r(0, 0, 0, 0)
def lp(n, *b): return b * n if n < 2 else (("l", n, tuple(b)),)
def part(W, first, last): return (Z, *(lp(W - 1, first) if W > 1 else (first,)), *((last,) if W > 1 else ()))
def gen(Wa, Wb, c, h):
    A = part(Wa, r(0, 0x8000, 0x80000800, 0x8812), r(0, 0x8200, 0x80800800, 0x8c3a)); B = part(Wb, r(0, 0x88000, 0x80000800, 0xa812), r(0, 0x88400, 0x80800800, 0xac3a))
    row = (r(4, 0, 0, 0xa0), Z, r(2, 0, 0, 0), Z, *lp(c, *A, r(0, 0x200, 0x800000, 0x428)), r(0, 0x800, 0, 0), r(0, 0x600, 0, 0), r(2, 0x300, 0, 0), Z, *lp(c, *B, r(0, 0x400, 0x800000, 0x428)), r(0, 0x800, 0, 0), r(0, 0x600, 0, 0), r(0, 0x500, 0, 0), r(0, 0x200, 0, 0), r(0, 0x400, 0, 0), r(0, 0, 0, 0x80000), Z, *lp(8, r(0, 0x1000, 0, 0x40000)), Z)
    return (Z, *lp(16, Z), *lp(h, *row), Z)
