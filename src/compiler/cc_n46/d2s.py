"""d2s.py: depth to space by 2 (half of a transposed conv): channel 4 k + 2 r + c of pixel (i, j) -> channel k of pixel (2 i + r, 2 j + c). 8 bit, full rows in and out, any width.
One pair of 8-pixel words (left and right phase) gives two words side by side; per output row: channels x strips pairs."""
r = lambda h, *w: ("r", h, w); DOT = r(0, 0, 0, 0); H = r(0, 0x1000, 0, 0x40000); F = r(0, 0x200, 0x10800000, 0x428)
PAIR = (r(0, 0x8000, 0x2000, 0x800), r(0, 0, 0x2020, 0x800), r(2, 0, 0x20, 0), r(0, 0x8000, 0x80000024, 0x8032), F, r(0, 0, 0x80000026, 0x8032))
lpn = lambda n, x: x if n == 1 else (("l", n, x),)
def tree(h, W, o, V):
    end = PAIR if V == 2 * W else PAIR[:4]   # an odd number of output strips: the last pair has no right word
    row = lpn(o, lpn(W - 1, (DOT,) + PAIR) + (F,) + end if W > 1 else (DOT,) + end); two = lambda e: row + (F, ("l", 8, (H,)), DOT) + row + (F, r(0, 0x40000, 0, 0x80000), DOT, ("l", 8, (H,)), DOT) + e; J = (r(4, 0, 0, 0), DOT)
    return (DOT, ("l", 16, (DOT,)), r(4, 0, 0, 0xa0), DOT) + two(()) + (lpn(h - 2, J + two(())) if h > 2 else ()) + J + two((DOT,))
def tables(W, V, o, I, O):
    i, q = I[0], O[0]
    T = {0: {0: 1, 1: 1, 4: 1, 5: 1, 25: 2 ** (len(O) + 1) - 2}, 0x120: {3: 2, 59: 0xf1f, 62: 0xff800}, 0xb000: {1: 0xfff}, 0xd000: {1: 0xfff}, 0xe000: {1: 0xfff},
         0x8000: {1: 0xfff, 2: W, 3: W - 1, 4: 4 * W * (o - 1), 5: 2 * W, 9: (i["n"] - 1) * i["S"], 15: 2, 16: 2, 17: 2, 26: W, 27: 1, 28: 4 * W, 29: 2 * W, 33: i["S"]}, 0xa000: {1: 0xfff, 2: V * o - 1, 9: (q["n"] - 1) * q["S"], 26: 1, 33: q["S"]}}
    return T
def ready(x, I, O):
    import kcol
    if x.bits != "a8_w8_a8" or any(b["p"] for b in I + O) or getattr(x, "sd", None): raise KeyError("depth to space: 8 bit, full rows")
    W, V = -(-x.w // 8), -(-x.wo // 8)
    if x.h < 2: raise KeyError("depth to space of one row")
    return tree(x.h, W, x.o, V), kcol.lists(tables(W, V, x.o, I, O))
