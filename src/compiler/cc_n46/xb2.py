"""xb2.py: value of each crossbar register against the units wired to its owner. prints, per register family, value field -> source offset"""
from xb1 import *
if __name__ == "__main__":
    Q = samples(); T = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    FAM = [("IAa", 0xe00004, 4, "IA", 32), ("APa", 0xe00084, 16, "APU", 20), ("APb", 0xe001c4, 32, "APU", 20), ("X444", 0xe00444, 4, "SC", 64), ("INa", 0xe00544, 16, "IN", 8), ("OUTa", 0xe005c4, 4, "OUT", 8), ("SCa", 0xe007b4, 4, "SC", 64), ("APc", 0xe008b4, 4, "APU", 20), ("IAb", 0xe00904, 4, "IA", 32)]
    IN_ = lambda ED, K, b: [(k[0], k[2], a) for k, v in ED.items() for a, z in v if k[1] == K and z == b]; OUT_ = lambda ED, K, a: [(k[1], k[2], z) for k, v in ED.items() for q, z in v if k[0] == K and q == a]
    want = sys.argv[1:]
    for n, base, st, K, cnt in FAM:
        if n not in want: continue
        for nm, c, w, U, ED, B, o in Q:
            for u in sorted(U[K]):
                v = [w.get(base + st * u + 4 * j, 0) for j in range(st // 4)]; print(n, u, [hex(x) for x in v], "in", sorted(IN_(ED, K, u)), "out", sorted(OUT_(ED, K, u)))
