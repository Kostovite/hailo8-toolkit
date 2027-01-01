"""control instruction = 120 data bits + 8-bit SECDED Hamming check in byte 15: check[0:7] = xor of positions of the set data bits
(data bits fill positions 3,5,6,7,9,... skipping powers of two), bit 7 = parity over data and check bits."""
import numpy as np
POS = [p for p in range(1, 128) if p & (p - 1)]
def ecc(row):
    v = int.from_bytes(row[:15], "little"); s = 0; n = 0
    for i, p in enumerate(POS):
        if v >> i & 1: s ^= p; n ^= 1
    return s | ((n ^ (bin(s).count("1") & 1)) << 7)
ok = lambda row: any(row) and ecc(row) == row[15]
if __name__ == "__main__":
    import os; from ctl import imgs; from collections import Counter
    tot = Counter(); first = {}; rnd = np.random.default_rng(0)
    for c in sorted(os.listdir("out")):
        if "z=1" in c or not os.path.exists(f"out/{c}/m.hef"): continue
        try: im = max(imgs(c), key=lambda t: len(t[1]))[1]
        except Exception: continue
        best = None
        for off in range(0, 16, 4):
            good = [i for i in range(off, min(0x3000, len(im) - 16), 16) if ok(im[i:i+16])]
            if best is None or len(good) > len(best): best = good
        # longest run of valid rows
        runs = []
        for i in best:
            if runs and i - runs[-1][1] == 16: runs[-1][1] = i
            else: runs.append([i, i])
        a, z = max(runs, key=lambda r: r[1] - r[0]); tot["cases"] += 1; first[c] = (hex(a), hex(z + 16), (z - a) // 16 + 1, len(best))
        tot[hex(a)] += 1
    print(tot); [print(c, first[c]) for c in ("base","h=8","k=1","k=5","c=4","c=64","o=64","w=10","s=2","d=2","n=2")]
    r = rnd.integers(0, 256, (20000, 16), dtype=np.uint8); print("random rows passing by luck: %.2f%%" % (100 * np.mean([ok(bytes(x)) for x in r])))
