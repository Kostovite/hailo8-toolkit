"""gense.py SEED N PREFIX: probe list for the layers of a squeeze-excite block (global average pool, dense, broadcast, multiply), average pools K x K and products of two maps"""
import sys, numpy as np; seed, n, p = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; r = np.random.default_rng(seed)
for i in range(n):
    t = r.choice(["se", "avg", "mul"], p=[.6, .2, .2]); ci = int(r.choice([8, 16, 24])); C = int(r.choice([8, 16, 24, 32, 40, 48, 64, 72, 96, 128, 144, 192, 256])) if r.random() < .8 else int(r.integers(5, 90)); k0 = int(r.choice([1, 3]))
    if t == "se": h, w = [int(z) for z in r.choice([7, 8, 14, 16, 20, 28, 32, 40, 56, 64, 80], 2)] if r.random() < .6 else [int(z) for z in r.integers(4, 65, 2)]; h, w = (h, h) if r.random() < .4 else (h, w); M = max(8, C // 4); s = f"a=conv(x,{C},{k0}) | g=gap(a) | f=conv(g,{M},1) | s=sfc(f,{C}) | m=mul(a,s) | z=conv(m,16,1)"
    elif t == "avg": K = int(r.integers(3, 9)); h, w = K * int(r.integers(1, 8)), K * int(r.integers(1, 8)); s = f"a=conv(x,{C},{k0}) | g=avg(a,{K},{K}) | z=conv(g,16,1)"
    else: h, w = [int(z) for z in r.integers(4, 65, 2)]; s = f"a=conv(x,{C},{k0}) | b=conv(x,{C},1) | m=mul(a,b) | z=conv(m,16,1)"
    print(f"{p}{i}\th={max(h, 2)},w={max(w, 2)},c={ci},fps=100,seed={i} | {s}\t")
