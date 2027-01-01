"""genk.py PREFIX N SEED KIND: oracle probes of large / other kernels, chains with 1x1 convs and pools between. KIND: k = conv 5x5 7x7 s1 s2, small images and all widths; K = many input channels; x = fixed list given in KIND"""
import sys, random
pre, N, seed, kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; R = random.Random(seed)
for n in range(N):
    c0 = R.choice([3, 8, 8, 16]); h = R.randrange(14, 44); w = R.choice([R.randrange(10, 90), 8 * R.randrange(2, 12)]); h0, w0 = h, w; P = []; cur = "x"; c = c0; j = 0; ks = R.choice([[5], [7], [5, 7]])
    for i in range(R.choice([3, 4, 5])):
        if min(h, w) < 10: break
        k = R.choice(ks); s = 2 if R.random() < .35 else 1; o = R.choice([8, 8, 16, 16, 24, 32, 40, 48, 64, R.randrange(5, 60)]); 
        if kind == "K": o = R.choice([16, 32, 64, 64, 96, 128])
        P.append(f"a{j}=conv({cur},{o},{k},{s})"); cur = f"a{j}"; j += 1; h, w = -(-h // s), -(-w // s); c = o
        if R.random() < .3: o = R.choice([8, 16, 24, 32, 48]); P.append(f"a{j}=conv({cur},{o},1)"); cur = f"a{j}"; j += 1; c = o
    print(f"{pre}{n}\tfps={R.choice([60, 300, 1000, 2000, 4000])},seed={seed * 1000 + n},h={h0},w={w0},c={c0}|{'|'.join(P)}\t")
