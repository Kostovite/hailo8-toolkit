"""genp.py PREFIX N SEED: oracle probes for max pool 2x2 and dw 3x3 stride 2 (and dw stride 1) at all widths: 1x1 convs between them"""
import sys, random
pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed)
for n in range(N):
    c0 = R.choice([3, 8, 16]); h = R.randrange(16, 60); w = R.randrange(9, 100); h0, w0 = h, w; c = R.choice([8, 16, 24, 32, 48]); P = [f"a0=conv(x,{c},1)"]; cur = "a0"; k = 0
    for i in range(6):
        if min(h, w) < 6: break
        r = R.random(); k += 1; y = f"a{k}"
        if r < .55: P.append(f"{y}=max({cur},2,2)"); h, w = h // 2, w // 2
        elif r < .85: P.append(f"{y}=dw({cur},3,2)"); h, w = -(-h // 2), -(-w // 2)
        else: P.append(f"{y}=dw({cur},3)")
        cur = y; k += 1; c = R.choice([8, 16, 24, 32, 48, 64]); P.append(f"a{k}=conv({cur},{c},1)"); cur = f"a{k}"
    print(f"{pre}{n}\tfps={R.choice([60, 500, 2000])},seed={seed * 1000 + n},h={h0},w={w0},c={c0}|{'|'.join(P)}\t")
