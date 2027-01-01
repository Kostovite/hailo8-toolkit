"""gensd5.py PREFIX N SEED: first layers of detectors: wide pictures (320 .. 640), 3 channels, stride 2, cut along the width; second and third layer wide too (silu: zero point)"""
import sys, random; pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed)
def sd(L, d): return ", ".join(f"{L}_sd{z}" for z in range(d)) + f", {L}_sdc = defuse({L}, {d}, defuse_type=SPATIAL)"
for n in range(N):
    P = []; A = []; cur = "x"; c = 3 if R.random() < .8 else 8; w = R.choice([256, 320, 384, 416, 448, 512, 640, 640, 640]); h = R.choice([16, 24, 32, 40, 48]); W = w // 8
    for j in range(3):
        s = 2 if j < 2 else 1; W = -(-W // s); o = R.choice([[8, 16, 16, 24, 32], [16, 32, 32, 48, 64], [8, 16, 32, 64]][j]); P += [f"a{j}=lin({cur},{o},3{',2' if s == 2 else ''})", f"b{j}=silu(a{j})"]; cur = f"b{j}"
        d = R.choice([z for z in (2, 3, 4, 4, 5, 6, 8) if z <= W]); L = f"conv{j + 1}"; A.append(sd(L, d)); G = -(-o // 8); g = R.choice([z for z in (1, 2, 3, 4, 6, 8) if z <= G]); m = min(8, -(-G // g))
        for z in range(d): A.append(f"compilation_param({L}_sd{z}, resources_allocation_strategy=manual_scs_selection, number_of_subclusters={m})")
    print(f"{pre}{n}\tseed={seed * 1000 + n},h={h},w={w},c={c}|{'|'.join(P)}\t{';'.join(A)}")
