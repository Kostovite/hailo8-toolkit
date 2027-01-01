"""gensd4.py PREFIX N SEED: width pieces behind a layer WITH a zero point (silu): conv 3x3 stride 1 / 2, groups per unit 1 .. 8, few channels too"""
import sys, random; pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed)
def sd(L, d): return ", ".join(f"{L}_sd{z}" for z in range(d)) + f", {L}_sdc = defuse({L}, {d}, defuse_type=SPATIAL)"
for n in range(N):
    P = []; A = []; cur = "x"; c = R.choice([3, 8, 16]); W = R.choice([4, 5, 6, 7, 8, 10, 12, 14, 16, 20]); h = R.choice([8, 12, 16, 20, 24, 28]); st = 1; W0 = W
    for j in range(4):
        k = 1 if j and R.random() < .12 else 3; s = 2 if k == 3 and W >= 4 and st < 4 and R.random() < .5 else 1; st *= s; W = -(-W // s); o = R.choice([8, 16, 16, 16, 24, 32, 32, 48, 64, 64, 96])
        P += [f"a{j}=lin({cur},{o},{k}{',2' if s == 2 else ''})", f"b{j}=silu(a{j})"]; cur = f"b{j}"; d = [z for z in (2, 3, 4, 5, 6, 8) if z <= W]
        if j and k == 3 and d:
            d = R.choice(d); L = f"conv{j + 1}"; A.append(sd(L, d)); G = -(-o // 8); g = R.choice([1, 1, 2, 2, 3, 4, 4, 6, 8]); m = min(8, -(-G // g))
            for z in range(d): A.append(f"compilation_param({L}_sd{z}, resources_allocation_strategy=manual_scs_selection, number_of_subclusters={m})")
    w0 = W0 * 8 - R.choice([0, 0, 0, 0, 0, 4, R.randrange(8)])
    print(f"{pre}{n}\tseed={seed * 1000 + n},h={h * st},w={w0},c={c}|{'|'.join(P)}\t{';'.join(A)}")
