"""gensd3.py PREFIX N SEED [K]: probes with width pieces that use MANY subclusters (few groups per unit): every conv split along the width, units per piece set by hand"""
import sys, random; pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed); KS = sys.argv[4] if len(sys.argv) > 4 else "331"
def sd(L, d): return ", ".join(f"{L}_sd{z}" for z in range(d)) + f", {L}_sdc = defuse({L}, {d}, defuse_type=SPATIAL)"
for n in range(N):
    P = []; A = []; cur = "x"; c = R.choice([8, 16, 32]); W = R.choice([3, 4, 5, 6, 7, 8, 10, 12, 14]); h = R.choice([8, 12, 16, 24, 28]); st = 1; i = 0; L = []; W0 = W
    for j in range(3):
        k = int(R.choice(KS)); s = 2 if k == 3 and W >= 4 and st < 4 and R.random() < .45 else 1; st *= s; W = -(-W // s); o = R.choice([8, 16, 16, 24, 32, 32, 40, 48, 64, 64, 96, 128]); i += 1; L.append((k, s, o, W))
        P.append(f"a{j}=conv({cur},{o},{k}{',2' if s == 2 else ''})"); cur = f"a{j}"; d = [z for z in range(2, 8) if z <= W]
        if d:
            d = W if W < 8 and R.random() < .5 else R.choice(d); A.append(sd(f"conv{i}", d)); G = -(-o // 8); g = R.choice([1, 1, 1, 2, 2, 3]); m = min(8, -(-G // g))
            for z in range(d): A.append(f"compilation_param(conv{i}_sd{z}, resources_allocation_strategy=manual_scs_selection, number_of_subclusters={m})")
    w0 = W0 * 8 - R.choice([0, 0, 0, 0, 4, R.randrange(8)])
    print(f"{pre}{n}\tseed={seed * 1000 + n},h={h * st},w={w0},c={c}|{'|'.join(P)}\t{';'.join(A)}")
