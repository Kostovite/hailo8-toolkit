"""gensd.py PREFIX N SEED: oracle probes with a conv split along the image width (defuse_type=SPATIAL)"""
import sys, random; pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed); ODD = len(sys.argv) > 4
for n in range(N):
    h = R.choice([12, 16, 20, 28, 32, 40, 56]); w = (R.choice([32, 40, 48, 56, 64, 80, 96, 112, 128, 160]) if h < 40 else R.choice([48, 56, 64, 80, 96])) - (R.choice([0, 1, 2, 3, 4, 4, 4, 5, 6, 7]) if ODD else 0); c = R.choice([8, 16, 24]); P = []; A = []; cur = "x"; i = 0
    for j in range(R.choice([3, 4])):
        k = R.choice([3, 3, 3, 3, 1]); s = 2 if k == 3 and min(h, w) > 24 and R.random() < .4 else 1; o = R.choice([8, 16, 16, 24, 32, 32, 48, 64]); w2 = -(-w // s); m = -(-w2 // 8); i += 1; P.append(f"a{j}=conv({cur},{o},{k}{',2' if s == 2 else ''})"); cur = f"a{j}"
        q = [z for z in (2, 2, 3, 4, 8) if z <= (m if ODD else m // 2)]
        if (j or R.random() < .5) and q and len(A) < 2: d = R.choice(q); L = f"conv{i}"; A.append(", ".join(f"{L}_sd{z}" for z in range(d)) + f", {L}_sdc = defuse({L}, {d}, defuse_type=SPATIAL)")
        h, w = -(-h // s), w2
    h0 = 0; H, W = [int(z) for z in ("0", "0")]
    print(f"{pre}{n}\tfps={R.choice([60, 300, 1500])},seed={seed * 1000 + n},h=%d,w=%d,c={c}|{'|'.join(P)}\t{';'.join(A)}" % (h0, W)) if 0 else rows_.append((P, A, c)) if 0 else None
    st = 1
    for p in P: st *= 2 if p.endswith(",2)") else 1
    print(f"{pre}{n}\tfps={R.choice([60, 300, 1500])},seed={seed * 1000 + n},h={h * st},w={w * st},c={c}|{'|'.join(P)}\t{';'.join(A)}")
