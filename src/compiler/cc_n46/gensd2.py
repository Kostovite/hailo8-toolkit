"""gensd2.py PREFIX N SEED: width-split probes for 3-channel first layers, depthwise layers and convs fused with an add"""
import sys, random; pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed)
def sd(L, d): return ", ".join(f"{L}_sd{z}" for z in range(d)) + f", {L}_sdc = defuse({L}, {d}, defuse_type=SPATIAL)"
for n in range(N):
    kind = n % 3 if len(sys.argv) < 5 else int(sys.argv[4]); h = R.choice([16, 24, 32, 40, 48]); w = R.choice([64, 80, 96, 112, 120, 128, 160, 192, 224]) if h < 40 else R.choice([64, 80, 96, 112]); w -= R.choice([0, 0, 4, R.randrange(8)]); P = []; A = []; pick = lambda w2, top=8: R.choice([z for z in (2, 2, 3, 4, 4, 6, 8) if z <= -(-w2 // 8) and z <= top])
    o = R.choice([8, 16, 16, 24, 32]); s = R.choice([2, 2, 1])
    if kind == 0:
        c = 3; w2 = -(-w // s); P = [f"a0=conv(x,{o},3,{s})", f"a1=conv(a0,{R.choice([16, 24, 32])},{R.choice([1, 3])})", f"a2=conv(a1,16,3)"]; A = [sd("conv1", pick(w2))]
        if R.random() < .5: A.append(sd("conv2", pick(w2)))
    elif kind == 1:
        c = R.choice([8, 16]); s = R.choice([1, 1, 2]); P = [f"a0=conv(x,{o},3)", f"a1=dw(a0,3,{s})", "a2=conv(a1,16,1)", "a3=dw(a2,3)", "a4=conv(a3,24,1)"]; w2 = -(-w // s); A = [sd("dw1", pick(w2)), sd("dw2", pick(w2))]
    else:
        c = R.choice([3, 8, 16]); w = max(w // R.choice([1, 2, 2, 4]), 32); k = R.choice([3, 3, 3, 1]); P = [f"a0=conv(x,{o},3)", f"a1=conv(a0,{R.choice([16, 32])},1)", f"a2=lin(a1,{o},{k})", "a3=addr(a2,a0)", "a4=conv(a3,16,3)"]; A = [sd("conv3", pick(w, 4))]
    print(f"{pre}{n}\tfps={R.choice([60, 300, 1500])},seed={seed * 1000 + n},h={h},w={w},c={c}|{'|'.join(P)}\t{';'.join(A)}")
