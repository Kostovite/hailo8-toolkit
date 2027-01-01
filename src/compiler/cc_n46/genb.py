"""genb.py PREFIX REPS SEED [widths]: oracle probes at the image widths of the bench nets: chains of conv 3x3 / 1x1, dw 3x3 (stride 1, 2), concat, max pool; weights up to 8 subclusters, several speeds"""
import sys, random
pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed); WD = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [5, 7, 8, 10, 12, 13, 14, 16, 20, 24, 26, 28, 32, 40, 48, 52, 56, 64, 80, 96, 104, 112, 128, 160, 224]
CH = [8, 16, 16, 24, 32, 32, 48, 64, 64, 96, 96, 128, 128, 192, 256, 384, 512]; n = 0
for rep in range(N):
    for w in WD:
        big = w > 64; h = R.randrange(9, 22) if not big else R.randrange(9, 14); T = {"x": (R.choice([3, 16, 32]) if not big else R.choice([3, 8, 16]), h, w)}; P = []; cur = "x"; tot = 0
        for i in range(R.randrange(3, 6)):
            c, h, w1 = T[cur]; y = f"a{i}"; r = R.random(); same = [q for q in T if T[q][1:] == (h, w1) and q not in (cur, "x")]
            if cur != "x" and same and r < .15: q = R.choice(same); P.append(f"{y}=cat({q},{cur})"); T[y] = (c + T[q][0], h, w1)
            elif cur != "x" and r < .32: s = R.choice([1, 1, 2]) if h > 8 else 1; P.append(f"{y}=dw({cur},3{',2' if s == 2 else ''})"); T[y] = (c, -(-h // s), -(-w1 // s))
            elif cur != "x" and r < .37 and h > 8 and w1 > 8: P.append(f"{y}=max({cur},2,2)"); T[y] = (c, h // 2, w1 // 2)
            else:
                k = 1 if r > .85 else 3; o = R.choice(CH if not big else CH[:11])
                while c * o * k * k > 131072 or tot + c * o * k * k > 400000: o //= 2
                if o < 8: break
                tot += c * o * k * k; P.append(f"{y}=conv({cur},{o},{k})"); T[y] = (o, h, w1)
            cur = y
        if len(P) < 2: continue
        c, h, w1 = T["x"]; print(f"{pre}{n}\tfps={R.choice([60, 60, 300, 1000, 3000])},seed={seed * 1000 + n},h={h},w={w1},c={c}|{'|'.join(P)}\t"); n += 1
