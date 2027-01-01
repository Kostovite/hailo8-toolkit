"""gchain.py PREFIX N SEED : random oracle nets (8 bit) of conv 1x1 / 3x3 (stride 1, 2), dw 3x3, pools, add, concat, all in one cluster per <= 9 layers, whole layers (fps=60)"""
import sys, random
pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed); easy = len(sys.argv) > 4
def ch(big=96):
    x = R.choice([8, 16, 16, 24, 32, 32, 40, 48, 64, 64, 80, 96, 128]); x = min(x, big); return x if R.random() < .75 or x <= 8 and R.random() < .5 else max(1, x - R.randrange(1, 8))
for n in range(N):
    h = R.randrange(9, 60); w = R.choice([R.randrange(8, 100), 8 * R.randrange(1, 14)]); c = R.choice([3, ch(), ch()]); T = {"x": (c, h, w)}; P = []; cur = "x"; budget = 60000; k_ = 0; prev = {}
    for i in range(R.randrange(3, 8)):
        c, h, w = T[cur]; y = f"a{i}"; r = R.random(); same = [q for q in T if T[q] == T[cur] and q != cur and q != "x"]
        if cur != "x" and same and r < .45 and not P[-1].split("=")[1].startswith(("add", "cat")): P.append(f"{y}=add({cur},{R.choice(same)})"); T[y] = T[cur]
        elif cur != "x" and r < .52 and [q for q in T if T[q][1:] == (h, w) and q not in (cur, "x")]: q = R.choice([q for q in T if T[q][1:] == (h, w) and q not in (cur, "x")]); P.append(f"{y}=cat({q},{cur})"); T[y] = (c + T[q][0], h, w)
        elif cur != "x" and r < .64: P.append(f"{y}=dw({cur},3)"); T[y] = (c, h, w)
        elif cur != "x" and r < .72 and h > 8 and w > 8: P.append(f"{y}={R.choice(['max', 'avg'])}({cur},2,2)"); T[y] = (c, h // 2, w // 2)
        else:
            k = R.choice([1, 1, 3, 3, 3]); s = 2 if k == 3 and R.random() < .2 and h > 8 and w > 8 else 1; o = c if R.random() < .4 else ch()
            while c * o * k * k > budget and o > 8: o = max(8, o // 2)
            if c * o * k * k > budget: break
            budget -= c * o * k * k; P.append(f"{y}=conv({cur},{o},{k}{',2' if s == 2 else ''})"); T[y] = (o, -(-h // s), -(-w // s))
        cur = y
    if len(P) < 2: continue
    c, h, w = T["x"]; print(f"{pre}{n}\tfps=60,seed={n},h={h},w={w},c={c}|{'|'.join(P)}\tplace({R.randrange(8)}, [{', '.join('{%s}' % p.split('=')[0] for p in P)}])")
