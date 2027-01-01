"""gena.py PREFIX N SEED: oracle probes for all image widths (w mod 8 = 0..7): chains of conv 3x3 s1 / s2, dw 3x3 s1 / s2, max pool, add, concat with small channel counts"""
import sys, random
pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed)
for n in range(N):
    c = R.choice([3, 8, 16, 24]); h = R.randrange(12, 50); w = R.randrange(10, 72)
    if w % 8 == 0 and R.random() < .6: w += R.randrange(1, 8)
    x0 = (c, h, w); cur = "x"; P = []; T = {"x": x0}
    for i in range(R.randrange(4, 8)):
        c, h, w = T[cur]; y = f"a{i}"; r = R.random(); s = 2 if min(h, w) > 11 and R.random() < .3 else 1; o = R.choice([16, 16, 24, 32, 32, 40, 48, 64]); same = [q for q in T if T[q] == T[cur] and q not in (cur, "x")]; cat = [q for q in T if T[q][1:] == (h, w) and q not in (cur, "x")]
        if i and same and r < .12: P.append(f"{y}=add({same[-1]},{cur})"); T[y] = T[cur]
        elif i and cat and r < .2 and c + T[cat[-1]][0] < 100: P.append(f"{y}=cat({cat[-1]},{cur})"); T[y] = (c + T[cat[-1]][0], h, w)
        elif i and r < .42: P.append(f"{y}=dw({cur},3{',2' if s == 2 else ''})"); T[y] = (c, -(-h // s), -(-w // s))
        elif i and r < .48 and min(h, w) > 11: P.append(f"{y}=max({cur},2,2)"); T[y] = (c, h // 2, w // 2)
        elif r > .93: P.append(f"{y}=conv({cur},{o},1)"); T[y] = (o, h, w)
        else: P.append(f"{y}=conv({cur},{o},3{',2' if s == 2 else ''})"); T[y] = (o, -(-h // s), -(-w // s))
        cur = y
    c, h, w = x0; print(f"{pre}{n}\tfps={R.choice([60, 300, 1000, 2000])},seed={seed * 1000 + n},h={h},w={w},c={c}|{'|'.join(P)}\t")
