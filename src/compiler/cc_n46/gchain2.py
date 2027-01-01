"""gchain2.py PREFIX N SEED: like the bench nets: stride-2 stages, residual blocks with the add fused into a linear conv, bottlenecks, CSP / dense concats, FPN (nearest x2 + fused add), max pool; 8 bit, whole layers"""
import sys, random
pre, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed)
for n in range(N):
    h, w = [R.choice([16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112]) for _ in "ab"]; w = w if R.random() < .5 else h; c = R.choice([3, 3, 16, 24, 32, 48]); P = []; T = {"x": (c, h, w)}; i = 0; B = 55000
    def add(op, src, o=None, k=None, s=1, extra=""):
        global i, B
        c, h, w = T[src]; y = f"a{i}"; i += 1
        if op in ("conv", "lin"): P.append(f"{y}={op}({src},{o},{k}{',2' if s == 2 else ''})"); T[y] = (o, -(-h // s), -(-w // s)); B -= c * o * k * k
        elif op == "dw": P.append(f"{y}=dw({src},3{',2' if s == 2 else ''})"); T[y] = (c, -(-h // s), -(-w // s))
        elif op in ("max", "avg"): P.append(f"{y}={op}({src},2,2)"); T[y] = (c, h // 2, w // 2)
        elif op == "up": P.append(f"{y}=up({src})"); T[y] = (c, 2 * h, 2 * w)
        elif op in ("addr", "add"): P.append(f"{y}={op}({src},{extra})"); T[y] = T[src]
        elif op == "cat": P.append(f"{y}=cat({src},{extra})"); T[y] = (c + sum(T[q][0] for q in extra.split(",")), h, w)
        return y
    o = R.choice([8, 16, 16, 24, 32]); cur = add("conv", "x", o, 3, R.choice([1, 2, 2]))
    while i < R.randrange(5, 9) and B > 0:
        c, h, w = T[cur]; r = R.random()
        if r < .25 and c * c * 18 < B: a = add("conv", cur, c, 3); b = add("lin", a, c, 3); cur = add(R.choice(["addr", "add"]), b, extra=cur)
        elif r < .4: q = max(8, c // 4); a = add("conv", cur, q, 1); b = add("conv", a, q, 3); d = add("lin", b, c, 1); cur = add("addr", d, extra=cur)
        elif r < .55 and c * c * 9 < B: a = add("conv", cur, c, 1); b = add("conv", a, c, 3); d = add("cat", a, extra=b); cur = add("conv", d, c, 1)
        elif r < .65 and h > 11 and w > 11 and h % 2 == 0 and w % 2 == 0: a = add("conv", cur, c, 1) if R.random() < .5 else cur; b = add("max", a) if R.random() < .5 else add("dw", a, s=2); d = add("lin", b, c, 1); u = add("up", d); cur = add("cat", u, extra=cur) if R.random() < .5 else add("add", add("lin", cur, c, 1), extra=u)
        elif r < .8: a = add("dw", cur, s=R.choice([1, 2]) if h > 11 and w > 11 else 1); cur = add("conv", a, R.choice([c, 2 * c, 16, 32, 64]), 1)
        elif h > 11 and w > 11: o = R.choice([c, 2 * c]); cur = add("conv", cur, o if c * o * 9 < B else max(8, c // 2), 3, 2)
        else: cur = add("conv", cur, R.choice([16, 32, 40, 64]), 1)
    if R.random() < .5: cur = add("lin", cur, R.choice([10, 32, 32, 20]), 1)
    c, h, w = T["x"]; ns = [p.split("=")[0] for p in P]; cl = R.sample(range(8), 1 + (len(ns) - 1) // 9); al = ";".join(f"place({q}, [{', '.join('{%s}' % z for z in ns[9 * j:9 * j + 9])}])" for j, q in enumerate(cl)) if 0 else ""
    print(f"{pre}{n}\tfps=60,seed={n},h={h},w={w},c={c}|{'|'.join(P)}\t{al}")
