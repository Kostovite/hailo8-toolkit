"""genatt.py KIND N SEED PREFIX > LIST: probe nets for the layers of transformers (whole layers: fps=100). KIND: mv = space_to_depth / depth_to_space / table activation"""
import sys, random
kind, n, seed, pre = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; r = random.Random(seed); ACT = ["silu", "sigm", "tanh", "hsw"]
CH = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 16, 20, 24, 24, 32, 32, 40, 48, 64, 64, 96]
def mv():
    b = r.choice([2, 2, 2, 2, 4]); h = b * r.randint(4 if b == 2 else 2, 20 if b == 2 else 12); w = b * r.randint(4 if b == 2 else 2, 56 if b == 2 else 24); c = r.choice(CH if b == 2 else CH[:14]); x = r.choice([3, 8, 16]); k = r.choice([1, 1, 3]); o = r.choice([8, 16, 24, 32])
    s = f"h={h},w={w},c={x},fps=100,seed={r.randint(1, 9999)} | a=conv(x,{c},{r.choice([1, 3])}) | b=s2d(a,{b}) | "
    f = r.randint(0, 3)
    if f == 0: return s + f"d=conv(b,{o},{k})"
    if f == 1: return s + f"e={r.choice(ACT)}(b) | d=conv(e,{o},{k})"
    if f == 2: return s + f"d=conv(b,{4 * r.choice([1, 2, 3, 4, 6, 8])},{k}) | u=d2s(d,2) | v=conv(u,{o},{k})"
    return s + f"d=conv(b,{4 * r.choice([1, 2, 3, 4, 6, 8])},1) | u=d2s(d,2) | e={r.choice(ACT)}(u) | v=conv(e,{o},{k})"
def sf():   # softmax over the channels of a picture
    n = r.choice([8, 16, 24, 32, 40, 48, 64, 96, 100, 128, 13, 20, 50, 196]); h, w = r.choice([(r.randint(2, 20), r.randint(3, 60)), (1, r.randint(8, 200))])
    return f"h={h},w={w},c={r.choice([8, 16])},fps=100,seed={r.randint(1, 9999)} | a=conv(x,{n},1) | b=csoft(a)" + r.choice(["", " | d=conv(b,16,1)"])
def mh():   # attention block: hd heads, d channels, tokens of a h x w picture
    hd = r.choice([1, 2, 2, 4, 4, 8]); d = hd * r.choice([8, 16, 16, 24, 32]); h = r.randint(4, 14); w = r.randint(4, 14)
    if d > 128: d = 128
    return f"h={h},w={w},c=16,fps=100,seed={r.randint(1, 9999)} | i=conv(x,16,1) | q=lin(i,{d}) | k=lin(i,{d}) | v=lin(i,{d}) | tq=tok(q) | tk=tok(k) | tv=tok(v) | hq=heads(tq,{hd}) | hk=heads(tk,{hd}) | hv=heads(tv,{hd}) | kt=tr(hk) | m=mm(hq,kt) | s=soft(m) | o=mm(s,hv) | u=unh(o) | g=grid(u,{h},{w}) | e=conv(g,16,1)"
for i in range(n): print(f"{pre}{i}\t{globals()[kind]()}\t")
