"""mid.py HAR LAYER P [G n]: one stride-2 conv in P width pieces, order mid forced on every piece; every form (n, G) on the chip"""
import sys, os; A = sys.argv[1:]; os.environ["OWN_TRY"] = "mid"; import owncc, front, fr40, layers as LY
f, k, p = A[0], A[1], int(A[2]); V0 = LY.variants; seen = set()
for G in range(1, 9):
    for n in (1, 2, 4):
        LY.variants = lambda x, G=G, n=n: [z for z in V0(x) if not x.name.startswith(k) or x.op != "conv" or z[2][0] == "mid" and z[2][1] == G and z[1] == n]
        try: o = f"{os.environ['OWN_TMP']}/mid{os.getpid()}.hef"; c = owncc.C(front.load(f), want={k: f"w{p}"} if p > 1 else {}); i = c.compile(o); print(os.path.basename(os.path.dirname(f)), "p", p, "G", G, "n", n, "R", -(-c.L[k + ("__w0" if p > 1 else "")].o // 8 // n // G), [(z.wo, z.sd["x0"]) for a, z in c.L.items() if a.startswith(k + "__w")], fr40.frames(f, o), flush=True)
        except front.Unsupported as e: seen.add(str(e)[-70:])
        except TypeError as e: seen.add(repr(e)[:80])
print("refused", seen)
