"""slow.py HAR: the slowest layers when every layer may take its fastest writable form, and what the allocator does with each alone"""
import sys; A = sys.argv[1:]; import owncc, front, layers as LY, mcut
P = mcut.Plan(front.load(A[0]), log=lambda *a: None); r = []
for k in P.K:
    x = P.net.L[k]
    try: V = list(LY.variants(x))
    except Exception as e: r.append((9e9, k, str(e)[:60])); continue
    b = min(V, key=lambda v: v[0]) if V else (9e9, 0, 0); r.append((b[0], k, f"{x} n={b[1]} {b[2]} forms {len(V)} most SC {max((v[1] for v in V), default=0)}"))
for z in sorted(r, reverse=True)[:7]: print(z[0], z[1], z[2])
