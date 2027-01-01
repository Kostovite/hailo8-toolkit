"""cmpt.py OP [N]: groups the loop trees of one layer type of all my probes by shape-blind form (counts blanked) and prints each form with the shapes that use it"""
import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, "lay")
import lds, lp, collections, re
R = lds.rows(); G = collections.defaultdict(list); f = lambda t: tuple(x if x[0] == "r" else ("l", f(x[2])) for x in t); cn = lambda t: [z for x in t if x[0] == "l" for z in [x[1]] + cn(x[2])]
def show(t, d=0):
    for x in t:
        if x[0] == "r": print("   " + "  " * d + f"{x[1]:3d} {x[2][0]:08x} {x[2][1]:08x} {x[2][2]:08x}")
        else: print("   " + "  " * d + f"loop"); show(x[1], d + 1)
for r in R:
    if not r["hn"] or r["hn"]["type"] != A[0]: continue
    try: t = lp.tree(r["PROG"], r["L"][0xcc])
    except Exception as e: print("bad", r["probe"], r["name"], repr(e)[:80]); continue
    h = r["hn"]; I = h["input_shapes"][0]; O = h["output_shapes"][0]; b = [x.split(", ") for x in r["buf"] if r["name"] in x]
    pr = lambda j: "P" if any(x[-1] == "PARTIAL_ROW" and x[j] == r["name"] for x in b) else "F"
    G[f(t)].append((I[1:], O[1:], pr(1) + pr(0), cn(t), r["probe"]))
print(A[0], sum(map(len, G.values())), "layers", len(G), "forms")
for t, v in sorted(G.items(), key=lambda z: -len(z[1]))[:int(A[1]) if len(A) > 1 else 4]:
    print("-- form with", len(v), "layers"); [print("   ", x) for x in sorted(v)[:14]]
    if len(A) > 2: show(t)
