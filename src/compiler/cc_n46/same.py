"""same.py OP K S F [n]: full contents (tables, program, IA, APU, SC, weights) of our writer against every n-th oracle layer"""
import sys; A = sys.argv[1:]; import mkconv, mylib as ML, cont, num, collections, layers
op, k, s, fu = A[0], *map(int, A[1:4]); C = collections.Counter(); ex = {}
PR = A[5] if len(A) > 5 else ""
for e in [e for e in ML.fam(op, k, s, fu) if e["r"]["probe"].startswith(PR)][::int(A[4]) if len(A) > 4 else 5]:
    r = e["r"]
    try: P = num.par(r["probe"])[r["name"]]; X = cont.content(op, k, s, fu, cont.spec({z: e[z] for z in ("h", "w", "c", "ho", "wo", "o", "nsc")}, e["I"], e["O"], e["var"], k, P), P)
    except KeyError as x: C[e["od"], "refused " + str(x)[:40]] += 1; continue
    b = cont.same(X, r); q = tuple(b); C[e["od"], "equal" if not b else "+".join(b)] += 1; b and ex.setdefault((e["od"], q), (r["probe"], r["name"], b))
print(dict(C)); print(list(ex.values())[:5])
