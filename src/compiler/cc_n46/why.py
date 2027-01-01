"""why.py NAME LAYER: chosen variant, program class, how many shapes support it, loop counters with formulas; nearest oracle layers"""
import sys; A = sys.argv[1:]; import owncc, front, layers as LY, mylib as ML, cont, collections, mkconv
h = A[0] if "/" in A[0] else f"/dev/shm/hailo_swarm/m2/n/{A[0]}/q.har"; c = owncc.C(front.load(h)); mode = c.modes(); var = c.alloc(mode, 60); x = c.L[A[1]]; I, O = c.bufs(A[1], mode, var); n, v = var[A[1]]; f = LY.family(x); e = LY.spec(x, I, O, n, v); M = cont.lib(*f); k = ML.key(e, *M["K"]); t = M["map"][k]; q = M["tpl"][t]
print(x, n, v, "class", k, "rows", len(t), "shapes", q["ns"]); print("I", I, "O", O)
print([(j, ML.ev(g, e), g[1][1:] if g[0] == "f" else g) for j, g in enumerate(q["c"]) if ML.ev(g, e)])
L = [z for z in ML.fam(*f) if ML.key(z, *M["K"]) == k]
for z in L[:12]: print(z["r"]["probe"], z["r"]["name"], z["h"], z["w"], z["c"], z["o"], z["nsc"], z["var"], [(b["n"], b["f"], b["b"], b["S"]) for b in z["I"]], [(b["n"], b["f"], b["b"], b["S"]) for b in z["O"]], [y for y in ML.cnts(z["r"]["PROG"]) if y])
