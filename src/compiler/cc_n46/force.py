"""force.py HAR LAYER nsc:order:G[:P|F] ...: compile with one layer forced to a variant, run on the chip"""
import sys, json; A = sys.argv[1:]; import verify, owncc
h = A[0] if "/" in A[0] else f"/dev/shm/hailo_swarm/m2/n/{A[0]}/q.har"; al = owncc.C.alloc
for z in A[2:]:
    n, od, G = z.split(":")[:3]
    def alloc(s, mode, budget):
        v = al(s, mode, budget); x = s.L[A[1]]; v[A[1]] = (int(n), (od, int(G), 0)); I, O = s.bufs(A[1], mode, v); print("known:", owncc.LY.known(x, I, O, *v[A[1]]), end=" "); return v
    owncc.C.alloc = alloc
    try: r = verify.run(h); print(z, r.get("exact"), r.get("refused", ""), flush=True)
    except Exception as e: print(z, "ERR", repr(e)[:150], flush=True)
