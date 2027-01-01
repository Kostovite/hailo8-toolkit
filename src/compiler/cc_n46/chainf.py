"""chainf.py NAME LAYER: every form (order, groups, subclusters) of LAYER whose weights need a chain of 2+ L3 blocks, one file each, on the chip"""
import sys; A = sys.argv[1:]; import owncc, front, layers as LY, fr40
T = "/dev/shm/hailo_swarm/m2/"; har = T + f"p/{A[0]}/q.har"; k = A[1]; F = []
x = owncc.C(front.load(har)).net.L[k]; F = [(n, v) for _, n, v in LY.variants(x) if LY.l3blocks(x, n, v) > 1]; O = LY.variants; print(A[0], x, "forms", len(F))
for n, v in F:
    LY.variants = lambda y: [z for z in O(y) if y.name != k or z[1:] == (n, v)]
    try: c = owncc.C(front.load(har), want={k: 1}); i = c.compile(T + f"m/{A[0]}_f.hef"); assert i["var"][k][0] == (n, v)
    except Exception as e: print(n, v, "blocks", LY.l3blocks(x, n, v), "refused", str(e)[-90:], flush=True); continue
    print(n, v, "blocks", LY.l3blocks(x, n, v), i["est_fps"], fr40.frames(har, T + f"m/{A[0]}_f.hef"), flush=True)
