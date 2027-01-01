"""mcctl.py HAR HEF CUT: control: the same net with one bias of the LAST layer and, in a second file, of the FIRST layer changed; both must differ from the exact engine"""
import sys; A = sys.argv[1:]; import mc, front, legal, numpy as np, fr40
for pos in (0, -1):
    net = front.load(A[0]); L = [x for x in net.L.values() if x.op == "conv"]; x = L[pos]; b = np.array(x.P["bias"]); b.reshape(-1)[0] += 4000; x.P = dict(x.P, bias=b); net = legal.run(mc.L_(**net.__dict__), {}); f = A[1] + f".c{pos}.hef"; mc.build(net, mc.cut(net, mc.given(net, A[2])), f); print("control", x.name, fr40.frames(A[0], f), flush=True)
