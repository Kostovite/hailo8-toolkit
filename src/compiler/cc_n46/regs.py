"""regs.py HEF PREFIX_REGEX: registers outside the clusters that a file writes (last value per address and context)"""
import sys, re, struct; A = sys.argv[1:]; from hefw import *
hef, _, _, bo = load(A[0]); raw = open(A[0], "rb").read(); W = {}
def allops(h):
    g = h.network_groups[0]; yield 0, g.preliminary_config.operation
    for i, c in enumerate(g.contexts): yield i + 1, c.operations
for i, O in allops(hef):
    for op in O:
        for a in op.actions:
            k = a.WhichOneof("action")
            if k == "write_data_ccw_ptr":
                for ad, d, _ in stream(raw[bo + a.write_data_ccw_ptr.offset:][:a.write_data_ccw_ptr.size]):
                    if ad >= 0x20000000:
                        for j in range(len(d) // 4): W[ad + 4 * j] = struct.unpack_from("<I", d, 4 * j)[0]
for a, v in sorted(W.items()):
    if re.match(A[1], hex(a)) and v: print(hex(a), hex(v))
