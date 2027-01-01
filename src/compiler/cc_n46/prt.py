"""prt.py HEF: port tables (IN 0xa.., OUT 0xb..) of every configuration image of a file, and layer tables on request"""
import sys; from hefw import *
import struct as st
def blocks(f):
    raw = open(f, "rb").read(); hef, _, _, bo = load(f); g = hef.network_groups[0]
    for nm, O in [("prelim", g.preliminary_config.operation)] + [(f"part{i}", c.operations) for i, c in enumerate(g.contexts)]:
        mem = {}; starts = []
        for op in O:
            for a in op.actions:
                k = a.WhichOneof("action")
                if k == "write_data_ccw_ptr":
                    m = a.write_data_ccw_ptr
                    for ad, d, _ in stream(raw[bo + m.offset:bo + m.offset + m.size]):
                        if ad < 0x20000000 and ad >= 0x11000000: c = ad - 0x11000000 >> 25; M = mem.setdefault(c, bytearray(1 << 22)); o = ad - 0x11000000 - (c << 25); M[o:o + len(d)] = d
                if k == "enable_sequencer": starts.append((a.enable_sequencer.cluster_index, a.enable_sequencer.initial_l3_info.initial_l3_index))
        for c, s in starts:
            M = mem.get(c)
            if M is None: continue
            p = s * 0x8000 + 0x7fc0 + 56; h, _ = st.unpack_from("<II", M, p); p = (h >> 13 >> 4) * 0x8000; n = 0
            while n < 100000:
                h, d = st.unpack_from("<II", M, p); w = h & 0x1fff; t = h >> 13; yield nm, c, d & 0x7fffffff, list(st.unpack_from(f"<{w}I", M, p + 8)); n += 1
                if t & 8 and t >> 4 != p >> 15: p = (t >> 4) * 0x8000
                elif t & 8 and not w: break
                else: p += 8 + (4 * w + 7) // 8 * 8
                if p + 8 >= len(M) or w == 0: break
if __name__ == "__main__":
    for nm, c, d, w in blocks(sys.argv[1]):
        if d >> 20 in (0xa, 0xb) : print(nm, c, "IN" if d >> 20 == 0xa else "OUT", d >> 16 & 15, hex(d & 0xffff), {i: hex(x) for i, x in enumerate(w) if x})
