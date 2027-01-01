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
                h, d = st.unpack_from("<II", M, p); w = h & 0x1fff; t = h >> 13; yield nm, c, (t & 7, d & 0x7fffffff), w; n += 1
                if t & 8 and t >> 4 != p >> 15: p = (t >> 4) * 0x8000
                elif t & 8 and not w: break
                else: p += 8 + (4 * w + 7) // 8 * 8
                if p + 8 >= len(M) or w == 0: break
if __name__ == "__main__":
    import collections
    for f in sys.argv[1:]:
        print(f[-14:]); R = collections.OrderedDict()
        for nm, c, (t, d), w in blocks(f):
            u = "WEIGHT" if d < 0x400000 and d & 0xffff >= 0x8000 else "SC" if d < 0x400000 else "IA" if d >> 20 == 4 else "xbar" if d >> 20 == 0xe else "APU" if d >> 20 in (12, 13) else "PROG" if 8 <= d >> 20 < 10 and d & 0x1ffff >= 0x10000 else "L" if d >> 20 < 10 else "port"
            k = (nm, c); q = R.setdefault(k, collections.Counter()); q[u, t] += w; q[u, t, "blocks"] += 1
        for k, q in R.items(): print("  ", *k, " ".join(f"{a[0]}/{a[1]}:{n}w/{q[a + ('blocks',)]}" for a, n in q.items() if len(a) == 2))
