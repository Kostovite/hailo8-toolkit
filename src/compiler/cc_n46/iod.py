"""iod.py HEF...: everything of a HEF outside the cluster images: actions in order (register writes shown as address:words), header fields"""
from hefw import *; import re
def dump(f, full=False):
    raw = open(f, "rb").read(); hef, _, _, bo = load(f); g = hef.network_groups[0]; out = []
    for i, op in enumerate(list(g.preliminary_config.operation) + [q for c in g.contexts for q in c.operations]):
        out.append(f"OP {i} trig " + re.sub(r"\s+", " ", str(op.trigger)))
        for a in op.actions:
            k = a.WhichOneof("action"); m = getattr(a, k)
            if k == "write_data_ccw_ptr":
                rr = [(ad, d) for ad, d, _ in stream(raw[bo + m.offset:bo + m.offset + m.size])]; cl = [x for x in rr if 0x11000000 <= x[0] < 0x20000000]; rs = [x for x in rr if not 0x11000000 <= x[0] < 0x20000000]
                if rs or full: out.append(f"  ccw ch{m.cfg_channel_index} " + " ".join("%x:%s" % (ad, ",".join("%x" % w for w in struct.unpack("<%dI" % (len(d) // 4), d))) for ad, d in rs))
                elif not out[-1].startswith("  ccw image"): out.append("  ccw image")
            else: out.append(f"  {k} " + re.sub(r"\s+", " ", str(m)))
    return out
if __name__ == "__main__":
    for f in sys.argv[1:]: print("\n".join(x[:420] for x in dump(f)))
