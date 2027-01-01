"""hefw.py: write a HEF file. rewrite(container bytes, clusters) replaces everything that belongs to the clusters; the rest (header, I/O cluster registers) is changed by the caller.
clusters = {c: dict(chunks=[bytes], start=L3 block holding the start pointer, slots=[L3 block of every chunk], extra={block: bytes}, sq=sequencer bitmaps, lcus=[(LCU number, ...)])}"""
import struct, sys, os; HERE = os.path.dirname(os.path.abspath(__file__)); [sys.path.append(os.path.join(HERE, x)) for x in ("../../hefre", "../../hefre/onefac")]
from hef_dump import load; from hefpatch import rehash; from ccwdec import stream
CW = lambda c: 0x11000000 + 0x2000000 * c; LE = lambda c, l: 0x108001dc + 0x2000000 * c + 0x20000 * l - 0x800000 + 0x800000
def rec(a, d): s = struct.pack("<II", len(d) // 4 - 1, a) + d; return s + bytes(-len(s) % 8)
def ops(hef): g = hef.network_groups[0]; return list(g.preliminary_config.operation) + [q for cx in g.contexts for q in cx.operations]
def cluster_stream(c, k, skip=()):
    sl = k["slots"]; h = (sl[0] * 16 + 8) << 13; hd = struct.pack("<16I", *[0] * 14, h, (0 if bin(h).count("1") & 1 else 1 << 31)); s = rec(CW(c) + k["start"] * 0x8000 + 0x7fc0, hd)
    for i, x in enumerate(k["chunks"]): s += b"" if sl[i] in skip else rec(CW(c) + sl[i] * 0x8000, x)
    for b, x in sorted(k.get("extra", {}).items()): s += b"" if b in skip else rec(CW(c) + b * 0x8000, x)
    return s
def write(raw, hef, bo, clusters, regs, out, patch=None):
    """clusters by number (same cluster set as in the container); regs(addr, data) -> data for all other records"""
    ver = struct.unpack(">I", raw[4:8])[0]; h0 = {2: 44, 3: 56}[ver]; blob = b""; done = set(); acts = []
    for op in ops(hef):
        for a in op.actions:
            k = a.WhichOneof("action"); m = getattr(a, k)
            if k == "write_data_ccw_ptr": acts.append((op, a, m))
            if k == "enable_sequencer" and m.cluster_index in clusters:
                q = clusters[m.cluster_index]["sq"]; m.active_apu_bitmap = q["apu"]; m.active_ia_bitmap = q["ia"]; m.active_sc_bitmap = q["sc"]; m.active_l2_bitmap = q["l2"]
                m.l2_write_0, m.l2_write_1, m.l2_write_2, m.l2_write_3 = q["l2w"]; m.initial_l3_info.initial_l3_index = clusters[m.cluster_index]["start"]
                m.initial_l3_legacy = 0x7fc00 | clusters[m.cluster_index]["start"]
            if k in ("enable_lcu", "disable_lcu") and m.cluster_index in clusters: m.lcu_index = clusters[m.cluster_index]["lcu"][m.lcu_index]; m.lcu_enable_address = LE(m.cluster_index, m.lcu_index)
    for op, a, m in acts:
        s = b""
        for ad, d, _ in stream(raw[bo + m.offset:bo + m.offset + m.size]):
            if 0x11000000 <= ad < 0x21000000 - 0x1000000 or 0x11000000 <= ad < 0x20000000:
                c = ad - 0x11000000 >> 25
                if c not in done: done.add(c); s += cluster_stream(c, clusters[c])
            else: s += rec(ad, regs(ad, d) if regs else d)
        if s: m.offset = len(blob); m.size = len(s); blob += s
        else: op.actions.remove(a)
    pb = hef.SerializeToString(); hdr = bytearray(raw[:h0]); hdr[8:12] = struct.pack(">I", len(pb)); assert ver == 2
    if struct.unpack(">Q", raw[20:28])[0] == len(raw) - bo: hdr[20:28] = struct.pack(">Q", len(blob))
    open(out, "wb").write(rehash(bytearray(hdr + pb + blob)))
