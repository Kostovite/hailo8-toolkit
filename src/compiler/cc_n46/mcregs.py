"""mcregs.py FILE.hef: I/O registers per context (state after all writes that belong to it), compared with ioblk.direct + route"""
import sys, collections; from hefw import *; import hef_dump
IOA = lambda a: a >= 0x20000000
def ctxregs(f):
    """[{addr: word}] per context: what is in force when the context runs: written in the preliminary part (context 0) or at the end of the context before"""
    raw = open(f, "rb").read(); hef, _, _, bo = load(f); g = hef.network_groups[0]; n = len(g.contexts); R = []
    def writes(ops_, sel):
        W = {}
        for op in ops_:
            for a in op.actions:
                if a.WhichOneof("action") == "write_data_ccw_ptr":
                    m = a.write_data_ccw_ptr
                    for ad, d, _ in stream(raw[bo + m.offset:bo + m.offset + m.size]):
                        if ad >= 0x20000000:
                            for i in range(len(d) // 4): W[ad + 4 * i] = struct.unpack_from("<I", d, 4 * i)[0]
        return W
    R.append(writes(g.preliminary_config.operation, 0))
    for c in g.contexts[:-1]: R.append(writes(c.operations, 1))
    return R, writes(g.contexts[-1].operations, 1) if n > 1 else None, g
def edges(cx):
    out = []
    for e in cx.metadata.edge_layers:
        L = getattr(e, e.WhichOneof("edge")); b = getattr(L, "edge_layer_base", None); s = e.context_switch_info
        if b is None: out.append(("?", e.WhichOneof("edge"))); continue
        out.append(("out" if e.direction else "in", {0: "host", 1: "ctx", 2: "ddr"}[s.edge_connection_type], f"s{b.sys_index}", (b.height, b.width, b.features), "pad", (b.padded_width, b.padded_features), "f", b.format, "buf", b.core_bytes_per_buffer, b.core_buffers_per_frame, "B", b.data_bytes, "port", [(z.cluster_index, z.index) for z in b.buffer_indices], "peer", [(c.index, c.sys_index) for c in s.connected_contexts], L.name))
    return out
HUB = os.environ.get("HUB")
def base():
    import json; W = {int(a, 16): v for a, v in json.load(open(os.path.join(HERE, "data/io_direct.json")))["words"].items()}; return W
def diff(r):
    """registers that differ from the constant block of ioblk.direct (routing table apart, only its used entries)"""
    W = base(); return {hex(a): (hex(r.get(a, 0)), hex(W.get(a, 0))) for a in sorted(set(r) | set(W)) if r.get(a, 0) != W.get(a, 0) and a >> 16 != 0x2904}, {hex(a): hex(v) for a, v in sorted(r.items()) if a >> 16 == 0x2904 and v != 0x3f and (a & 0x3fff) < 0x98}
if __name__ == "__main__":
    for f in sys.argv[1:]:
        R, last, g = ctxregs(f); print("####", f)
        for i, (r, cx) in enumerate(zip(R, g.contexts)):
            print("CTX", i); [print("  ", *e) for e in edges(cx)]; d, h = diff(r); print("   io", {k: v for k, v in d.items() if k[:6] not in ("0x2020", "0x2060", "0x2070")}, "conv", collections.Counter(k[:6] for k in d if k[:6] in ("0x2020", "0x2060", "0x2070"))); print("   hub", h) if HUB else 0
        print("reload of context 0 equals preliminary:", None if last is None else {hex(a): (hex(last[a]), hex(R[0].get(a, -1))) for a in last if last[a] != R[0].get(a)})
