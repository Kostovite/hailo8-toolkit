"""mcdump.py FILE.hef: per context: actions in order (runs folded), operations and their triggers, address blocks written, edge layers"""
import sys, collections; from hefw import *; import hef_dump
def folded(op, raw, bo):
    out = []; last = None
    for a in op.actions:
        k = a.WhichOneof("action"); m = getattr(a, k)
        if k == "write_data_ccw_ptr":
            b = [(ad, len(d) // 4) for ad, d, _ in stream(raw[bo + m.offset:bo + m.offset + m.size])]; r = collections.OrderedDict()
            for ad, n in b: g = f"C{ad - 0x11000000 >> 25}" if 0x11000000 <= ad < 0x21000000 - 0x1000000 else hex(ad >> 16) if ad > 0x1000000 else hex(ad); r[g] = r.get(g, 0) + n
            t = f"ccw[ch{m.cfg_channel_index}] {m.size}B {dict(r)}"
        elif k in ("enable_lcu", "disable_lcu"): t = f"{k} C{m.cluster_index}" + (f" done {m.lcu_kernel_done_address},{m.lcu_kernel_done_count}" if k[0] == "e" else ""); 
        else: t = k + " " + str(m).replace("\n", " ")
        if out and out[-1][0] == t: out[-1][1] += 1
        else: out.append([t, 1])
    return out
if __name__ == "__main__":
    f = sys.argv[1]; raw = open(f, "rb").read(); hef, ver, _, bo = load(f); full = len(sys.argv) > 2
    for g in hef.network_groups:
        print("GROUP", g.network_group_metadata, "sorted", list(g.sorted_outputs_order), "nets", list(g.networks_names)); print("FEATURES", str(hef.included_features).replace("\n", " "), [(x.type_index, x.name) for x in hef.extensions], [(x.type_index, x.name) for x in hef.optional_extensions])
        def ops_(L):
            for op in L:
                print("  OP trigger", str(op.trigger).replace("\n", " "))
                for t, n in folded(op, raw, bo): print("     ", n, t[:400])
        print("PRELIM"); ops_(g.preliminary_config.operation)
        for cx in g.contexts:
            print("CONTEXT", cx.context_index, "end", str(cx.metadata.cluster_end_guarantee).replace("\n", " ")[:600], "order", str(cx.metadata.trigger_order).replace("\n", " ")[:600], "sorted", list(cx.metadata.sorted_outputs_order), "pkg", str(cx.metadata.hw_package_info).replace("\n", " ")); ops_(cx.operations)
            for e in cx.metadata.edge_layers:
                e2 = type(e)(); e2.CopyFrom(e); L = getattr(e2, e2.WhichOneof("edge"))
                if hasattr(L, "numeric_info"): del L.numeric_info.qp_zps[1:]; del L.numeric_info.qp_scales[1:]
                print("  EDGE", str(e2).replace("\n", " ").replace("  ", " "))
