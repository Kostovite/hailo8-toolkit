"""edges.py HEF...: host streams of a file: direction, stream, cluster:port, format, sizes, bytes"""
import sys; A = sys.argv[1:]; from hefw import load
for f in A:
    hef = load(f)[0]; g = hef.network_groups[0]; print("==", f.split("/")[-1], "contexts", len(g.contexts))
    for ci, cx in enumerate(g.contexts):
        for e in cx.metadata.edge_layers:
            w = e.WhichOneof("edge"); t = e.context_switch_info.edge_connection_type
            if t != 0 and len(g.contexts) > 1 and "-a" not in A: continue
            b = getattr(e, w).edge_layer_base if w != "layer_mux" and hasattr(getattr(e, w), "edge_layer_base") else None
            if b is None: print("  ", ci, w, str(getattr(e, w))[:300].replace("\n", " ")); continue
            print("  ", ci, "OUT" if e.direction else "IN ", "sys", b.sys_index, "port", [(z.cluster_index, z.index) for z in b.buffer_indices], "fmt", b.format, (b.height, b.width, b.features), "pad", (b.padded_height, b.padded_width, b.padded_features), "bytes", b.data_bytes, "core", b.core_bytes_per_buffer, b.core_buffers_per_frame, getattr(e, w).name if hasattr(getattr(e, w), "name") else "")
