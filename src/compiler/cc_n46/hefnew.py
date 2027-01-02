"""hefnew.py: a HEF file from nothing (no container file): header, action list, I/O block, routing, cluster images. One context, one input, up to 8 outputs, any number of clusters.
make(N, out): N = dict(name, inp=dict(name, shape=(h, w, c), scale, zp), outs=[dict(same)], clusters={c: chunks, start, slots, extra, sq, lcu=[LCU numbers in use]}, nets=[...] for ioblk.route)"""
from hefw import *; import pickle, time, hef_dump, ioblk; H = hef_dump.H
_M = {}; DIRECT = bool(os.environ.get("OWN_DIRECT"))   # test switch: no format converter even for one output
def iomodel():
    if not _M: _M.update(pickle.load(open(os.path.join(HERE, "data/io.pkl"), "rb")))
    return _M
def rowbytes(o): h, w, c = o["shape"]; return -(-w // 8) * 8 * c if o.get("bytes", 1) == 1 else -(-w // 4) * 8 * c   # row of a direct host output
def crop(o):
    """may the device cut the columns behind the picture? A frame whose bytes are no multiple of 8 is filled up by the device, the runtime takes that only up to 65535 bytes: longer ones go out with full strips and the host cuts (RULES 102)"""
    h, w, c = o["shape"]; n = h * w * c * o.get("bytes", 1); return n % 8 == 0 or n <= 0xffff - 8
def pieces(n, h=1):
    """the frame register holds the bytes of a row in 16 bits: a longer row goes to the host as p equal pieces, p = 1, 2, 4 .., the same p in the register and in the file header (stock: 65536 -> 2 x 32768, 139264 -> 4 x 34816; RULES 101, 102)"""
    p = 1
    while n // p > 0xffff: p *= 2
    if p > 1 and (n % (8 * p) or h * p > 0xffff): from front import Unsupported; raise Unsupported(f"output: rows of {n} bytes cannot be cut into {p} pieces")
    return p
def per_channel(outs):
    """format number 25: the steps of an output differ per channel; without it the runtime uses the first step for all, silently"""
    return (25,) if any(isinstance(o.get("scale"), (list, tuple)) for o in outs) else ()
def edge(e, layer, out, sysi, cl, port, direct=False):
    many = layer["scale"] if isinstance(layer["scale"], (list, tuple)) else [layer["scale"]] * layer["shape"][2]; many = [struct.unpack("f", struct.pack("f", v))[0] for v in many]
    if len(many) != layer["shape"][2]: from front import Unsupported; raise Unsupported(f"{layer['name']}: {len(many)} steps for {layer['shape'][2]} channels")
    layer = dict(layer, scale=many[0]); top = max(many)  # the runtime compares the single value (float) with the list (double)
    h, w, c = layer["shape"]; c8 = -(-c // 8) * 8; W8 = -(-w // 8) * 8; e.direction = 1 if out else 0; L = e.layer_info; L.name = layer["name"]; b = L.edge_layer_base
    b.height = b.padded_height = h; b.width = w; b.padded_width = w if out else W8; b.features = c; b.padded_features = c8 if out and not direct else c; b.format = 3 if out and not direct else 1; b.sys_index = sysi; b.core_bytes_per_buffer = w * c8 if out and not direct else W8 * c; b.core_buffers_per_frame = h; nb = layer.get("bytes", 1); b.data_bytes = nb
    if direct and not out: b.format = 0 if c % 8 else 3; b.padded_width = w; b.core_bytes_per_buffer = -(-w * c // 8) * 8; b.padded_features = c   # host input through the format converter
    if direct and out and nb == 2: b.core_bytes_per_buffer = -(-w // 4) * 4 * c   # 16-bit data without converter: strips of 4 columns (8 bytes)
    b.core_bytes_per_buffer *= nb
    if out and direct and not crop(layer): b.padded_width = -(-w // (8 // nb)) * (8 // nb)
    if out: q = pieces(b.core_bytes_per_buffer, h); b.core_bytes_per_buffer //= q; b.core_buffers_per_frame *= q
    z = b.buffer_indices.add(); z.index = port; z.cluster_index = cl; b.max_shmifo_size = 65536; n = L.numeric_info; n.qp_scale = layer["scale"]; n.qp_zp = layer["zp"]; n.limvals_min = -layer["zp"] * top; n.limvals_max = ((255 if nb == 1 else 32767) - layer["zp"]) * top
    n.qp_zps.extend([layer["zp"]] * c); n.qp_scales.extend(many); L.hn_output_layer_name = layer.get("hn", layer["name"]); L.original_names.append(layer.get("orig", layer["name"])); e.context_switch_info.context_name = layer["ctx"]; e.context_switch_info.buffers = 4294967295; e.context_switch_info.cache_id = -1
STREAMS = (12, 13, 14, 15, 0, 2, 3, 5, 6, 7, 4, 8, 10, 11, 9)   # device-to-host streams used for direct outputs (8-column form, no format converter), in this order; stream 1 = host input
def plan(outs, ci):
    """outs = [(bytes per value, channels)], ci = input channels -> [(stream, through a format converter?)]. Several outputs go straight from the clusters to the host, 8 and 16 bit alike (the host puts the 8-byte strips together);
    the converter is used only where it is proven: 2 - 4 outputs, all 16 bit, or one 16-bit output next to 8-bit ones, channels a multiple of 8"""
    import io16; wide = [z[0] == 2 for z in outs]; n = sum(wide); outs = [z[:2] for z in outs] if not any(z[2] for z in outs) else None
    if outs is None: return list(zip(STREAMS, [False] * len(wide)))   # rows above 65535 bytes: never through a converter
    if n and not DIRECT and not any(w and c % 8 for w, (_, c) in zip(wide, outs)) and (n == 1 or n == len(outs) and io16.table(n, ci, True)): return streams(wide)
    return list(zip(STREAMS, [False] * len(outs)))
def single(outs):
    """one output through the converter of hub 0"""
    return len(outs) == 1 and not DIRECT and not outs[0][2] and not (outs[0][0] == 2 and outs[0][1] % 8)
_o = lambda N: [(o.get("bytes", 1), o["shape"][2], rowbytes(o) > 0xffff) for o in N["outs"]]   # bytes, channels, row too long for one piece?
conv16 = lambda N: sum(z[0] == 2 for z in _o(N)) > 1 and any(f for _, f in plan(_o(N), N["inp"]["shape"][2]))
def streams(wide):
    """wide = [16-bit output?] -> [(stream, through the converter of its hub?)] for a net with several outputs. 16-bit data needs a format converter: hub 0 has one (stream 0), 8-bit data goes straight out. (Hubs 1 - 3 have one too, words = ioblk.hubaddr, but the event routing 0x2024.... of several converters is not known yet)"""
    if sum(wide) > 1:   # stock table for this number of 16-bit outputs (io16.py): slot = converter input (hub, port); 8-bit outputs take free direct streams
        import io16; M = io16.table(sum(wide)); a = iter(zip(M["streams"], M["slots"])); used = {k // 2 for k in [*M["streams"], M["insys"], 1]}; b = (k for k in STREAMS if k // 2 not in used); r = [next(a) if w else (next(b, None), False) for w in wide]
        if any(k is None for k, _ in r): raise ValueError("too many outputs next to the 16 bit ones")
        return r
    a = iter((0,)); use = {0} if any(wide) else set(); b = (k for k in STREAMS if k not in use); return [(next(a), True) if w else (next(b), False) for w in wide]
def ioregs(N):
    M = iomodel(); lay = list(M["lay"])
    w16 = [o["shape"] for o in N["outs"] if o.get("bytes") == 2]
    if conv16(N):
        if len(w16) != len(N["outs"]): raise ValueError("8 bit outputs next to several 16 bit outputs")
        import io16; W, M16 = io16.words(N["inp"]["shape"], w16); nets = [(("S", *M16["src"]) if a[0] == "H" else a, d) for a, d in N["nets"]]
        W.update(ioblk.route(nets)); W.update({int(a, 16): int(v, 16) for a, v in M16["hub"].items()}); rec_ = []; w = sorted(W)
        for a in w:
            if rec_ and rec_[-1][0] + 4 * len(rec_[-1][1]) == a and len(rec_[-1][1]) < 64: rec_[-1][1].append(W[a])
            else: rec_.append((a, [W[a]]))
        return [(a, struct.pack(f"<{len(v)}I", *v)) for a, v in rec_]
    if not single(_o(N)):
        Q = plan(_o(N), N["inp"]["shape"][2]); W = ioblk.direct(N["inp"]["shape"], [(k, (*o["shape"], o.get("bytes", 1))) for (k, f), o in zip(Q, N["outs"]) if not f], [k for k, f in Q if f])
        for (k, f), o in zip(Q, N["outs"]):
            if not f and not crop(o): W[0x300000c4 + 4 * k] = 0
            if not f and (q := pieces(rowbytes(o), o["shape"][0])) > 1: W[0x30000000 + 4 * k] = o["shape"][0] * q << 16 | rowbytes(o) // q; W[0x300000c4 + 4 * k] = W[0x300000c4 + 4 * k] if o["shape"][1] % 8 else 0   # width register: stock 0 for full tiles
        for (k, f), o in zip(Q, N["outs"]):
            if f: m0 = W[0x202408e4]; w1 = ioblk.words(M["M"], N["inp"]["shape"], o["shape"]); W.update({a: v for a, v in w1.items() if a >> 24 == 0x20}); W.update(ioblk.out16(o["shape"])); W[0x202408e4] = m0 | w1.get(0x202408e4, 0)
    
    else: W = ioblk.words(M["M"], N["inp"]["shape"], N["outs"][0]["shape"])
    if N["outs"][0].get("bytes") == 2 and single(_o(N)): W.update(ioblk.out16(N["outs"][0]["shape"]))
    W.update(ioblk.route(N["nets"]))
    if N.get("l4"):
        import l4p
        ws24 = [W.get(0x20240000 + 4 * j, 0) for j in range(570)]
        l4p.patch_2024(ws24, N["l4"])
        for j, v in enumerate(ws24): W[0x20240000 + 4 * j] = v
    recs = [(a, struct.pack(f"<{n}I", *[W.get(a + 4 * j, 0) for j in range(n)])) for a, n in lay]
    if N.get("l4"):
        import l4p
        for p in N["l4"]: recs.extend(l4p.engine_recs(p["eng"], p["B"], p["N"]))
        recs.extend(l4p.reset_recs(prelim=True))
    return recs
def make(N, out, regs=None):
    conv = conv16(N)
    if conv: import io16; N = dict(N, insys=io16.table(len(N['outs']))['insys'])
    if rowbytes(N["inp"]) > 0xffff: from front import Unsupported; raise Unsupported(f"input {N['inp']['name']} has rows of {rowbytes(N['inp'])} bytes, a stream takes 65535")   # pieces need p marks per row in every reader (owncc.pieces): only between contexts so far
    p = H.ProtoHEFHef(); p.header.hw_arch = 1; p.header.timestamp = 1000 * int(__import__("os").environ.get("SOURCE_DATE_EPOCH", "1766448000")); p.header.sdk_version = "3.33.1"; p.header.version = 5; 
    for x in ("abbale", "padded_ddr_buffers", "sequencer"): setattr(p.included_features, x, True)
    for lst, ids in ((p.extensions, (0, 3, 26, 12) + per_channel(N["outs"])), (p.optional_extensions, (8, 11))):   # file format capability numbers the runtime asks for
        for t in ids: x = lst.add(); x.type_index = t; x.name = f"feature {t}"
    g = p.network_groups.add(); m = g.network_group_metadata; m.network_group_name = N["name"]; m.cfg_channels_count = 1; m.cfg_channels_config.add(); ctx = N["name"] + "_context_0"; [x.update(ctx=ctx) for x in [N["inp"]] + N["outs"]]
    uid = [100]
    def nid(): uid[0] += 1; return uid[0]
    op = g.preliminary_config.operation.add(); op.trigger.unique_id = nid(); op.trigger.trigger_none.SetInParent(); blob = [b""]
    def act(k, **kw):
        a = op.actions.add(); a.unique_id = nid(); x = getattr(a, k); x.SetInParent()
        for q, v in kw.items(): setattr(x, q, v)
        return x
    def ccw(s): act("write_data_ccw_ptr", offset=len(blob[0]), size=len(s)); blob[0] += s
    trig = lambda k: ccw(rec(0x200684, struct.pack("<I", 1 << k))); lcus = [(c, l) for c in sorted(N["clusters"]) for l in N["clusters"][c]["lcu"]]
    for c, l in lcus: act("disable_lcu", lcu_index=l, cluster_index=c, lcu_enable_address=LE(c, l))
    for c in sorted(N["clusters"]): ccw(cluster_stream(c, N["clusters"][c]))
    for a, d in regs or ioregs(N): ccw(rec(a, d))
    trig(11); act("wait_for_module_config_done", index=11)
    for c in sorted(N["clusters"]):
        k = N["clusters"][c]; q = k["sq"]; x = act("enable_sequencer", cluster_index=c, active_apu_bitmap=q["apu"], active_ia_bitmap=q["ia"], active_sc_bitmap=q["sc"], active_l2_bitmap=q["l2"], initial_l3_legacy=0x7fc00 | k["start"]); x.l2_write_0, x.l2_write_1, x.l2_write_2, x.l2_write_3 = q["l2w"]
        x.initial_l3_info.initial_l3_index = k["start"]; x.initial_l3_info.initial_l3_offset = 0x7fc0; x.initial_l3_info.includes_initial_l3_info = True
    for c in sorted(N["clusters"]): act("wait_for_seqeuncer", cluster_index=c)
    act("allow_input_dataflow", sys_index=N.get("insys", 1))
    for c, l in lcus: act("enable_lcu", lcu_index=l, cluster_index=c, lcu_kernel_done_address=1, lcu_kernel_done_count=2, lcu_enable_address=LE(c, l))
    cx = g.contexts.add(); op = cx.operations.add(); op.trigger.unique_id = nid(); op.trigger.trigger_none.SetInParent(); act("allow_input_dataflow", sys_index=N.get("insys", 1)); md = cx.metadata
    i = next(z for s, d in N["nets"] if s[0] == "H" for z in d); edge(md.edge_layers.add(), N["inp"], False, N.get("insys", 1), i[1], i[2], conv); one = single(_o(N))
    for (k, f), o in zip(plan(_o(N), N["inp"]["shape"][2]) if not one else [(0, False)], N["outs"]):
        if one: edge(md.edge_layers.add(), o, True, 0, 0, 0)
        else: q = next(z[0] for z in N["nets"] if ("D", k) in z[1] or ("F", k) in z[1] or f and ("P", *(f if isinstance(f, (tuple, list)) else (0, 0))) in z[1]); edge(md.edge_layers.add(), o, True, k, q[1], q[2], not f)
        md.sorted_outputs_order.append(o["name"]); g.sorted_outputs_order.append(o["name"]); g.fused_layers_metadata.updated_sorted_output_names.append(o["name"])
    g.networks_names.append(N["name"])
    pb = p.SerializeToString(); hdr = bytearray(44); struct.pack_into(">III", hdr, 0, 0x01484546, 2, len(pb)); struct.pack_into(">Q", hdr, 20, len(blob[0])); open(out, "wb").write(rehash(bytearray(hdr + pb + blob[0])))
