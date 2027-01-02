"""mchef.py: HEF file with several contexts. The runtime swaps them in one after another; tensors between them live in host memory (one device-to-host stream per tensor, one host-to-device stream per reading context).
make(name, C, out): C = [dict(clusters=.., nets=.., ins=[edge], outs=[edge])] in run order; edge = dict(name, stream, shape=(h, w, c), bytes, host, [scale, zp, orig] for host edges, peers=[(context, stream)] for the others, conv = True: 16-bit host output through the converter of hub 0)
Order of actions (learned from stock files, own images): preliminary part = context 0 is written and started. Part i: open the inputs of context i; every layer controller that ends is switched off; when all output data has left, context i + 1 (after the last one: context 0) is written and started."""
import struct, os; from front import Unsupported; from hefnew import *; import hefnew, ioblk, hefw
LOAD = os.environ.get("LOAD", "2z")   # 1 = one channel, plain (old) ; 2 = two channels ; z = compressed ; 2z = both
MAXROW = 65535   # the frame register holds the bytes of a row in 16 bits
def parts(e):
    """a longer row goes as p equal parts, p = 1, 2, 4 .. (stock: rows of 65536 -> 2 x 32768, 81920 -> 2 x 40960, 131072 -> 4 x 32768). File header and frame register must use the SAME p (true in all stock files looked at)"""
    n = rowbytes(e); p = 1
    while n // p > MAXROW: p *= 2
    if n % (8 * p) or e["shape"][0] * p > 0xffff: raise Unsupported(f"tensor {e['name']}: rows of {n} bytes cannot be cut into {p} parts")
    return p
WREG = os.environ.get("WREG", "real")   # width register of an edge between contexts: real width on both sides (stock)
def rowbytes(e): h, w, c = e["shape"]; return -(-w // 8) * 8 * c if e["bytes"] == 1 else -(-w // 4) * 8 * c
CONV = (0x2020, 0x2060, 0x2070)   # converter blocks of hub 0
def regs(X):
    """I/O block of one context: frame registers of every stream, routing"""
    f = lambda e: (e["stream"], (e["shape"][0] * parts(e), rowbytes(e) // parts(e), 1))
    W = ioblk.direct(None, [f(e) for e in X["outs"] if not e.get("conv")], [e["stream"] for e in X["outs"] if e.get("conv")], [f(e) for e in X["ins"]])
    for e in X["ins"] + X["outs"]:
        if e.get("conv"): continue
        k = e["stream"]; w = e["shape"][1]; full = -(-w // 8) * 8 if e["bytes"] == 1 else -(-w // 4) * 4; inp = any(e is z for z in X["ins"])
        W[0x300000c4 + 4 * k] = (0 if inp or not crop(e) else w * e["bytes"]) if e["host"] else {"real": w * e["bytes"], "full": full * e["bytes"], "old": 0 if inp else w * e["bytes"]}[WREG]
    for o in X["outs"]:
        if o.get("conv"):
            m0 = W[0x202408e4]; w1 = ioblk.words(iomodel()["M"], (X["ins"][0]["shape"][0], X["ins"][0]["shape"][1], -(-X["ins"][0]["shape"][2] // 8) * 8), o["shape"]); W.update({a: v for a, v in w1.items() if a >> 24 == 0x20}); W.update(ioblk.out16(o["shape"])); W[0x202408e4] = m0 | w1.get(0x202408e4, 0)
            if any(e["stream"] % 4 in (2, 3) for e in X["ins"]):   # the template above lets data in on hubs 0 and 1 only: inputs on hubs 2 and 3 never arrived (zeros, no time out)
                import json; W.update({int(k, 16): v for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/io_hub23.json")))["words"].items()})
    W.update(ioblk.route(X["nets"]))
    if X.get("l4"):
        import l4p
        ws24 = [W.get(0x20240000 + 4 * j, 0) for j in range(570)]
        l4p.patch_2024(ws24, X["l4"])
        for j, v in enumerate(ws24): W[0x20240000 + 4 * j] = v
    recs = []
    if X.get("l4"):
        import l4p
        for p in X["l4"]: recs.extend(l4p.engine_recs(p["eng"], p["B"], p["N"]))
    recs.extend((a, struct.pack(f"<{n}I", *[W.get(a + 4 * j, 0) for j in range(n)])) for a, n in iomodel()["lay"] if any(o.get("conv") for o in X["outs"]) or a >> 16 not in CONV)
    return recs
def cedge(md, e, out, name, i, port):
    """edge between contexts"""
    h, w, c = e["shape"]; q = md.edge_layers.add(); q.direction = int(out); L = q.layer_info; L.name = L.hn_output_layer_name = e["name"]; b = L.edge_layer_base; n = rowbytes(e); p = parts(e)
    b.height = b.padded_height = h; b.width = w; b.padded_width = w if WREG == "real" else -(-w // (8 // e["bytes"])) * (8 // e["bytes"]); b.features = b.padded_features = c; b.format = 1; b.sys_index = e["stream"]; b.core_bytes_per_buffer = n // p; b.core_buffers_per_frame = h * p; b.data_bytes = e["bytes"]
    z = b.buffer_indices.add(); z.cluster_index, z.index = port; b.max_shmifo_size = 65536; L.numeric_info.SetInParent(); L.original_names.append(e["name"])
    s = q.context_switch_info; s.context_index = i; s.context_name = name(i); s.edge_connection_type = 2 if e.get("rows") else 1; s.connected_context_index = e["peers"][0][0]; s.connected_context_name = name(e["peers"][0][0]); s.connected_sys_index = e["peers"][0][1]; s.buffers = e.get("rows") or 4294967295; s.cache_id = -1
    for j, k in e["peers"]: t = s.connected_contexts.add(); t.index = j; t.name = name(j); t.sys_index = k
def turn(K):
    """order of the clusters of one context: the largest loading image first, its copy into the units takes longest (RULES 103.202)"""
    return sorted(K, key=lambda c: (-sum(map(len, K[c]["chunks"])), c)) if os.environ.get("LOADORD", "1") == "1" else sorted(K)
def make(net, C, out):
    p = H.ProtoHEFHef(); p.header.hw_arch = 1; p.header.timestamp = 1000 * int(os.environ.get("SOURCE_DATE_EPOCH", "1766448000")); p.header.sdk_version = "3.33.1"; p.header.version = 5; many = len(C) > 1
    for x in ("abbale", "padded_ddr_buffers", "sequencer") + (("is_multi_context",) if many else ()) + (("ddr",) if any(e.get("rows") for X in C for e in X["ins"]) else ()): setattr(p.included_features, x, True)
    for lst, ids in ((p.extensions, (0, 3, 26, 12) + ((4,) if many else ()) + ((2,) if any(e.get("rows") for X in C for e in X["ins"]) else ()) + hefnew.per_channel([o for c in C for o in c["outs"]])), (p.optional_extensions, (8, 11))):
        for t in ids: x = lst.add(); x.type_index = t; x.name = f"feature {t}"
    g = p.network_groups.add(); m = g.network_group_metadata; m.network_group_name = net; m.cfg_channels_count = 1; m.cfg_channels_config.add(); g.networks_names.append(net); name = lambda i: f"{net}_context_{i}"; blob = [b""]; uid = [100]
    def nid(): uid[0] += 1; return uid[0]
    def newop(where, kind="trigger_none", **kw):
        op = where.add(); op.trigger.unique_id = nid(); t = getattr(op.trigger, kind); t.SetInParent(); [setattr(t, a, v) for a, v in kw.items()]; return op
    def act(op, k, **kw):
        a = op.actions.add(); a.unique_id = nid(); x = getattr(a, k); x.SetInParent(); [setattr(x, q, v) for q, v in kw.items()]; return x
    seen = {}
    two = many and LOAD in ("2", "2z"); pz = many and LOAD in ("z", "2z")   # settings over two channels / compressed: stock does both (RULES 103.96)
    if two: m.cfg_channels_count = 2; m.cfg_channels_config.add().cfg_channel_index = 1
    def ccw(op, s, ch=0):   # the same bytes (context 0 is written twice) are stored once
        if s not in seen: seen[s] = len(blob[0]); blob[0] += s
        act(op, "write_data_ccw_ptr", offset=seen[s], size=len(s), **({"cfg_channel_index": 1} if ch else {}))
    allow = lambda op, X: [act(op, "allow_input_dataflow", sys_index=e["stream"], **({} if e["host"] else dict(connection_type=1))) for e in X["ins"] if not e.get("rows")]
    lcus = lambda X: [(c, l) for c in sorted(X["clusters"]) for l in X["clusters"][c]["lcu"]]
    def load(op, X, prelim, pre=None, D_pre=None):
        K = X["clusters"]
        if prelim:   # blocks that stay on the chip for ever (resident.py): the ones of the other contexts are written once, here
            for Y in C[1:]:
                for c, k in sorted(Y["clusters"].items()):
                    z = b"".join(rec(hefw.CW(c) + b * 0x8000, bytes(x)) for b, x in list(zip(k["slots"], k["chunks"])) + sorted(k.get("extra", {}).items()) if b in k.get("stay", ()))
                    if z: ccw(op, z)
        done = lambda i, ch=0: ccw(op, rec(0x200684, struct.pack("<I", 1 << i)), ch); wait = lambda i: act(op, "wait_for_module_config_done", index=i)
        if two or pz:   # stock order: images of cluster c, done bit 5 + c on the same channel; wait and start cluster by cluster; the I/O block last
            import cfgz; D = dict(D_pre or {})
            for ch in (0, 1):
                if ch in D: continue
                I = [bytes(x) for c in K if c // 4 == ch for _, x in cfgz.images(K[c])]
                if I and pz: D[ch] = cfgz.dictionary(I); ccw(op, cfgz.dictrec(ch, D[ch]), ch if two else 0)
            for c in turn(K):
                sk = set(K[c].get("stay", ()) if not prelim else ()) | (pre.get(c, set()) if pre else set())
                for r in cfgz.blocks(c, K[c], D.get(c // 4), sk): ccw(op, r, c // 4 if two else 0)
                done(5 + c, c // 4 if two else 0)
        else:
            for c in sorted(K): ccw(op, cluster_stream(c, K[c], K[c].get("stay", ()) if not prelim else ()))
            for a, d in regs(X): ccw(op, rec(a, d))
            done(11); wait(11)
        for c in turn(K) if two or pz else sorted(K):
            if two or pz: wait(5 + c)
            k = K[c]; q = k["sq"]; x = act(op, "enable_sequencer", cluster_index=c, active_apu_bitmap=q["apu"], active_ia_bitmap=q["ia"], active_sc_bitmap=q["sc"], active_l2_bitmap=q["l2"], initial_l3_legacy=0x7fc00 | k["start"]); x.l2_write_0, x.l2_write_1, x.l2_write_2, x.l2_write_3 = q["l2w"]
            x.initial_l3_info.initial_l3_index = k["start"]; x.initial_l3_info.initial_l3_offset = 0x7fc0; x.initial_l3_info.includes_initial_l3_info = True
        for c in sorted(K): act(op, "wait_for_seqeuncer", cluster_index=c)
        if two or pz:
            for a, d in regs(X): ccw(op, rec(a, d))
            if prelim and any(Y.get("l4") for Y in C):
                for b in range(17, 26): ccw(op, rec(0x00200684, struct.pack("<I", 1 << b)))
            if two: done(14, 1)
            done(13); [wait(i) for i in ((14, 13) if two else (13,))]
        if prelim: allow(op, X)
        for c, l in lcus(X): act(op, "enable_lcu", lcu_index=l, cluster_index=c, lcu_kernel_done_address=1, lcu_kernel_done_count=2, lcu_enable_address=LE(c, l))
    op = newop(g.preliminary_config.operation); [act(op, "disable_lcu", lcu_index=l, cluster_index=c, lcu_enable_address=LE(c, l)) for c, l in lcus(C[0])]; load(op, C[0], True)
    for i, X in enumerate(C):
        cx = g.contexts.add(); cx.context_index = i; op0 = newop(cx.operations); allow(op0, X); md = cx.metadata
        if many:
            Y = C[(i + 1) % len(C)]; pre = {}; D_pre = {}
            if (two or pz) and os.environ.get("OWN_PREFETCH", "1") != "0":
                import cfgz; KY = Y["clusters"]; KX = X["clusters"]
                for ch in (0, 1):
                    I = [bytes(x) for c in KY if c // 4 == ch for _, x in cfgz.images(KY[c])]
                    if I and pz: D_pre[ch] = cfgz.dictionary(I); ccw(op0, cfgz.dictrec(ch, D_pre[ch]), ch if two else 0)
                for c in turn(KY):
                    kx = KX.get(c)
                    busy = (set(kx["used"]) | set(kx["slots"]) | set(kx.get("extra", ())) | {kx["start"]}) if kx else set()
                    stay = set(KY[c].get("stay", ()))
                    pre[c] = set()
                    for b, x in cfgz.images(KY[c]):
                        if b not in busy and b not in stay:
                            x = bytes(x); z = cfgz.pack(x, D_pre.get(c // 4)) if D_pre.get(c // 4) is not None else None
                            ccw(op0, rec(hefw.CW(c) + b * 0x8000 + (0 if z is None else 0x400000), x if z is None else z), c // 4 if two else 0)
                            pre[c].add(b)
            for c, l in lcus(X): act(newop(cx.operations, "trigger_lcu", cluster_index=c, lcu_index=l), "disable_lcu", lcu_index=l, cluster_index=c, lcu_enable_address=LE(c, l))
            for e in X["outs"]: op = newop(cx.operations, "trigger_all_data_was_sent", shmifo_index=e["stream"])
            load(op, Y, False, pre=pre, D_pre=D_pre)
        for e in X["ins"]:
            src = ("S", e["stream"] % 4, 0x22 + e["stream"] // 4); port = next(d for s, d in X["nets"] if s == src)[0][1:]
            if e["host"]: edge(md.edge_layers.add(), dict(e, ctx=name(i)), False, e["stream"], *port, 0); md.edge_layers[-1].context_switch_info.context_index = i
            else: cedge(md, e, False, name, i, port)
        for e in X["outs"]:
            port = next(s for s, d in X["nets"] if (("F",) if e.get("conv") else ("D", e["stream"])) in d)[1:]
            if e["host"]: edge(md.edge_layers.add(), dict(e, ctx=name(i)), True, e["stream"], *port, not e.get("conv")); md.edge_layers[-1].context_switch_info.context_index = i
            else: cedge(md, e, True, name, i, port)
            md.sorted_outputs_order.append(e["name"])
    H_ = {e["name"]: e for X in C for e in X["outs"] if e["host"]}
    for n in sorted(H_, key=lambda n: H_[n].get("rank", 0)): g.sorted_outputs_order.append(n); g.fused_layers_metadata.updated_sorted_output_names.append(n)
    pb = p.SerializeToString(); hdr = bytearray(44); struct.pack_into(">III", hdr, 0, 0x01484546, 2, len(pb)); struct.pack_into(">Q", hdr, 20, len(blob[0])); open(out, "wb").write(rehash(bytearray(hdr + pb + blob[0])))
    if os.environ.get("DUMPMK"): import pickle, hashlib; pickle.dump((net, C), open(os.path.join(os.environ["DUMPMK"], hashlib.md5(open(out, "rb").read()).hexdigest() + ".pk"), "wb"))   # plan of this file, for relinking
