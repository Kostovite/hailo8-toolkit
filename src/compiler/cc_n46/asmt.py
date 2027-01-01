"""asmt.py [regex]: round trip. every oracle cluster is taken apart into position-free unit contents and rebuilt from them + units + wires; written memory must be equal word for word"""
from xb1 import *; import asm, hef_pb2 as HP
def seqact(o, c):
    h = HP.ProtoHEFHef(); h.ParseFromString(o["hef"]); g = h.network_groups[0]
    for op in list(g.preliminary_config.operation) + [q for z in g.contexts for q in z.operations]:
        for a in op.actions:
            if a.WhichOneof("action") == "enable_sequencer" and a.enable_sequencer.cluster_index == c: e = a.enable_sequencer; return dict(apu=e.active_apu_bitmap, ia=e.active_ia_bitmap, sc=e.active_sc_bitmap, l2=e.active_l2_bitmap, l2w=[e.l2_write_0, e.l2_write_1, e.l2_write_2, e.l2_write_3])
def mem(B, sc, sq):
    """effect of the blocks: {address: word}; subcluster interleaving undone"""
    M = {}; order = sorted(sc, key=asm.ORD_SC); st = {s: (sq["l2w"][s // 16] >> 2 * (s % 16) & 3) + 8 for s in order}
    for t, d, b in B:
        w = W(b)
        if t & 7 == 3:
            a = d & 0xffff; act = [s for s in order if sq["l2"] >> s & 1]; i = 0; s0 = d >> 16; lanes = [s for s in act if a >> 12 >= st[s]]; j = lanes.index(s0)
            while i < len(w):
                M["WT", lanes[j], a] = w[i]; i += 1; j += 1
                if j == len(lanes): a += 4; j = 0; lanes = [s for s in act if a >> 12 >= st[s]] if a < 0xc000 else [None]
        elif d < 0x400000 and t & 7 == 0 and d & 0xffff >= 0x8000: M.update({("WT", d >> 16, (d & 0xffff) + 4 * i): v for i, v in enumerate(w)})
        elif t & 7 in (1, 2, 4): M.update({(t & 7, d, i): v for i, v in enumerate(w)})
        else: M.update({(0, d + 4 * i): v for i, v in enumerate(w)})
    return M
def wt_of(M):
    X = collections.defaultdict(dict)
    for k, v in M.items():
        if k[0] == "WT": X[k[1]][k[2]] = v
    return {s: b"".join(struct.pack("<I", d.get(a, 0)) for a in range(min(d), 0xc000, 4)) for s, d in X.items()}
if __name__ == "__main__":
    ok = bad = err = 0; bits = 0
    for nm, c, w, U, ED, B, o in samples(sys.argv[1] if len(sys.argv) > 1 else ".*"):
        try:
            sq = seqact(o, c); M = mem(B, U["SC"], sq); X = asm.disasm(B, U); X.update({("WT", s): b for s, b in wt_of(M).items()}); ch, sq2 = asm.image(U, ED, X)
            B2 = []; 
            for x in ch: B2 += blocks(x)[0]
            M2 = mem(B2, U["SC"], sq2)
            d = [k for k in set(M) | set(M2) if M.get(k, 0) != M2.get(k, 0)]; ok += not d; bad += bool(d); bits += sq == sq2
            if d or sq != sq2: print(nm, c, "words different", len(d), sorted(map(str, d))[:3], {k: (sq[k], sq2[k]) for k in sq if sq[k] != sq2[k]})
        except Exception as e: err += 1; print("ERR", nm, repr(e)[:200])
    print("clusters equal", ok, "different", bad, "errors", err, "sequencer bitmaps equal", bits)
