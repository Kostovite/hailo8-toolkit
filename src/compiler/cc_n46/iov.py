"""iov.py: I/O part of all probes: registers {addr: word} outside clusters + action skeleton + edge layer header; cached io.pkl"""
from iod import *; import pickle, collections, glob
from multiprocessing import Pool
IP = "/dev/shm/hailo_swarm/m2/io.pkl"
def one(f):
    raw = open(f, "rb").read(); hef, _, _, bo = load(f); g = hef.network_groups[0]; R = {}; T = []; sk = []; cls = set(); order = []
    for i, op in enumerate(list(g.preliminary_config.operation) + [q for c in g.contexts for q in c.operations]):
        sk.append("OP")
        for a in op.actions:
            k = a.WhichOneof("action"); m = getattr(a, k)
            if k == "write_data_ccw_ptr":
                for ad, d, _ in stream(raw[bo + m.offset:bo + m.offset + m.size]):
                    if 0x11000000 <= ad < 0x20000000: cls.add(ad - 0x11000000 >> 25); s = "ccw image"
                    elif ad == 0x200684: s = "T%x" % struct.unpack("<I", d)[0]
                    else:
                        s = "R%x" % ad; order.append(ad)
                        for j in range(0, len(d), 4): R[ad + j] = struct.unpack_from("<I", d, j)[0]
                    if sk[-1] != s: sk.append(s)
            elif k in ("enable_lcu", "disable_lcu"): sk.append(k)
            else: sk.append(k + " " + re.sub(r"\s+", " ", str(m)) if k != "enable_sequencer" else k + str(m.cluster_index))
    return dict(R=R, sk=sk, cls=sorted(cls), nctx=len(g.contexts), order=order)
def safe(f):
    try: return one(f)
    except Exception as e: return repr(e)[:80]
def allio():
    C = pickle.load(open(IP, "rb")) if os.path.exists(IP) else {}; new = [f for f in sorted(glob.glob("/dev/shm/hailo_swarm/m2/p/*/m.hef")) if f.split("/")[-2] not in C]
    if new:
        with Pool(6) as p: C.update(zip([f.split("/")[-2] for f in new], p.map(safe, new, chunksize=8)))
        pickle.dump(C, open(IP, "wb"))
    return C
if __name__ == "__main__":
    C = allio(); print(len(C), collections.Counter(type(v).__name__ for v in C.values())); C = {k: v for k, v in C.items() if isinstance(v, dict)}
    print(collections.Counter((tuple(v["cls"]), v["nctx"]) for v in C.values()).most_common(12)); print(collections.Counter(tuple(v["order"]) for v in C.values()).most_common(3)[0][1], len({tuple(v["order"]) for v in C.values()}))
    print(collections.Counter(tuple("%x" % (a >> 16) for a in v["order"]) for v in C.values()).most_common(4))
