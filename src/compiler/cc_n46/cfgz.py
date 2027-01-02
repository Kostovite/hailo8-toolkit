"""cfgz.py: compressed configuration images as stock writes them (RULES 37, 103.96): one byte dictionary per configuration channel (0 = clusters 0-3, 1 = clusters 4-7), images through the window + 0x400000"""
import ctypes, os, struct, numpy as np; from hefw import rec, CW
_H = os.path.dirname(os.path.abspath(__file__)); _F = next((f for f in (os.path.join(_H, "../../../build/libcfgz.so"), os.path.join(_H, "libcfgz.so")) if os.path.exists(f)), None)
if not _F: raise ImportError("build/libcfgz.so is missing: run make (source: src/compiler/cpp/cfgz.c)")
_L = ctypes.CDLL(_F); U8 = ctypes.POINTER(ctypes.c_uint8); U32 = ctypes.POINTER(ctypes.c_uint32); q = lambda a, t: a.ctypes.data_as(t)
_L.enc.restype = _L.dec.restype = ctypes.c_long; _L.enc.argtypes = _L.dec.argtypes = [U8, ctypes.c_long, U32, U8, ctypes.c_long]
def dictionary(images):
    """62 words: 0, the 56 most frequent byte values, 5 empty (as in stock files)"""
    n = sum((np.bincount(np.frombuffer(b, np.uint8), minlength=256) for b in images), np.zeros(256, np.int64)); o = np.argsort(-n, kind="stable")[:56]; D = np.zeros(62, np.uint32); D[1:57] = o; return D
def dictrec(ch, D): return rec(0x11800000 + 0x8000000 * ch, D.tobytes())
def pack(x, D):
    """compressed image or None when it does not get shorter; every block is decoded again and compared"""
    a = np.frombuffer(x, np.uint8); o = np.zeros(len(a) + 16, np.uint8); k = _L.enc(q(a, U8), len(a), q(D, U32), q(o, U8), len(o))
    if k < 0 or k >= len(a): return None
    b = np.zeros(len(a), np.uint8); n = _L.dec(q(o, U8), k, q(D, U32), q(b, U8), len(b)); assert n == len(a) and (a == b).all(), "compressed image does not decode to itself"
    return o[:k].tobytes()
def images(k):
    """[(memory block, bytes)] of a cluster"""
    return list(zip(k["slots"], k["chunks"])) + sorted(k.get("extra", {}).items())
def blocks(c, k, D, skip=()):
    """records of cluster c, start block first (never compressed)"""
    h = (k["slots"][0] * 16 + 8) << 13; hd = struct.pack("<16I", *[0] * 14, h, (0 if bin(h).count("1") & 1 else 1 << 31)); R = [rec(CW(c) + k["start"] * 0x8000 + 0x7fc0, hd)]
    for b, x in images(k):
        if b in skip: continue
        x = bytes(x); z = pack(x, D) if D is not None else None; R.append(rec(CW(c) + b * 0x8000 + (0 if z is None else 0x400000), x if z is None else z))
    return R
