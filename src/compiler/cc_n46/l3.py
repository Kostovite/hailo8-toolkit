"""l3.py: conv weights that do not fit into the 16 KB of a subcluster. File of one subcluster = biases (H bytes, padded to 64) + weights.
The subcluster keeps the biases and the LAST part of the weights; the part in between goes to one 32 KB L3 block per subcluster, its 8-byte words in reversed order. The subcluster memory also holds the 32-bit partial sums of one output row."""
import numpy as np
def rev(b): return np.frombuffer(b, "<u8")[::-1].tobytes()
def head(G, R): return -(-16 * 8 * G * R // 64) * 64
def room(wo, G, R): return 0x4000 - 8 * G * R * 32 * -(-wo // 8)
def cut(w, H, S):
    """(subcluster part of S bytes, L3 part)"""
    if len(w) <= S: return w, b""
    m = len(w) - S; return w[:H] + w[H + m:], rev(w[H:H + m])
def blocks(b):
    """reversed middle part -> 32 KB blocks; the first one lies next to the part in the subcluster (= start of the reversed bytes)"""
    return [b[i:i + 0x8000] for i in range(0, len(b), 0x8000)]
def variant(r, P):
    """weight order of a stock layer with L3 weights; the parts belong to the L3 blocks in the order of their index"""
    import num
    k = r["hn"]["params"]["kernel_shape"]; O8 = -(-k[3] // 8); n = r["nsc"]; S = len(r["WT"][0]); have = [(bytes(t), bytes(b)) for t, b in zip(r["WT"], r["wblk"]) if b]
    for G in range(1, 9):
        R = -(-O8 // (n * G))
        for od in ("col", "r1", "mid"):
            try: W = [cut(bytes(w), head(G, R), S) for w in num.wt("conv", P, n, od, G)]
            except Exception: continue
            if have and all(h in W for h in have): return od, G, 0
    return None

KEEP16 = 16256   # 16-bit weights: bytes that stay in the subcluster (the end of the file, with the biases)
def chain(w):
    """16-bit weights: L3 blocks of one subcluster, first block = the 32 KB next to the kept part, 8-byte words reversed"""
    q = len(w) - KEEP16; o = []
    while q > 0: o.append(rev(w[max(q - 0x8000, 0):q])); q -= 0x8000
    return o
