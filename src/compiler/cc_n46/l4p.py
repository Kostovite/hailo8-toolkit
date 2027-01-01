"""l4p.py: Hailo-8 on-chip L4 SRAM Portal allocator and register emitter (RULES 289).

Hardware (proved on both Hailo-8 chips, 4/4 EXACT 0/1,003,520 over 40 frames):
- 8 L4 Portal Engines (eng = 0..7), 2 per Hub (h = 0..3):
    eng = 2*h     -> Hub h port 0x20  (write: ("P", h, 0x20), read: ("S", h, 0x20))
    eng = 2*h + 1 -> Hub h port 0x21  (write: ("P", h, 0x21), read: ("S", h, 0x21))
- 28 L4 SRAM Banks (b = 0..27) in a circular ring of 8 alternating groups of (3,4,3,4,3,4,3,4):
    g0=[27,0,1], g1=[2..5], g2=[6..8], g3=[9..12], g4=[13..15], g5=[16..19], g6=[20..22], g7=[23..26]
  Each engine eng reaches 3 consecutive groups (10 or 11 banks):
    g[(eng-1)%8] with mux=3, g[eng] with mux=2, g[(eng+1)%8] with mux=1.
- Each L4 bank holds >= 16,384 8-byte words (128 KiB conservative; up to 144 KiB observed in stock).
"""
import struct

GROUPS = (
    (27, 0, 1),          # g=0 (3)
    (2, 3, 4, 5),        # g=1 (4)
    (6, 7, 8),           # g=2 (3)
    (9, 10, 11, 12),     # g=3 (4)
    (13, 14, 15),        # g=4 (3)
    (16, 17, 18, 19),    # g=5 (4)
    (20, 21, 22),        # g=6 (3)
    (23, 24, 25, 26),    # g=7 (4)
)
BANK_WORDS = 16384  # conservative 128 KiB (16,384 8-byte words) per L4 SRAM bank


def window(eng):
    """Ordered list of (bank_id, mux_val) reachable by L4 portal engine eng (0..7)."""
    return ([(b, 3) for b in GROUPS[(eng - 1) % 8]] +
            [(b, 2) for b in GROUPS[eng]] +
            [(b, 1) for b in GROUPS[(eng + 1) % 8]])


def alloc(reqs, used_engs=(), used_banks=()):
    """Allocate L4 portal engines and contiguous L4 banks.
    reqs: list of (key, N_rows, B_words, pref_hub)
    Returns {key: dict(eng, hub, port, off, banks=[(b, mux)...], N, B)} or None if infeasible.
    """
    u_eng = set(used_engs)
    u_bnk = set(used_banks)
    out = {}
    # Allocate largest requests first (harder to fit contiguous banks)
    for key, N, B, pref_hub in sorted(reqs, key=lambda r: -(r[1] * r[2])):
        nb = max(1, -(-(N * B) // BANK_WORDS))
        # Order candidate engines: prefer same hub as pref_hub, then adjacent hubs
        cands = sorted(
            (e for e in range(8) if e not in u_eng),
            key=lambda e: (0 if e // 2 == pref_hub else 1 + ((pref_hub - e // 2) % 4), e),
        )
        placed = None
        for e in cands:
            win = window(e)
            if nb > len(win):
                continue
            # Silicon law (proved on both chips, RULES 292 & 299): eng=1 cannot start in g0 (banks 27/0/1); starting at off0=3 (bank >= 2 in g1) unlocks all 8/8 engines EXACT 0 across 3 contexts.
            off0 = 3 if e == 1 else 0
            for off in range(off0, len(win) - nb + 1):
                sl = win[off:off + nb]
                if all(b not in u_bnk for b, _ in sl):
                    placed = (e, off, sl)
                    break
            if placed:
                break
        if placed is None:
            return None
        e, off, sl = placed
        u_eng.add(e)
        u_bnk.update(b for b, _ in sl)
        out[key] = dict(eng=e, hub=e // 2, port=0x20 + (e % 2), off=off, banks=sl, N=N, B=B)
    return out


def engine_recs(eng, B, N):
    """Return the 4 CCW (addr, bytes) register records for L4 portal engine eng (0..7)."""
    w6_0 = [0] * 18
    w6_0[2] = 1
    w6_0[3] = w6_0[4] = w6_0[5] = 0x1010001
    w6_0[6] = N
    w6_0[9] = 2
    w6_8 = [0] * 24
    w6_8[1] = 1
    w6_8[2] = B - 1
    w6_8[4] = (N - 1) * B
    w6_8[10] = w6_8[11] = w6_8[12] = 2
    w6_8[16] = 1
    w6_8[17] = w6_8[18] = B
    w7_0 = [0] * 17
    w7_0[0] = 1
    w7_0[2] = 1
    w7_0[3] = w7_0[4] = w7_0[5] = 0x1010001
    w7_8 = [0] * 24
    w7_8[1] = 1
    w7_8[2] = B - 1
    w7_8[3] = (N - 1) * B
    w7_8[10] = w7_8[11] = 2
    w7_8[16] = 1
    w7_8[17] = B
    b6 = 0x20600000 + 0x10000 * eng
    b7 = 0x20700000 + 0x10000 * eng
    return [
        (b6,          struct.pack("<18I", *w6_0)),
        (b6 + 0x8000, struct.pack("<24I", *w6_8)),
        (b7,          struct.pack("<17I", *w7_0)),
        (b7 + 0x8000, struct.pack("<24I", *w7_8)),
    ]


def patch_2024(ws, portals):
    """Patch a 570-word 0x20240000 register list in-place for all allocated L4 portals."""
    for p in portals:
        eng, off = p["eng"], p["off"]
        for b, mv in p["banks"]:
            if ws[b] != 0:
                raise ValueError(f"L4 bank {b} already in use ({ws[b]})")
            ws[b] = mv
            ws[0x300 // 4 + b] = mv
            ws[0x370 // 4 + b] = mv
            ws[0x3e0 // 4 + b] = 2
            ws[0x450 // 4 + b] = 1
        ws[(0x0e0 + 0x10 * eng) // 4] = 0x100 | (off + 2)
        ws[(0x1e0 + 4 * eng) // 4] = off + 1
        ws[(0x4c0 + 0x0c * eng) // 4] = 3 * eng
        ws[(0x520 + 0x0c * eng) // 4] = 0x18 + 3 * eng
    return ws


def used_from_2024(ws):
    """Return (used_engs, used_banks) already occupied in a 570-word 0x20240000 table."""
    u_bnk = {b for b in range(28) if ws[b] != 0}
    u_eng = {e for e in range(8) if ws[(0x0e0 + 0x10 * e) // 4] != 0 or ws[(0x4c0 + 0x0c * e) // 4] not in (0, 0x2f)}
    return u_eng, u_bnk


def reset_recs(prelim=True):
    """Return 0x00200684 reset pulse records so L4 portal FIFO pointers start clean on frame 0."""
    bits = list(range(5, 15)) + (list(range(17, 26)) if prelim else [])
    return [(0x00200684, struct.pack("<I", 1 << b)) for b in bits]


def apply_nets(nets, l4_reqs, used_engs=(), used_banks=()):
    """Rewrite nets to splice allocated L4 SRAM portals into every (src, dst) in l4_reqs.
    l4_reqs: {(src, dst): (N_rows, B_words)}
    Returns (new_nets, portals_list) or (None, None) if L4 allocation fails.
    """
    if not l4_reqs:
        return nets, []
    reqs = [((src, dst), N, B, src[1] // 2 if src[0] == "C" else 0) for (src, dst), (N, B) in l4_reqs.items()]
    A = alloc(reqs, used_engs=used_engs, used_banks=used_banks)
    if A is None:
        return None, None
    new_nets = []
    extra_nets = []
    for src, dsts in nets:
        nd = []
        for d in dsts:
            if (src, d) in A:
                p = A[src, d]
                nd.append(("P", p["hub"], p["port"]))
                extra_nets.append((("S", p["hub"], p["port"]), [d]))
            else:
                nd.append(d)
        new_nets.append((src, nd))
    return new_nets + extra_nets, list(A.values())

