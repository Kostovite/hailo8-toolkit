"""fastmemo.py: answers of C.options (forms a layer can take) kept over all pieces, targets and plans of one process.
The answer depends on the layer, on the tensors it reads and writes, on every reader of these tensors (ring lengths, row distances) and on a few global limits: all of that is in the key.
Weights are represented by shape and, where they are small, by their values (names are unique inside a net, as in big.cost).  OWN_FASTMEMO=0 off, =check recomputes and compares"""
import os, ast, hashlib, numpy as np, layers as LY, store
DISK = store.Store("options")
MODE = os.environ.get("OWN_FASTMEMO", "1"); ALL = {}; hits = [0, 0]; SEEN = {}
def flat(v):
    if v.flat[0] != v.flat[v.size // 2] or v.flat[0] != v.flat[v.size - 1]: return 0
    return flat_(v)
def flat_(v):
    """1 = all values equal.  Kept per array (weights are never changed in place, the pieces of a layer share them); the array itself is kept too, so its id stays unique"""
    q = SEEN.get(id(v))
    if q is None or q[0] is not v:
        if len(SEEN) > 20000: SEEN.clear()
        q = SEEN[id(v)] = v, int(v.min() == v.max())
    return q[1]
def val(v):
    if isinstance(v, np.ndarray): return (v.shape, v.tobytes() if v.size <= 16 else (flat(v),) if v.dtype.kind in "iufb" else 0)
    if isinstance(v, dict): return tuple((k, val(v[k])) for k in sorted(v, key=repr))
    if isinstance(v, (list, tuple)): return tuple(map(val, v)) if any(isinstance(z, (dict, list, tuple, np.ndarray)) for z in v) else tuple(v)
    return v
def flags():
    """switches that can change while a net is compiled"""
    import cols16; return LY.MAXB, cols16.ON, LY.add16.ON, tuple(os.environ.get(k) for k in ("OWN_WCOL", "OWN_ROWS", "OWN_EX"))
FORMS = store.Store("forms")
def forms(y, I, f):
    """answer of f() for one piece y with the input buffers I (plan.Table.opts), kept for the next compile"""
    if MODE == "0": return f()
    k = hashlib.blake2b(repr(([(a, val(v)) for a, v in sorted(y.__dict__.items())], val(I), flags())).encode(), digest_size=16).hexdigest(); t = FORMS.get(k)
    if t is not None and MODE != "check": return ast.literal_eval(t)
    r = f(); assert t is None or repr(r) == t, (y, r, t); FORMS.put(k, repr(r)); return r
def layer(s, a):
    r = s.sigs.get(a)
    if r is None: r = s.sigs[a] = hashlib.blake2b(repr([(k, val(v)) for k, v in sorted(s.net.L[a].__dict__.items())]).encode(), digest_size=16).digest()
    return r
def around(s, k):
    """text that fixes everything options(k) looks at, None = glued tensors are involved"""
    if k in s.ar_: return s.ar_[k]
    x = s.net.L[k]; T = [*x.inp, k]; r = None
    if not any(a in s.comp or a in s.glue for a in T):
        o = [layer(s, k)]
        for a in T:
            o.append(f"|{a} {a in s.thru} {layer(s, a) if a != k else ''}")
            for q, j in s.cons[a]: o.append(f"<{q} {j} {s.extra.get((q, j))} {s.extra.get((a, q, j))} {layer(s, q)}")
        r = hashlib.blake2b(repr((o, s.skip, flags())).encode(), digest_size=16).digest()
    s.ar_[k] = r; return r
def options(f):
    if MODE == "0": return f
    def g(s, k, mode, var):
        x = s.L[k]; key = around(s, k) if not var else None
        if key is None: return f(s, k, mode, var)
        key = key, tuple(mode[a] for a in x.inp), mode[k]; r = ALL.get(key)
        if r is None:
            q = hashlib.blake2b(repr(key).encode(), digest_size=16).hexdigest(); t = DISK.get(q); hits[1] += 1
            if t is None or MODE == "check": r = f(s, k, mode, var); assert t is None or repr(r) == t, (k, r, t); DISK.put(q, repr(r))
            else: r = ast.literal_eval(t)
            ALL[key] = r; return r
        hits[0] += 1
        if MODE == "check": z = f(s, k, mode, var); assert repr(z) == repr(r), (k, z, r)
        return r
    return g
