"""hailo_verify Model -> plan file for the C++ engine.  python export_plan.py MODEL.npz OUT.hve
All decisions (which rule, which table, chip corrections) are taken here; the plan holds integer operations only.  Tensors are C x H x W, one sample."""
import os, struct, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../verify"))
from hailo_verify.engine import atomic as A, intops as I, net as N, silicon

K = {k: i + 1 for i, k in enumerate("GATHER CONV ADDTERM BIAS APU MOCK EWADD EWMULT EWMAC MATMUL REDMAX REDSUM AVGPOOL MAXPOOL BILPPU BILMAC ARGMAX CONST LOWBITS HIGHBITS".split())}
No = NotImplementedError


def ints(a, clamp=False):
    a = np.asarray(a)
    if a.dtype.kind == "f":
        a = np.clip(a, -2.0 ** 31, 2.0 ** 31 - 1) if clamp else a
        if not (a == np.rint(a)).all():
            raise No("a table holds values that are not integers")
    a = a.astype(np.int64)
    if a.size and (a.min() < -2 ** 31 or a.max() >= 2 ** 31):
        raise No("a table holds values beyond 32 bits")
    return a.astype(np.int32)


def one(v):
    return int(ints(np.asarray(v).ravel()[:1])[0])


class Exporter:
    def __init__(self, m):
        m.set_mode(silicon.ALL)
        self.m, self.shape, self.ops, self.src = m, [], [], {}

    # -- building blocks: a tensor is an index into self.shape ((c, h, w) or (c,))
    def new(self, shape):
        self.shape.append(tuple(int(v) for v in shape))
        return len(self.shape) - 1

    def add(self, kind, ins, shape, p=(), a=()):
        t = self.new(shape)
        self.ops.append((K[kind], list(ins), t, [int(v) for v in p], [np.ascontiguousarray(x, np.int32).ravel() for x in a]))
        return t

    def index(self, *xs):
        """C x H x W arrays that hold each operand's position in the joined operands."""
        out, at = [], 0
        for x in xs:
            n = int(np.prod(self.shape[x]))
            out.append(np.arange(at, at + n).reshape(self.shape[x]))
            at += n
        return out

    def move(self, xs, idx, const=0):
        if len(xs) == 1 and idx.shape == self.shape[xs[0]] and np.array_equal(idx.ravel(), np.arange(idx.size)):
            return xs[0]
        return self.add("GATHER", xs, idx.shape, (), (ints(idx), ints(const)))

    # -- rules with tables
    def apu(self, r, x):
        c = self.shape[x][0]
        thr, mant, shift, offs = (np.asarray(r[k]) for k in ("thr", "mant", "shift", "offs"))
        tab = [v.reshape(v.shape[0], -1) for v in (thr, mant, shift, offs)]
        g = tab[0].shape[1]
        if c % g:
            raise No("activation table does not fit the channels")
        tab = [v.repeat(c // g, 1)[:, :c] for v in tab]  # some records hold more (equal) columns than channels
        if any(v.shape[1] != c for v in tab):
            raise No("activation table does not fit the channels")
        thr = np.ceil(tab[0][1:-1].astype(np.float64)) if len(tab[0]) > 2 else np.zeros((0, c))
        for k in np.flatnonzero((np.diff(thr, axis=0) < 0).any(0)):  # the quantizer can store breakpoints out of order; the last one at or below the value wins (seen on the chip)
            v, q = np.concatenate([thr[:, k], thr[:, k] - 1]), thr[:, k].copy()
            if not np.array_equal(((v[:, None] >= q) * np.arange(1, len(q) + 1)).max(1), I.torch.searchsorted(I.torch.tensor(q), I.torch.tensor(v), right=True).numpy()):
                raise No("activation table with breakpoints out of order")
        p = [c, int(r["final_shift"]), I.signed_shift(r), *N.lossy_of(r, "clip1"), *N.lossy_of(r, "clip2"), *N.lossy_of(r, "out"), len(tab[1])]
        return self.add("APU", [x], self.shape[x], p, [ints(thr, True)] + [ints(v) for v in tab[1:]])

    def bias(self, b, q, x):
        b = np.asarray(b, np.float64).ravel()
        return self.add("BIAS", [x], self.shape[x], [self.shape[x][0], *q], [ints(b)])

    def mock(self, r, x):
        return self.add("MOCK", [x], self.shape[x], [self.shape[x][0], int(r["pre_acc_shift"]), *N.lossy_of(r)], [ints(np.asarray(r["kernel_q"]).ravel())])

    def mac(self, r, x):
        p = N.conv_params(r, "cpu")
        if len(self.shape[x]) == 1:
            x = self.view(x, self.shape[x] + (1, 1))
        c, h, w = self.shape[x]
        k, (sh, sw), (dh, dw), pad = p["k"].numpy(), p["strides"].tolist(), p["dilation"].tolist(), [int(v) for v in p["pad"].tolist()]
        co, _, kh, kw = k.shape
        if k.shape[1] * p["groups"] != c:
            raise No("kernel does not fit the channels")
        ho, wo = (h + pad[0] + pad[1] - dh * (kh - 1) - 1) // sh + 1, (w + pad[2] + pad[3] - dw * (kw - 1) - 1) // sw + 1
        q = [int(r["acc_bits"]), bool(r["acc_signed"]), bool(r["acc_wrap"])]
        return self.add("CONV", [x], (co, ho, wo), [c, h, w, co, kh, kw, sh, sw, dh, dw, *pad, one(p["pad_value"]), p["groups"], one(p["pre_acc_shift"]), *q], [ints(k)])

    def view(self, x, shape):
        return self.move([x], np.arange(int(np.prod(shape))).reshape(shape)) if self.shape[x] != tuple(shape) else x

    def tail(self, r, x):
        return self.apu(r, self.bias(r["bias"], N.lossy_of(r, "bias"), x))

    def repeat(self, x, rep):
        rep = [int(v) for v in np.asarray(rep).ravel()]
        i = self.index(x)[0]
        for n, axis in zip(rep, (1, 2, 0)):
            i = i.repeat(n, axis)
        return self.move([x], i)

    def cat(self, xs, axis=0, groups=None):
        i = self.index(*xs)
        if groups is None:
            return self.move(xs, np.concatenate(i, axis))
        tot, parts = sum(groups), []
        for k, g in enumerate(groups):
            for v in i:
                u = v.shape[0] // tot
                parts.append(v[u * sum(groups[:k]): u * (sum(groups[:k]) + g)])
        return self.move(xs, np.concatenate(parts, 0))

    # -- layers with a handler (net._HANDLERS)
    def handler(self, t, n, L, xs):
        m, P = self.m, L.get("params", {})
        x = xs[0]
        if t in ("conv", "dw", "normalization", "batch_norm", "dense"):
            r = m.conv[n]
            if t == "dense":
                fl = [v for _, v in m.by_layer[n] if v["type"] == "FlattenOp"]
                x = self.gather(fl[0], [x]) if fl and "perm" in fl[0] else x
            y = self.mac(r, x)
            if t != "dense" and P.get("elementwise_add"):
                ew, q = m.op(n, "ElementwiseAddOp"), [int(r["acc_bits"]), bool(r["acc_signed"]), bool(r["acc_wrap"])]
                if self.shape[xs[1]] != self.shape[y]:
                    raise No("skip input of another shape")
                y = self.add("ADDTERM", [y, xs[1]], self.shape[y], [self.shape[y][0], one(ew["pre_acc_shift"]), one(ew["elwa_feed_repeat"]), q[0], 1, 1, *q],
                             [ints(np.rint(np.asarray(ew["elwa_factor"], np.float64)).ravel())])
            return self.tail(r, y)
        if t in ("ew_add", "ew_sub"):
            r = m.conv[n]
            a, b = (self.repeat(v, k) for v, k in zip(xs, np.asarray(r["ew_repeats"])))
            if self.shape[a] != self.shape[b]:
                raise No("operands of different shape")
            k = ints(r["ew_k"])
            y = self.add("EWADD", [a, b], self.shape[a], [self.shape[a][0], one(r["ew_shift"]), *N.lossy_of(r, "ewacc")], [k[0], k[1]])
            return self.tail(r, y)
        if t == "argmax":
            c, h, w = self.shape[x]
            return self.add("ARGMAX", [x], (1, h, w), [c, bool(P.get("reverse_order"))])
        if t == "feature_splitter":
            i, at, out = self.index(x)[0], 0, []
            for s in L["output_shapes"]:
                out.append(self.move([x], i[at: at + int(s[-1])]))
                at += int(s[-1])
            return out
        if t == "shortcut":
            return x
        if t == "concat":
            ax = {"spatial_h": 1, "spatial_w": 2}.get(P.get("concat_axis"), 0)
            g = I.concat_groups(m.layers, n) if ax == 0 else 1
            return self.cat(xs, ax, [1] * g if g > 1 else None)
        if t == "resize":
            return self.repeat(x, [int(P["resize_h_ratio_list"][0]), int(P["resize_w_ratio_list"][0]), 1])
        if t == "activation":
            b = m.op(n, "AddBiasOp")
            return self.apu(m.op(n, "ActivationOp"), self.bias(b["bias"], N.lossy_of(b), self.mock(m.op(n, "MockConvOp"), x)))
        if t == "matmul":
            r = m.op(n, "MatmulOp")
            return self.apu(m.op(n, "ActivationOp"), self.matmul(r, xs, N._bits(m, L["input"][1])))
        if t == "reduce_max":
            c, h, w = self.shape[x]
            return self.add("REDMAX", [x], (int(P["groups"]), h, w), [c, h, w, int(P["groups"]), 0, 0])
        if t == "reduce_sum":
            r, b = m.op(n, "ReduceSumOp"), m.op(n, "AddBiasOp")
            return self.apu(m.op(n, "ActivationOp"), self.bias(b["bias"], N.lossy_of(b), self.sum(r, x, int(P["groups"]))))
        if t == "ew_mult":
            mk, bs = (sorted((k, v) for k, v in m.by_layer[n] if v["type"] == o) for o in ("MockConvOp", "AddBiasOp"))
            mu, rep = m.op(n, "ElementwiseMultOp"), P.get("input_repeats", [[1, 1, 1], [1, 1, 1]])
            a, b = (self.repeat(self.bias(bs[i][1]["bias"], N.lossy_of(bs[i][1]), self.mock(mk[i][1], xs[i])), rep[i]) for i in (0, 1))
            return self.apu(m.op(n, "ActivationOp"), self.mult(mu, a, b))
        raise KeyError(t)

    def mult(self, r, a, b):
        if self.shape[a] != self.shape[b]:
            raise No("operands of different shape")
        return self.add("EWMULT", [a, b], self.shape[a], [one(r["_multiplier_shift"]), *N.lossy_of(r)])

    def sum(self, r, x, groups, over=(0, 0), plain=False):
        c, h, w = self.shape[x]
        q = [0, 32, 1, 1, 1] if plain else [int(r["pre_acc_shift"]), *N.lossy_of(r), 0]
        return self.add("REDSUM", [x], (groups, 1 if over[0] else h, 1 if over[1] else w), [c, h, w, groups, *over, *q], [ints([1] if plain else np.asarray(r["kernel_q"]).ravel())])

    def matmul(self, r, xs, bits):
        (c0, h0, w0), (c1, h1, w1) = (self.shape[x] for x in xs)
        g, tr, comp = int(r["_groups"]), bool(r["_transpose_matmul_input"]), bool(r["_zp_comp_added"])
        zr = int(r.get("zp_comp_rank", 1)) if comp else 0
        if comp and not tr:
            raise No("zero point compensation on a matmul that is not transposed")
        wh, ww = (int(v) for v in np.asarray(r.get("_input_windows", [1, 1, 1])).ravel()[:2])
        j = h1 // wh * (w1 // ww) if tr else c1 // g - zr
        zp0 = one(r["input_zero_points"][0]) if comp else 0
        return self.add("MATMUL", xs, (g * j, h0, w0), [c0, h0, w0, c1, h1, w1, g, tr, zr, zp0, int(r["_multiplier_shift"]), *N.lossy_of(r), wh, ww, bits == 8],
                        [ints(np.asarray(r.get("feed_repeat", 1)).ravel())])

    # -- layers without a handler: the recorded operations (net.chain)
    def gather(self, r, xs):
        perm = np.asarray(r["perm"])
        if perm.shape[0] != 1:
            raise No("data movement recorded on more than one sample")
        nhwc = np.concatenate([(i.transpose(1, 2, 0) if i.ndim == 3 else i).ravel() for i in self.index(*xs)])
        idx = np.where(perm[0] > 0, nhwc[np.maximum(perm[0], 1) - 1], -1)
        fill = np.asarray(r["fill"], np.float64).reshape(-1)[: idx.size].reshape(idx.shape) if (idx < 0).any() else np.zeros(1)
        if idx.ndim == 3:
            idx = idx.transpose(2, 0, 1)
            fill = fill.transpose(2, 0, 1) if fill.ndim == 3 else fill
        return self.move(xs, idx, np.where(idx < 0, fill, 0) if fill.size > 1 else fill)

    def bilinear(self, r, x, clamp):
        _, h, w = self.shape[x]
        oh, ow = (int(v) for v in r["sout"][0][1:3])
        return oh, ow, A._bilinear_axis(r, h, oh, clamp), A._bilinear_axis(r, w, ow, clamp)

    def same(self, r, x, k, s):
        _, h, w = self.shape[x]
        return A.same_pads(r, h, w, *k, *s)

    def pad(self, x, t, b, l, r, v, f=(0, 0)):
        return self.move([x], np.pad(self.index(x)[0], ((f[0], f[1]), (t, b), (l, r)), constant_values=-1), [one(v)])

    def op(self, r, n, xs):
        t, x = r["type"], xs[0] if xs else None
        if "perm" in r:
            return self.gather(r, xs)
        if t == "ConstOp":
            v = np.asarray(r["value"])
            if v.shape[0] != 1:
                raise No("constant with several samples")
            return self.add("CONST", [], v[0].transpose(2, 0, 1).shape, (), [ints(v[0].transpose(2, 0, 1))])
        if t not in A.OPS or A.OPS[t] is A.gather:
            raise No(f"operation {t}")
        s = self.shape[x]
        pair = lambda k, d=None: [int(v) for v in np.asarray(A._a(r, k, d)).ravel()[:2]]  # noqa: E731
        if t == "PassthruOp":
            return x
        if t in ("AddBiasOp", "AddBiasDeconvOp"):
            b = np.asarray(r["bias"], np.float64).ravel()
            if t == "AddBiasDeconvOp" and b.size != s[0] and s[0] % b.size == 0:
                b = np.tile(b, s[0] // b.size)
            return self.bias(b, N.lossy_of(r), x)
        if t == "ActivationOp":
            return self.apu(r, x)
        if t == "MockConvOp":
            return self.mock(r, x)
        if t == "ConvStrippedOp":
            return self.mac(self.m.conv[n], x)
        if t == "ReduceSumWOKernelOp":
            return self.sum(r, x, int(A._a(r, "_groups", 1) or 1), plain=True)
        if t in ("ReduceSumOp", "ReduceMeanOp"):
            o = r["sout"][0]
            if o[3] != s[0] or (o[1] == s[1] and o[2] == s[2]):
                return self.sum(r, x, int(A._a(r, "_groups", 1) or 1))
            return self.sum(r, x, s[0], (int(o[1] == 1 and s[1] != 1), int(o[2] == 1 and s[2] != 1)))
        if t == "ReduceMaxOp":
            o = r["sout"][0]
            g, over = (int(o[3]), (0, 0)) if o[3] != s[0] else (s[0], (int(o[1] == 1 and s[1] != 1), int(o[2] == 1 and s[2] != 1)))
            return self.add("REDMAX", [x], (g, 1 if over[0] else s[1], 1 if over[1] else s[2]), [*s, g, *over])
        if t in ("ElementwiseMultOnMacOp", "ElementwiseMultOp"):
            a, b = xs
            if self.shape[a] != self.shape[b]:
                rep = np.asarray(A._a(r, "input_repeats", [[1, 1, 1], [1, 1, 1]])).reshape(2, -1)
                a, b = self.repeat(a, rep[0]), self.repeat(b, rep[1])
            if t == "ElementwiseMultOp":
                return self.mult(r, a, b)
            if self.shape[a] != self.shape[b]:
                raise No("operands of different shape")
            zp = ints(np.asarray(r["input_zero_points"], np.float64).ravel())
            return self.add("EWMAC", [a, b], self.shape[a], [max(one(r["_multiplier_shift"]), 0), zp[0], zp[min(1, zp.size - 1)]])
        if t == "ReorderOp":
            rec = np.array([int(np.asarray(v)) for v in np.asarray(r["recipe"], dtype=object).ravel()])
            v = 1.0 / float(np.mean(np.asarray(r["input_scales"], np.float64))) + float(np.asarray(r["input_zero_points"], np.float64).ravel()[0])
            v = float(I.hw_lossy(I.torch.tensor(v, dtype=I.torch.float64), *N.lossy_of(r)))
            i = np.concatenate([self.index(x)[0], np.full((1,) + s[1:], -1)], 0)[rec]
            return self.move([x], i, [v] if (i < 0).any() else 0)
        if t == "SliceOp":
            (h0, h1, hs), (w0, w1, ws), (f0, f1, fs) = ([int(v) for v in np.asarray(A._a(r, k)).ravel()] for k in ("_height_slice", "_width_slice", "_features_slice"))
            return self.move([x], self.index(x)[0][f0:f1:fs, h0:h1:hs, w0:w1:ws])
        if t == "ConcatOp":
            gs, diff = A._a(r, "_group_sizes"), [d for d in (0, 1, 2) if len({self.shape[v][d] for v in xs}) > 1]
            axis = diff[0] if diff else 0
            return self.cat(xs, axis, [int(g) for g in np.asarray(gs).ravel()] if gs is not None and axis == 0 else None)
        if t == "SpaceToDepthOp":
            hb, wb = pair("block_sizes", [2, 2])
            c, h, w = s
            i = self.index(x)[0].reshape(c, h // hb, hb, w // wb, wb).transpose(0, 2, 4, 1, 3).reshape(c * hb * wb, h // hb, w // wb)
            o = r["sout"][0]
            return self.move([x], i.reshape(i.shape[0], o[1], o[2]) if o[1] != h // hb else i)
        if t in ("AvgPoolOp", "MaxPoolOp"):
            mx = t == "MaxPoolOp"
            k, st = pair("pool_size" if mx else "kernel_size"), pair("strides")
            pd = self.same(r, x, k, st) if "SAME" in str(A._a(r, "padding", "SAME" if mx else "VALID")).upper() else (0, 0, 0, 0)
            ho, wo = (s[1] + pd[0] + pd[1] - k[0]) // st[0] + 1, (s[2] + pd[2] + pd[3] - k[1]) // st[1] + 1
            if mx:
                return self.add("MAXPOOL", [x], (s[0], ho, wo), [*s, *k, *st, pd[0], pd[2], ho, wo])
            x = self.pad(x, *pd, r.get("pad_q", 0.0)) if any(pd) else x
            return self.add("AVGPOOL", [x], (s[0], ho, wo), [*self.shape[x], *k, *st, int(r["pre_acc_shift"]), *N.lossy_of(r)], [ints(np.asarray(r["kernel_q"]).ravel())])
        if t in ("SplitPrecisionLow", "SplitPrecisionHigh"):
            return self.add("LOWBITS" if t.endswith("Low") else "HIGHBITS", [x], s, [one(A._a(r, "low_bits", 8))])
        if t == "ResizeNearestNeighborOp":
            _, oh, ow = r["sout"][0][:3]
            i = self.index(x)[0]
            return self.move([x], i[:, np.floor(np.arange(oh) * s[1] / oh).astype(int)][:, :, np.floor(np.arange(ow) * s[2] / ow).astype(int)])
        if t == "PaddingOp":
            p = [int(v) for v in np.asarray(A._a(r, "padding")).ravel()]
            return self.pad(x, *p[:4], np.asarray(r.get("input_zero_points", [0]), np.float64).ravel()[0], p[4:6] if len(p) > 5 else (0, 0))
        if t == "ResizeBilinearPpuOp":
            oh, ow, (y0, y1, fy), (x0, x1, fx) = self.bilinear(r, x, True)
            return self.add("BILPPU", [x], (s[0], oh, ow), [*s, oh, ow], [ints(v) for v in (y0, y1, np.rint(fy * 16), x0, x1, np.rint(fx * 16))])
        if t == "ResizeBilinearMacOp":
            oh, ow, (y0, y1, _), (x0, x1, _) = self.bilinear(r, x, False)
            q = [1, *N.lossy_of(r)] if "outq_bits" in r else [0, 32, 1, 0]
            return self.add("BILMAC", [x], (s[0], oh, ow), [*s, oh, ow, max(one(r["pre_acc_shift"]), 0), *q], [ints(v) for v in (y0, y1, x0, x1, np.asarray(r["grid_q"]).ravel())])
        raise No(f"operation {t}")

    def chain(self, n, xs):
        recs, wiring, edges = self.m._wire(n)
        outs = []
        for (_, r), srcs in zip(recs, wiring):
            outs.append(self.op(r, n, [xs[j] if kind == "in" else outs[j] for kind, j in srcs]))
        return [outs[j] for j in edges] if edges else outs[-1]

    # -- the whole net
    def build(self):
        m, out, self.inputs = self.m, {}, []
        for n in m.inputs:
            out[n] = self.new([m.layers[n]["output_shapes"][0][i] for i in (3, 1, 2)])
            self.inputs.append((n, out[n]))
        for n in m.order():
            L = m.layers[n]
            if n in out or L["type"] in ("output_layer", "postprocess"):
                continue
            xs, keep = I.layer_inputs(out, m.layers, n), (len(self.shape), len(self.ops))
            try:
                if L["type"] not in N._HANDLERS or N._use_chain(m, n, L):
                    raise KeyError(L["type"])
                out[n] = self.handler(L["type"], n, L, xs)
            except (KeyError, NotImplementedError, AssertionError, ValueError, IndexError) as e:
                del self.shape[keep[0]:], self.ops[keep[1]:]
                try:
                    out[n] = self.chain(n, xs)
                except (KeyError, NotImplementedError) as e2:
                    raise No(f"layer {n} (type {L['type']}): {type(e).__name__} {e} / {e2}") from None
        self.outputs = [(n, out[n]) for n in m.outputs]
        if any(isinstance(t, list) for _, t in self.outputs):
            raise No("an output layer with several tensors")
        return self

    def save(self, path):
        q = lambda *v: struct.pack(f"<{len(v)}q", *v)  # noqa: E731
        lst = lambda v: q(len(v), *v)  # noqa: E731
        with open(path, "wb") as f:
            f.write(b"HVEPLAN1" + lst([int(np.prod(s)) for s in self.shape]))
            for ports in (self.inputs, self.outputs):
                f.write(q(len(ports)))
                for n, t in ports:
                    b = n.encode()
                    f.write(q(len(b)) + b + q(t) + lst(self.shape[t]))
            f.write(q(len(self.ops)))
            for kind, ins, t, p, a in self.ops:
                f.write(q(kind) + lst(ins) + q(t) + lst(p) + q(len(a)))
                for v in a:
                    f.write(q(v.size) + v.astype("<i4").tobytes())


def export(m, path):
    e = Exporter(m).build()
    e.save(path)
    return e


if __name__ == "__main__":
    e = export(N.Model.load(sys.argv[1]), sys.argv[2])
    print(f"{len(e.ops)} operations, {os.path.getsize(sys.argv[2])} bytes")
