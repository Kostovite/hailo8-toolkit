// views.cpp: removes changes of layout (reference: views.py).  A tensor that is only another order of an N x C x H x W map is kept as that map + a kind:
//   nhwc [1, h, w, c] | bnc [1, h w, c] | bcn [1, c, h w].   Transpose, Reshape .. between kinds disappear; elementwise nodes, matrices on the channels, norms, means and joins are written on the map
#include "rewrite.hpp"

namespace oq {
namespace {

enum Kind { NCHW, NHWC, BNC, BCN };
struct View { Str t; i64 c = 0, h = 0, w = 0; Kind k = NCHW; bool ok = false; };

struct Views : Build {
    Graph& g;
    const Vals& V;
    const std::map<Str, Cst>& C;
    std::map<Str, View> W;
    std::set<Str> made, outs;
    Views(Graph& g_, const Vals& V_, const std::map<Str, Cst>& C_) : g(g_), V(V_), C(C_) { mark = "v__"; init = g.init; for (auto& o : g.out) outs.insert(o.name); }

    Ints dim(const Str& t) const { auto q = V.find(t); return q == V.end() ? Ints{} : q->second.at(0).d; }
    static bool last(Kind k_) { return k_ == NHWC || k_ == BNC; }
    static Ints size(const View& v, Kind k_) { return k_ == NCHW ? Ints{1, v.c, v.h, v.w} : k_ == NHWC ? Ints{1, v.h, v.w, v.c} : k_ == BNC ? Ints{1, v.h * v.w, v.c} : Ints{1, v.c, v.h * v.w}; }
    View view(const Str& t) const {
        auto q = W.find(t);
        if (q != W.end()) return q->second;
        const Ints d = dim(t);
        if (d.size() == 4 && !C.count(t)) return {t, d[1], d[2], d[3], NCHW, true};
        return {};
    }
    void real(const Str& t) {   // t itself as a node output, for a reader that does not know views
        auto q = W.find(t);
        if (q == W.end() || !made.insert(t).second) return;
        const View v = q->second;
        if (v.k == NCHW) op("Identity", {v.t}, t);
        else if (v.k == NHWC) op("Transpose", {v.t}, t, {{"perm", aii({0, 2, 3, 1})}});
        else if (v.k == BNC) op("Transpose", {op("Reshape", {v.t, cst(list({1, v.c, v.h * v.w}))})}, t, {{"perm", aii({0, 2, 1})}});
        else op("Reshape", {v.t, cst(list({1, v.c, v.h * v.w}))}, t);
    }
    bool elementwise(const Node& n, const View& v, View& r) {
        for (auto& t : n.inp) if (!t.empty() && !C.count(t)) { const View u = view(t); if (!u.ok || u.c != v.c || u.h != v.h || u.w != v.w || u.k != v.k) return false; }
        const i64 all = v.c * v.h * v.w;
        for (auto& t : n.inp) if (auto q = C.find(t); q != C.end()) { const i64 z = q->second->size(); if (z != 1 && z != v.c && z != all) return false; if (z != 1 && z == v.c && !(last(v.k) ? q->second->dim(-1) == v.c : q->second->dim(-1) == 1) && z != all) return false; }
        Strs I;
        for (auto& t : n.inp) {
            auto q = C.find(t);
            if (t.empty()) I.push_back(t);
            else if (q == C.end()) I.push_back(view(t).t);
            else {
                const Nd& a = *q->second;
                if (a.size() == 1) I.push_back(cst(num(a.v[0])));
                else if (a.size() == v.c && (last(v.k) ? a.dim(-1) == v.c : a.dim(-1) == 1)) I.push_back(cst(arr({1, v.c, 1, 1}, a.v, a.ty)));
                else if (last(v.k)) I.push_back(cst(turn(arr({1, v.h, v.w, v.c}, a.v, a.ty), {0, 3, 1, 2})));
                else I.push_back(cst(arr({1, v.c, v.h, v.w}, a.v, a.ty)));
            }
        }
        r = v;
        r.t = op(n.op, I, "", n.attr);
        return true;
    }
    bool one(const Node& n, View& r) {
        Strs x;
        for (auto& t : n.inp) if (!t.empty() && !C.count(t)) x.push_back(t);
        if (x.empty()) return false;
        const View v = view(x[0]);
        if (!v.ok || (n.out.size() != 1 && n.op != "LayerNormalization")) return false;
        const Str& o = n.op;
        const Ints S = dim(n.out[0]), D = dim(x[0]);
        const i64 rank = i64(D.size());
        const bool L = last(v.k), end = n.num("axis", -1) == -1 || n.num("axis", -1) == rank - 1;
        r = v;
        if (o == "Transpose" && x.size() == 1) {
            Ints p = n.ints("perm");
            if (p.empty()) p = range(rank - 1, -1, -1);
            if (v.k == NCHW && p == Ints{0, 2, 3, 1}) r.k = NHWC;
            else if (v.k == NHWC && p == Ints{0, 3, 1, 2}) r.k = NCHW;
            else if (v.k == BCN && p == Ints{0, 2, 1}) r.k = BNC;
            else if (v.k == BNC && p == Ints{0, 2, 1}) r.k = BCN;
            else return false;
            return true;
        }
        if ((o == "Reshape" || o == "Flatten" || o == "Squeeze" || o == "Unsqueeze") && x.size() == 1) {   // kind of a tensor whose numbers lie in this order of the map's axes
            for (Kind q : {NCHW, NHWC, BNC, BCN}) if (size(v, q) == S && (last(q) == L || v.h * v.w == 1 || v.c == 1)) { r.k = q; return true; }
            return false;
        }
        if (v.k != NCHW && (has(UN, o) || has(BI, o))) return elementwise(n, v, r);
        if (!L) return false;
        if (o == "MatMul" && C.count(n.inp[1]) && n.inp[0] == x[0] && C.at(n.inp[1])->d.size() == 2) { const Mat M = flip(mat(*C.at(n.inp[1]))); r.t = point(v.t, M); r.c = M.r; return true; }
        if (o == "LayerNormalization" && end) {
            for (size_t i = 1; i < n.out.size(); i++) if (!n.out[i].empty()) return false;
            Strs I = n.inp;
            I[0] = op("Transpose", {v.t}, "", {{"perm", aii({0, 2, 3, 1})}});
            r.t = op("Transpose", {op("LayerNormalization", I, "", {{"axis", ai(-1)}, {"epsilon", af(n.real("epsilon", 1e-5))}})}, "", {{"perm", aii({0, 3, 1, 2})}});
            return true;
        }
        if ((o == "Softmax" || o == "LogSoftmax" || o == "Hardmax") && end) { r.t = op(o, {v.t}, "", {{"axis", ai(1)}}); return true; }
        if (o == "Concat" && (n.num("axis", 0) == -1 || n.num("axis", 0) == i64(S.size()) - 1)) {
            Strs I;
            for (auto& t : n.inp) { const View u = view(t); if (C.count(t) || !u.ok || u.h != v.h || u.w != v.w || u.k != v.k) return false; I.push_back(u.t); }
            r.t = op("Concat", I, "", {{"axis", ai(1)}});
            r.c = S.back();
            return true;
        }
        if (v.k == NHWC && (o == "ReduceMean" || o == "ReduceSum" || o == "ReduceMax") && S.size() == 4) {
            Ints ax = n.ints("axes");
            if (ax.empty() && n.inp.size() > 1 && C.count(n.inp[1])) for (double a : C.at(n.inp[1])->v) ax.push_back(i64(a));
            if (ax.empty()) return false;
            static const i64 to[4] = {0, 2, 3, 1};
            for (i64& a : ax) a = to[mod(a, 4)];
            const bool inp = (o == "ReduceSum" && g.ops() >= 13) || g.ops() >= 18;
            Strs I{v.t};
            Atts A{{"keepdims", ai(1)}};
            if (inp) I.push_back(cst(list(ax))); else A.push_back({"axes", aii(ax)});
            r.t = op(o, I, "", A);
            for (i64 a : ax) (a == 1 ? r.c : a == 2 ? r.h : a == 3 ? r.w : r.c) = a ? 1 : r.c;
            return true;
        }
        return false;
    }
    i64 run() {
        i64 did = 0;
        for (auto& n : g.nodes) {
            View r;
            const size_t k0 = out.size();
            const bool ok = one(n, r);
            if (ok && !(r.k == NCHW && (has(UN, n.op) || has(BI, n.op)))) {
                r.ok = true;
                W[n.out[0]] = r;
                did++;
                if (outs.count(n.out[0])) real(n.out[0]);
                continue;
            }
            out.resize(k0);
            for (auto& t : n.inp) real(t);
            out.push_back(n);
        }
        prune(g, out, init);
        return did;
    }
};

}  // namespace

i64 views(Graph& g, const Vals& V, const std::map<Str, Cst>& C) { return Views(g, V, C).run(); }

}  // namespace oq
