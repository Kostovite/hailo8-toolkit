// simple.cpp: operators written with simpler ones before any other rewrite, valid for every input (reference: simple.py, tiles.py)
//   GridSample with a fixed grid = a fixed matrix over the places;  TopK along an axis = a sorting network of max(a, b) = a + relu(b - a), min(a, b) = b - relu(b - a)
//   LSTM / GRU / RNN with a fixed number of steps = every step written out;  windows over more than 7 values = 2 or 4 smaller ones
#include "rewrite.hpp"

namespace oq {
namespace {

struct Cmp { i64 i, j; };
using Layers = std::vector<std::vector<Cmp>>;

Layers network(i64 n, i64 keep) {  // Batcher's odd-even merge sort for any n, larger value first; comparators that no kept output needs are dropped
    std::vector<Cmp> N;
    std::function<void(i64, i64, i64)> merge = [&](i64 lo, i64 m, i64 r) {
        const i64 z = r * 2;
        if (z < m) {
            merge(lo, m, z); merge(lo + r, m, z);
            for (i64 i = lo + r; i < lo + m - r; i += z) N.push_back({i, i + r});
        } else N.push_back({lo, lo + r});
    };
    std::function<void(i64, i64)> sort = [&](i64 lo, i64 m) { if (m > 1) { sort(lo, m / 2); sort(lo + m / 2, m / 2); merge(lo, m, 1); } };
    i64 p = 2;
    while (p < n) p *= 2;
    sort(0, p);
    std::set<i64> need;
    for (i64 i = 0; i < keep; i++) need.insert(i);
    std::vector<Cmp> K;
    for (size_t q = N.size(); q--;) if (N[q].j < n && (need.count(N[q].i) || need.count(N[q].j))) { K.push_back(N[q]); need.insert({N[q].i, N[q].j}); }
    Layers L;
    std::map<i64, size_t> at;
    for (size_t q = K.size(); q--;) {
        const size_t z = std::max(at[K[q].i], at[K[q].j]);
        while (L.size() <= z) L.push_back({});
        L[z].push_back(K[q]);
        at[K[q].i] = at[K[q].j] = z + 1;
    }
    return L;
}

struct Simple : Build {
    Graph& g;
    std::map<Str, Ints> S;
    std::set<Str> use;
    i64 did = 0;
    Simple(Graph& g_, const std::vector<Tn>& X) : g(g_) {
        mark = "s__";
        init = g.init;
        for (auto& n : g.nodes) use.insert(n.inp.begin(), n.inp.end());
        for (auto& o : g.out) use.insert(o.name);
        for (auto& [k, v] : values(g, first_images(g, X, 1))) S[k] = v[0].d;
        for (auto& n : g.nodes) if (n.op == "Constant" && n.get("value")) init.emplace(n.out[0], std::make_shared<Nd>(n.get("value")->t));
    }
    const Nd* con(const Str& t) const { auto q = init.find(t); return t.empty() || q == init.end() ? nullptr : q->second.get(); }
    const Ints* shape(const Str& t) const { auto q = S.find(t); return q == S.end() ? nullptr : &q->second; }

    bool grid(const Node& n) {
        const Nd* G = con(n.inp[1]);
        const Ints* s = shape(n.inp[0]);
        if (!G || !s || s->size() != 4 || (*s)[0] != 1) return false;
        const i64 c = (*s)[1], h = (*s)[2], w = (*s)[3], ho = G->d[1], wo = G->d[2];
        Node q = n;
        q.inp = {"x", "g"}; q.out = {"y"};
        Session r(pack_onnx({q}, {}, {{"x", {1, h * w, h, w}, 1, ""}, {"g", {1, ho, wo, 2}, 1, ""}}, {{"y", {}, -1, ""}}, g.opsets, std::min<i64>(g.ir, 9)));
        Nd gf = *G;
        gf.ty = 1;
        const Tn M = r.run({{"x", tensor(arr({1, h * w, h, w}, eye(h * w).v))}, {"g", tensor(gf)}}).at("y");
        Str x = op("Reshape", {n.inp[0], cst(list({1, c, h * w}))});
        x = op("MatMul", {x, cst(arr({h * w, ho * wo}, M.vec()))});
        op("Reshape", {x, cst(list({1, c, ho, wo}))}, n.out[0]);
        return true;
    }

    bool topk(const Node& n) {
        const Ints* s = shape(n.inp[0]);
        const Nd* K = n.inp.size() > 1 ? con(n.inp[1]) : nullptr;
        if ((n.out.size() > 1 && use.count(n.out[1])) || !K || !s || s->size() != 4) return false;
        const i64 ax = mod(n.num("axis", -1), 4), k_ = i64(K->v[0]);
        const double q = n.num("largest", 1) ? 1. : -1.;
        const i64 c = (*s)[size_t(ax)];
        if (ax == 0 || c > 64) return false;
        Ints P{0, 1, 2, 3};
        std::swap(P[1], P[size_t(ax)]);
        Str x = n.inp[0];
        if (ax != 1) x = op("Transpose", {x}, "", {{"perm", aii(P)}});
        const Layers L = network(c, k_);
        Mat E = mul(eye(c), q);   // rows = lines of the network
        for (size_t z = 0; z < L.size(); z++) {
            const auto& l = L[z];
            const i64 m = i64(l.size());
            Mat D(m, c), B = E, R(c, m);
            for (i64 t = 0; t < m; t++) {
                const auto [i, j] = l[size_t(t)];
                for (i64 v = 0; v < c; v++) { D[t][v] = E[j][v] - E[i][v]; B[i][v] = E[i][v]; B[j][v] = E[j][v]; }
                R[i][t] = 1; R[j][t] = -1;   // the larger one, the smaller one
            }
            const bool last = z + 1 == L.size();
            if (last) { B = mul(rows(B, range(0, k_)), q); R = mul(rows(R, range(0, k_)), q); }
            const Str a = point(x, B), d = point(x, D), e = point(op("Relu", {d}), R);
            x = op("Add", {a, e}, last && ax == 1 ? n.out[0] : "");
            E = eye(c);
        }
        if (ax != 1) op("Transpose", {x}, n.out[0], {{"perm", aii(P)}});
        return true;
    }

    bool recurrent(const Node& n, i64 gates) {
        const Ints* s = shape(n.inp[0]);
        const Nd* w[3] = {nullptr, nullptr, nullptr};
        for (size_t i = 1; i < 4 && i < n.inp.size(); i++) w[i - 1] = con(n.inp[i]);
        bool more = false;
        for (size_t i = 4; i < n.inp.size(); i++) more |= !n.inp[i].empty();
        if (more || !s || s->size() != 3 || (*s)[1] != 1 || !w[0] || !w[1] || n.text("direction", "forward") != "forward" || n.num("layout", 0) || n.get("activations") || n.real("clip", 0) != 0 || n.num("input_forget", 0)) return false;
        const i64 T = (*s)[0], F = (*s)[2], H = n.num("hidden_size", 0);
        if (T > 64) return false;
        auto part = [&](const Nd& a, i64 i, i64 c) { Mat m(H, c); std::copy_n(a.v.begin() + i * H * c, H * c, m.v.begin()); return m; };
        auto bias = [&](i64 r, i64 i) { Vec b(static_cast<size_t>(H), 0.); if (w[2]) std::copy_n(w[2]->v.begin() + (r * gates + i) * H, H, b.begin()); return b; };
        auto both = [&](i64 i) { Vec a = bias(0, i), b = bias(1, i); for (size_t j = 0; j < a.size(); j++) a[j] += b[j]; return a; };
        auto fix = [](Vec b) { return b; };
        const Mat E = eye(H);
        Str x = op("Transpose", {n.inp[0]}, "", {{"perm", aii({2, 1, 0})}});
        const Str m = op("Reshape", {x, cst(list({1, F, 1, T}))});
        Str h, c;
        Strs Y;
        auto con_ = [&](const Str& t, const Mat& K, const Vec& b) { return point(t, K, fix(b)); };
        for (i64 t = 0; t < T; t++) {
            Mat K(1, T);
            K[0][t] = 1;
            const Str xt = deep(m, F, K);
            const bool first = h.empty();
            const Str j = first ? xt : op("Concat", {xt, h}, "", {{"axis", ai(1)}});
            auto gate = [&](i64 i, const char* f) { const Mat W = part(*w[0], i, F); return op(f, {con_(j, first ? W : beside(W, part(*w[1], i, H)), both(i))}); };
            if (gates == 1) h = gate(0, "Tanh");
            else if (gates == 4) {   // input, output, forget, cell
                const Str a = gate(0, "Sigmoid"), b = gate(3, "Tanh"), v = op("Mul", {a, b});
                if (first) c = v;
                else { const Str f = gate(2, "Sigmoid"); c = op("Add", {v, op("Mul", {f, c})}); }
                const Str o = gate(1, "Sigmoid");
                h = op("Mul", {o, op("Tanh", {c})});
            } else {   // update, reset, hidden
                const Str z = gate(0, "Sigmoid");
                if (first) {
                    const Str q = op("Tanh", {con_(xt, part(*w[0], 2, F), both(2))});
                    h = op("Mul", {con_(z, mul(E, -1), Vec(size_t(H), 1.)), q});
                } else {
                    const Str r = gate(1, "Sigmoid");
                    Str q;
                    if (n.num("linear_before_reset", 0)) {
                        const Str a = con_(xt, part(*w[0], 2, F), bias(0, 2)), b = con_(h, part(*w[1], 2, H), bias(1, 2));
                        q = op("Tanh", {op("Add", {a, op("Mul", {r, b})})});
                    } else {
                        const Str a = op("Mul", {r, h}), b = op("Concat", {xt, a}, "", {{"axis", ai(1)}});
                        q = op("Tanh", {con_(b, beside(part(*w[0], 2, F), part(*w[1], 2, H)), both(2))});
                    }
                    const Str d = op("Sub", {h, q});
                    h = op("Add", {q, op("Mul", {z, d})});
                }
            }
            Y.push_back(h);
        }
        if (!n.out[0].empty()) {
            const Str y = op("Concat", Y, "", {{"axis", ai(3)}}), r = op("Reshape", {y, cst(list({1, 1, H, T}))});
            op("Transpose", {r}, n.out[0], {{"perm", aii({3, 0, 1, 2})}});
        }
        const Str last[2] = {h, c};
        for (size_t i = 1; i < n.out.size() && i < 3; i++) if (!n.out[i].empty() && use.count(n.out[i])) op("Reshape", {last[i - 1], cst(list({1, 1, H}))}, n.out[i]);
        return true;
    }

    bool run() {
        for (auto& n : g.nodes) {
            const bool ok = n.op == "GridSample" ? grid(n) : n.op == "TopK" ? topk(n) : n.op == "LSTM" ? recurrent(n, 4) : n.op == "GRU" ? recurrent(n, 3) : n.op == "RNN" && recurrent(n, 1);
            if (ok) did++; else out.push_back(n);
        }
        if (did) prune(g, out, init);
        return did > 0;
    }
};

std::vector<std::pair<i64, i64>> pieces(i64 k, i64 d, i64 a, i64 b, bool& bad) {  // taps [i, j) of each piece along one axis: a piece may only drop taps that the padding covers
    const i64 reach = 7;
    if (d * (k - 1) < reach) return {{0, k}};
    const i64 t = (reach - 1) / d + 1;
    if (t >= 2 && 2 * t >= k && b - d * (k - t) >= 0 && a - d * (k - t) >= 0) return {{0, t}, {k - t, k}};
    bad = true;
    return {};
}

}  // namespace

bool simple(Graph& g, const std::vector<Tn>& X) {
    static const std::set<Str> mine{"GridSample", "TopK", "LSTM", "GRU", "RNN"};
    bool any = false;
    for (auto& n : g.nodes) any |= has(mine, n.op);
    return any && Simple(g, X).run();
}

bool tiles(Graph& g) {
    Build b;
    b.mark = "t__";
    b.init = g.init;
    i64 did = 0;
    for (auto& n : g.nodes) {
        const auto c = n.op == "Conv" ? g.init.find(n.inp[1]) : g.init.end();
        if (c == g.init.end() || c->second->d.size() != 4 || n.text("auto_pad", "NOTSET") != "NOTSET") { b.out.push_back(n); continue; }
        const Nd& W = *c->second;
        const i64 O = W.d[0], C = W.d[1], k[2] = {W.d[2], W.d[3]};
        const Ints d = n.ints("dilations", {1, 1}), p = n.ints("pads", {0, 0, 0, 0}), s = n.ints("strides", {1, 1});
        Atts rest;
        for (auto& a : n.attr) if (a.first != "pads" && a.first != "kernel_shape") rest.push_back(a);
        auto emit = [&](Strs I, const Nd& w, const Ints& q, const Str& y) {
            I[1] = b.cst(w);
            Atts A = rest;
            A.push_back({"pads", aii(q)});
            A.push_back({"kernel_shape", aii({w.d[2], w.d[3]})});
            return b.op("Conv", I, y, A);
        };
        if (k[0] == 1 && k[1] == 1 && C == 1 && std::max(s[0], s[1]) > 1 && n.num("group", 1) > 1) {   // one value of every 2 x 2 per channel: written as a 3 x 3 window
            Nd w = arr({O, 1, 3, 3});
            for (i64 i = 0; i < O; i++) w.v[size_t(i * 9 + 4)] = W.v[size_t(i)];
            emit(n.inp, w, {p[0] + 1, p[1] + 1, p[2] + 1, p[3] + 1}, n.out[0]);
            did++;
            continue;
        }
        bool bad = false;
        const auto T0 = pieces(k[0], d[0], p[0], p[2], bad), T1 = pieces(k[1], d[1], p[1], p[3], bad);
        if (bad || T0.size() * T1.size() == 1) { b.out.push_back(n); continue; }
        std::vector<char> done(size_t(k[0] * k[1]), 0);
        Strs parts;
        for (auto [a0, a1] : T0) for (auto [c0, c1] : T1) {
            const i64 h = a1 - a0, wd = c1 - c0, e = h == 1;   // the window mover wants more than one row
            Nd w = arr({O, C, h + 2 * e, wd});
            for (i64 i = 0; i < O * C; i++) for (i64 y = 0; y < h; y++) for (i64 x = 0; x < wd; x++) if (!done[size_t((a0 + y) * k[1] + c0 + x)]) w.v[size_t((i * (h + 2 * e) + y + e) * wd + x)] = W.v[size_t((i * k[0] + a0 + y) * k[1] + c0 + x)];
            for (i64 y = a0; y < a1; y++) for (i64 x = c0; x < c1; x++) done[size_t(y * k[1] + x)] = 1;
            Strs I{n.inp[0], ""};
            if (parts.empty() && n.inp.size() > 2 && !n.inp[2].empty()) I.push_back(n.inp[2]);
            parts.push_back(emit(I, w, {p[0] - d[0] * a0 + e * d[0], p[1] - d[1] * c0, p[2] - d[0] * (k[0] - a1) + e * d[0], p[3] - d[1] * (k[1] - c1)}, ""));
        }
        did++;
        while (parts.size() > 1) {   // sums in pairs
            const Str z = b.op("Add", {parts[0], parts[1]}, parts.size() == 2 ? n.out[0] : "");
            parts.erase(parts.begin(), parts.begin() + 2);
            parts.push_back(z);
        }
    }
    if (did) prune(g, b.out, b.init);
    return did > 0;
}

}  // namespace oq
