// lower.cpp: ONNX model -> ONNX model with the same function that uses only what the chip does exactly (reference: lower.py):
// plain / depthwise convolutions, additions, products, joins, 3x3 / 2x2 maximum, means, curves.  The result is compared with the original on the calibration images.
// Curves: any function of one number is a sum of two RISING ones: f(x) = up(x) + down(-x); they are given to the reader as node Curve (domain own) with a dense table.
#include "rewrite.hpp"
#include <deque>

namespace oq {
namespace {

using Taps = std::function<i64(int, i64, i64)>;

struct Low : Build {
    Graph& g;
    const std::vector<Tn>& X;
    const bool fine, wide;
    Vals V;
    std::map<Str, Cst> C;
    std::set<Str> base, done, did;
    std::map<Str, const Node*> src;
    std::map<Str, std::vector<const Node*>> use;
    std::vector<Str> log;
    i64 ops;

    Low(Graph& g_, const std::vector<Tn>& X_, bool fine_, bool wide_) : g(g_), X(X_), fine(fine_), wide(wide_), ops(g_.ops()) {}

    // ---- questions
    const Nd* con(const Str& t) const { auto q = C.find(t); return q == C.end() ? nullptr : q->second.get(); }
    const Nd& must(const Str& t) const { auto q = con(t); if (!q) throw Unsupported("tensor " + t + " is not a constant"); return *q; }
    bool known(const Str& t) const { return C.count(t) || V.count(t); }
    Ints shape(const Str& t) const { if (t.empty()) return {}; if (auto c = con(t)) return c->d; auto v = V.find(t); return v == V.end() ? Ints{} : v->second.at(0).d; }
    std::pair<double, double> rng(const Str& t) const {
        double lo = INF, hi = -INF;
        for (auto& a : V.at(t)) for (double v : a.vec()) { lo = std::min(lo, v); hi = std::max(hi, v); }
        return {lo, hi};
    }
    double big(const Strs& x) const { double m = 0; for (auto& t : x) { auto [a, b] = rng(t); m = std::max({m, std::fabs(a), std::fabs(b)}); } return m; }
    const Node* source(const Str& t) const { auto q = src.find(t); return q == src.end() ? nullptr : q->second; }
    size_t uses(const Str& t) const { auto q = use.find(t); return q == use.end() ? 0 : q->second.size(); }
    static bool up4(i64 c, i64 h, i64 w) { return 2 * h * up(c, 4) * w * 8 > 80000; }   // too large for a mover that needs the whole map

    // ---- small writers
    Str curve(const Str& x, const Vec& xs, const Vec& ys, const Str& y = "") { return op("Curve", {x}, y, {{"xs", aff(xs)}, {"ys", aff(ys)}}, "own"); }
    Str move(const Str& x, const Str& kind, const Str& y = "", Atts a = {}) { a.push_back({"kind", as(kind)}); return op("Move", {x}, y, a, "own"); }
    Str d2s(const Str& x, i64 sh, i64 sw, const Str& y = "") { return move(x, "d2s", y, {{"sh", ai(sh)}, {"sw", ai(sw)}}); }
    Str one(const char* t, const Str& x, const Str& y = "") { return op(t, {x}, y); }
    bool ident(const Str& x, const Str& y) { op("Identity", {x}, y); return true; }
    Str square(const Str& x) { return op("Pow", {x, cst(num(2))}); }
    Str crop(const Str& x, i64 c, i64 h, i64 w, i64 ax, i64 a, i64 n, i64 step, const Str& y) {   // rows a, a + step .. (n of them) of axis 2 or 3
        const i64 H = ax == 2 ? h : w, r = H - (a + step * (n - 1)) - 1, k = step == 1 ? a + 1 + r : a + 1;
        Mat K = ax == 2 ? Mat(k, 1) : Mat(1, k);
        K.v[size_t(a)] = 1;
        return deep(x, c, K, y, step == 1 ? Atts{} : Atts{{"strides", aii(ax == 2 ? Ints{step, 1} : Ints{1, step})}});
    }
    Str vmax(const Str& a, const Str& b, const Str& y = "") { const Str d = op("Sub", {b, a}); return op("Add", {a, one("Relu", d)}, y); }
    Str two(const Str& x, i64 c, i64 ax, i64 d, double a, double b, i64 before = 0, i64 after = 0) {   // a x[i] + b x[i + d] along one axis: 2x2 kernel with dilation d whose second line is zero
        Mat K(2, 2);
        K[0][0] = a; (ax == 3 ? K[0][1] : K[1][0]) = b;
        Ints P{0, 0, d, d};
        P[size_t(ax - 2)] = before; P[size_t(ax)] = after;
        return deep(x, c, K, "", {{"dilations", aii({d, d})}, {"pads", aii(P)}});
    }
    Str cutline(const Str& x, i64 c, i64 ax, i64 a, i64 b, i64 n) { const i64 k = a + 1 + n - b; Mat K = ax == 3 ? Mat(1, k) : Mat(k, 1); K.v[size_t(a)] = 1; return deep(x, c, K); }   // places a .. b - 1 of an axis
    Str reach(Str x, i64 c, i64 ax, i64 n, bool sum) {   // reduce axis 2 or 3 to one place, distances 1, 2, 4 ..
        const i64 rest = n & (n - 1);
        if (sum && rest) {
            if (n <= 15) return deep(x, c, ax == 2 ? ones(n, 1) : ones(1, n));
            const Str a = reach(cutline(x, c, ax, 0, rest, n), c, ax, rest, true), b = reach(cutline(x, c, ax, rest, n, n), c, ax, n - rest, true);
            return op("Add", {a, b});
        }
        for (i64 d = 1, have = n; have > 1; d *= 2) {
            const i64 q = std::min(d, have - 1);
            if (sum) x = two(x, c, ax, q, 1, 1);
            else { const Str a = two(x, c, ax, q, 1, 0), b = two(x, c, ax, q, 0, 1); x = vmax(a, b); }
            have -= q;
        }
        return x;
    }
    Str cmax(Str x, i64 c) {
        while (c > 1) {
            const i64 h = c / 2;
            Ints a = range(0, h), b = range(h, 2 * h);
            if (c % 2) { a.push_back(c - 1); b.push_back(c - 1); }
            const Mat E = eye(c), A = rows(E, a), B = rows(E, b);
            const Str p = point(x, A), q = one("Relu", point(x, sub(B, A)));
            x = op("Add", {p, q});
            c = A.r;
        }
        return x;
    }
    Str padded(const Str& x, i64 c, const Ints& P, double v) { return point(point(x, eye(c), {-v}), eye(c), {v}, "", {{"pads", aii(P)}}); }
    Str along(Str x, i64 c, i64 ax, i64 n) {   // a map with one place on axis ax -> the same value on n places
        const bool k_ = known(x);
        const Ints I = shape(x);
        const i64 w0 = k_ && !I.empty() ? (ax == 3 ? n : I.at(3)) : 1;
        if (n > 4 && c % 4 == 0 && w0 % 4 == 0 && c * n <= 2048 && k_ && !I.empty() && !up4(c, ax == 2 ? n : 1, w0)) return d2s(point(x, copies(eye(c), n)), ax == 2 ? n : 1, ax == 2 ? 1 : n);   // copies as channels, then channels -> places
        for (i64 m = 1; m < n;) { const i64 q = std::min(m, n - m); x = two(x, c, ax, m, 1, 1, m, q); m += q; }
        return x;
    }
    static Mat copies(const Mat& a, i64 n) { Mat m(a.r * n, a.c); for (i64 i = 0; i < n; i++) std::copy(a.v.begin(), a.v.end(), m.v.begin() + i * i64(a.v.size())); return m; }
    bool full(const Str& x, i64 c, i64 h, i64 w, const Str& y) {   // one place -> a map: product with a map of ones; false = no map of this size at hand
        auto fits = [&](const Str& t) { if (!done.count(t) || !V.count(t)) return false; const Ints d = shape(t); return d.size() == 4 && d[2] == h && d[3] == w; };
        Str t;
        for (auto& i : g.in) if (t.empty() && fits(i.name)) t = i.name;
        for (auto& n : g.nodes) { if (!t.empty()) break; for (auto& o : n.out) if (fits(o)) { t = o; break; } }
        if (t.empty()) return false;
        op("Mul", {point(t, Mat(c, shape(t)[1]), {1.}), x}, y);
        return true;
    }
    Str fixed(const Str& x, const Nd& v) {   // constant map v [c, h, w] from any map x of this size: ones -> impulse in the corner -> kernel h x w
        const i64 c = v.d[0], h = v.d[1], w = v.d[2], cx = known(x) ? shape(x).at(1) : c;
        auto table = [&](i64 C4) { Mat m(w * C4, h); for (i64 i = 0; i < c; i++) for (i64 y = 0; y < h; y++) for (i64 z = 0; z < w; z++) m[z * C4 + i][y] = v.v[size_t((i * h + y) * w + z)]; return m; };
        if (h * w > 49 && !(h % 4 || w % 4) && h * h <= 2048 && (c + 3) * w <= 2048) {   // stored unit matrix, one row per map row, then the values as a 1 x 1 convolution (RULES 103.176)
            const Str p = point(one("GlobalAveragePool", x), Mat(h * h, cx), eye(h).v), r = move(d2s(p, 1, h), "hw");
            const i64 C4 = up(c, 4) * 4;
            const Str q = d2s(point(r, table(C4)), 1, w);
            return C4 == c ? q : point(q, rows(eye(C4), range(0, c)));
        }
        const Str o = point(x, Mat(1, cx), {1.});
        const Vec b1{1.};
        const Str d = one("Relu", conv(o, arr({1, 1, 2, 2}, {0, -1, -1, 0}), &b1, {{"pads", aii({1, 1, 0, 0})}}));
        Nd K = arr({c, 1, h, w});
        for (i64 i = 0; i < c; i++) std::reverse_copy(v.v.begin() + i * h * w, v.v.begin() + (i + 1) * h * w, K.v.begin() + i * h * w);
        return conv(d, K, nullptr, {{"pads", aii({h - 1, w - 1, 0, 0})}});
    }

    // ---- one round
    void look_() {
        V = values(g, X);
        C = g.init; init = g.init; out.clear(); did.clear(); base.clear(); src.clear(); use.clear();
        for (auto& o : g.out) base.insert(o.name);
        for (auto& n : g.nodes) { for (auto& t : n.out) src[t] = &n; for (auto& t : n.inp) use[t].push_back(&n); }
    }
    void constants() {
        look_();
        std::set<Str> live;
        for (auto& i : g.in) live.insert(i.name);
        for (auto& n : g.nodes) {
            bool l = false;
            for (auto& t : n.inp) l |= live.count(t) > 0;
            if (n.op == "Shape" || !l) { for (auto& t : n.out) if (!t.empty()) C[t] = std::make_shared<Nd>(V.at(t)[0].nd()); }
            else live.insert(n.out.begin(), n.out.end());
        }
    }
    bool round() {
        look_();
        std::set<Str> live;
        for (auto& i : g.in) live.insert(i.name);
        const auto hold = products(live);
        done.clear();
        for (auto& i : g.in) done.insert(i.name);
        Strs prev;
        for (auto& n : g.nodes) {
            done.insert(prev.begin(), prev.end());
            prev = n.out;
            if (hold.count(&n)) { live.insert(n.out.begin(), n.out.end()); out.push_back(n); continue; }
            bool l = false;
            for (auto& t : n.inp) l |= live.count(t) > 0;
            if ((!l && n.op != "RandomNormal" && n.op != "RandomUniform") || n.op == "Shape") {
                for (auto& t : n.out) {
                    if (t.empty()) continue;
                    Nd a = V.at(t)[0].nd();
                    if (a.ty == 11) a.ty = 1;
                    C[t] = std::make_shared<Nd>(a);
                    init.emplace(t, C[t]);
                }
                continue;
            }
            live.insert(n.out.begin(), n.out.end());
            const size_t k0 = out.size();
            const auto i0 = init;
            Shp I;
            for (auto& t : n.inp) I.push_back(shape(t));
            if (n.domain != "own" && node(n, I, shape(n.out[0]))) { did.insert(n.op); log.push_back(n.op); }
            else { out.resize(k0); init = i0; out.push_back(n); }
        }
        prune(g, out, init);
        return !did.empty();
    }
    std::set<const Node*> products(const std::set<Str>& first) {   // nodes around a product of two maps (attention): the reader takes them as one pattern
        std::set<Str> dyn = first;
        for (auto& n : g.nodes) for (auto& t : n.inp) if (dyn.count(t)) { dyn.insert(n.out.begin(), n.out.end()); break; }
        static const std::set<Str> near{"Reshape", "Transpose", "Mul", "Div", "Softmax", "Split", "Gather", "Squeeze"};
        std::set<const Node*> o;
        for (auto& m : g.nodes) {
            if (m.op != "MatMul" || !dyn.count(m.inp[0]) || !dyn.count(m.inp[1])) continue;
            o.insert(&m);
            std::vector<std::pair<Str, bool>> todo{{m.inp[0], false}, {m.inp[1], false}, {m.out[0], true}};
            while (!todo.empty()) {
                const auto [t, up_] = todo.back();
                todo.pop_back();
                std::vector<const Node*> L;
                if (up_) { auto q = use.find(t); if (q != use.end()) L = q->second; }
                else if (auto q = source(t)) L = {q};
                for (auto q : L) {
                    if (!has(near, q->op) || o.count(q)) continue;
                    const bool md = q->op == "Mul" || q->op == "Div";
                    if ((md || q->op == "Softmax") && !up_) continue;
                    if (md) { bool s = false; for (auto& a : q->inp) if (auto c = con(a)) s |= c->size() == 1; if (!s) continue; }
                    o.insert(q);
                    if (q->op == "Reshape") continue;
                    if (up_) for (auto& z : q->out) todo.push_back({z, true});
                    else todo.push_back({q->inp[0], false});
                }
            }
        }
        return o;
    }

    // ---- elementwise
    static bool flat(const Nd& v, Vec& p) {   // [1, c, h, w]: the same number on every place of a channel?
        const i64 n = v.d[2] * v.d[3];
        p.clear();
        for (i64 i = 0; i < v.d[1]; i++) { p.push_back(v.v[size_t(i * n)]); for (i64 j = 1; j < n; j++) if (v.v[size_t(i * n + j)] != p.back()) return false; }
        return true;
    }
    static std::pair<Vec, Vec> stairs(double t, double up_, double big_) { const double e = 1e-3 * std::max(big_, 1e-6), b = 2 * std::max(big_, 1.); (void)up_; return {{t - b, t, t + e, t + b}, {0, 0, 1, 1}}; }
    bool elementwise(const Node& n, const Ints& O) {
        const Str &t = n.op, &y = n.out[0];
        Strs x;
        for (auto& a : n.inp) if (!a.empty() && !con(a)) x.push_back(a);
        if (O.size() != 4) return false;
        const i64 c = O[1], h = O[2], w = O[3];
        Strs K;
        for (auto& a : n.inp) if (!a.empty() && con(a) && con(a)->size() > 1) K.push_back(a);
        const Mat E = eye(c);
        if (x.size() == 1 && K.empty()) return unary(n, x[0], y);
        if (x.size() == 1) {
            if (K.size() != 1 || con(K[0])->d.size() > 4) return false;
            Nd v = bcast(*con(K[0]), {1, c, h, w});
            Vec p;
            const bool even_ = flat(v, p);
            const Str& X0 = x[0];
            const Ints S = shape(X0);
            if (t == "PRelu") {
                if (!even_) return false;
                const Str a = one("Relu", point(X0, E)), b = point(one("Relu", point(X0, mul(E, -1))), diag(neg(p)));
                op("Add", {a, b}, y);
                return true;
            }
            const bool arith = t == "Add" || t == "Sub" || t == "Mul" || t == "Div", first = n.inp[0] == X0;
            if (S.size() != 4 || S[1] != c || S[2] != h || S[3] != w) {
                if (!arith || S.size() != 4 || S[2] != h || S[3] != w) return false;
                Strs I;
                for (auto& a : n.inp) I.push_back(a == X0 ? point(X0, ones(c, 1)) : a);
                op(t, I, y);
                return true;
            }
            if (!even_) {
                if (!arith || std::max(h, w) > 31 || ((t == "Sub" || t == "Div") && !first)) return false;
                Nd f = arr({c, h, w}, v.v);
                for (double& q : f.v) q = t == "Sub" ? -q : t == "Div" ? 1 / q : q;
                op(t == "Add" || t == "Sub" ? "Add" : "Mul", {X0, fixed(X0, f)}, y);
                return true;
            }
            const Node* s = source(X0);
            if (first && arith && s && s->op == "Conv" && uses(X0) == 1 && !base.count(X0)) return false;   // the reader folds it
            Vec inv = p;
            for (double& q : inv) q = 1 / q;
            if (t == "Add") point(X0, E, p, y);
            else if (t == "Mul") point(X0, diag(p), {}, y);
            else if (t == "Sub") point(X0, first ? E : mul(E, -1), first ? neg(p) : p, y);
            else if (t == "Div" && first) point(X0, diag(inv), {}, y);
            else if (t == "Div") point(one("Reciprocal", X0), diag(p), {}, y);
            else if (t == "Max" || t == "Min") { const double q = t == "Max" ? 1 : -1; point(one("Relu", point(X0, mul(E, q), q > 0 ? neg(p) : p)), mul(E, q), p, y); }
            else return false;
            return true;
        }
        if (x.size() != 2 || n.inp.size() != 2) return false;
        const Ints S[2] = {shape(x[0]), shape(x[1])};
        if (S[0].size() != 4 || S[1].size() != 4) return false;
        if (S[0] != S[1]) {   // bring both to one shape: channels by a layer of ones; a 1 x 1 map is spread by the reader
            auto here = [&](const Ints& q) { return (q[2] == h && q[3] == w) || (q[2] == 1 && q[3] == 1); };
            const bool wide_[2] = {S[0][1] == 1 && c > 1, S[1][1] == 1 && c > 1};
            if (!here(S[0]) || !here(S[1])) return spread(n, x, O);
            if ((t == "Add" || t == "Mul") && !wide_[0] && !wide_[1]) return false;
            if (t != "Add" && t != "Mul" && t != "Sub" && t != "Div") return false;
            Strs z;
            for (int i = 0; i < 2; i++) z.push_back(wide_[i] ? point(x[size_t(i)], ones(c, 1)) : x[size_t(i)]);
            if (t == "Add" || t == "Mul") op(t, z, y);
            else if (t == "Sub") op("Add", {z[0], point(x[1], wide_[1] ? mul(ones(c, 1), -1) : mul(E, -1))}, y);
            else op("Mul", {z[0], one("Reciprocal", z[1])}, y);
            return true;
        }
        if (t == "Add" || t == "Mul" || t == "Sub") {
            if (x[0] == x[1] && t == "Mul") { op("Pow", {x[0], cst(num(2))}, y); return true; }
            return false;
        }
        auto d = [&](const Str& a, const Str& b) { return op("Sub", {a, b}); };
        auto step = [&](const Str& a, double at) { const auto [xs, ys] = stairs(at, 1, big(x)); curve(a, xs, ys, y); };
        if (t == "Div") op("Mul", {x[0], one("Reciprocal", x[1])}, y);
        else if (t == "Max") vmax(x[0], x[1], y);
        else if (t == "Min") op("Sub", {x[0], one("Relu", d(x[0], x[1]))}, y);
        else if (t == "Pow") one("Exp", op("Mul", {x[1], one("Log", x[0])}), y);
        else if (t == "Greater" || t == "GreaterOrEqual") step(d(x[0], x[1]), 0);
        else if (t == "Less" || t == "LessOrEqual") step(d(x[1], x[0]), 0);
        else if (t == "Equal") step(one("Neg", one("Abs", d(x[0], x[1]))), -1e-3 * big(x));
        else if (t == "And") op("Mul", x, y);
        else if (t == "Or") { const Str a = op("Add", x), l = cst(num(0)), u = cst(num(1)); op("Clip", {a, l, u}, y); }
        else if (t == "Xor") one("Abs", d(x[0], x[1]), y);
        else return false;
        return true;
    }
    bool spread(const Node& n, const Strs& x, const Ints& O) {   // one of the two has height 1 or width 1 only
        const i64 c = O[1], h = O[2], w = O[3];
        Strs z;
        for (Str a : x) {
            const Ints q = shape(a);
            if (q[1] != c) a = point(a, ones(c, 1));
            if (!(q[2] == h && q[3] == w) && !(q[2] == 1 && q[3] == 1)) {
                if (q[2] == 1 && h > 1) a = along(a, c, 2, h);
                if (q[3] == 1 && w > 1) a = along(a, c, 3, w);
            }
            z.push_back(a);
        }
        op(n.op, z, n.out[0]);
        return true;
    }
    bool unary(const Node& n, const Str& x, const Str& y) {   // one node of one tensor: kept when the reader can do it well, else a curve
        static const std::set<Str> good{"Relu", "LeakyRelu", "Clip", "Sigmoid", "Tanh", "HardSigmoid", "Add", "Sub", "Mul", "Softplus", "Elu", "Softsign", "Erf", "PRelu"}, soft{"HardSwish", "Gelu", "Mish", "Swish"};
        if (has(good, n.op)) {
            bool bad = n.op == "Sub" && con(n.inp[0]);
            if (n.op == "Mul") for (auto& a : n.inp) if (auto c = con(a)) { bad = c->v[0] < 0; break; }
            if (n.op == "LeakyRelu") bad = n.real("alpha", .01) < 0;
            if (n.op == "PRelu") bad = must(n.inp[1]).v[0] < 0;
            if (!bad) return false;
        }
        const auto [lo, hi] = rng(x);
        const double r = std::max(hi - lo, 1e-6);
        double a = lo - .1 * r, b = hi + .1 * r;
        if (lo >= 0) a = std::max(a, lo * .5);
        if (hi <= 0) b = std::min(b, hi * .5);
        const Vec x0 = line(a, b, 40001), y0 = evaluate(n, x, x0);
        Vec xs, ys;
        for (size_t i = 0; i < x0.size(); i++) if (std::isfinite(y0[i])) { xs.push_back(x0[i]); ys.push_back(y0[i]); }
        if (xs.empty()) return false;
        const Mat E = eye(shape(x)[1]);
        double down = 0, all = 0;
        for (size_t i = 1; i < ys.size(); i++) { const double d = ys[i] - ys[i - 1]; all += std::fabs(d); if (d < 0) down -= d; }
        const double fall = all == 0 ? 0 : down / all;
        if (fall <= 1e-9) curve(point(x, E), xs, ys, y);
        else if (fall >= 1 - 1e-9) curve(point(x, mul(E, -1)), neg(back(xs)), back(ys), y);
        else if (has(soft, n.op) && !fine) return false;
        else {
            Vec U(ys.size(), 0.), D(ys.size(), 0.);
            size_t z = 0;
            for (size_t i = 1; i < ys.size(); i++) { const double d = ys[i] - ys[i - 1]; U[i] = U[i - 1] + std::max(d, 0.); D[i] = D[i - 1] + std::min(d, 0.); if (std::fabs(xs[i]) < std::fabs(xs[z])) z = i; }
            const double u = ys[z] - U[z], v = D[z];
            for (double& q : U) q += u;
            for (double& q : D) q -= v;
            const Str p = curve(point(x, E), xs, U), q = curve(point(x, mul(E, -1)), neg(back(xs)), back(D));
            op("Add", {p, q}, y);
        }
        return true;
    }
    Vec evaluate(const Node& n, const Str& x, const Vec& xs) {
        const bool flag = V.at(x)[0].ty == 9;
        Tensors T;
        std::set<Str> seen;
        for (auto& a : n.inp) if (con(a) && seen.insert(a).second) T.v.push_back({a, con(a)});
        Session s(pack_onnx({n}, T, {{x, {-1, -1, -1, -1}, flag ? 9 : 1, ""}}, {{n.out[0], {}, -1, ""}}, g.opsets, 9));
        Nd v = arr({1, 1, 1, i64(xs.size())}, xs, flag ? 9 : 1);
        if (flag) for (double& q : v.v) q = q > .5;
        return s.run({{x, tensor(v)}}).at(n.out[0]).vec();
    }

    // ---- joins and cuts
    bool cut(const Str& x, const Ints& S, i64 ax, const Ints& idx, const Str& y) {
        const i64 c = S[1], h = S[2], w = S[3], n = i64(idx.size());
        if (ax == 1) { point(x, rows(eye(c), idx), {}, y); return true; }
        bool run = true, same = n > 1;
        for (size_t i = 1; i < idx.size(); i++) { run &= idx[i] - idx[i - 1] == 1; same &= idx[i] - idx[i - 1] == idx[1] - idx[0]; }
        if (run && n == S[size_t(ax)]) return ident(x, y);
        if (run) { crop(x, c, h, w, ax, idx.at(0), n, 1, y); return true; }
        if (same && idx[1] > idx[0]) { crop(x, c, h, w, ax, idx[0], n, idx[1] - idx[0], y); return true; }
        if (!(c % 4 || h % 4 || w % 4 || n % 4) && !up4(c, h, w)) { const Mat M = rows(eye(S[size_t(ax)]), idx); axes(x, c, ax == 2 ? &M : nullptr, ax == 3 ? &M : nullptr, y); return true; }   // any order of places: the axis on the channels
        return false;
    }
    static Ints slice(i64 n, i64 b, i64 e, i64 q) {   // places of [b : e : q]
        const bool none = std::llabs(e) >= (i64(1) << 40) && (e > 0 || q < 0);
        if (std::llabs(e) >= (i64(1) << 40) && !none) e = 0;
        if (b < 0) b += n;
        if (e < 0 && !none) e += n;
        if (q > 0) return range(clampi(b, 0, n), none ? n : clampi(e, 0, n), q);
        return range(clampi(b, -1, n - 1), none ? -1 : clampi(e, -1, n - 1), q);
    }
    static i64 clampi(i64 v, i64 a, i64 b) { return std::min(std::max(v, a), b); }
    static Ints whole(const Nd& a) { Ints o; for (double v : a.v) o.push_back(v >= 9.2e18 ? std::numeric_limits<i64>::max() : v <= -9.2e18 ? std::numeric_limits<i64>::min() + 1 : i64(v)); return o; }
    bool n_Slice(const Node& n, const Shp& I) {
        if (I[0].size() != 4) return false;
        std::vector<Ints> v;
        if (n.inp.size() > 1) for (size_t i = 1; i < n.inp.size(); i++) v.push_back(whole(must(n.inp[i])));
        else { v = {n.ints("starts"), n.ints("ends")}; if (!n.ints("axes").empty()) v.push_back(n.ints("axes")); }
        const i64 m = i64(v[0].size());
        const Ints ax = v.size() > 2 ? v[2] : range(0, m), sp = v.size() > 3 ? v[3] : Ints(size_t(m), 1);
        std::vector<std::pair<i64, Ints>> J;
        for (size_t i = 0; i < size_t(m); i++) {
            const i64 a = mod(ax[i], 4), z = I[0][size_t(a)];
            const Ints q = slice(z, v[0][i], v[1][i], sp[i]);
            if (q != range(0, z)) J.push_back({a, q});
        }
        if (J.empty()) return ident(n.inp[0], n.out[0]);
        Str x = n.inp[0];
        Ints S = I[0];
        if (J.size() == 2 && J[0].first + J[1].first == 5 && std::min(J[0].first, J[1].first) == 2 && S[2] % 2 == 0 && S[3] % 2 == 0) {
            bool ok = true;
            for (auto& [a, i] : J) { ok &= i.at(0) < 2; for (size_t j = 1; j < i.size(); j++) ok &= i[j] - i[j - 1] == 2; }
            if (ok) {
                Mat K(2, 2);
                const i64 r = J[0].first == 2 ? J[0].second[0] : J[1].second[0], c = J[0].first == 3 ? J[0].second[0] : J[1].second[0];
                K[r][c] = 1;
                deep(x, S[1], K, n.out[0], {{"strides", aii({2, 2})}});
                return true;
            }
        }
        for (size_t j = 0; j < J.size(); j++) {
            const Str y = j + 1 == J.size() ? n.out[0] : name("cut");
            if (!cut(x, S, J[j].first, J[j].second, y)) return false;
            x = y;
            S[size_t(J[j].first)] = i64(J[j].second.size());
        }
        return true;
    }
    bool n_Concat(const Node& n, const Shp& I, const Ints& O) {
        if (O.size() != 4) return false;
        const i64 a = mod(n.num("axis", 0), 4);
        Strs live;
        bool any = false, even_ = true;
        std::vector<Vec> P(n.inp.size());
        for (size_t i = 0; i < n.inp.size(); i++) if (auto c = con(n.inp[i])) { any = true; if (a == 1) even_ &= flat(*c, P[i]); } else live.push_back(n.inp[i]);
        if (a == 1) {
            if (!any) return false;
            if (!even_) {
                if (std::max(O[2], O[3]) > 31) return false;
                Strs L;
                for (auto& t : n.inp) L.push_back(con(t) ? fixed(live.at(0), arr({con(t)->d[1], con(t)->d[2], con(t)->d[3]}, con(t)->v)) : t);
                op("Concat", L, n.out[0], {{"axis", ai(1)}});
                return true;
            }
            const Str x = live.size() == 1 ? live[0] : op("Concat", live, "", {{"axis", ai(1)}});
            i64 cx = 0, r = 0, p = 0;
            for (auto& t : live) cx += shape(t)[1];
            Mat W(O[1], cx);
            Vec b(size_t(O[1]), 0.);
            for (size_t i = 0; i < n.inp.size(); i++) for (i64 j = 0; j < I[i][1]; j++, r++) if (con(n.inp[i])) b[size_t(r)] = P[i][size_t(j)]; else W[r][p++] = 1;
            point(x, W, b, n.out[0]);
            return true;
        }
        if (a < 2 || any) return false;
        Str r;
        i64 p = 0;
        for (size_t j = 0; j < n.inp.size(); j++) {
            Ints P_(4, 0);
            const i64 q = I[j][size_t(a)];
            P_[size_t(a - 2)] = p; P_[size_t(a)] = O[size_t(a)] - p - q;
            p += q;
            const Str z = point(n.inp[j], eye(O[1]), {}, "", {{"pads", aii(P_)}});
            r = j == 0 ? z : op("Add", {r, z}, j + 1 == n.inp.size() ? n.out[0] : "");
        }
        return true;
    }
    bool n_Expand(const Node& n, const Shp& I, const Ints& O) {
        if (I[0] == O) return ident(n.inp[0], n.out[0]);
        if (O.size() != 4 || I[0].size() != 4) return false;
        const i64 c = O[1];
        if (I[0][2] == O[2] && I[0][3] == O[3]) { point(n.inp[0], ones(c, 1), {}, n.out[0]); return true; }
        if (std::max(O[2], O[3]) > 512) return false;
        Str x = n.inp[0];
        if (I[0][1] != c) x = point(x, ones(c, 1));
        if (I[0][2] == 1 && I[0][3] == 1 && full(x, c, O[2], O[3], n.out[0])) return true;
        for (i64 a : {2, 3}) if (I[0][size_t(a)] != O[size_t(a)]) x = along(x, c, a, O[size_t(a)]);
        return ident(x, n.out[0]);
    }
    bool n_Pad(const Node& n, const Shp& I, const Ints& O) {
        if (I[0].size() != 4) return false;
        const Str md = n.text("mode", "constant");
        Ints p = n.inp.size() > 1 ? whole(must(n.inp[1])) : n.ints("pads");
        const double v = n.inp.size() > 2 && !n.inp[2].empty() ? must(n.inp[2]).v[0] : n.real("value", 0);
        if (n.inp.size() > 3 && !n.inp[3].empty()) { Ints q(8, 0); const Ints ax = whole(must(n.inp[3])); for (size_t i = 0; i < ax.size(); i++) { q[size_t(mod(ax[i], 4))] = p[i]; q[size_t(mod(ax[i], 4)) + 4] = p[ax.size() + i]; } p = q; }
        if (p[0] || p[4]) return false;
        const i64 c = I[0][1];
        if (*std::min_element(p.begin(), p.end()) < 0) {   // below zero: places are cut off first
            Str x = n.inp[0];
            Ints S = I[0];
            for (size_t a = 1; a < 4; a++) {
                const i64 u = std::max<i64>(0, -p[a]), v_ = std::max<i64>(0, -p[a + 4]);
                p[a] += u; p[a + 4] += v_;
                if (u + v_ == 0) continue;
                const Str z = name("cut");
                if (!cut(x, S, i64(a), range(u, S[a] - v_), z)) return false;
                x = z;
                S[a] -= u + v_;
            }
            if (S == O) return ident(x, n.out[0]);
            if (md != "constant") return false;   // (a border from what is left: not seen in any model)
            Mat E(O[1], S[1]);
            Vec b(size_t(O[1]), 0.);
            for (i64 i = 0; i < O[1]; i++) if (i >= p[1] && i < p[1] + S[1]) E[i][i - p[1]] = 1; else b[size_t(i)] = v;
            if (v != 0 && (p[2] || p[3] || p[6] || p[7])) return false;
            point(x, E, v != 0 ? b : Vec{}, n.out[0], {{"pads", aii({p[2], p[3], p[6], p[7]})}});
            return true;
        }
        if (md != "constant") {   // reflect, edge, wrap: the border lines one by one, joined with the map
            if (p[1] || p[5]) return false;
            Str x = n.inp[0];
            Ints S = I[0];
            const bool two_ = (p[2] || p[6]) && (p[3] || p[7]);
            for (size_t a = 2; a < 4; a++) {
                const i64 u = p[a], z = p[a + 4], L = S[a];
                if (u + z == 0) continue;
                if (md == "wrap" ? std::max(u, z) > L : md == "reflect" ? std::max(u, z) >= L : L < 1) return false;
                auto line_ = [&](i64 i, i64 m = 1) { return crop(x, c, S[2], S[3], i64(a), i, m, 1, ""); };
                Strs J;
                if (md == "wrap") { if (u) J.push_back(line_(L - u, u)); J.push_back(x); if (z) J.push_back(line_(0, z)); }
                else if (md == "edge") {
                    if (u) { const Str q = line_(0); J.assign(size_t(u), q); }
                    J.push_back(x);
                    if (z) { const Str q = line_(L - 1); J.insert(J.end(), size_t(z), q); }
                } else {
                    for (i64 i = u; i > 0; i--) J.push_back(line_(i));
                    J.push_back(x);
                    for (i64 i = 1; i <= z; i++) J.push_back(line_(L - 1 - i));
                }
                x = op("Concat", J, two_ && a == 2 && (p[3] || p[7]) ? "" : n.out[0], {{"axis", ai(i64(a))}});
                S[a] += u + z;
            }
            return true;
        }
        Mat E(O[1], c);
        Vec b(size_t(O[1]), v);
        for (i64 i = 0; i < c; i++) { E[p[1] + i][i] = 1; b[size_t(p[1] + i)] = 0; }
        const Ints P{p[2], p[3], p[6], p[7]};
        if (P == Ints(4, 0)) { point(n.inp[0], E, b, n.out[0]); return true; }
        if (v != 0) { point(point(n.inp[0], eye(c), {-v}), E, Vec(size_t(O[1]), v), n.out[0], {{"pads", aii(P)}}); return true; }
        point(n.inp[0], E, {}, n.out[0], {{"pads", aii(P)}});
        return true;
    }

    // ---- convolutions
    static void same_pads(const Str& a, const Ints& S, const Ints& O, const Ints& k, const Ints& sr, const Ints& d, Ints& P) {
        for (size_t j = 0; j < 2; j++) { const i64 t = std::max<i64>(0, (O[2 + j] - 1) * sr[j] + (k[j] - 1) * d[j] + 1 - S[2 + j]); P[j] = a == "SAME_UPPER" ? t / 2 : t - t / 2; P[j + 2] = t - P[j]; }
    }
    bool n_Conv(const Node& n, const Shp& I, const Ints& O) {
        const Str a = n.text("auto_pad", "NOTSET");
        if (a == "NOTSET" || a == "VALID" || a.empty() || I[0].size() != 4) return false;
        const Ints k(I[1].begin() + 2, I[1].end()), sr = n.ints("strides", {1, 1}), d = n.ints("dilations", {1, 1});
        Ints P(4, 0);
        same_pads(a, I[0], O, k, sr, d, P);
        op("Conv", n.inp, n.out[0], {{"kernel_shape", aii(k)}, {"strides", aii(sr)}, {"dilations", aii(d)}, {"group", ai(n.num("group", 1))}, {"pads", aii(P)}});
        return true;
    }
    bool n_ConvTranspose(const Node& n, const Shp& I, const Ints& O) {
        if (I[0].size() != 4 || !con(n.inp[1])) return false;
        const Ints sr = n.ints("strides", {1, 1}), d = n.ints("dilations", {1, 1}), P = n.ints("pads", {0, 0, 0, 0});
        const i64 G = n.num("group", 1), c = I[0][1], o = O[1];
        const Nd& W = *con(n.inp[1]);   // [c, o / G, kh, kw]
        const i64 kh = W.d[2], kw = W.d[3], ci = c / G, oi = o / G;
        if (sr == Ints{1, 1}) {   // stride 1: a convolution with the kernel turned round
            Nd K = arr({o, ci, kh, kw});
            for (i64 t = 0; t < G; t++) for (i64 i = 0; i < ci; i++) for (i64 j = 0; j < oi; j++) for (i64 y = 0; y < kh; y++) for (i64 x = 0; x < kw; x++)
                K.v[size_t((((t * oi + j) * ci + i) * kh + y) * kw + x)] = W.v[size_t((((t * ci + i) * oi + j) * kh + kh - 1 - y) * kw + kw - 1 - x)];
            const i64 f0 = d[0] * (kh - 1), f1 = d[1] * (kw - 1);
            Ints p{f0 - P[0], f1 - P[1]};
            p.push_back(O[2] + f0 - I[0][2] - p[0]);
            p.push_back(O[3] + f1 - I[0][3] - p[1]);
            if (*std::min_element(p.begin(), p.end()) < 0) return false;
            Strs J = n.inp;
            J[1] = cst(K);
            op("Conv", J, n.out[0], {{"kernel_shape", aii({kh, kw})}, {"dilations", aii(d)}, {"group", ai(G)}, {"pads", aii(p)}});
            return true;
        }
        const i64 h = I[0][2], w = I[0][3];
        const Str ap = n.text("auto_pad", "NOTSET");
        if ((ap != "NOTSET" && !ap.empty()) || !n.ints("output_shape").empty()) return false;
        if (!wide && sr[0] == sr[1] && (sr[0] == 2 || sr[0] == 4 || sr[0] == 8) && d == Ints{1, 1} && O[2] == sr[0] * h && O[3] == sr[1] * w) return false;   // the reader has this one
        Nd D = arr({c, o, (kh - 1) * d[0] + 1, (kw - 1) * d[1] + 1});
        for (i64 t = 0; t < G; t++) for (i64 i = 0; i < ci; i++) for (i64 j = 0; j < oi; j++) for (i64 y = 0; y < kh; y++) for (i64 x = 0; x < kw; x++)
            D.v[size_t((((t * ci + i) * o + t * oi + j) * D.d[2] + y * d[0]) * D.d[3] + x * d[1])] = W.v[size_t((((t * ci + i) * oi + j) * kh + y) * kw + x)];
        const Vec b = n.inp.size() > 2 && !n.inp[2].empty() ? must(n.inp[2]).v : Vec(size_t(o), 0.);
        return phases(n.inp[0], {c, h, w}, sr, {1, 1}, [&](int ax, i64 p, i64 e) { return p + P[size_t(ax)] - sr[size_t(ax)] * e; }, D, b, O, n.out[0]);
    }
    /* output pixel u t + p = sum over e of x[down t + e] D[.., tap(p, e)] for both axes, then channels -> blocks of u[0] x u[1] */
    bool phases(const Str& x, const Ints& S, const Ints& u, const Ints& down, const Taps& tap, const Nd& D, const Vec& b, const Ints& O, const Str& y) {
        const i64 c = S[0], o = O[1], q = up(o, 4) * 4;
        i64 T[2] = {up(O[2], u[0]), up(O[3], u[1])}, lo[2] = {99, 99}, hi[2] = {-99, -99}, pads[4], ad[2][2], k[2];
        while (T[1] * u[1] % 4) T[1]++;
        for (int j = 0; j < 2; j++) {
            for (i64 e = -64; e < 65; e++) for (i64 p = 0; p < u[size_t(j)]; p++) { const i64 t = tap(j, p, e); if (t >= 0 && t < D.d[size_t(2 + j)]) { lo[j] = std::min(lo[j], e); hi[j] = std::max(hi[j], e); } }
            pads[j] = -lo[j];
            pads[j + 2] = (T[j] - 1) * down[size_t(j)] + hi[j] + 1 - S[size_t(1 + j)];
            for (int z = 0; z < 2; z++) { ad[j][z] = std::max<i64>(0, -pads[j + 2 * z]); pads[j + 2 * z] = std::max<i64>(0, pads[j + 2 * z]); }   // a pad below zero: a kernel with empty lines instead
            k[j] = hi[j] - lo[j] + 1 + ad[j][0] + ad[j][1];
        }
        Nd K = arr({u[0] * u[1] * q, c, k[0], k[1]});
        Vec B(size_t(u[0] * u[1] * q), 0.);
        for (i64 p0 = 0; p0 < u[0]; p0++) for (i64 p1 = 0; p1 < u[1]; p1++) {
            for (i64 j = 0; j < o; j++) B[size_t((p0 * u[1] + p1) * q + j)] = b[size_t(j)];
            for (i64 e0 = lo[0]; e0 <= hi[0]; e0++) for (i64 e1 = lo[1]; e1 <= hi[1]; e1++) {
                const i64 a = tap(0, p0, e0), z = tap(1, p1, e1);
                if (a < 0 || a >= D.d[2] || z < 0 || z >= D.d[3]) continue;
                for (i64 j = 0; j < o; j++) for (i64 i = 0; i < c; i++) K.v[size_t(((((p0 * u[1] + p1) * q + j) * c + i) * k[0] + e0 - lo[0] + ad[0][0]) * k[1] + e1 - lo[1] + ad[1][0])] = D.v[size_t(((i * o + j) * D.d[2] + a) * D.d[3] + z)];
            }
        }
        Str t = conv(x, K, &B, {{"strides", aii(down)}, {"pads", aii(Ints(pads, pads + 4))}});
        const i64 H = T[0] * u[0], W = T[1] * u[1];
        if (q == o && H == O[2] && W == O[3]) { d2s(t, u[0], u[1], y); return true; }
        t = d2s(t, u[0], u[1]);
        Nd L = arr({o, q, H - O[2] + 1, W - O[3] + 1});
        for (i64 i = 0; i < o; i++) L.v[size_t((i * q + i) * L.d[2] * L.d[3])] = 1;
        conv(t, L, nullptr, {}, y);
        return true;
    }
    bool n_DepthToSpace(const Node& n, const Ints& O) {
        const i64 b = n.num("blocksize", 1), c = O[1];
        if (!wide || O[3] % 4 || up4(c, b, O[3])) return false;
        const bool crd = n.text("mode", "DCR") == "CRD";
        const i64 q = up(c, 4) * 4;   // the mover wants whole groups of 4 channels per pixel: empty ones in between
        if (q == c && !crd) { d2s(n.inp[0], b, b, n.out[0]); return true; }
        Mat E(b * b * q, c * b * b);
        for (i64 p = 0; p < b * b; p++) for (i64 i = 0; i < c; i++) E[p * q + i][crd ? i * b * b + p : p * c + i] = 1;
        const Str x = point(n.inp[0], E);
        if (q == c) d2s(x, b, b, n.out[0]); else point(d2s(x, b, b), rows(eye(q), range(0, c)), {}, n.out[0]);
        return true;
    }

    // ---- order of the axes
    Str orders(Str x, const Ints& p, const Str& y = "") {   // map with its axes (c, h, w) in the order p: exchanges c <-> w (one mover) and h <-> w (two)
        std::map<Ints, Strs> best{{{0, 1, 2}, {}}};
        std::deque<Ints> todo{{0, 1, 2}};
        while (!todo.empty()) {
            const Ints a = todo.front();
            todo.pop_front();
            for (int k_ = 0; k_ < 2; k_++) {
                const Ints q = k_ ? Ints{a[0], a[2], a[1]} : Ints{a[2], a[1], a[0]};
                if (best.count(q)) continue;
                Strs L = best[a];
                L.push_back(k_ ? "hw" : "cw");
                best[q] = L;
                todo.push_back(q);
            }
        }
        const Strs& L = best.at(p);
        for (size_t i = 0; i < L.size(); i++) x = move(x, L[i], i + 1 == L.size() ? y : "");
        return !L.empty() || y.empty() ? x : op("Identity", {x}, y);
    }
    Str axes(Str x, i64, const Mat* Mh, const Mat* Mw, const Str& y = "") {   // fixed matrices along the rows and the columns: the axis becomes the channels, the matrix a 1 x 1 convolution
        if (Mw) x = point(move(x, "cw"), *Mw);
        if (Mw && !Mh) return move(x, "cw", y);
        x = orders(x, Mw ? Ints{1, 2, 0} : Ints{1, 0, 2});
        return orders(point(x, *Mh), {1, 0, 2}, y);
    }
    bool n_Reshape(const Node& n, const Shp& I, const Ints& O) {   // numbers stay in the order c, h, w: factors go from one axis to its neighbour
        if (I[0].size() != 4 || O.size() != 4 || I[0][0] != 1 || O[0] != 1 || con(n.inp[0])) return false;
        Ints a(I[0].begin() + 1, I[0].end());
        const Ints b(O.begin() + 1, O.end());
        if (a == b) return ident(n.inp[0], n.out[0]);
        struct Do { Str kind; Ints p; i64 k; };
        std::vector<Do> L;
        auto step = [&](size_t i, i64 k_, bool to) {   // k from axis i to i + 1 (to) or back
            const Str m = to ? "merge" : "split";
            if (i == 1) L.push_back({m, {}, k_}); else { L.push_back({"p", {2, 0, 1}, 0}); L.push_back({m, {}, k_}); L.push_back({"p", {1, 2, 0}, 0}); }
            if (to) { a[i] /= k_; a[i + 1] *= k_; } else { a[i] *= k_; a[i + 1] /= k_; }
        };
        for (int r = 0; r < 4; r++) {
            if (a[2] != b[2]) { if (b[2] % a[2] == 0 && a[1] % (b[2] / a[2]) == 0) step(1, b[2] / a[2], true); else if (a[2] % b[2] == 0) step(1, a[2] / b[2], false); }
            if (a[0] != b[0]) { if (a[0] % b[0] == 0) step(0, a[0] / b[0], true); else if (b[0] % a[0] == 0 && a[1] % (b[0] / a[0]) == 0) step(0, b[0] / a[0], false); }
        }
        if (a != b) return false;
        Str x = n.inp[0];
        for (auto& d : L) x = d.kind == "p" ? orders(x, d.p) : move(x, d.kind, "", {{"k", ai(d.k)}});
        return ident(x, n.out[0]);
    }
    bool n_MatMul(const Node& n, const Shp& I) {   // a map times a fixed matrix, along the columns (right) or the rows (left)
        const Str &a = n.inp[0], &b = n.inp[1];
        if (con(b) && !con(a) && I[0].size() == 4 && I[1].size() == 2) { const Mat M = flip(mat(*con(b))); axes(a, I[0][1], nullptr, &M, n.out[0]); return true; }
        if (con(a) && !con(b) && I[1].size() == 4 && I[0].size() == 2) { const Mat M = mat(*con(a)); axes(b, I[1][1], &M, nullptr, n.out[0]); return true; }
        return false;
    }
    bool n_Gemm(const Node& n, const Shp& I) {   // Flatten and a dense layer: one window as large as the map
        const Node* q = source(n.inp[0]);
        if (!q || (q->op != "Flatten" && q->op != "Reshape") || !con(n.inp[1]) || n.num("transA", 0)) return false;
        const Ints S = shape(q->inp[0]);
        if (S.size() != 4 || S[0] != 1 || I[0] != Ints{1, prod(S)} || (S[2] == 1 && S[3] == 1)) return false;
        Mat W = mul(mat(*con(n.inp[1])), n.real("alpha", 1));
        if (!n.num("transB", 0)) W = flip(W);
        Vec b(size_t(W.r), 0.);
        if (n.inp.size() > 2 && !n.inp[2].empty()) { const Vec& v = must(n.inp[2]).v; for (size_t i = 0; i < b.size(); i++) b[i] = v[v.size() == 1 ? 0 : i] * n.real("beta", 1); }
        op("Flatten", {conv(q->inp[0], arr({W.r, S[1], S[2], S[3]}, W.v), &b)}, n.out[0]);
        return true;
    }

    // ---- pools
    struct Pool { Ints k, sr, P, d; };
    Pool pool(const Node& n, const Ints& S, const Ints& O) {
        Pool p{n.ints("kernel_shape"), n.ints("strides", {1, 1}), n.ints("pads", {0, 0, 0, 0}), n.ints("dilations", {1, 1})};
        const Str a = n.text("auto_pad", "NOTSET");
        if (a.rfind("SAME", 0) == 0) same_pads(a, S, O, p.k, p.sr, p.d, p.P);
        for (size_t j = 0; j < 2; j++) p.P[j + 2] = (O[2 + j] - 1) * p.sr[j] + (p.k[j] - 1) * p.d[j] + 1 - S[2 + j] - p.P[j];   // with ceil_mode: what is really read
        return p;
    }
    Str maxp(const Str& x, i64 k_, i64 s, i64 p, const Str& y = "") { return op("MaxPool", {x}, y, {{"kernel_shape", aii({k_, k_})}, {"strides", aii({s, s})}, {"pads", aii({p, p, p, p})}}); }
    bool n_MaxPool(const Node& n, const Shp& I, const Ints& O) {
        if (I[0].size() != 4) return false;
        auto [k_, sr, P, d] = pool(n, I[0], O);
        const i64 c = I[0][1], h = I[0][2], w = I[0][3], r = k_[0] / 2;
        Str x = n.inp[0];
        const Str& y = n.out[0];
        const Ints one1{1, 1}, two2{2, 2};
        const bool sq = k_[0] == k_[1], k35 = sq && (k_[0] == 3 || k_[0] == 5), half_ = O[2] == up(h, 2) && O[3] == up(w, 2);
        const bool same = (sq && k_[0] % 2 && d == one1 && sr[0] == sr[1] && P[0] == P[1] && P[0] <= r && std::max(P[2], P[3]) <= r) || (k35 && sr == two2 && P[0] == r && P[1] == r && half_);
        if (*std::max_element(P.begin(), P.end()) > 0 && !same) {   // border of the smallest value, then a pool without padding
            for (i64& v : P) v = std::max<i64>(v, 0);
            op("MaxPool", {padded(x, c, P, rng(x).first)}, y, {{"kernel_shape", aii(k_)}, {"strides", aii(sr)}, {"dilations", aii(d)}});
            return true;
        }
        if (d != one1 && k_ != one1) return wide_(x, y, I[0], O, k_, sr, P, d);
        const bool none = P == Ints(4, 0);
        if ((k35 && P == Ints(4, r) && (sr == one1 || sr == two2)) || (k_ == two2 && sr == two2 && none)) return false;
        if (k_ == Ints{3, 3} && sr == two2 && P[0] == 1 && P[1] == 1 && half_) { maxp(x, 3, 2, 1, y); return true; }
        if (k_ == sr && sq && (k_[0] == 4 || k_[0] == 8 || k_[0] == 16) && none) { for (i64 q = k_[0] / 2; q >= 1; q /= 2) x = op("MaxPool", {x}, q == 1 ? y : "", {{"kernel_shape", aii(two2)}, {"strides", aii(two2)}}); return true; }
        if (sq && k_[0] % 2 && sr[0] == sr[1]) { for (i64 i = 0; i < r; i++) x = maxp(x, 3, 1, 1); return select(x, y, c, h, w, r - P[0], r - P[1], sr, O); }
        return wide_(x, y, I[0], O, k_, sr, P, d);
    }
    bool select(const Str& x, const Str& y, i64 c, i64 h, i64 w, i64 a, i64 b, const Ints& r, const Ints& O) {   // places a + r i, b + r j
        if (std::min(a, b) < 0) return false;
        if (a == 0 && b == 0 && r == Ints{1, 1} && h == O[2] && w == O[3]) return ident(x, y);
        const i64 ka = r[0] == 1 ? h - O[2] + 1 : a + 1, kb = r[1] == 1 ? w - O[3] + 1 : b + 1, p2 = (O[2] - 1) * r[0] + ka - h, p3 = (O[3] - 1) * r[1] + kb - w;
        Mat K(ka + std::max<i64>(0, -p2), kb + std::max<i64>(0, -p3));
        if (a >= K.r || b >= K.c) throw Unsupported("pool: a place outside of the window");
        K[a][b] = 1;
        deep(x, c, K, y, {{"strides", aii(r)}, {"pads", aii({0, 0, std::max<i64>(0, p2), std::max<i64>(0, p3)})}});
        return true;
    }
    bool wide_(Str x, const Str& y, const Ints& S, const Ints& O, const Ints& k_, const Ints& sr, const Ints& P, const Ints& d) {   // any window without padding: maximum of shifted copies
        if (*std::max_element(P.begin(), P.end()) > 0) return false;
        i64 z[2] = {S[2], S[3]};
        for (size_t j = 0; j < 2; j++) for (i64 q = 1; q < k_[j];) {
            const i64 v = std::min(q, k_[j] - q);
            const Str a = two(x, S[1], i64(j) + 2, v * d[j], 1, 0), b = two(x, S[1], i64(j) + 2, v * d[j], 0, 1);
            x = vmax(a, b);
            q += v;
            z[j] -= v * d[j];
        }
        return select(x, y, S[1], z[0], z[1], 0, 0, sr, O);
    }
    bool n_AveragePool(const Node& n, const Shp& I, const Ints& O) {
        if (I[0].size() != 4) return false;
        auto [k_, sr, P, d] = pool(n, I[0], O);
        const i64 c = I[0][1], h = I[0][2], w = I[0][3], inc = n.num("count_include_pad", 0), r = k_[0] / 2;
        const Str &x = n.inp[0], &y = n.out[0];
        if (sr[0] != sr[1] || d != Ints{1, 1}) {
            if (k_ == Ints{1, w} && O[3] == 1) { point(reach(x, c, 3, w, true), mul(eye(c), 1 / double(w)), {}, y); return true; }
            if (k_ == Ints{h, 1} && O[2] == 1) { point(reach(x, c, 2, h, true), mul(eye(c), 1 / double(h)), {}, y); return true; }
            if (d != Ints{1, 1}) return false;
        }
        const bool none = P == Ints(4, 0);
        if ((k_ == Ints{h, w} && none) || (k_ == Ints{2, 2} && sr == k_ && none && h % 2 == 0 && w % 2 == 0)) return false;
        if (k_[0] == k_[1] && (k_[0] == 3 || k_[0] == 5 || k_[0] == 7) && P == Ints(4, r) && inc && (sr[0] == 1 || sr[0] == 2) && !n.num("ceil_mode", 0)) return false;
        const i64 q0 = std::max<i64>(0, -P[2]), q1 = std::max<i64>(0, -P[3]);
        for (i64& v : P) v = std::max<i64>(0, v);
        const double least = 1 / double(k_[0] * k_[1]);
        Mat K(k_[0] + q0, k_[1] + q1);
        for (i64 i = 0; i < k_[0]; i++) for (i64 j = 0; j < k_[1]; j++) K[i][j] = least;
        const Ints given = n.ints("pads", {0, 0, 0, 0});
        const auto f = [&, P = P, sr = sr](const Str& t, const Str& o) { return deep(t, c, K, o, {{"strides", aii(sr)}, {"pads", aii(P)}}); };
        if (P == Ints(4, 0) || (inc && P[2] == given[2] && P[3] == given[3])) { f(x, y); return true; }
        return fair(x, y, c, f, least);
    }
    bool fair(const Str& x, const Str& y, i64 c, const std::function<Str(const Str&, const Str&)>& f, double least) {   // a layer f that loses weight at the border, divided by the weight that is left
        const Str o = point(x, Mat(c, c), {1.});
        const Vec z = line(least, 1.05, 4001);
        Vec r = back(z);
        for (double& v : r) v = 1 / v;
        const Str a = f(x, ""), b = curve(point(f(o, ""), mul(eye(c), -1)), neg(back(z)), r);
        op("Mul", {a, b}, y);
        return true;
    }
    bool n_GlobalAveragePool(const Node& n, const Shp& I) {   // the sum of too many places does not fit: halved maps first
        if (I[0].size() != 4) return false;
        const i64 c = I[0][1], h = I[0][2], w = I[0][3];
        if (h * w <= 16000) return false;   // 32-bit sum of 16-bit values
        const double f = double((h + h % 2) * (w + w % 2)) / double(h * w);
        one("GlobalAveragePool", deep(n.inp[0], c, Mat(2, 2, f / 4), "", {{"strides", aii({2, 2})}, {"pads", aii({0, 0, h % 2, w % 2})}}), n.out[0]);
        return true;
    }
    Str gmax(Str x, const Ints& S) {
        i64 h = S[2], w = S[3];
        while (h != 1 || w != 1) {
            if (h % 2 == 0 && w % 2 == 0) x = op("MaxPool", {x}, "", {{"kernel_shape", aii({2, 2})}, {"strides", aii({2, 2})}});
            else if (std::min(h, w) >= 2) x = maxp(x, 3, 2, 1);
            else return reach(x, S[1], w == 1 ? 2 : 3, std::max(h, w), false);
            h = up(h, 2); w = up(w, 2);
        }
        return x;
    }

    // ---- reductions
    bool reduce(const Node& n, const Shp& I, const Ints& O) {
        const Str& t = n.op;
        if (I[0].size() != 4) return false;
        Ints a0 = n.ints("axes");
        if (a0.empty()) a0 = n.inp.size() > 1 && con(n.inp[1]) ? whole(*con(n.inp[1])) : Ints{0, 1, 2, 3};
        std::set<i64> ax;
        double size = 1;
        for (i64 a : a0) ax.insert(mod(a, 4));
        for (i64 a : ax) size *= double(I[0][size_t(a)]);
        for (i64 a = 0; a < 4; a++) if (I[0][size_t(a)] == 1) ax.erase(a);
        if (t == "ReduceLogSumExp" && O.size() == 4 && !ax.empty()) {   // the largest number taken off first: the sum stays between 1 and the number of values
            const Ints A(ax.begin(), ax.end());
            const Str m = reduced("ReduceMax", n.inp[0], A, true), e = one("Exp", op("Sub", {n.inp[0], m}));
            Strs J{e};
            Atts T{{"keepdims", ai(1)}};
            if (ops >= 13) J.push_back(cst(list(A))); else T.push_back({"axes", aii(A)});
            op("Add", {m, one("Log", op("ReduceSum", J, "", T))}, n.out[0]);
            return true;
        }
        i64 c = I[0][1];
        const i64 h = I[0][2], w = I[0][3], a = ax.count(2) ? 2 : 3;
        const bool c_ = ax.count(1), r_ = ax.count(2), w_ = ax.count(3);
        Str x = n.inp[0];
        const Mat E = eye(c);
        if (t == "ReduceMean" && ax == std::set<i64>{2, 3} && O.size() == 4) { if (!fine) return false; one("GlobalAveragePool", x, n.out[0]); return true; }
        if (t == "ReduceMin" || t == "ReduceMax") {
            const bool m = t == "ReduceMin";
            if (m) x = point(x, mul(E, -1));
            if (r_ && w_) x = gmax(x, I[0]); else if (r_ || w_) x = reach(x, c, a, I[0][size_t(a)], false);
            if (c_) { x = cmax(x, c); c = 1; }
            if (m) x = point(x, mul(eye(c), -1));
        } else {
            static const std::map<Str, const char*> pre{{"ReduceL1", "Abs"}, {"ReduceLogSumExp", "Exp"}, {"ReduceProd", "Log"}}, post{{"ReduceL2", "Sqrt"}, {"ReduceLogSum", "Log"}, {"ReduceLogSumExp", "Log"}, {"ReduceProd", "Exp"}};
            if (auto q = pre.find(t); q != pre.end()) x = one(q->second, x);
            if (t == "ReduceL2" || t == "ReduceSumSquare") x = square(x);
            double f = t == "ReduceMean" ? 1 / size : 1;
            if (r_ && w_) { x = one("GlobalAveragePool", x); f *= double(h * w); } else if (r_ || w_) x = reach(x, c, a, I[0][size_t(a)], true);
            if (c_) x = point(x, mul(ones(1, c), f)); else if (f != 1) x = point(x, mul(E, f));
            if (auto q = post.find(t); q != post.end()) x = one(q->second, x);
        }
        if (O.size() == 4) return ident(x, n.out[0]);
        op("Reshape", {x, cst(list(O))}, n.out[0]);
        return true;
    }
    Str reduced(const char* t, const Str& x, const Ints& ax, bool keep = false, const Str& y = "") {
        Strs I{x};
        Atts A;
        if (ops >= 18) I.push_back(cst(list(ax))); else A.push_back({"axes", aii(ax)});
        if (keep) A.push_back({"keepdims", ai(1)});
        return op(t, I, y, A);
    }
    bool softmax_(const Node& n, const Shp& I, bool log_) {
        if (I[0].size() != 4) return false;
        const i64 a = mod(n.num("axis", -1), 4), c = I[0][1];
        const Str &x = n.inp[0], &y = n.out[0];
        const auto [lo, hi] = rng(x);
        (void)lo;
        if (a != 1) {
            const i64 m = I[0][size_t(a)];
            if (wide && m > 16 && !(I[0][1] % 4 || I[0][2] % 4 || I[0][3] % 4)) {   // long axis: onto the channels and back
                const Ints p = a == 3 ? Ints{2, 1, 0} : Ints{1, 0, 2};
                orders(op(log_ ? "LogSoftmax" : "Softmax", {orders(x, p)}, "", {{"axis", ai(1)}}), p, y);
                return true;
            }
            const Str z = fine || wide ? op("Sub", {x, along(reach(x, c, a, m, false), c, a, m)}) : point(x, eye(c), {-hi}), e = one("Exp", z), q = reach(e, c, a, m, true);
            if (log_) op("Sub", {z, along(one("Log", q), c, a, m)}, y); else op("Mul", {e, along(one("Reciprocal", q), c, a, m)}, y);
            return true;
        }
        const Str z = (fine || wide) && c > 1 ? op("Sub", {x, point(cmax(x, c), ones(c, 1))}) : point(x, eye(c), {-hi}), e = one("Exp", z), q = point(e, ones(1, c));   // the largest value of every place taken off: the sum stays between 1 and c
        if (log_) op("Sub", {z, one("Log", q)}, y); else op("Mul", {e, one("Reciprocal", q)}, y);
        return true;
    }
    Str unit(const Str& x, const Ints& ax, double eps, const Str& y = "") {   // mean 0, spread 1 over the axes
        const Str d = op("Sub", {x, reduced("ReduceMean", x, ax)}), v = reduced("ReduceMean", square(d), ax), s = op("Add", {v, cst(num(eps))});
        return op("Mul", {d, op("Pow", {s, cst(num(-.5))})}, y);
    }
    bool n_LayerNormalization(const Node& n, const Shp& I) {
        if (I[0].size() != 4) return false;
        const i64 a = mod(n.num("axis", -1), 4);
        i64 outs = 0;
        for (auto& t : n.out) outs += !t.empty();
        if (outs > 1) return false;
        const Node* q = source(n.inp[0]);
        const auto u = use.find(n.out[0]);
        if (a == 3 && q && q->op == "Transpose" && q->ints("perm") == Ints{0, 2, 3, 1} && u != use.end() && u->second.size() == 1 && u->second[0]->op == "Transpose" && u->second[0]->ints("perm") == Ints{0, 3, 1, 2}) return false;   // over the channels: the reader has it
        Str y = unit(n.inp[0], range(a, 4), n.real("epsilon", 1e-5));
        for (size_t i = 1; i < 3 && i < n.inp.size(); i++) y = op(i == 1 ? "Mul" : "Add", {y, n.inp[i]});
        return ident(y, n.out[0]);
    }
    bool n_Hardmax(const Node& n, const Shp& I) {
        if (I[0].size() != 4 || mod(n.num("axis", -1), 4) != 1) return false;
        const Str& x = n.inp[0];
        const i64 c = I[0][1], N = I[0][2] * I[0][3];
        const auto [lo, hi] = rng(x);
        const double r = hi - lo;
        double least = INF;
        if (c > 1) for (auto& a : V.at(x)) { const Vec v = a.vec(); for (i64 p = 0; p < N; p++) { double m = -INF, s = -INF; for (i64 i = 0; i < c; i++) { const double q = v[size_t(i * N + p)]; if (q > m) { s = m; m = q; } else s = std::max(s, q); } if (m > s) least = std::min(least, m - s); } }
        else least = 1;
        const double u = wide ? clip(least < INF ? .5 * least / r : 0, 1e-5, 1e-4) : 1e-5;   // no wider than the smallest distance of the two largest values that was seen
        const Str d = op("Add", {x, point(cmax(x, c), mul(ones(c, 1), -1))});
        curve(d, {-2 * r, -u * r, -.3 * u * r, r}, {0, 0, 1, 1}, n.out[0]);
        return true;
    }
    bool n_ArgMax(const Node& n, const Shp& I, bool least) {
        if (I[0].size() != 4 || mod(n.num("axis", 0), 4) != 1 || n.num("keepdims", 1) != 1) return false;
        const i64 c = I[0][1];
        const Str x = least ? point(n.inp[0], mul(eye(c), -1)) : n.inp[0];
        Mat W(1, c);
        for (i64 i = 0; i < c; i++) W[0][i] = double(i);
        point(op("Hardmax", {x}, "", {{"axis", ai(1)}}), W, {}, n.out[0]);
        return true;
    }
    bool n_Where(const Node& n, const Ints& O) {
        if (O.size() != 4 || con(n.inp[0]) || shape(n.inp[0]).size() != 4) return false;
        const Str &q = n.inp[0], &a = n.inp[1], &b = n.inp[2];
        const Ints S = shape(q);
        const i64 c = O[1];
        if (!std::equal(S.begin() + 1, S.end(), O.begin() + 1)) return false;
        const Nd *A = con(a), *B = con(b);
        if ((A && A->size() > 1) || (B && B->size() > 1)) return false;
        const Mat E = eye(c);
        if (A && B) { point(q, mul(E, A->v[0] - B->v[0]), {B->v[0]}, n.out[0]); return true; }
        auto pass = [&](const Str& t, const Nd* k_, const Str& m) { return k_ ? point(m, mul(E, k_->v[0])) : op("Mul", {t, m}); };
        const Str u = pass(a, A, q), v = pass(b, B, point(q, mul(E, -1), {1.}));
        op("Add", {u, v}, n.out[0]);
        return true;
    }

    // ---- sizes
    Mat matrix(const Node& n, i64 ax, i64 a, i64 b) {   // each axis of a Resize is a fixed matrix, measured on a line of single ones
        Node q = n;
        q.inp = {"x", "", "", "z"}; q.out = {"y"};
        q.attr.erase(std::remove_if(q.attr.begin(), q.attr.end(), [](auto& p) { return p.first == "axes" || p.first == "keep_aspect_ratio_policy" || p.first == "antialias"; }), q.attr.end());
        const Ints S = ax == 2 ? Ints{1, a, a, 1} : Ints{1, a, 1, a};
        Nd z = list({1, a, 1, 1});
        z.v[size_t(ax)] = double(b);
        Session s(pack_onnx({q}, {{{"z", &z}}}, {{"x", S, 1, ""}}, {{"y", {}, -1, ""}}, {{"", ops}}, 8));
        Mat M;
        M.r = a; M.c = b;
        M.v = s.run({{"x", tensor(arr(S, eye(a).v))}}).at("y").vec();
        return flip(M);
    }
    static bool periodic(const Mat& M, i64 u, i64 d, Mat& K, i64& lo) {   // rows of M that repeat after u rows, moved by d places -> (kernel of every phase, place of its first tap)
        i64 a = std::numeric_limits<i64>::max(), b = -a;
        for (i64 i = 0; i < M.r; i++) for (i64 j = 0; j < M.c; j++) if (std::fabs(M[i][j]) > 1e-7) { a = std::min(a, j - i / u * d); b = std::max(b, j - i / u * d); }
        if (b - a > 8) return false;
        K = Mat(u, b - a + 1);
        std::vector<char> seen(K.v.size(), 0);
        for (i64 i = 0; i < M.r; i++) for (i64 e = a; e <= b; e++) {
            const i64 j = i / u * d + e;
            if (j < 0 || j >= M.c) continue;
            char& s = seen[size_t(i % u * K.c + e - a)];
            double& v = K[i % u][e - a];
            if (s && std::fabs(v - M[i][j]) > 1e-6) return false;
            v = M[i][j];
            s = 1;
        }
        lo = a;
        return true;
    }
    bool n_Resize(const Node& n, const Shp& I, const Ints& O) {
        if (I[0].size() != 4 || I[0][0] != O[0] || I[0][1] != O[1]) return false;
        const i64 c = I[0][1], h = I[0][2], w = I[0][3];
        const double r = double(O[2]) / double(h), r1 = double(O[3]) / double(w);
        const Str mode = n.text("mode", "nearest"), ct = n.text("coordinate_transformation_mode", "half_pixel"), &y = n.out[0];
        const bool lin = mode == "linear", near = mode == "nearest", half_ = ct == "half_pixel" || ct == "pytorch_half_pixel";
        Str x = n.inp[0];
        if (r == 1 && r1 == 1) return ident(x, y);
        if (h == 1 && w == 1 && (near || lin)) return n_Expand(n, I, O);
        if (near && r == r1 && (r == 4 || r == 8 || r == 16) && ct != "align_corners") {
            for (i64 q = i64(r) / 2; q >= 1; q /= 2) x = op("Resize", {x, "", cst(arr({4}, {1, 1, 2, 2}))}, q == 1 ? y : "", {{"mode", as("nearest")}, {"coordinate_transformation_mode", as("asymmetric")}, {"nearest_mode", as("floor")}});
            return true;
        }
        if (near && r == .5 && r1 == .5 && ct == "asymmetric") { deep(x, c, eye(1), y, {{"strides", aii({2, 2})}}); return true; }
        if (lin && r == r1 && (r == 2 || (up4(c, h, w) && (r == 4 || r == 8))) && half_) {
            const i64 q = i64(r);
            Mat K(2 * q, 2 * q);
            auto u = [&](i64 i) { return 1 - std::fabs(double(i) + .5 - double(q)) / double(q); };
            for (i64 i = 0; i < 2 * q; i++) for (i64 j = 0; j < 2 * q; j++) K[i][j] = u(i) * u(j);
            return fair(x, y, c, [&](const Str& t, const Str& o) { return op("ConvTranspose", {t, cst(bcast(arr({1, 1, 2 * q, 2 * q}, K.v), {c, 1, 2 * q, 2 * q}))}, o, {{"kernel_shape", aii({2 * q, 2 * q})}, {"strides", aii({q, q})}, {"pads", aii(Ints(4, q / 2))}, {"group", ai(c)}}); }, .2);
        }
        if (lin && r == .5 && r1 == .5 && half_) { op("AveragePool", {x}, y, {{"kernel_shape", aii({2, 2})}, {"strides", aii({2, 2})}}); return true; }
        if (near && r == 2 && r1 == 2) return false;   // the reader has it
        const bool crop_ = ct == "tf_crop_and_resize", mh = h != O[2] || crop_, mw = w != O[3] || crop_;
        Mat Mh, Mw, A(1, 1, 1.), B(1, 1, 1.);
        i64 a0 = 0, b0 = 0;
        if (mh) Mh = matrix(n, 2, h, O[2]);
        if (mw) Mw = matrix(n, 3, w, O[3]);
        const i64 g0 = std::gcd(h, O[2]), g1 = std::gcd(w, O[3]);
        const Ints u{O[2] / g0, O[3] / g1}, dn{h / g0, w / g1};
        const bool ok0 = !mh || periodic(Mh, u[0], dn[0], A, a0), ok1 = !mw || periodic(Mw, u[1], dn[1], B, b0);
        if (ok0 && ok1 && std::max(u[0], u[1]) <= 8) {   // the same small kernel at every place: one convolution per phase
            Nd D = arr({c, c, A.r * A.c, B.r * B.c});
            for (i64 i = 0; i < c; i++) for (size_t p = 0; p < A.v.size(); p++) for (size_t q = 0; q < B.v.size(); q++) D.v[(size_t(i * c + i) * A.v.size() + p) * B.v.size() + q] = A.v[p] * B.v[q];
            const i64 L[2] = {A.c, B.c}, z0[2] = {a0, b0};
            return phases(x, {c, h, w}, u, dn, [&](int ax, i64 p, i64 e) { return e >= z0[ax] && e - z0[ax] < L[ax] ? p * L[ax] + e - z0[ax] : -1; }, D, Vec(size_t(c), 0.), O, y);
        }
        axes(x, c, mh ? &Mh : nullptr, mw ? &Mw : nullptr, y);
        return true;
    }

    bool node(const Node& n, const Shp& I, const Ints& O) {
        const Str &t = n.op, &y = n.out[0];
        const bool map = !I.empty() && I[0].size() == 4;
        if (has(UN, t) || has(BI, t)) return elementwise(n, O);
        if (t == "Cast" || t == "CastLike") return !con(n.inp[0]) && ident(n.inp[0], y);
        if (t == "BatchNormalization") {
            const Node* q = source(n.inp[0]);
            if ((q && q->op == "Conv" && uses(n.inp[0]) == 1) || O.size() != 4) return false;
            const Vec &a = must(n.inp[1]).v, &b = must(n.inp[2]).v, &mu = must(n.inp[3]).v, &v = must(n.inp[4]).v;
            Vec f = a, s = b;
            for (size_t i = 0; i < f.size(); i++) { f[i] = a[i] / std::sqrt(v[i] + n.real("epsilon", 1e-5)); s[i] = b[i] - mu[i] * f[i]; }
            point(n.inp[0], diag(f), s, y);
            return true;
        }
        if (t == "Slice") return n_Slice(n, I);
        if (t == "Split") {
            if (!map) return false;
            const i64 a = mod(n.num("axis", 0), 4);
            i64 p = 0;
            for (auto& o : n.out) { const i64 z = shape(o).at(size_t(a)); if (!cut(n.inp[0], I[0], a, range(p, p + z), o)) return false; p += z; }
            return true;
        }
        if (t == "Gather") {
            if (!map || !con(n.inp[1]) || con(n.inp[1])->d.size() != 1) return false;
            const i64 a = mod(n.num("axis", 0), 4);
            Ints i = whole(*con(n.inp[1]));
            for (i64& v : i) v = mod(v, I[0][size_t(a)]);
            return cut(n.inp[0], I[0], a, i, y);
        }
        if (t == "Tile") {
            if (!map) return false;
            const Ints r = whole(must(n.inp[1]));
            i64 more = 0, a = 0;
            for (i64 i = 0; i < 4; i++) if (r[size_t(i)] > 1) { more++; a = i; }
            if (r[0] != 1 || more != 1) return false;
            if (a == 1) { Ints i = range(0, O[1]); for (i64& v : i) v %= I[0][1]; return cut(n.inp[0], I[0], 1, i, y); }
            op("Concat", Strs(size_t(r[size_t(a)]), n.inp[0]), y, {{"axis", ai(a)}});
            return true;
        }
        if (t == "Expand") return n_Expand(n, I, O);
        if (t == "Concat") return n_Concat(n, I, O);
        if (t == "Pad") return n_Pad(n, I, O);
        if (t == "Conv") return n_Conv(n, I, O);
        if (t == "ConvTranspose") return n_ConvTranspose(n, I, O);
        if (t == "SpaceToDepth") {   // 16 bit: one window per block with a unit matrix; order (row, column, channel)
            const i64 b = n.num("blocksize", 1), c = I[0][1];
            if (!wide || b < 2 || b > 8) return false;
            Nd K = arr({b * b * c, c, b, b});
            for (i64 p = 0; p < b * b; p++) for (i64 i = 0; i < c; i++) K.v[size_t(((p * c + i) * c + i) * b * b + p)] = 1;
            conv(n.inp[0], K, nullptr, {{"strides", aii({b, b})}}, y);
            return true;
        }
        if (t == "DepthToSpace") return n_DepthToSpace(n, O);
        if (t == "Transpose") {
            Ints p = n.ints("perm");
            if (!map || I[0][0] != 1) return false;
            if (p.empty()) p = {3, 2, 1, 0};
            if (p[0] != 0) return false;
            orders(n.inp[0], {p[1] - 1, p[2] - 1, p[3] - 1}, y);
            return true;
        }
        if (t == "Reshape") return n_Reshape(n, I, O);
        if (t == "MatMul") return n_MatMul(n, I);
        if (t == "Gemm") return n_Gemm(n, I);
        if (t == "MaxPool") return n_MaxPool(n, I, O);
        if (t == "AveragePool") return n_AveragePool(n, I, O);
        if (t == "GlobalAveragePool") return n_GlobalAveragePool(n, I);
        if (t == "GlobalMaxPool") return map && ident(gmax(n.inp[0], I[0]), y);
        static const std::set<Str> red{"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSum", "ReduceLogSumExp", "ReduceProd"};
        if (has(red, t)) return reduce(n, I, O);
        if (t == "LpNormalization") { op("Div", {n.inp[0], reduced(n.num("p", 2) == 2 ? "ReduceL2" : "ReduceL1", n.inp[0], {n.num("axis", -1)})}, y); return true; }
        if (t == "Softmax" || t == "LogSoftmax") return softmax_(n, I, t[0] == 'L');
        if (t == "QuantizeLinear") {   // a pair of quantize and dequantize: our quantizer sets its own steps
            auto u = use.find(y);
            if (u == use.end()) return false;
            for (auto q : u->second) if (q->op != "DequantizeLinear") return false;
            return ident(n.inp[0], y);
        }
        if (t == "DequantizeLinear") {
            const Node* q = source(n.inp[0]);
            if (!q || q->op != "QuantizeLinear") return false;
            const Nd *s = q->inp.size() > 1 ? con(q->inp[1]) : nullptr, *z = q->inp.size() > 2 ? con(q->inp[2]) : nullptr;
            const int k_ = z ? z->ty : 2;
            if (s && s->size() == 1 && (!z || z->size() == 1) && (k_ == 2 || k_ == 3) && V.count(q->inp[0])) {   // numbers beyond the 8-bit range are cut off by the pair
                const double z0 = z ? z->v[0] : 0, a = ((k_ == 2 ? 0 : -128) - z0) * s->v[0], b = ((k_ == 2 ? 255 : 127) - z0) * s->v[0];
                const auto [lo, hi] = rng(q->inp[0]);
                if (lo < a || hi > b) { const Str u = cst(num(a)), w = cst(num(b)); op("Clip", {q->inp[0], u, w}, y); return true; }
            }
            return ident(q->inp[0], y);
        }
        if (t == "LpPool") {   // root of the sum of squares in a window (p = 1: sum of the sizes)
            const i64 p = n.num("p", 2);
            if (!map || p < 1 || p > 2) return false;
            const Pool q = pool(n, I[0], O);
            if (*std::min_element(q.P.begin(), q.P.end()) < 0) return false;
            const Str s = deep(p == 1 ? one("Abs", n.inp[0]) : square(n.inp[0]), I[0][1], ones(q.k[0], q.k[1]), p == 1 ? y : "", {{"strides", aii(q.sr)}, {"pads", aii(q.P)}, {"dilations", aii(q.d)}});
            if (p == 2) one("Sqrt", s, y);
            return true;
        }
        if (t == "MeanVarianceNormalization") { Ints ax; for (i64 a : n.ints("axes", {0, 2, 3})) if (mod(a, 4)) ax.push_back(a); unit(n.inp[0], ax, 1e-9, y); return true; }
        if (t == "CenterCropPad") {
            if (!map) return false;
            Str x = n.inp[0];
            Ints S = I[0];
            for (size_t a = 1; a < 4; a++) {
                if (O[a] > S[a]) return false;
                if (O[a] == S[a]) continue;
                const i64 b = (S[a] - O[a]) / 2;
                const Str z = name("crop");
                if (!cut(x, S, i64(a), range(b, b + O[a]), z)) return false;
                x = z;
                S[a] = O[a];
            }
            return ident(x, y);
        }
        if (t == "GlobalLpPool") { const i64 p = n.num("p", 2); if (!map || p < 1 || p > 2) return false; reduced(p == 1 ? "ReduceL1" : "ReduceL2", n.inp[0], {2, 3}, true, y); return true; }
        if (t == "Einsum") {   // matrix on the channels: "nchw,kc->nkhw" and its other spellings
            Str e;
            for (char ch : n.text("equation", "")) if (ch != ' ') e += ch;
            const size_t p = e.find("->"), q = e.find(',');
            if (p == Str::npos || q == Str::npos || q > p || e.find(',', q + 1) != Str::npos) return false;
            const Str a = e.substr(0, q), b = e.substr(q + 1, p - q - 1), c = e.substr(p + 2);
            if (a.size() != 4 || b.size() != 2 || c.size() != 4 || !con(n.inp[1]) || b.find(a[1]) == Str::npos || c[0] != a[0] || c.substr(2) != a.substr(2) || b.find(c[1]) == Str::npos) return false;
            const Mat W = mat(*con(n.inp[1]));
            point(n.inp[0], b[0] == c[1] ? W : flip(W), {}, y);
            return true;
        }
        if (t == "Trilu") {
            if (!map || std::max(I[0][2], I[0][3]) > 31) return false;
            const i64 z = n.inp.size() > 1 ? i64(must(n.inp[1]).v[0]) : 0;
            const bool U = n.num("upper", 1);
            Nd M = arr({I[0][1], I[0][2], I[0][3]});
            size_t q = 0;
            for (i64 i = 0; i < M.d[0]; i++) for (i64 a = 0; a < M.d[1]; a++) for (i64 b = 0; b < M.d[2]; b++) M.v[q++] = U ? b - a >= z : b - a <= z;
            op("Mul", {n.inp[0], fixed(n.inp[0], M)}, y);
            return true;
        }
        if (t == "LRN") {
            const i64 c = I[0][1], z = n.num("size", 1);
            Mat W(c, c);
            for (i64 i = 0; i < c; i++) for (i64 j = 0; j < c; j++) if (j >= i - (z - 1) / 2 && j <= i + up(z - 1, 2)) W[i][j] = n.real("alpha", 1e-4) / double(z);
            const Str q = point(square(n.inp[0]), W, {n.real("bias", 1)});
            op("Mul", {n.inp[0], op("Pow", {q, cst(num(-n.real("beta", .75)))})}, y);
            return true;
        }
        if (t == "CumSum") {
            if (!map || n.num("exclusive", 0)) return false;
            const i64 a = mod(i64(must(n.inp[1]).v[0]), 4), c = I[0][1], m = I[0][size_t(a)], r = n.num("reverse", 0);
            if (a == 1) { Mat T(c, c); for (i64 i = 0; i < c; i++) for (i64 j = 0; j <= i; j++) T[i][j] = 1; point(n.inp[0], r ? flip(T) : T, {}, y); return true; }
            Str x = n.inp[0];
            for (i64 d = 1; d < m; d *= 2) x = two(x, c, a, d, 1, 1, r ? 0 : d, r ? d : 0);   // sums of 1, 2, 4 .. places
            return ident(x, y);
        }
        if (t == "LayerNormalization") return n_LayerNormalization(n, I);
        if (t == "Hardmax") return n_Hardmax(n, I);
        if (t == "ArgMax" || t == "ArgMin") return n_ArgMax(n, I, t == "ArgMin");
        if (t == "Where") return n_Where(n, O);
        if (t == "Sum") {
            Str x = n.inp[0];
            for (size_t j = 1; j < n.inp.size(); j++) x = op("Add", {x, n.inp[j]}, j + 1 == n.inp.size() ? y : "");
            return n.inp.size() > 1;
        }
        if (t == "Mean") {
            for (auto& q : I) if (q != O) return false;
            if (O.size() != 4) return false;
            const i64 m = i64(I.size());
            point(op("Concat", n.inp, "", {{"axis", ai(1)}}), flip(copies(mul(eye(O[1]), 1 / double(m)), m)), {}, y);
            return true;
        }
        if (t == "Resize") return n_Resize(n, I, O);
        return false;
    }
};

}  // namespace

Lowered lower(Graph& g, const std::vector<Tn>& X, bool fine, bool every, const Forms& f) {
    const Graph first = g;
    Lowered r;
    Low s(g, X, fine, f.wide);
    static const std::set<Str> kinds{"Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze"};
    auto count = [](const Graph& a) { i64 n = 0; for (auto& q : a.nodes) n += has(kinds, q.op); return n; };
    try {
        s.constants();
        if (every) { atoms(g, s.V, s.C, f.free); s.log.push_back("atoms"); }   // tensors of any rank
        else {
            Graph m = g;
            if (views(m, s.V, s.C) && count(m) < count(g)) { g = std::move(m); s.log.push_back("views"); }
        }
    } catch (const std::exception& e) { if (every) throw; r.note = Str("views: ") + e.what(); }
    for (int i = 0; i < 12 && s.round(); i++) {}
    const std::vector<Tn> two = first_images(g, X, 2);
    const Vals a = values(first, two), b = values(g, two);
    static const std::set<Str> steps{"QuantizeLinear", "Sign", "Floor", "Ceil", "Round", "Mod", "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "ThresholdedRelu", "Shrink", "Hardmax", "ArgMax", "ArgMin", "Equal"};
    bool jump = false;
    for (auto& n : first.nodes) jump |= has(steps, n.op);
    for (auto& o : first.out) {   // functions with steps: numbers on the edge of a step may differ, so energy counts; all others: the largest difference
        double e2 = 0, sum = 0, sq = 0, m = 0, top = 0, cnt = 0;
        for (size_t i = 0; i < two.size() / g.in.size(); i++) {
            const Vec p = a.at(o.name)[i].vec(), q = b.at(o.name)[i].vec();
            if (p.size() != q.size()) throw Different("rewritten model has another output size");
            for (size_t j = 0; j < p.size(); j++) { const double e = std::fabs(p[j] - q[j]); e2 += e * e; m = e > m || std::isnan(e) ? e : m; sum += p[j]; sq += p[j] * p[j]; top = std::max(top, std::fabs(p[j])); cnt++; }
        }
        const double var = std::max(sq / cnt - sum / cnt * sum / cnt, 1e-30), w = jump ? std::sqrt(e2 / cnt / var) / 10 : m / (top + 1e-9);
        r.worst = w > r.worst || std::isnan(w) ? w : r.worst;
    }
    if (!(r.worst <= 5e-3)) { char t[80]; std::snprintf(t, sizeof t, "rewritten model differs by %.2g of the range", r.worst); throw Different(t); }
    r.log = s.log;
    return r;
}

}  // namespace oq
