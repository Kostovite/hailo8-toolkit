// rewrite.cpp: see rewrite.hpp
#include "rewrite.hpp"
#include <fstream>

namespace oq {

const std::set<Str> UN{"Relu", "LeakyRelu", "Clip", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish", "Elu", "Softplus", "Softsign", "Gelu", "Mish", "Erf", "Exp", "Sqrt", "Neg", "Abs", "Log", "Reciprocal", "Selu", "Celu", "Sign", "Floor", "Ceil", "Round", "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Sinh", "Cosh", "Asinh", "Acosh", "Atanh", "ThresholdedRelu", "Shrink", "Swish", "Not", "PRelu", "IsNaN", "IsInf"};
const std::set<Str> BI{"Add", "Sub", "Mul", "Div", "Min", "Max", "Pow", "Mod", "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Equal", "And", "Or", "Xor"};

Graph graph_of(const Model& m) {
    Graph g;
    g.nodes = m.nodes; g.in = m.inputs; g.out = m.outputs; g.opsets = m.opsets; g.ir = m.ir;
    for (auto& [k, a] : m.init) g.init[k] = std::make_shared<Nd>(a);
    return g;
}

Model model_of(const Graph& g) {
    Model m;
    m.nodes = g.nodes; m.inputs = g.in; m.outputs = g.out; m.opsets = g.opsets; m.ir = g.ir;
    for (auto& [k, a] : g.init) m.init[k] = *a;
    return m;
}

namespace {
Str pack(const Graph& g, const std::vector<Node>& nodes, const std::vector<Value>& in, const std::vector<Value>& out, i64 ir, bool own) {
    Tensors T;
    std::set<Str> need;
    for (auto& n : nodes) need.insert(n.inp.begin(), n.inp.end());
    for (auto& o : out) need.insert(o.name);
    for (auto& [k, a] : g.init) if (need.count(k)) T.v.push_back({k, a.get()});
    auto S = g.opsets;
    bool have = false;
    for (auto& s : S) have |= s.first == "own";
    if (own && !have) for (auto& n : nodes) if (n.domain == "own") { S.push_back({"own", 1}); break; }
    if (!own) S.erase(std::remove_if(S.begin(), S.end(), [](auto& s) { return s.first == "own"; }), S.end());
    return pack_onnx(nodes, T, in, out, S, ir);
}
}  // namespace

Str pack(const Graph& g) { return pack(g, g.nodes, g.in, g.out, g.ir, true); }

void save(const Graph& g, const Str& path) {
    const Str s = pack(g);
    std::ofstream f(path, std::ios::binary);
    f.write(s.data(), std::streamsize(s.size()));
    if (!f) throw std::runtime_error("cannot write " + path);
}

// ---- values
Vec interp(const Vec& x, const Vec& xs, const Vec& ys) {
    Vec o(x.size());
    const size_t n = xs.size();
    for (size_t i = 0; i < x.size(); i++) {
        const double v = x[i];
        if (std::isnan(v)) { o[i] = v; continue; }
        const size_t j = size_t(std::upper_bound(xs.begin(), xs.end(), v) - xs.begin());
        if (j == 0) o[i] = ys[0];
        else if (j >= n) o[i] = ys[n - 1];
        else o[i] = xs[j - 1] == v ? ys[j - 1] : (ys[j] - ys[j - 1]) / (xs[j] - xs[j - 1]) * (v - xs[j - 1]) + ys[j - 1];
    }
    return o;
}

Tn moved(const Node& n, const Tn& a) {
    const Str k = n.text("kind", "");
    const i64 N = a.d[0], c = a.d[1], h = a.d[2], w = a.d[3];
    float* p;
    Tn o;
    const float* q = a.f();
    if (k == "cw") {
        o = floats({N, w, h, c}, p);
        for (i64 b = 0; b < N; b++) for (i64 i = 0; i < w; i++) for (i64 y = 0; y < h; y++) for (i64 z = 0; z < c; z++) *p++ = q[((b * c + z) * h + y) * w + i];
    } else if (k == "hw") {
        o = floats({N, c, w, h}, p);
        for (i64 b = 0; b < N; b++) for (i64 z = 0; z < c; z++) for (i64 i = 0; i < w; i++) for (i64 y = 0; y < h; y++) *p++ = q[((b * c + z) * h + y) * w + i];
    } else if (k == "merge" || k == "split") {
        const i64 m = n.num("k", 1);
        o = a;
        o.d = k == "merge" ? Ints{N, c, h / m, w * m} : Ints{N, c, h * m, w / m};
    } else if (k == "d2s") {
        const i64 sh = n.num("sh", 1), sw = n.num("sw", 1), r = c / (sh * sw);
        o = floats({N, r, h * sh, w * sw}, p);
        for (i64 b = 0; b < N; b++) for (i64 z = 0; z < r; z++) for (i64 y = 0; y < h; y++) for (i64 i = 0; i < sh; i++) for (i64 x = 0; x < w; x++) for (i64 j = 0; j < sw; j++) *p++ = q[((b * c + (i * sw + j) * r + z) * h + y) * w + x];
    } else throw Unsupported("Move " + k);
    return o;
}

std::vector<Tn> first_images(const Graph& g, const std::vector<Tn>& X, size_t n) {
    const size_t N = X.size() / g.in.size();
    std::vector<Tn> o;
    for (size_t j = 0; j < g.in.size(); j++) for (size_t b = 0; b < std::min(n, N); b++) o.push_back(X.at(j * N + b));
    return o;
}

Vals values(const Graph& g, const std::vector<Tn>& images) {
    Vals V;
    const size_t N = images.size() / g.in.size();   // images of input 1, then of input 2 ..
    for (size_t j = 0; j < g.in.size(); j++) V[g.in[j].name].assign(images.begin() + i64(j * N), images.begin() + i64((j + 1) * N));
    for (size_t i = 0; i < g.nodes.size();) {
        size_t j = i;
        while (j < g.nodes.size() && g.nodes[j].domain != "own") j++;
        if (j > i) {
            const std::vector<Node> part(g.nodes.begin() + i64(i), g.nodes.begin() + i64(j));
            std::set<Str> made, seen;
            Strs need;
            for (auto& n : part) for (auto& t : n.out) if (!t.empty()) made.insert(t);
            for (auto& n : part) for (auto& t : n.inp) if (!t.empty() && !made.count(t) && !g.init.count(t) && seen.insert(t).second) need.push_back(t);
            std::vector<Value> in, out;
            for (auto& t : need) { auto v = V.find(t); if (v == V.end()) throw std::runtime_error("tensor " + t + " has no value"); in.push_back({t, v->second.at(0).d, v->second[0].ty, ""}); }
            for (auto& t : made) out.push_back({t, {}, -1, ""});
            Session s(pack(g, part, in, out, std::min<i64>(g.ir, 9), false));
            for (size_t b = 0; b < N; b++) {
                std::vector<std::pair<Str, Tn>> I;
                for (auto& t : need) I.push_back({t, V[t][b]});
                for (auto& [k, t] : s.run(I)) V[k].push_back(t);
            }
        }
        if (j < g.nodes.size()) {
            const Node& n = g.nodes[j];
            std::vector<Tn> r;
            for (auto& a : V.at(n.inp[0])) {
                if (n.op == "Move") { r.push_back(moved(n, a)); continue; }
                const Vec y = interp(a.vec(), n.get("xs")->fs, n.get("ys")->fs);
                float* p;
                Tn o = floats(a.d, p);
                for (double v : y) *p++ = float(v);
                r.push_back(o);
            }
            V[n.out[0]] = r;
        }
        i = j + 1;
    }
    return V;
}

// ---- attributes and arrays
Attr ai(i64 v) { Attr a; a.kind = 2; a.i = v; return a; }
Attr af(double v) { Attr a; a.kind = 1; a.f = float(v); return a; }
Attr as(const Str& v) { Attr a; a.kind = 3; a.s = v; return a; }
Attr aii(const Ints& v) { Attr a; a.kind = 7; a.is = v; return a; }
Attr aff(const Vec& v) { Attr a; a.kind = 6; for (double x : v) a.fs.push_back(float(x)); return a; }
i64 prod(const Ints& d) { i64 n = 1; for (i64 v : d) n *= v; return n; }
Nd arr(const Ints& d, Vec v, int ty) { Nd a; a.d = d; a.v = v.empty() ? Vec(size_t(prod(d))) : std::move(v); a.ty = ty; a.isint = ty != 1; return a; }
Nd list(const Ints& v) { Nd a; a.d = {i64(v.size())}; a.v.assign(v.begin(), v.end()); a.ty = 7; a.isint = true; return a; }
Nd num(double v) { Nd a; a.v = {v}; return a; }
Mat eye(i64 n) { Mat m(n, n); for (i64 i = 0; i < n; i++) m[i][i] = 1; return m; }
Mat diag(const Vec& v) { Mat m(i64(v.size()), i64(v.size())); for (i64 i = 0; i < m.r; i++) m[i][i] = v[size_t(i)]; return m; }
Mat ones(i64 r, i64 c) { return Mat(r, c, 1.); }
Mat mul(Mat a, double f) { for (double& v : a.v) v *= f; return a; }
Mat flip(const Mat& a) { Mat m(a.c, a.r); for (i64 i = 0; i < a.r; i++) for (i64 j = 0; j < a.c; j++) m[j][i] = a[i][j]; return m; }
Mat rows(const Mat& a, const Ints& idx) { Mat m(i64(idx.size()), a.c); for (i64 i = 0; i < m.r; i++) std::copy(a[idx[size_t(i)]], a[idx[size_t(i)]] + a.c, m[i]); return m; }
Mat below(const Mat& a, const Mat& b) { Mat m(a.r + b.r, a.c); std::copy(a.v.begin(), a.v.end(), m.v.begin()); std::copy(b.v.begin(), b.v.end(), m.v.begin() + i64(a.v.size())); return m; }
Mat beside(const Mat& a, const Mat& b) { return flip(below(flip(a), flip(b))); }
Mat sub(const Mat& a, const Mat& b) { Mat m = a; for (size_t i = 0; i < m.v.size(); i++) m.v[i] -= b.v[i]; return m; }

Nd turn(const Nd& a, const Ints& p) {
    const size_t r = a.d.size();
    Nd o = a;
    if (!r) return o;
    Ints st(r, 1), s(r), i(r, 0);
    for (size_t j = r - 1; j--;) st[j] = st[j + 1] * a.d[j + 1];
    for (size_t j = 0; j < r; j++) { o.d[j] = a.d[size_t(p[j])]; s[j] = st[size_t(p[j])]; }
    i64 at = 0;
    for (size_t q = 0; q < o.v.size(); q++) {
        o.v[q] = a.v[size_t(at)];
        for (size_t j = r; j--;) {
            at += s[j];
            if (++i[j] < o.d[j]) break;
            at -= s[j] * o.d[j];
            i[j] = 0;
        }
    }
    return o;
}

Nd bcast(const Nd& a, const Ints& d) {
    const size_t r = d.size();
    if (a.d.size() > r) throw Unsupported("shapes do not fit");
    Nd o = a;
    o.d = d;
    o.v.assign(size_t(prod(d)), 0);
    Ints st(r, 0), i(r, 0);
    i64 z = 1;
    for (size_t j = r, q = a.d.size(); j-- && q;) { const i64 n = a.d[--q]; if (n != 1 && n != d[j]) throw Unsupported("shapes do not fit"); st[j] = n == 1 ? 0 : z; z *= n; }
    i64 at = 0;
    for (double& v : o.v) {
        v = a.v[size_t(at)];
        for (size_t j = r; j--;) { at += st[j]; if (++i[j] < d[j]) break; at -= st[j] * d[j]; i[j] = 0; }
    }
    return o;
}

Mat mat(const Nd& a) { if (a.d.size() != 2) throw Unsupported("a matrix with " + str(i64(a.d.size())) + " axes"); Mat m; m.r = a.d[0]; m.c = a.d[1]; m.v = a.v; return m; }
Vec line(double a, double b, i64 n) { Vec o(size_t(n), a); const double s = (b - a) / double(n - 1); for (i64 i = 0; i < n; i++) o[size_t(i)] = double(i) * s + a; o.back() = b; return o; }
Vec neg(Vec v) { for (double& x : v) x = -x; return v; }
Vec back(Vec v) { std::reverse(v.begin(), v.end()); return v; }
i64 mod(i64 a, i64 b) { const i64 r = a % b; return r < 0 ? r + b : r; }
i64 up(i64 a, i64 b) { return a >= 0 ? (a + b - 1) / b : -((-a) / b); }
Ints range(i64 a, i64 b, i64 s) { Ints o; for (i64 i = a; s > 0 ? i < b : i > b; i += s) o.push_back(i); return o; }

// ---- writers
Str Build::cst(Nd a) {
    if (a.ty == 1 || a.ty == 10 || a.ty == 11) { a.ty = 1; a.isint = false; for (double& v : a.v) v = float(v); }
    else { a.ty = 7; a.isint = true; }
    const Str n = name("c");
    init.emplace(n, std::make_shared<Nd>(std::move(a)));
    return n;
}

Str Build::op(const Str& t, Strs inp, const Str& y, Atts a, const Str& domain) {
    Node n;
    n.op = t; n.domain = domain; n.attr = std::move(a); n.inp = std::move(inp);
    Str o = y;
    if (o.empty()) { for (char c : t) o += char(std::tolower(c)); o = name(o); }
    n.out = {o};
    n.name = o + "_n";
    out.push_back(std::move(n));
    return o;
}

Str Build::conv(const Str& x, const Nd& W, const Vec* b, Atts a, const Str& y) {
    Strs I{x, cst(W)};
    if (b) I.push_back(cst(arr({i64(b->size())}, *b)));
    bool have = false;
    for (auto& q : a) have |= q.first == "kernel_shape";
    if (!have) a.push_back({"kernel_shape", aii(Ints(W.d.begin() + 2, W.d.end()))});
    return op("Conv", I, y, a);
}

Str Build::point(const Str& x, const Mat& W, Vec b, const Str& y, Atts a) {
    if (b.size() == 1 && W.r != 1) b.assign(size_t(W.r), b[0]);
    return conv(x, arr({W.r, W.c, 1, 1}, W.v), b.empty() ? nullptr : &b, std::move(a), y);
}

Str Build::deep(const Str& x, i64 c, const Mat& K, const Str& y, Atts a) {
    a.push_back({"group", ai(c)});
    return conv(x, bcast(arr({1, 1, K.r, K.c}, K.v), {c, 1, K.r, K.c}), nullptr, std::move(a), y);
}

void prune(Graph& g, std::vector<Node>& out, const std::map<Str, Cst>& init) {
    std::set<Str> need;
    for (auto& o : g.out) need.insert(o.name);
    std::vector<Node> keep;
    for (size_t i = out.size(); i--;) {
        bool use = false;
        for (auto& t : out[i].out) use |= need.count(t) > 0;
        if (!use) continue;
        need.insert(out[i].inp.begin(), out[i].inp.end());
        keep.push_back(std::move(out[i]));
    }
    std::reverse(keep.begin(), keep.end());
    std::set<Str> made;
    for (auto& n : keep) made.insert(n.out.begin(), n.out.end());
    std::map<Str, Cst> C;
    for (auto& [k, a] : init) if (need.count(k) && !made.count(k)) C.emplace(k, a);
    g.nodes = std::move(keep);
    g.init = std::move(C);
}

}  // namespace oq
