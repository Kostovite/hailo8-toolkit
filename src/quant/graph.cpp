// graph.cpp: ONNX nodes -> chip layers.  Every chain or tree of elementwise nodes that depends on one tensor only becomes ONE function of one number (Act).
// The same steps in the same order as graph.py; see there for the reasons.
#include "graph.hpp"
#include "num.hpp"
#include <list>
#include <set>

namespace oq {
namespace {

enum Code { RELU, LEAKY, CLIP, SIGMOID, TANH, HSIG, HSWISH, ELU, SOFTPLUS, SOFTSIGN, GELU, GELUT, MISH, ERF, EXP, SQRT, NEG, ABS, ADD, SUB, MUL, DIV, MIN, MAX, POW, SAME, CURVE };
const std::map<Str, int> CODE = {{"Relu", RELU}, {"LeakyRelu", LEAKY}, {"PRelu", LEAKY}, {"Clip", CLIP}, {"Sigmoid", SIGMOID}, {"Tanh", TANH}, {"HardSigmoid", HSIG}, {"HardSwish", HSWISH}, {"Elu", ELU}, {"Softplus", SOFTPLUS}, {"Softsign", SOFTSIGN},
    {"Gelu", GELU}, {"Mish", MISH}, {"Erf", ERF}, {"Exp", EXP}, {"Sqrt", SQRT}, {"Neg", NEG}, {"Abs", ABS}, {"Add", ADD}, {"Sub", SUB}, {"Mul", MUL}, {"Div", DIV}, {"Min", MIN}, {"Max", MAX}, {"Pow", POW}, {"Curve", CURVE}, {"Identity", SAME}};

double erf_(double x) {  // the same series and continued fraction as graph.py
    const double a = std::fabs(x);
    double y;
    if (a < 2.5) {
        double t = a, s = a;
        for (int n = 1; n < 70; n++) { t = -t * a * a / n; s += t / (2 * n + 1); }
        y = 2 / std::sqrt(M_PI) * s;
    } else {
        const double q = std::min(std::max(a, 2.), 26.);
        double f = q;
        for (int n = 80; n > 0; n--) f = q + n / 2. / f;
        y = 1 - std::exp(-q * q) / (std::sqrt(M_PI) * f);
    }
    return x > 0 ? y : x < 0 ? -y : 0;
}

double logaddexp0(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

double eval(int code, double a, double b, double c, double p, double q) {
    switch (code) {
    case RELU: return std::max(a, 0.);
    case LEAKY: return a < 0 ? a * p : a;
    case CLIP: return std::min(std::max(a, b), c);
    case SIGMOID: return 1 / (1 + std::exp(-clip(a, -500, 500)));
    case TANH: return std::tanh(a);
    case HSIG: return clip(a * p + q, 0, 1);
    case HSWISH: return a * clip(a / 6 + .5, 0, 1);
    case ELU: return a > 0 ? a : p * std::expm1(std::min(a, 0.));
    case SOFTPLUS: return logaddexp0(a);
    case SOFTSIGN: return a / (1 + std::fabs(a));
    case GELU: return .5 * a * (1 + erf_(a / std::sqrt(2.)));
    case GELUT: return .5 * a * (1 + std::tanh(std::sqrt(2 / M_PI) * (a + .044715 * (a * a * a))));
    case MISH: return a * std::tanh(logaddexp0(a));
    case ERF: return erf_(a);
    case EXP: return std::exp(std::min(a, 700.));
    case SQRT: return std::sqrt(std::max(a, 0.));
    case NEG: return -a;
    case ABS: return std::fabs(a);
    case ADD: return a + b;
    case SUB: return a - b;
    case MUL: return a * b;
    case DIV: return a / b;
    case MIN: return std::min(a, b);
    case MAX: return std::max(a, b);
    case POW: return b == 2 ? a * a : b == .5 ? std::sqrt(a) : std::pow(a, b);
    default: return a;
    }
}

struct Size { i64 c = 0, h = 0, w = 0; bool operator==(const Size& o) const { return c == o.c && h == o.h && w == o.w; } };

struct View {  // a tensor that is a view of a map as heads x features x tokens, or a product of such views
    Str t;
    i64 at = 0, g = 0, f = 0, n = 1;
    bool tr = false, soft = false;
    double mul = 1;
    Ints shape;
    std::shared_ptr<View> q, k, att, v;
};

struct Norm { i64 groups; double eps; Vec ga, be; Str out; std::vector<Node*> ids; };

struct Builder {
    std::map<Str, Nd> C;
    std::map<Str, Size> sh;
    std::map<Str, Str> made;
    std::map<Str, View> V;
    std::map<std::pair<Str, i64>, Str> tok;
    std::list<Layer> N;
    std::map<Str, int> cnt;
    std::vector<Node*> nodes;
    std::vector<Str> outs;

    bool known(const Str& t) const { return C.count(t) > 0; }
    bool out(const Str& t) const { return std::find(outs.begin(), outs.end(), t) != outs.end(); }
    std::vector<Node*> use(const Str& t) const {
        std::vector<Node*> r;
        for (auto n : nodes) if (std::find(n->inp.begin(), n->inp.end(), t) != n->inp.end()) r.push_back(n);
        return r;
    }
    Layer& layer(const Str& k) { for (auto& x : N) if (x.name == k) return x; throw std::runtime_error("no layer " + k); }
    const Vec& val(const Str& t) const { return C.at(t).v; }
    bool scalar(const Str& t) const { return known(t) && C.at(t).size() == 1; }

    Layer& add(Str op, Str t, std::vector<Str> inp, i64 h, i64 w, i64 c, i64 ho, i64 wo, i64 o) {
        N.emplace_back();
        Layer& x = N.back();
        x.name = op + str(++cnt[op]);
        x.op = op;
        x.t = t;
        x.inp = std::move(inp);
        x.h = h; x.w = w; x.c = c; x.ho = ho; x.wo = wo; x.o = o;
        made[t] = x.name;
        sh[t] = {o, ho, wo};
        return x;
    }

    // ---- functions of one number
    std::pair<std::vector<Node*>, Str> region(const Str& x) const {  // largest group of elementwise nodes that depends on x only and leaves through one tensor
        std::set<Str> S{x};
        std::vector<Node*> R;
        std::pair<std::vector<Node*>, Str> best;
        for (auto n : nodes) {
            if (n->done || !CODE.count(n->op)) continue;
            bool any = false, all = true;
            for (auto& i : n->inp) { any |= S.count(i) > 0; all &= S.count(i) || scalar(i) || i.empty(); }
            if (!any || !all) continue;
            R.push_back(n);
            S.insert(n->out[0]);
            const Str y = n->out[0];
            std::set<Str> need{y};
            std::vector<Node*> K;
            for (auto q = R.rbegin(); q != R.rend(); ++q)
                if (need.count((*q)->out[0])) { K.push_back(*q); for (auto& i : (*q)->inp) if (S.count(i)) need.insert(i); }
            std::reverse(K.begin(), K.end());
            bool ok = true;
            for (auto q : K) {
                if (q->out[0] == y) continue;
                ok &= !out(q->out[0]);
                for (auto u : use(q->out[0])) ok &= std::find(K.begin(), K.end(), u) != K.end();
            }
            if (ok) best = {K, y};
        }
        return best;
    }
    bool lone(const Str& x, const std::vector<Node*>& R) const {
        if (out(x)) return false;
        for (auto u : use(x)) if (std::find(R.begin(), R.end(), u) == R.end()) return false;
        return true;
    }
    static std::shared_ptr<Act> function(const std::vector<Node*>& R, const Str& x, const std::map<Str, Nd>& C) {
        auto f = std::make_shared<Act>();
        std::map<Str, int> slot{{x, 0}};
        f->constant.push_back(0);
        for (auto n : R) for (auto& i : n->inp) if (C.count(i) && !slot.count(i)) { slot[i] = int(f->constant.size()); f->constant.push_back(C.at(i).v[0]); }
        int next = int(f->constant.size());
        for (auto n : R) {
            Act::Step s{CODE.at(n->op), -1, -1, -1, 0, 0};
            auto at = [&](size_t j) { return j < n->inp.size() && !n->inp[j].empty() ? slot.at(n->inp[j]) : -1; };
            s.a = at(0); s.b = at(1); s.c = at(2);
            auto cst = [&](double v) { return v; };
            if (n->op == "LeakyRelu") s.p = n->real("alpha", .01);
            if (n->op == "PRelu") { s.p = f->constant[size_t(s.b)]; s.b = -1; }
            if (n->op == "HardSigmoid") { s.p = cst(n->real("alpha", .2)); s.q = n->real("beta", .5); }
            if (n->op == "Elu") s.p = n->real("alpha", 1.);
            if (n->op == "Clip") { s.p = n->real("min", -INF); s.q = n->real("max", INF); }
            if (n->op == "Gelu" && n->text("approximate", "none") == "tanh") s.code = GELUT;
            if (n->op == "Curve") { const Attr *u = n->get("xs"), *v = n->get("ys"); if (!u || !v || u->fs.size() < 2 || u->fs.size() != v->fs.size()) throw Unsupported("node " + n->name + ": table"); s.p = double(f->tables.size()); f->tables.push_back({u->fs, v->fs}); }
            f->steps.push_back(s);
            slot[n->out[0]] = next++;
            Str l = n->op;
            for (auto& ch : l) ch = char(std::tolower(ch));
            f->name += (f->name.empty() ? "" : "+") + l;
        }
        homog(*f);
        return f;
    }
    static void homog(Act& f) {
        f.homog = true;
        for (int sg = -1; sg < 2; sg += 2)
            for (int j = 0; j < 200; j++) {
                const double z = sg * std::pow(10., -6 + 9. * j / 199), a = f(2 * z), b = 2 * f(z);
                if (!(a == b || std::fabs(a - b) <= 1e-9 * std::fabs(b))) { f.homog = false; return; }
            }
    }
    void attach(Layer& x, const Str& t, const std::vector<Node*>& R) {
        x.act = function(R, t, C);
        for (auto n : R) n->done = true;
    }

    // ---- layers
    void finish(Layer& x, Str t) {  // layer x computes tensor t: fold scales, offsets and the activation behind it
        while (x.op == "conv" || x.op == "dw") {
            auto u = use(t);
            if (u.size() != 1 || out(t)) break;
            Node* n = u[0];
            if (n->op == "BatchNormalization") {
                const Vec &g = val(n->inp[1]), &be = val(n->inp[2]), &mu = val(n->inp[3]), &va = val(n->inp[4]);
                const double eps = n->real("epsilon", 1e-5);
                Vec f(size_t(x.o));
                for (size_t j = 0; j < f.size(); j++) { f[j] = g[j] / std::sqrt(va[j] + eps); x.b[j] = (x.b[j] - mu[j]) * f[j] + be[j]; }
                for (size_t j = 0; j < x.W.size(); j++) x.W[j] *= f[j % f.size()];
            } else if (n->op == "Mul" || n->op == "Add" || n->op == "Sub" || n->op == "Div") {
                std::vector<Str> k;
                for (auto& i : n->inp) if (known(i)) k.push_back(i);
                if (k.size() != 1) break;
                const Nd& a = C.at(k[0]);
                if ((a.size() != 1 && a.size() != x.o) || (a.size() > 1 && (a.d.size() < 3 || a.dim(-3) != x.o)) || ((n->op == "Sub" || n->op == "Div") && known(n->inp[0]))) break;
                const size_t o = size_t(x.o);
                Vec v(o);
                for (size_t j = 0; j < o; j++) { v[j] = a.v[a.size() == 1 ? 0 : j]; if (n->op == "Div") v[j] = 1 / v[j]; }
                if (n->op == "Mul" || n->op == "Div") {
                    for (size_t j = 0; j < o; j++) x.b[j] *= v[j];
                    for (size_t j = 0; j < x.W.size(); j++) x.W[j] *= v[j % o];
                } else for (size_t j = 0; j < o; j++) x.b[j] += n->op == "Add" ? v[j] : -v[j];
            } else break;
            n->done = true;
            t = n->out[0];
        }
        if (x.op == "conv" || x.op == "dw" || x.op == "ew_add") {
            auto r = region(t);
            if (!r.first.empty() && lone(t, r.first)) { attach(x, t, r.first); t = r.second; }
        }
        x.t = t;
        made[t] = x.name;
        sh[t] = {x.o, x.ho, x.wo};
    }
    static void weights(Layer& x, i64 k, i64 ci, Vec W, Vec b) { x.k = k; x.ci = ci; x.W = std::move(W); x.b = std::move(b); }
    static Vec eye(i64 c, const Ints& p = {}) {
        Vec W(size_t(c * c));
        for (i64 j = 0; j < c; j++) W[size_t((p.empty() ? j : p[size_t(j)]) * c + j)] = 1;
        return W;
    }
    Layer& ident(const Str& t, const Ints& p = {}) {
        const Size z = sh[t];
        Layer& x = add("conv", t, {made[t]}, z.h, z.w, z.c, z.h, z.w, z.c);
        weights(x, 1, z.c, eye(z.c, p), Vec(size_t(z.c)));
        return x;
    }
    Str permuted(const Str& t, const Ints& p) {
        Layer& x = layer(made[t]);
        bool same = true;
        for (size_t j = 0; j < p.size(); j++) same &= p[j] == i64(j);
        if (same && (x.op == "conv" || x.op == "dw")) return x.name;
        if (x.op == "conv" && x.groups == 1 && x.t == t && !out(t) && use(t).size() == 1) {
            const Vec W = x.W, b = x.b;
            const size_t o = size_t(x.o);
            for (size_t j = 0; j < W.size(); j++) x.W[j] = W[j - j % o + size_t(p[j % o])];
            for (size_t j = 0; j < o; j++) x.b[j] = b[size_t(p[j])];
            return x.name;
        }
        const Str k = made[t];
        const Str q = ident(t, p).name;
        made[t] = k;
        return q;
    }
    struct Square { Vec W; i64 k = 0, d = 1; };
    static Square odd(const Vec& W, i64 kh, i64 kw, i64 m, i64 pt, i64 pl, i64 dh, i64 dw, i64 h, i64 w, i64 ho, i64 wo, i64 s) {  // m = numbers per tap
        if (ho != (h - 1) / s + 1 || wo != (w - 1) / s + 1) return {};
        if (kh == kw && kh % 2 && pt == pl && pt == dh * (kh / 2) && dh == dw) return {W, kh, dh};
        const i64 p = std::max({pt, dh * (kh - 1) - pt, pl, dw * (kw - 1) - pl}), n = 2 * p + 1;
        if (n > std::max(kh, kw) + 2 && s == 1 && dh == dw && kh == kw) return {};  // few taps far apart: the kernel as it is with its own border (short program)
        Square q{Vec(size_t(n * n * m)), n, 1};
        for (i64 a = 0; a < kh; a++)
            for (i64 b = 0; b < kw; b++) std::copy_n(W.begin() + (a * kw + b) * m, m, q.W.begin() + ((p - pt + a * dh) * n + p - pl + b * dw) * m);
        return q;
    }
    Layer& unshuffle(const Str& t, const Str& y, i64 b) {
        const Size z = sh[t];
        Layer& x = add("s2d", y, {made[t]}, z.h, z.w, z.c, z.h / b, z.w / b, z.c * b * b);
        x.s = b;
        return x;
    }
    void shuffled(Str k, const Str& t, i64 b) {
        for (; b > 1; b /= 2) {
            const Layer x = layer(k);
            Layer& q = add("d2s", b == 2 ? t : t + "/" + str(b), {k}, x.ho, x.wo, x.o, 2 * x.ho, 2 * x.wo, x.o / 4);
            q.s = 2;
            k = q.name;
        }
    }
    static std::vector<std::pair<i64, i64>> phases(i64 b) {
        int n = 0;
        while ((i64(1) << n) < b) n++;
        std::vector<std::pair<i64, i64>> P(size_t(b * b));
        for (i64 y = 0; y < b; y++)
            for (i64 x = 0; x < b; x++) {
                i64 k = 0;
                for (int i = 0; i < n; i++) k += ((y >> i & 1) * 2 + (x >> i & 1)) << 2 * (n - 1 - i);
                P[size_t(k)] = {y, x};
            }
        return P;
    }
    static Vec halve(i64 c) {  // mean of 2 x 2 pixels as a 3 x 3 depthwise layer whose first row and column are zero
        Vec W(size_t(9 * c));
        for (int a = 1; a < 3; a++) for (int b = 1; b < 3; b++) std::fill_n(W.begin() + (a * 3 + b) * c, c, .25);
        return W;
    }
    Layer& pool(const Str& y, const Str& k, i64 h, i64 w, i64 c) {
        Layer& x = add("dw", y, {k}, h, w, c, h / 2, w / 2, c);
        weights(x, 3, 1, halve(c), Vec(size_t(c)));
        x.s = 2;
        x.groups = c;
        return x;
    }
    Layer& gap(const Str& t, const Str& y) {
        Size z = sh[t];
        Str k = made[t];
        while (z.h * z.w > 16000 && z.h % 2 == 0 && z.w % 2 == 0) {
            k = pool(y + "/" + str(z.h), k, z.h, z.w, z.c).name;
            z.h /= 2;
            z.w /= 2;
        }
        return add("gap", y, {k}, z.h, z.w, z.c, 1, 1, z.c);
    }
    Str full(const Str& t, i64 h, i64 w) {
        const Size z = sh[t];
        if (z.h == h && z.w == w) return made[t];
        const Str u = t + "/" + str(h) + "x" + str(w);
        if (!made.count(u)) add("bcast", u, {made[t]}, 1, 1, z.c, h, w, z.c);
        return made[u];
    }
    static bool pow2(i64 b) { return b > 1 && (b & (b - 1)) == 0; }

    // ---- attention
    bool attention(Node& n) {
        const Str& op = n.op;
        const Str y = n.out[0];
        std::vector<Str> i;
        for (auto& a : n.inp) if (!a.empty() && !known(a)) i.push_back(a);
        const Str a = i[0];
        std::vector<const Nd*> num;
        for (size_t j = 1; j < n.inp.size(); j++) if (known(n.inp[j])) num.push_back(&C.at(n.inp[j]));
        if (op == "Reshape" && sh.count(a) && num.size() == 1) {
            const Size z = sh[a];
            Ints d;
            for (double v : num[0]->v) d.push_back(i64(v));
            const i64 dims[4] = {1, z.c, z.h, z.w};
            for (size_t j = 0; j < d.size() && j < 4; j++) if (d[j] == 0) d[j] = dims[j];
            i64 p = 1;
            for (i64 q : d) p *= q;
            for (auto& q : d) if (q == -1) q = p ? z.c * z.h * z.w / -p : 0;
            const i64 T = z.h * z.w;
            if (d.size() == 4 && d[1] * d[2] == z.c && d[3] == T && T > 1 && !(d[1] == z.c && d[2] == z.h && d[3] == z.w)) { View v; v.t = a; v.g = d[1]; v.f = d[2]; v.shape = d; V[y] = v; }
            else if (d.size() == 5 && d[1] * d[2] * d[3] == z.c && d[4] == T && T > 1) { View v; v.t = a; v.g = d[2]; v.f = d[3]; v.n = d[1]; v.shape = d; V[y] = v; }
            return V.count(y) > 0;
        }
        if (!V.count(a)) return false;
        const View v = V[a];
        const bool plain = !v.q && !v.att;
        if (op == "Shape") {
            Nd s;
            s.isint = true;
            for (i64 q : v.shape) s.v.push_back(double(q));
            s.d = {i64(s.v.size())};
            C[y] = s;
        } else if (v.n > 1 && op == "Split" && n.num("axis", 0) == 1 && i64(n.out.size()) == v.n) {
            for (size_t j = 0; j < n.out.size(); j++) { View u = v; u.at += i64(j) * v.g * v.f; u.n = 1; u.shape[1] = 1; V[n.out[j]] = u; }
        } else if (v.n > 1 && op == "Gather" && n.num("axis", 0) == 1 && num.at(0)->size() == 1) {
            View u = v;
            u.at += i64(num[0]->v[0]) * v.g * v.f;
            u.n = 1;
            u.shape.erase(u.shape.begin() + 1);
            V[y] = u;
        } else if (op == "Squeeze" && v.n == 1 && v.shape.size() == 5) {
            View u = v;
            u.shape.erase(u.shape.begin() + 1);
            V[y] = u;
        } else if (op == "Transpose" && n.ints("perm") == Ints{0, 1, 3, 2}) {
            View u = v;
            u.tr = !u.tr;
            std::swap(u.shape[2], u.shape[3]);
            V[y] = u;
        } else if ((op == "Mul" || op == "Div") && num.size() == 1 && num[0]->size() == 1 && !v.soft) {
            View u = v;
            const double f = num[0]->v[0];
            u.mul *= op == "Mul" ? f : 1 / f;
            V[y] = u;
        } else if (op == "Softmax" && (n.num("axis", -1) == -1 || n.num("axis", -1) == 3) && v.q && !v.tr) {
            View u = v;
            u.soft = true;
            V[y] = u;
        } else if (op == "MatMul" && i.size() == 2 && V.count(i[1])) {
            const View p = v, q = V[i[1]];
            const bool pp = plain, qp = !q.q && !q.att;
            if (pp && qp && p.tr && !q.tr && p.g == q.g && p.f == q.f) {
                View u;
                u.q = std::make_shared<View>(p);
                u.k = std::make_shared<View>(q);
                u.g = p.g; u.f = p.f;
                u.mul = p.mul * q.mul;
                u.shape = {1, p.g, p.shape[2], q.shape[3]};
                V[y] = u;
            } else if ((q.soft && q.tr && pp && !p.tr) || (p.soft && !p.tr && qp && q.tr)) {
                const View &s = q.soft ? q : p, &m = q.soft ? p : q;
                View u;
                u.att = std::make_shared<View>(s);
                u.v = std::make_shared<View>(m);
                u.g = m.g; u.f = m.f;
                u.tr = p.soft;
                u.mul = m.mul;
                const i64 T = s.shape[q.soft ? 3 : 2];
                u.shape = p.soft ? Ints{1, m.g, T, m.f} : Ints{1, m.g, m.f, T};
                V[y] = u;
            } else return false;
        } else if (op == "Reshape" && v.att && !v.tr) {
            const View q = *v.att->q, k = *v.att->k, u = *v.v;
            const i64 c = v.g * v.f;
            const Size z = sh[q.t], z2 = sh[k.t], z3 = sh[u.t];
            Ints d;
            for (double e : num.at(0)->v) d.push_back(i64(e));
            if (z.h != z2.h || z.w != z2.w || z.h != z3.h || z.w != z3.w || Ints(d.begin() + 1, d.end()) != Ints{c, z.h, z.w} || v.mul != 1) return false;
            attend(y, q, k, u, v.att->mul, z.h, z.w);
        } else return false;
        return true;
    }
    Str tokens(const Str& k, i64 h, i64 w, i64 ho, i64 wo, const Str& t) {
        auto key = std::make_pair(k, ho);
        if (!tok.count(key)) { const i64 o = layer(k).o; tok[key] = add("tokens", t, {k}, h, w, o, ho, wo, o).name; }
        return tok[key];
    }
    Layer& features(const Str& y, const View& z, i64 h, i64 w, bool flat, const Mat& W0, bool sign) {
        const Layer x = layer(made[z.t]);
        const i64 o = W0.c, m = W0.r;
        const bool direct = x.op == "conv" && x.k == 1 && x.s == 1 && x.groups == 1 && !x.act;
        Str k = direct ? x.inp[0] : x.name;
        const i64 c = direct ? x.c : x.o;
        Vec W(size_t(c * o)), b(static_cast<size_t>(o));
        for (i64 j = 0; j < m; j++)
            for (i64 e = 0; e < o; e++) {
                const double f = W0[j][e];
                if (f == 0) continue;
                if (!direct) { W[size_t((z.at + j) * o + e)] += f; continue; }
                for (i64 a = 0; a < c; a++) W[size_t(a * o + e)] += x.W[size_t(a * x.o + z.at + j)] * f;
                b[size_t(e)] += x.b[size_t(z.at + j)] * f;
            }
        if (flat) { k = tokens(k, h, w, 1, h * w, layer(k).t + "/tokens"); w = h * w; h = 1; }
        Layer& q = add("conv", y, {k}, h, w, c, h, w, o);
        weights(q, 1, c, W, b);
        q.sign = sign;
        return q;
    }
    void attend(const Str& y, const View& q, const View& k, const View& v, double mul, i64 h, i64 w) {
        const i64 g = q.g, f = q.f, T = h * w, f8 = (v.f + 7) / 8 * 8, c = g * f8, o = g * v.f;  // the unit takes whole groups of 8 features per head
        Mat S(g * f, g * 2 * f), K(g * f, g * (2 * f + 1)), E(o, c);
        for (i64 j = 0; j < g; j++)
            for (i64 a = 0; a < f; a++) {
                S[j * f + a][j * 2 * f + a] = K[j * f + a][j * (2 * f + 1) + a] = 1;
                S[j * f + a][j * 2 * f + f + a] = K[j * f + a][j * (2 * f + 1) + f + a] = -1;
            }
        for (i64 j = 0; j < o; j++) E[j][j / v.f * f8 + j % v.f] = 1;
        Layer& Q = features(y + "/q", q, h, w, false, S, false);
        Node relu;
        relu.op = "Relu";
        relu.inp = {"x"};
        relu.out = {"y"};
        Q.act = function({&relu}, "x", {});
        std::vector<Str> I{tokens(Q.name, h, w, 1, T, y + "/q/tokens")};
        I.push_back(features(y + "/k", k, h, w, true, K, true).name);
        I.push_back(features(y + "/v", v, h, w, true, E, true).name);
        Layer& x = add("attn", y + "/attn", I, 1, T, g * 2 * f, 1, T, c);
        x.groups = g;
        x.mul = mul;
        const Str t = add("tokens", f8 == v.f ? y : y + "/all", {x.name}, 1, T, c, h, w, c).name;
        if (f8 == v.f) return;
        Vec W(size_t(c * o));
        for (i64 j = 0; j < o; j++) W[size_t((j / v.f * f8 + j % v.f) * o + j)] = 1;
        weights(add("conv", y, {t}, h, w, c, h, w, o), 1, c, W, Vec(size_t(o)));
    }

    // ---- norms
    Node* one_use(const Str& t, const char* op) const { auto u = use(t); return u.size() == 1 && u[0]->op == op ? u[0] : nullptr; }
    Str affine(Str t, i64 c, std::vector<Node*>& ids, Vec& ga, Vec& be) const {
        ga.assign(size_t(c), 1);
        be.assign(size_t(c), 0);
        for (int j = 0; j < 2; j++) {
            Node* u = one_use(t, j ? "Add" : "Mul");
            std::vector<Str> k;
            if (u) for (auto& a : u->inp) if (known(a)) k.push_back(a);
            if (k.size() == 1 && C.at(k[0]).size() == c) { (j ? be : ga) = val(k[0]); t = u->out[0]; ids.push_back(u); }
        }
        return t;
    }
    bool layer_norm(Node& n, Norm& r) const {
        if (n.ints("perm") != Ints{0, 2, 3, 1}) return false;
        Str t = n.out[0];
        const i64 c = sh.at(n.inp[0]).c;
        auto u = use(t);
        r.ids = {&n};
        r.groups = 0;
        auto last = [&](Node* q) {
            if (!q || q->op != "ReduceMean") return false;
            Ints a = q->ints("axes");
            if (a.empty()) for (double e : val(q->inp.at(1))) a.push_back(i64(e));
            return a == Ints{-1} || a == Ints{3};
        };
        if (u.size() == 1 && u[0]->op == "LayerNormalization" && (u[0]->num("axis", -1) == -1 || u[0]->num("axis", -1) == 3)) {
            Node* q = u[0];
            r.ids.push_back(q);
            r.eps = q->real("epsilon", 1e-5);
            r.ga = val(q->inp[1]);
            r.be = q->inp.size() > 2 ? val(q->inp[2]) : Vec(size_t(c));
            t = q->out[0];
        } else {
            Node *m = nullptr, *s = nullptr, *v = nullptr;
            for (auto q : u) { if (!m && last(q)) m = q; if (!s && q->op == "Sub") s = q; }
            if (u.size() != 2 || !m || !s || s->inp != std::vector<Str>{t, m->out[0]}) return false;
            for (auto q : use(s->out[0])) if (!v && q->op == "Pow") v = q;
            Node* m2 = v ? one_use(v->out[0], "ReduceMean") : nullptr;
            Node* a = last(m2) ? one_use(m2->out[0], "Add") : nullptr;
            Node* e = a ? one_use(a->out[0], "Sqrt") : nullptr;
            Node* d = e ? one_use(e->out[0], "Div") : nullptr;
            if (!d || d->inp != std::vector<Str>{s->out[0], e->out[0]} || val(v->inp[1])[0] != 2) return false;
            for (auto& b : a->inp) if (known(b)) { r.eps = val(b)[0]; break; }
            for (auto q : {m, s, v, m2, a, e, d}) r.ids.push_back(q);
            t = affine(d->out[0], c, r.ids, r.ga, r.be);
        }
        Node* e = one_use(t, "Transpose");
        if (!e || e->ints("perm") != Ints{0, 3, 1, 2}) return false;
        r.ids.push_back(e);
        r.out = e->out[0];
        return true;
    }
    bool group_norm(Node& n, Norm& r) const {
        const i64 c = sh.at(n.inp[0]).c;
        r.ids = {&n};
        Node* q = &n;
        Str t = n.out[0];
        if (n.op == "Reshape") {
            q = one_use(n.out[0], "InstanceNormalization");
            Vec d;
            if (known(n.inp[1])) d = val(n.inp[1]);
            Node* e = q ? one_use(q->out[0], "Reshape") : nullptr;
            if (!e || d.size() != 3 || c % i64(d[1])) return false;
            r.groups = i64(d[1]);
            t = e->out[0];
            r.ids.push_back(q);
            r.ids.push_back(e);
        } else r.groups = n.op[0] == 'I' ? c : n.num("num_groups", 1);
        const Vec &g1 = val(q->inp[1]), &b1 = val(q->inp[2]);
        r.eps = q->real("epsilon", 1e-5);
        r.out = affine(t, c, r.ids, r.ga, r.be);
        for (size_t j = 0; j < size_t(c); j++) {
            const double g = g1[j / (size_t(c) / g1.size())], b = b1[j / (size_t(c) / b1.size())];
            r.be[j] = b * r.ga[j] + r.be[j];
            r.ga[j] = g * r.ga[j];
        }
        return true;
    }
    void normalise(const Str& t, const Norm& r) {
        const Str& y = r.out;
        const Size z = sh[t];
        const i64 c = z.c, h = z.h, w = z.w, g = std::max<i64>(r.groups, 1), f = c / g;
        Mat M(c, c);
        for (i64 i = 0; i < c; i++) for (i64 j = i / f * f; j < i / f * f + f; j++) M[i][j] = double(g) / double(c);
        auto point = [&](const Str& name, const Str& k, i64 hh, i64 ww, Vec W, Vec b) -> Layer& {
            Layer& q = add("conv", name, {k}, hh, ww, c, hh, ww, c);
            weights(q, 1, c, std::move(W), std::move(b));
            return q;
        };
        Vec I = eye(c);
        for (size_t j = 0; j < I.size(); j++) I[j] -= M.v[j];
        Layer& x = layer(made[t]);
        Str d;
        bool sole = x.op == "conv" && !x.act && x.t == t && !out(t);
        for (auto u : use(t)) sole &= std::find(r.ids.begin(), r.ids.end(), u) != r.ids.end();
        if (r.groups) {
            gap(t, y + "/m");
            Vec m = M.v;
            for (auto& e : m) e = -e;
            point(y + "/-m", made[y + "/m"], 1, 1, m, Vec(size_t(c)));
            const std::vector<Str> in{made[t], full(y + "/-m", h, w)};
            d = add("ew_add", y + "/d", in, h, w, c, h, w, c).name;
        } else if (sole) {
            auto times = [&](const Vec& A) {
                Vec o(A.size());
                for (size_t i = 0; i < A.size() / size_t(c); i++)
                    for (i64 a = 0; a < c; a++) for (i64 e = 0; e < c; e++) o[i * size_t(c) + size_t(e)] += A[i * size_t(c) + size_t(a)] * I[size_t(a * c + e)];
                return o;
            };
            x.W = times(x.W);
            x.b = times(x.b);
            d = x.name;
        } else d = point(y + "/d", made[t], h, w, I, Vec(size_t(c))).name;
        Str s = add("mul", y + "/s", {d, d}, h, w, c, h, w, c).name;
        if (r.groups) s = gap(y + "/s", y + "/v").name;
        Layer& q = point(y + "/r", s, r.groups ? 1 : h, r.groups ? 1 : w, M.v, Vec(size_t(c), r.eps));
        Node a, b;
        a.op = "Max"; a.inp = {"x", "lo"}; a.out = {"u"};
        b.op = "Pow"; b.inp = {"u", "p"}; b.out = {"y"};
        Nd lo, p;
        lo.v = {r.eps};
        p.v = {-.5};
        q.act = function({&a, &b}, "x", {{"lo", lo}, {"p", p}});
        const std::vector<Str> in{d, full(y + "/r", h, w)};
        const Str zz = add("mul", y + "/z", in, h, w, c, h, w, c).name;
        Vec G(size_t(c * c));
        for (i64 j = 0; j < c; j++) G[size_t(j * c + j)] = r.ga[size_t(j)];
        finish(point(y, zz, h, w, G, r.be), y);
    }

    // ---- constants
    bool constant(const Node& n, Nd& o) const {
        std::vector<const Nd*> v;
        for (auto& a : n.inp) v.push_back(known(a) ? &C.at(a) : nullptr);
        const Str& op = n.op;
        auto flat = [&](const Nd& a) { o = a; o.d = {a.size()}; return true; };
        if (CODE.count(op)) {
            const Nd* big = v.at(0);
            if (op == "Curve") { o = *big; for (auto& e : o.v) e = interp(e, n.get("xs")->fs, n.get("ys")->fs); return true; }
            for (auto a : v) if (a && a->size() > big->size()) big = a;
            o = *big;
            Act::Step s{CODE.at(op), 0, 0, 0, n.real("alpha", op == "LeakyRelu" ? .01 : op == "HardSigmoid" ? .2 : 1.), n.real("beta", .5)};
            const double lo = op == "Clip" ? n.real("min", -INF) : 0, hi = op == "Clip" ? n.real("max", INF) : 0;
            for (size_t j = 0; j < o.v.size(); j++) {
                auto g = [&](size_t k, double d) { return k < v.size() && v[k] ? v[k]->v[v[k]->size() == 1 ? 0 : j % v[k]->v.size()] : d; };
                o.v[j] = eval(s.code, g(0, 0), g(1, lo), g(2, hi), op == "PRelu" ? g(1, 0) : s.p, s.q);
            }
            return true;
        }
        if (op == "Cast") { o = *v.at(0); return true; }
        if (op == "Slice" && v.at(0)->d.size() == 1) {
            const i64 L = v[0]->size(), st = v.size() > 4 && v[4] ? i64(v[4]->v[0]) : 1;
            auto lim = [&](double e) { e = e < 0 ? e + double(L) : e; return i64(clip(e, 0, double(L))); };
            if (st != 1) return false;
            const i64 a = lim(v.at(1)->v[0]), b = std::max(a, lim(v.at(2)->v[0]));
            o.v.assign(v[0]->v.begin() + a, v[0]->v.begin() + b);
            o.d = {b - a};
            o.isint = v[0]->isint;
            return true;
        }
        if (op == "Gather" && v.at(0)->d.size() == 1) {
            o.d = v.at(1)->d;
            for (double e : v[1]->v) o.v.push_back(v[0]->v.at(size_t(e < 0 ? e + double(v[0]->size()) : e)));
            return true;
        }
        if (op == "Concat") { for (auto a : v) o.v.insert(o.v.end(), a->v.begin(), a->v.end()); o.d = {o.size()}; return true; }
        if (op == "Unsqueeze" || op == "Squeeze" || op == "Reshape") return flat(*v.at(0));
        return false;
    }

    // ---- three nodes: reshape, transpose, reshape
    struct Three { bool ok = false; Ints d, perm; Str out; Node *u = nullptr, *v = nullptr; };
    Three three(const Node& n, size_t rank) const {
        Three r;
        auto u = use(n.out[0]);
        auto v = u.size() == 1 && u[0]->op == "Transpose" ? use(u[0]->out[0]) : std::vector<Node*>{};
        if (n.inp.size() > 1 && known(n.inp[1])) for (double e : val(n.inp[1])) r.d.push_back(i64(e));
        if (v.size() == 1 && v[0]->op == "Reshape" && r.d.size() == rank) { r.ok = true; r.perm = u[0]->ints("perm"); r.out = v[0]->out[0]; r.u = u[0]; r.v = v[0]; }
        return r;
    }
    i64 blocks(const Node& n, Three& q, Str& order) const {
        q = three(n, 6);
        const Size z = sh.at(n.inp[0]);
        if (!q.ok || q.d[3] < 1) return 0;
        const i64 b = q.d[3];
        if (Ints(q.d.begin() + 1, q.d.end()) != Ints{z.c, z.h / b, b, z.w / b, b}) return 0;
        order = q.perm == Ints{0, 1, 3, 5, 2, 4} ? "crd" : q.perm == Ints{0, 3, 5, 1, 2, 4} ? "dcr" : "";
        return order.empty() ? 0 : b;
    }
    i64 unblocks(const Node& n, Three& q, Str& order) const {
        q = three(n, 6);
        const Size z = sh.at(n.inp[0]);
        if (!q.ok) return 0;
        const Ints d(q.d.begin() + 1, q.d.end());
        order = "crd";
        if (q.perm == Ints{0, 1, 4, 2, 5, 3} && d[1] > 0 && d == Ints{z.c / (d[1] * d[1]), d[1], d[1], z.h, z.w}) return d[1];
        order = "dcr";
        return q.perm == Ints{0, 3, 4, 1, 5, 2} && d[0] > 0 && d == Ints{d[0], d[0], z.c / (d[0] * d[0]), z.h, z.w} ? d[0] : 0;
    }
    bool mean(const Node& n, const Size& z) const {
        if (n.op == "AveragePool") { for (i64 p : n.ints("pads", {0})) if (p) return false; return n.ints("kernel_shape") == Ints{z.h, z.w} && z.h * z.w > 1; }
        if (n.op == "GlobalAveragePool") return true;
        Ints a = n.ints("axes");
        if (a.empty() && n.inp.size() > 1 && known(n.inp[1])) for (double e : val(n.inp[1])) a.push_back(i64(e));
        for (auto& e : a) e = (e % 4 + 4) % 4;
        std::sort(a.begin(), a.end());
        return a == Ints{2, 3} && n.num("keepdims", 1) == 1;
    }

    // ---- one node
    void node(Node& n) {
        const Str op = n.op, y = n.out[0];
        std::vector<Str> i;
        for (auto& a : n.inp) if (!a.empty() && !known(a)) i.push_back(a);
        const Str who = "node " + n.name + " (" + op + "): ";
        if (i.empty()) {
            Nd o;
            if (!constant(n, o)) throw Unsupported(who + "computes a constant this reader does not fold");
            C[y] = o;
            return;
        }
        if (op == "Shape" && sh.count(i[0])) {
            const Size z = sh[i[0]];
            Nd s;
            s.isint = true;
            s.d = {4};
            s.v = {1, double(z.c), double(z.h), double(z.w)};
            C[y] = s;
            return;
        }
        if ((op == "Reshape" || V.count(i[0])) && attention(n)) return;
        Norm r;
        if ((op == "Transpose" && sh.count(n.inp[0]) && layer_norm(n, r)) || ((op == "Reshape" || op == "InstanceNormalization" || op == "GroupNormalization") && sh.count(i[0]) && group_norm(n, r))) {
            for (auto q : r.ids) q->done = true;
            normalise(i[0], r);
            return;
        }
        std::vector<Str> I;
        for (auto& a : i) {
            if (!made.count(a)) throw Unsupported(who + "input " + a + " not available");
            I.push_back(made[a]);
        }
        const Size z = sh[i[0]];
        const i64 c = z.c, h = z.h, w = z.w;
        Three q3;
        Str order;
        i64 b = 0;
        auto pad0 = [&](const Ints& p) { return std::all_of(p.begin(), p.end(), [](i64 e) { return e == 0; }); };
        auto bias = [&](i64 o) { return n.inp.size() > 2 ? val(n.inp[2]) : Vec(size_t(o)); };
        if (op == "Conv") {
            const Nd& A = C.at(n.inp[1]);
            const i64 o = A.d[0], ci = A.d[1], kh = A.d[2], kw = A.d[3], g = n.num("group", 1);
            const Ints st = n.ints("strides", {1, 1}), di = n.ints("dilations", {1, 1}), pd = n.ints("pads", {0, 0, 0, 0});
            const Str ap = n.text("auto_pad", "NOTSET");
            if (ap != "NOTSET" && ap != "VALID" && !ap.empty()) throw Unsupported(who + "auto_pad");
            const bool dw = g == c && o == c && g > 1;
            if (kh == kw && kh == st[0] && kh == st[1] && pow2(kh) && kh > 2 && g == 1 && pad0(pd) && h % kh == 0 && w % kh == 0 && !WIDE) {  // patches: every block becomes one pixel
                const Layer q = unshuffle(i[0], y + "/s2d", kh);
                Layer& x = add("conv", y, {q.name}, h / kh, w / kh, q.o, h / kh, w / kh, o);
                Vec W(size_t(q.o * o));
                for (i64 e = 0; e < o; e++) for (i64 a = 0; a < q.o; a++) W[size_t(a * o + e)] = A.v[size_t(e * q.o + a)];
                weights(x, 1, q.o, W, bias(o));
                finish(x, y);
                return;
            }
            i64 so[2];
            for (size_t j = 0; j < 2; j++) so[j] = i64(std::floor(double((j ? w : h) + pd[j] + pd[j + 2] - di[j] * ((j ? kw : kh) - 1) - 1) / double(st[j]))) + 1;
            Vec W(A.v.size());
            for (i64 e = 0; e < o; e++) for (i64 a = 0; a < ci; a++) for (i64 u = 0; u < kh; u++) for (i64 v = 0; v < kw; v++) W[size_t(((u * kw + v) * ci + a) * o + e)] = A.v[size_t(((e * ci + a) * kh + u) * kw + v)];
            const bool same = st[0] == st[1], few = st[0] == 2 || st[0] == 4 || st[0] == 8;
            Square q = same && (few || st[0] == 1) ? odd(W, kh, kw, ci * o, pd[0], pd[1], di[0], di[1], h, w, so[0], so[1], st[0]) : Square{};
            Ints pads;
            i64 top = (g > 1 && !dw) || (same && few) ? 7 : 31;
            if ((!q.k || q.k > top) && std::min(so[0], so[1]) > 0) {  // any other output size: a square kernel with its own border
                const i64 dd = di[0] == di[1] && kh == kw ? di[0] : 1, eh = di[0] * (kh - 1) + 1, ew = di[1] * (kw - 1) + 1;
                i64 K = kh;
                Vec V = W;
                if (dd == 1 && (kh != kw || std::max(di[0], di[1]) > 1)) {
                    K = std::max(eh, ew);
                    V.assign(size_t(K * K * ci * o), 0.);
                    for (i64 u = 0; u < kh; u++) for (i64 v = 0; v < kw; v++) std::copy_n(W.begin() + (u * kw + v) * ci * o, ci * o, V.begin() + (u * di[0] * K + v * di[1]) * ci * o);
                }
                const i64 e = dd * (K - 1) + 1;
                pads = {pd[0], pd[2] + e - eh, pd[1], pd[3] + e - ew};
                q = {std::move(V), K, dd};
            }
            if (WIDE && kh == kw && kh == st[0] && kh == st[1] && few && g == 1 && pad0(pd)) q = {W, kh, 1}, pads = {0, 0, 0, 0}, top = 31;  // blocks at 16 bit: the window mover (RULES 103.174)
            if (!q.k || q.k > top) throw Unsupported(who + "kernel " + str(kh) + "x" + str(kw) + " stride " + str(st[0]) + " " + str(st[1]) + " dilation " + str(di[0]) + " padding " + str(pd[0]) + ": at most 7x7 (31x31 for a plain conv of stride 1)");
            Layer& x = add(dw ? "dw" : "conv", y, I, h, w, c, so[0], so[1], o);
            weights(x, q.k, ci, q.W, bias(o));
            x.d = q.d, x.s = st[0], x.sw = st[1], x.groups = g, x.pads = pads;
            finish(x, y);
        } else if (op == "ConvTranspose") {
            const Nd& A = C.at(n.inp[1]);
            const i64 cin = A.d[0], og = A.d[1], kh = A.d[2], kw = A.d[3], g = n.num("group", 1), o = og * g, cg = cin / g;
            const Ints st = n.ints("strides", {1, 1}), pd = n.ints("pads", {0, 0, 0, 0}), op_ = n.ints("output_padding", {0, 0});
            const i64 s = st[0];
            const i64 s0 = (h - 1) * s + kh - pd[0] - pd[2] + op_[0], s1 = (w - 1) * s + kw - pd[1] - pd[3] + op_[1];
            const Str ap = n.text("auto_pad", "NOTSET");
            if (st[1] != s || !pow2(s) || n.ints("dilations", {1, 1}) != Ints{1, 1} || s0 != s * h || s1 != s * w || (ap != "NOTSET" && !ap.empty()) || n.get("output_shape")) throw Unsupported(who + "stride " + str(s) + " output size " + str(s0) + "x" + str(s1) + ": only stride 2, 4, 8 with output size = stride x input size");
            auto fdiv = [](i64 a, i64 d) { return i64(std::floor(double(a) / double(d))); };
            i64 R = 0;
            for (size_t j = 0; j < 2; j++) { const i64 k = j ? kw : kh; R = std::max({R, fdiv(s - 1 + pd[j], s), -fdiv(pd[j] - k + 1, s), fdiv(k - 1 - pd[j], s)}); }
            const i64 k = 2 * R + 1, O = o * s * s;
            Vec K(size_t(k * k * cg * O)), b0 = bias(o), bb(static_cast<size_t>(O));
            const auto P = phases(s);
            for (size_t j = 0; j < P.size(); j++)
                for (i64 ey = -R; ey <= R; ey++)
                    for (i64 ex = -R; ex <= R; ex++) {
                        const i64 a = P[j].first + pd[0] - s * ey, e = P[j].second + pd[1] - s * ex;
                        if (a < 0 || a >= kh || e < 0 || e >= kw) continue;
                        for (i64 u = 0; u < cg; u++) for (i64 v = 0; v < o; v++) K[size_t((((ey + R) * k + ex + R) * cg + u) * O + v * s * s + i64(j))] = A.v[size_t((((v / og * cg + u) * og + v % og) * kh + a) * kw + e)];
                    }
            for (size_t j = 0; j < bb.size(); j++) bb[j] = b0[j / size_t(s * s)];
            Layer& x = add("conv", y, I, h, w, c, h, w, O);
            weights(x, k, cg, K, bb);
            x.groups = g;
            Str t = y;
            auto rg = region(y);
            if (!rg.first.empty() && lone(y, rg.first)) { attach(x, y, rg.first); t = rg.second; }
            shuffled(x.name, t, s);
            x.t = t + "/phases";
        } else if (op == "SpaceToDepth" || (op == "Reshape" && (b = blocks(n, q3, order)))) {
            Str t = y;
            if (op == "SpaceToDepth") { b = n.num("blocksize", 0); order = "dcr"; } else t = q3.out;
            if (!pow2(b) || h % b || w % b) throw Unsupported(who + "block " + str(b));
            if (order == "crd") unshuffle(i[0], t, b);
            else {
                unshuffle(i[0], t + "/crd", b);
                Ints p;
                for (i64 e = 0; e < b * b; e++) for (i64 a = 0; a < c; a++) p.push_back(a * b * b + e);
                made[t] = permuted(t + "/crd", p);
                layer(made[t]).t = t;
                sh[t] = sh[t + "/crd"];
            }
            if (q3.ok) q3.u->done = q3.v->done = true;
        } else if (op == "DepthToSpace" || (op == "Reshape" && (b = unblocks(n, q3, order)))) {
            Str t = y;
            if (op == "DepthToSpace") {
                b = n.num("blocksize", 0);
                order = n.text("mode", "DCR");
                for (auto& e : order) e = char(std::tolower(e));
            } else t = q3.out;
            if (!pow2(b) || c % (b * b)) throw Unsupported(who + "block " + str(b));
            const i64 o = c / (b * b);
            Ints p;
            for (i64 j = 0; j < o; j++) for (auto& e : phases(b)) p.push_back(order == "crd" ? (j * b + e.first) * b + e.second : (e.first * b + e.second) * o + j);
            shuffled(permuted(i[0], p), t, b);
            if (q3.ok) q3.u->done = q3.v->done = true;
        } else if ((op == "GlobalAveragePool" || op == "ReduceMean" || op == "AveragePool") && mean(n, z)) {
            gap(i[0], y);
        } else if ((op == "Mul" || op == "Add") && i.size() == 2 && ((!(z == sh[i[1]]) && z.c == sh[i[1]].c && (z.h * z.w == 1 || sh[i[1]].h * sh[i[1]].w == 1)) || (op == "Mul" && z == sh[i[1]]))) {
            const Size z2 = sh[i[1]];
            const bool first = std::make_pair(z.h, z.w) >= std::make_pair(z2.h, z2.w);
            const i64 H = first ? h : z2.h, W = first ? w : z2.w;
            std::vector<Str> in;
            for (auto& a : i) in.push_back(full(a, H, W));
            finish(add(op == "Mul" ? "mul" : "ew_add", y, in, H, W, c, H, W, c), y);
        } else if ((op == "Flatten" || op == "Reshape" || op == "Squeeze" || op == "Unsqueeze") && h == 1 && w == 1) {
            made[y] = made[i[0]];
            sh[y] = z;
        } else if (op == "Gemm" && h == 1 && w == 1) {
            const Nd& A = C.at(n.inp[1]);
            const bool tb = n.num("transB", 0);
            const double al = n.real("alpha", 1.), bt = n.real("beta", 1.);
            const i64 o = tb ? A.d[0] : A.d[1], ci = tb ? A.d[1] : A.d[0];
            Vec W(A.v.size()), B(static_cast<size_t>(o));
            for (i64 a = 0; a < ci; a++) for (i64 e = 0; e < o; e++) W[size_t(a * o + e)] = A.v[size_t(tb ? e * ci + a : a * o + e)] * al;
            if (n.inp.size() > 2) for (size_t e = 0; e < B.size(); e++) B[e] = val(n.inp[2])[C.at(n.inp[2]).size() == 1 ? 0 : e] * bt;
            Layer& x = add("conv", y, I, h, w, c, 1, 1, o);
            weights(x, 1, ci, W, B);
            finish(x, y);
        } else if (op == "Add" && i.size() == 2 && z == sh[i[1]]) {
            finish(add("ew_add", y, I, h, w, c, h, w, c), y);
        } else if (op == "Concat" && (n.num("axis", 1) == 1 || n.num("axis", 1) == -3)) {
            i64 s = 0;
            for (auto& a : i) s += sh[a].c;
            add("concat", y, I, h, w, s, h, w, s);
        } else if (op == "Sub" && i.size() == 2 && z == sh[i[1]]) {  // join and a 1x1 convolution with weights 1 and -1
            const Str k = add("concat", y + "_cat", I, h, w, 2 * c, h, w, 2 * c).name;
            Vec W(size_t(2 * c * c));
            for (i64 e = 0; e < c; e++) W[size_t(e * c + e)] = 1, W[size_t((c + e) * c + e)] = -1;
            Layer& x = add("conv", y, {k}, h, w, 2 * c, h, w, c);
            weights(x, 1, 2 * c, W, Vec(size_t(c)));
            finish(x, y);
        } else if (op == "MaxPool" || op == "AveragePool") {
            const Ints k = n.ints("kernel_shape", {0}), st = n.ints("strides", {1, 1}), pd = n.ints("pads", {0});
            const bool eq = k.size() == 2 && k[0] == k[1] && (st == Ints{1, 1} || st == Ints{2, 2}) && pd == Ints(4, k[0] / 2) && !n.num("ceil_mode", 0);
            if (op == "AveragePool" && eq && (k[0] == 3 || k[0] == 5 || k[0] == 7) && n.num("count_include_pad", 0)) {  // depthwise layer with equal weights
                Layer& x = add("dw", y, I, h, w, c, (h + st[0] - 1) / st[0], (w + st[0] - 1) / st[0], c);
                weights(x, k[0], 1, Vec(size_t(k[0] * k[0] * c), 1 / double(k[0] * k[0])), Vec(size_t(c)));
                x.s = st[0], x.groups = c;
                finish(x, y);
            } else if (op == "MaxPool" && eq && (k[0] == 3 || k[0] == 5) && n.ints("dilations", {1, 1}) == Ints{1, 1} && std::min(h, w) >= 2) {
                std::vector<Str> in = I;
                if (k[0] == 5) { Layer& t = add("maxpool", y + "_3", I, h, w, c, h, w, c); t.k = 3; in = {t.name}; }  // the same as two of 3x3
                Layer& x = add("maxpool", y, in, h, w, c, (h + st[0] - 1) / st[0], (w + st[0] - 1) / st[0], c);
                x.k = 3, x.s = st[0];
            } else {
                const bool uneven = h % 2 || w % 2;
                if (k != Ints{2, 2} || st != Ints{2, 2} || !pad0(pd) || (n.num("ceil_mode", 0) && uneven) || (op == "AveragePool" && uneven) || std::min(h, w) < 2) throw Unsupported(who + "only 2x2 pools with stride 2 (mean pools: on even sizes)");
                if (op == "MaxPool") { Layer& x = add("maxpool", y, I, h, w, c, h / 2, w / 2, c); x.k = x.s = 2; }
                else finish(pool(y, I[0], h, w, c), y);
            }
        } else if (op == "Move") {
            Move m;
            m.kind = n.text("kind", ""), m.k = n.num("k", 1), m.sh = n.num("sh", 1), m.sw = n.num("sw", 1);
            const Ints t = m.size(c, h, w);
            add("omove", y, I, h, w, c, t[1], t[2], t[0]).mv = m;
        } else if (op == "Resize" || op == "Upsample") {
            Vec q;
            for (size_t j = 1; j < n.inp.size(); j++) if (known(n.inp[j]) && C.at(n.inp[j]).size() == 4) q = val(n.inp[j]);
            if (q.empty()) if (auto a = n.get("scales")) q = a->fs;
            if ((q != Vec{1, 1, 2, 2} && q != Vec{1, double(c), double(2 * h), double(2 * w)}) || n.text("mode", "nearest") != "nearest" || n.text("coordinate_transformation_mode", "asymmetric") == "align_corners") throw Unsupported(who + "only nearest neighbour times 2");
            add("resize", y, I, h, w, c, 2 * h, 2 * w, c);
        } else if (op == "Reshape") {  // channel shuffle: reshape (g, c / g) - transpose - reshape
            q3 = three(n, 5);
            if (!q3.ok || q3.perm != Ints{0, 2, 1, 3, 4} || q3.d[1] * q3.d[2] != c) throw Unsupported(who + "only the three nodes of a channel shuffle");
            q3.u->done = q3.v->done = true;
            add("shuffle", q3.out, I, h, w, c, h, w, c).groups = q3.d[1];
        } else {
            auto rg = region(i[0]);
            const bool elementwise = CODE.count(op) && i.size() == 1;
            if (rg.first.empty()) throw Unsupported(who + (elementwise ? "elementwise node with a constant per channel" : "not a layer this compiler has"));
            Layer& x = ident(i[0]);
            made[i[0]] = x.inp[0];
            attach(x, i[0], rg.first);
            x.t = rg.second;
            made[x.t] = x.name;
            sh[x.t] = z;
        }
        n.done = true;
    }
};

}  // namespace

bool WIDE = false;

void Act::run(const double* x, double* y, i64 n) const {
    const size_t m = constant.size() + steps.size();
    constexpr i64 B = 256;
    Vec v(m * size_t(B));
    for (size_t k = 1; k < constant.size(); k++) std::fill_n(v.begin() + i64(k) * B, B, constant[k]);
    auto at = [&](int s) { return v.data() + i64(s) * B; };
    const double* out = steps.empty() ? at(0) : at(int(m) - 1);
    for (i64 p = 0; p < n; p += B) {
        const i64 e = std::min(B, n - p);
        double* in = at(0);
        for (i64 j = 0; j < e; j++) in[j] = flip ? -x[p + j] : x[p + j];
        for (size_t k = 0; k < steps.size(); k++) {
            const Step& s = steps[k];
            const double *a = at(s.a), *b = s.b >= 0 ? at(s.b) : nullptr, *c = s.c >= 0 ? at(s.c) : nullptr;
            double* o = at(int(constant.size() + k));
            switch (s.code) {  // the frequent ones without a call per number
            case RELU: for (i64 j = 0; j < e; j++) o[j] = std::max(a[j], 0.); break;
            case ADD: for (i64 j = 0; j < e; j++) o[j] = a[j] + b[j]; break;
            case MUL: for (i64 j = 0; j < e; j++) o[j] = a[j] * b[j]; break;
            case DIV: for (i64 j = 0; j < e; j++) o[j] = a[j] / b[j]; break;
            case CLIP: for (i64 j = 0; j < e; j++) o[j] = std::min(std::max(a[j], b ? b[j] : s.p), c ? c[j] : s.q); break;
            case CURVE: { const auto& t = tables[size_t(s.p)]; for (i64 j = 0; j < e; j++) o[j] = interp(a[j], t.first, t.second); break; }
            default: for (i64 j = 0; j < e; j++) o[j] = eval(s.code, a[j], b ? b[j] : 0, c ? c[j] : 0, s.p, s.q);
            }
        }
        std::copy_n(out, e, y + p);
    }
}

Net build(const Str& path) { return build(read_onnx(path)); }

Net build(Model m) {
    if (m.inputs.empty()) throw Unsupported("a net without an input");
    for (auto& i : m.inputs) {
        if (i.dims.size() != 4) throw Unsupported("input " + i.name + ": only inputs with 4 dimensions (batch, channels, height, width)");
        if (i.dims[1] < 1 || i.dims[2] < 1 || i.dims[3] < 1) throw Unsupported("input " + i.name + " with a free size: fix height, width and channels in the ONNX");
    }
    Builder B;
    B.C = std::move(m.init);
    std::map<Str, Str> alias;
    auto real = [&](Str t) { while (alias.count(t)) t = alias[t]; return t; };
    for (auto& n : m.nodes) {
        for (auto& i : n.inp) i = real(i);
        if (n.op == "Constant") {
            const Attr& a = n.attr.at(0).second;
            Nd v = a.t;
            if (a.kind != 4) { v.v = a.kind == 1 ? Vec{a.f} : a.kind == 2 ? Vec{double(a.i)} : a.kind == 6 ? a.fs : Vec(a.is.begin(), a.is.end()); if (a.kind > 2) v.d = {v.size()}; }
            B.C[n.out[0]] = v;
        } else if (n.op == "Identity" || n.op == "Dropout" || (n.op == "Cast" && !B.known(n.inp[0]))) {
            if (B.known(n.inp[0])) B.C[n.out[0]] = B.C[n.inp[0]];
            else alias[n.out[0]] = n.inp[0];
        } else B.nodes.push_back(&n);
    }
    for (auto& o : m.outputs) B.outs.push_back(real(o.name));
    for (auto& i : m.inputs) { const Ints& d = i.dims; B.add("input", i.name, {}, d[2], d[3], d[1], d[2], d[3], d[1]); }
    for (auto n : B.nodes) if (!n->done) B.node(*n);
    for (auto& x : B.N) {  // a falling function becomes a rising one of the negated input
        auto a = std::dynamic_pointer_cast<Act>(x.act);
        if (!a || a->homog || !((*a)(4.) < (*a)(-4.)) || (x.op != "conv" && x.op != "dw")) continue;
        for (auto& v : x.W) v = -v;
        for (auto& v : x.b) v = -v;
        a->flip = true;
    }
    Net r;
    r.t_out = B.outs;
    r.input = "input1";
    r.t_in = m.inputs[0].name;
    for (auto& i : m.inputs) r.t_ins.push_back(i.name);
    for (auto& o : B.outs) { if (!B.made.count(o)) throw Unsupported("output " + o + " is not computed"); r.outputs.push_back(B.made[o]); }
    std::set<Str> seen;
    std::vector<Str> st = r.outputs;
    while (!st.empty()) {
        const Str a = st.back();
        st.pop_back();
        if (!seen.insert(a).second) continue;
        for (auto& i : B.layer(a).inp) st.push_back(i);
    }
    for (size_t j = 0; j < m.inputs.size(); j++) if (!seen.count("input" + str(i64(j + 1)))) throw Unsupported("input " + m.inputs[j].name + " has no influence on the outputs: remove it from the ONNX");
    for (auto& x : B.N) if (seen.count(x.name)) r.L.push_back(std::move(x));
    for (auto& x : r.L) {  // every layer reads as many channels as its inputs have (a join with a constant, for example, does not)
        if (x.op != "conv" && x.op != "dw" && x.op != "concat") continue;
        i64 w = 0;
        for (auto& a : x.inp) { w += r.at(a).o; if (x.op != "concat") break; }
        const i64 want = x.op == "conv" ? x.ci * x.groups : x.c;
        if (w != x.c || w != want) throw Unsupported(x.name + ": " + str(want) + " channels wanted, its inputs have " + str(w) + " (an input that is a constant?)");
    }
    return r;
}

}  // namespace oq
