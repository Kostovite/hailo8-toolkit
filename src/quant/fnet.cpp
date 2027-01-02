#include "fnet.hpp"
#ifdef OQ_CUDA
#include "quant_gpu.hpp"
#endif

namespace oq {

Ints perm(const Layer& x) {
    Ints p;
    const i64 n = x.c / x.groups;
    for (i64 j = 0; j < n; j++) for (i64 g = 0; g < x.groups; g++) p.push_back(g * n + j);
    return p;
}

void softrow(double* a, i64 n) {
    double m = -INF, s = 0;
    for (i64 i = 0; i < n; i++) m = std::max(m, a[i]);
    for (i64 i = 0; i < n; i++) a[i] = std::exp(a[i] - m);
    s = psum(a, n);
    for (i64 i = 0; i < n; i++) a[i] /= s;
}

Heads softmax(const Layer& x, const Heads& q, const Heads& k) {
    Heads p{q.n, q.g, q.T, k.T, Vec(size_t(q.n * q.g * q.T * k.T))};
    const i64 f = x.c / x.groups;
#pragma omp parallel for collapse(2) schedule(static)
    for (i64 i = 0; i < q.n; i++)
        for (i64 h = 0; h < q.g; h++)
            for (i64 t = 0; t < q.T; t++) {
                double* y = p.at(i, h, t);
                const double* a = q.at(i, h, t);
                for (i64 u = 0; u < k.T; u++) {
                    const double* b = k.at(i, h, u);
                    double s = 0;
                    for (i64 j = 0; j < f; j++) s += a[j] * b[j];
                    y[u] = s * x.mul;
                }
                softrow(y, k.T);
            }
    return p;
}

namespace {
// rounded to 21 bits below the largest value: then every sum of a layer is exact and does not depend on the order; see fnet.py
template <class V> double grid_step(const V& v) {
    double m = 0;
    for (auto x : v) m = std::max(m, std::fabs(double(x)));
    return m > 0 && std::isfinite(m) ? p2(std::floor(std::log2(m)) - 20) : 0;
}
template <class V> void grid(const V& v, std::vector<float>& o) {
    const double s = grid_step(v);
    o.resize(v.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < v.size(); i++) o[i] = s > 0 ? float(rint2(double(v[i]) / s) * s) : float(v[i]);
}

// sums of a weighted layer: every pixel, every tap, every input times a row of weights
void weighted(const Layer& x, const FMap& X, FMap* Z, Vec& Y) {
    const double gs = grid_step(x.W);
    Vec W(x.W);
    if (gs > 0) for (auto& w : W) w = double(float(rint2(w / gs) * gs));
    const i64 p = x.top(), pl = x.left(), sw = x.across(), ci = x.ci, G = x.c / ci, co = x.o / G;
#ifdef OQ_CUDA
    if (oq_gpu::weighted_conv_f64(
            X.v.data(), X.n, X.h, X.w, X.c,
            W.data(), x.b.data(),
            x.o, x.k, ci, G,
            x.s, sw, x.d, p, pl, x.ho, x.wo,
            Z ? Z->v.data() : nullptr, Y.data())) {
        if (x.act) {
            const i64 P = X.n * x.ho * x.wo;
#pragma omp parallel
            {
                Vec a(static_cast<size_t>(x.o));
#pragma omp for schedule(static)
                for (i64 at = 0; at < P; at++) {
                    double* yrow = Y.data() + size_t(at * x.o);
                    x.act->run(yrow, a.data(), x.o);
                    for (i64 o = 0; o < x.o; o++) yrow[o] = a[size_t(o)];
                }
            }
        }
        return;
    }
#endif
#pragma omp parallel
    {
        Vec y(static_cast<size_t>(x.o)), a(static_cast<size_t>(x.o));
#pragma omp for collapse(2) schedule(static)
        for (i64 i = 0; i < X.n; i++)
            for (i64 r = 0; r < x.ho; r++)
                for (i64 q = 0; q < x.wo; q++) {
                    std::fill(y.begin(), y.end(), 0.);
                    for (i64 u = 0; u < x.k; u++)
                        for (i64 v = 0; v < x.k; v++) {
                            const i64 b = r * x.s + u * x.d - p, c = q * sw + v * x.d - pl;
                            if (b < 0 || b >= X.h || c < 0 || c >= X.w) continue;
                            const float* in = X.at((i * X.h + b) * X.w + c);
                            const double* w = W.data() + (u * x.k + v) * ci * x.o;
                            if (ci == 1 && co == 1) { for (i64 o = 0; o < x.o; o++) y[size_t(o)] += double(in[o]) * w[o]; continue; }
                            for (i64 j = 0; j < ci; j++)
                                for (i64 g = 0; g < G; g++) {
                                    const double t = double(in[g * ci + j]);
                                    if (t == 0) continue;
                                    const double* m = w + j * x.o + g * co;
                                    double* o = y.data() + g * co;
                                    for (i64 e = 0; e < co; e++) o[e] += t * m[e];
                                }
                        }
                    const i64 at = (i * x.ho + r) * x.wo + q;
                    for (size_t o = 0; o < y.size(); o++) y[o] += x.b[o];
                    if (Z) for (size_t o = 0; o < y.size(); o++) Z->at(at)[o] = float(y[o]);
                    if (x.act) { x.act->run(y.data(), a.data(), x.o); for (size_t o = 0; o < y.size(); o++) Y[size_t(at * x.o) + o] = a[o]; }
                    else for (size_t o = 0; o < y.size(); o++) Y[size_t(at * x.o) + o] = y[o];
                }
    }
}

FMap move(const Layer& x, const std::vector<const FMap*>& X) {
    const FMap& a = *X[0];
    FMap y(a.n, x.ho, x.wo, x.o);
    if (x.op == "tokens") { y.v = a.v; return y; }
    const Ints pm = x.op == "shuffle" ? perm(x) : Ints();
#pragma omp parallel for collapse(2) schedule(static)
    for (i64 i = 0; i < a.n; i++)
        for (i64 r = 0; r < x.ho; r++)
            for (i64 q = 0; q < x.wo; q++) {
                float* o = y.at((i * x.ho + r) * x.wo + q);
                auto in = [&](i64 b, i64 c) { return a.at((i * a.h + b) * a.w + c); };
                if (x.op == "concat") { for (auto* v : X) o = std::copy_n(v->at((i * v->h + r) * v->w + q), v->c, o); }
                else if (x.op == "omove") { const i64 i0 = i * a.h * a.w; for (i64 c = 0; c < x.o; c++) { const i64 t = x.mv.from(c, r, q, a.c, a.h, a.w), P = a.h * a.w; o[c] = a.at(i0 + t % P)[t / P]; } }
                else if (x.op == "maxpool" && x.k == 3) {
                    std::copy_n(in(r * x.s, q * x.s), x.o, o);
                    for (i64 u = std::max<i64>(0, r * x.s - 1); u < std::min(a.h, r * x.s + 2); u++)
                        for (i64 v = std::max<i64>(0, q * x.s - 1); v < std::min(a.w, q * x.s + 2); v++) for (i64 c = 0; c < x.o; c++) o[c] = std::max(o[c], in(u, v)[c]);
                }
                else if (x.op == "maxpool") { for (i64 c = 0; c < x.o; c++) o[c] = std::max(std::max(in(2 * r, 2 * q)[c], in(2 * r, 2 * q + 1)[c]), std::max(in(2 * r + 1, 2 * q)[c], in(2 * r + 1, 2 * q + 1)[c])); }
                else if (x.op == "resize") std::copy_n(in(r / 2, q / 2), x.o, o);
                else if (x.op == "bcast") std::copy_n(in(0, 0), x.o, o);
                else if (x.op == "s2d") { const i64 s = x.s; for (i64 c = 0; c < a.c; c++) for (i64 u = 0; u < s; u++) for (i64 v = 0; v < s; v++) o[(c * s + u) * s + v] = in(r * s + u, q * s + v)[c]; }
                else if (x.op == "d2s") { const i64 s = x.s; const float* t = in(r / s, q / s); for (i64 c = 0; c < x.o; c++) o[c] = t[(c * s + r % s) * s + q % s]; }
                else if (x.op == "shuffle") { const float* t = in(r, q); for (i64 c = 0; c < x.o; c++) o[c] = t[pm[size_t(c)]]; }
                else throw std::runtime_error(x.op);
            }
    return y;
}
}  // namespace

void forward(const Net& net, const FMap& img, Maps& F, Maps* Z, bool all) {
    std::map<Str, int> left;
    for (auto& x : net.L) for (auto& a : x.inp) left[a]++;
    for (auto& x : net.L) {
        std::vector<const FMap*> X;
        for (auto& a : x.inp) X.push_back(&F.at(a));
        FMap y;
        if (x.op == "input") { const size_t j = size_t(std::stoi(x.name.substr(5))) - 1; const FMap& a = j ? img.more.at(j - 1) : img; y = FMap(a.n, a.h, a.w, a.c); grid(a.v, y.v); }
        else if (x.op == "conv" || x.op == "dw" || x.op == "ew_add") {
            y = FMap(X[0]->n, x.ho, x.wo, x.o);
            Vec w(y.v.size());
            FMap* z = Z ? &(*Z)[x.name] : nullptr;
            if (z) *z = FMap(y.n, y.h, y.w, y.c);
            if (x.op != "ew_add") weighted(x, *X[0], z, w);
            else {
#pragma omp parallel for schedule(static)
                for (i64 p = 0; p < y.px(); p++) {
                    Vec s(static_cast<size_t>(y.c)), t(static_cast<size_t>(y.c));
                    for (i64 c = 0; c < y.c; c++) s[size_t(c)] = double(X[0]->at(p)[c]) + double(X[1]->at(p)[c]);
                    if (z) for (i64 c = 0; c < y.c; c++) z->at(p)[c] = float(s[size_t(c)]);
                    if (x.act) x.act->run(s.data(), t.data(), y.c); else t = s;
                    for (i64 c = 0; c < y.c; c++) w[size_t(p * y.c + c)] = t[size_t(c)];
                }
            }
            grid(w, y.v);
        } else if (x.op == "gap") {
            const FMap& a = *X[0];
            y = FMap(a.n, 1, 1, a.c);
            const i64 P = a.h * a.w;
            Vec w;
            for (i64 i = 0; i < a.n; i++) {
                Vec s(static_cast<size_t>(a.c), 0.);
                for (i64 p = 0; p < P; p++) for (i64 c = 0; c < a.c; c++) s[size_t(c)] += double(a.at(i * P + p)[c]);
                for (i64 c = 0; c < a.c; c++) w.push_back(s[size_t(c)] / double(P));
            }
            grid(w, y.v);
        } else if (x.op == "attn") {
            const Heads p = softmax(x, heads(*X[0], x.groups), heads(*X[1], x.groups)), v = heads(*X[2], x.groups);
            y = FMap(X[2]->n, 1, x.w, x.o);
            Vec w(y.v.size());
            for (i64 i = 0; i < p.n; i++) for (i64 h = 0; h < p.g; h++) for (i64 t = 0; t < p.T; t++) for (i64 j = 0; j < v.f; j++) {
                double s = 0;
                for (i64 u = 0; u < v.T; u++) s += p.at(i, h, t)[u] * v.at(i, h, u)[j];
                w[size_t((i * x.w + t) * x.o + h * v.f + j)] = s;
            }
            grid(w, y.v);
        } else if (x.op == "mul") {
            const FMap &a = *X[0], &b = *X[1];
            y = a;
            Vec w(y.v.size());
            for (size_t i = 0; i < w.size(); i++) w[i] = double(a.v[i]) * double(b.v[i]);
            grid(w, y.v);
        } else y = move(x, X);
        F[x.name] = std::move(y);
        if (!all) for (auto& a : x.inp) if (!--left[a] && !net.is_output(a)) F.erase(a);
    }
}

}  // namespace oq
