#include "plan.hpp"
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <omp.h>

namespace oq {
namespace {
enum Kind { GATHER = 1, CONV, ADDTERM, BIAS, APU, MOCK, EWADD, EWMULT, EWMAC, MATMUL, REDMAX, REDSUM, AVGPOOL, MAXPOOL };
i64 prod(const Ints& s) { i64 n = 1; for (i64 v : s) n *= v; return n; }
Ints ints(const Arr& a) { Ints o; o.reserve(a.v.size()); for (double v : a.v) o.push_back(i64(v)); return o; }
Ints rep(const Ints& v, i64 o) { Ints r; for (i64 x : v) r.insert(r.end(), size_t(o), x); return r; }
}  // namespace

void constants(Params& P, const Table& T, bool wide) {
    const double top = wide ? 2147483647. : 32767.;
    Vec x{-top};
    x.insert(x.end(), T.t.begin(), T.t.end());
    x.push_back(top);
    auto d = [](const Ints& v) { Vec o{double(v.front())}; o.insert(o.end(), v.begin(), v.end()); o.push_back(double(v.back())); return o; };
    auto put = [&](const char* n, char t, Vec v) { const i64 c = i64(v.size()); P[PW + n] = arr(t, {1, c}, std::move(v)); };
    put("x_points", 'i', x), put("slopes_m", 'h', d(T.m)), put("slopes_e", 'B', d(T.e)), put("offsets", 'i', d(T.o));
}

Table table(const Params& P) {
    auto g = [&](const char* n) { const Vec& v = P.at(PW + n).v; return Ints(v.begin() + 1, v.end() - 1); };
    return {g("x_points"), g("slopes_m"), g("slopes_e"), g("offsets")};
}

int Plan::fresh(Ints s) { p.size.push_back(prod(s)); shape.push_back(std::move(s)); return int(shape.size()) - 1; }
int Plan::source(const Str& n, Ints s) { const int t = fresh(s); p.inputs.push_back({n, t, s}); return t; }
void Plan::output(const Str& n, int t) { p.outputs.push_back({n, t, shape[size_t(t)]}); }

int Plan::add(int kind, std::vector<int> in, Ints s, Ints par, std::vector<Ints> a) {
    hve::Op o;
    o.kind = kind, o.in = std::move(in), o.out = fresh(std::move(s)), o.p = std::move(par);
    for (auto& v : a) { hve::Array x; x.v.assign(v.begin(), v.end()); o.a.push_back(std::move(x)); }
    p.ops.push_back(std::move(o));
    return p.ops.back().out;
}

int Plan::finish(const Q& x, int t, const Ints& out) {
    const Unit U = unit(x.bits);
    const Table T = table(x.P);
    Ints e = T.e;
    for (auto& v : e) v += U.base;
    const i64 g = x.sign;
    return add(APU, {t}, out, {x.o, U.fin, U.sg, U.c1, 1, 0, U.c2, g, 0, U.ob, g, 0, i64(T.m.size())}, {rep(T.t, x.o), rep(T.m, x.o), rep(e, x.o), rep(T.o, x.o)});
}

int Plan::layer(const Q& x, std::vector<int> T, bool sums) {
    const Ints out{x.o, x.ho, x.wo};
    auto gather = [&](std::vector<int> in, Ints s, const std::function<i64(i64, i64, i64)>& f) {
        Ints I;
        I.reserve(size_t(prod(s)));
        for (i64 a = 0; a < s[0]; a++) for (i64 b = 0; b < s[1]; b++) for (i64 c = 0; c < s[2]; c++) I.push_back(f(a, b, c));
        return add(GATHER, std::move(in), s, {}, {I, {0}});
    };
    if (x.op == "output_layer") return T[0];
    if (x.op == "concat" || x.op == "format_conversion") return gather(T, out, [&](i64 a, i64 b, i64 c) { return (a * x.ho + b) * x.wo + c; });
    if (x.op == "bcast") return gather(T, out, [&](i64 a, i64, i64) { return a; });
    if (x.op == "resize") return gather(T, out, [&](i64 a, i64 b, i64 c) { return (a * x.h + b / (x.ho / x.h)) * x.w + c / (x.wo / x.w); });
    if (x.op == "space_to_depth") return gather(T, out, [&](i64 a, i64 b, i64 c) { const i64 s = x.s; return ((a / (s * s)) * x.h + b * s + a / s % s) * x.w + c * s + a % s; });
    if (x.op == "depth_to_space") return gather(T, out, [&](i64 a, i64 b, i64 c) { const i64 s = x.s; return ((a * s * s + b % s * s + c % s) * x.h + b / s) * x.w + c / s; });
    if (x.op == "feature_shuffle") return gather(T, out, [&](i64 a, i64 b, i64 c) { const i64 n = x.c / x.groups; return ((a % x.groups * n + a / x.groups) * x.ho + b) * x.wo + c; });
    if (x.op == "omove") return gather(T, out, [&](i64 a, i64 b, i64 c) { return x.mv.from(a, b, c, x.c, x.h, x.w); });
    if (x.op == "reduce_max") return add(REDMAX, T, out, {x.c, x.h, x.w, x.groups, 0, 0});
    if (x.op == "maxpool") return add(MAXPOOL, T, out, {x.c, x.h, x.w, x.k, x.k, x.s, x.s, x.k % 2 ? x.k / 2 : 0, x.k % 2 ? x.k / 2 : 0, x.ho, x.wo});
    const bool wide = x.bits == "a16_w16_a16" || x.bits == "a16_w16_a8";
    const i64 A = wide ? 32 : 16, s = i64(x.at("output_stage/mult_shift"));
    Ints b{0};
    if (x.P.count("bias")) b = ints(x.P.at("bias"));
    const i64 f = i64(x.at("bias_factor", double(i64(1) << s))), r = i64(x.at("bias_feed_repeat", 1));
    for (auto& v : b) v = (s ? even(v * f, int(s)) : v * f) * r;
    auto bias = [&](int t, const Ints& v) { return add(BIAS, {t}, out, {x.o, A, 1, 1}, {v}); };
    if (x.op == "matmul") {
        const i64 z = x.tr ? i64(x.at("zp_x_vals", 0)) : 0;
        const int t = add(MATMUL, T, out, {x.c, x.h, x.w, x.cs[1], x.h, x.w, x.groups, x.tr, x.tr, z, s, A, 1, 1, 1, 1, 1}, {ints(x.P.at("zp_feed_repeat"))});
        return finish(x, t, out);
    }
    if (x.op == "reduce_sum") {
        const int t = add(REDSUM, T, out, {x.c, x.h, x.w, x.groups, 0, 0, s, A, 1, 1, 0}, {{i64(x.at("kernel"))}});
        return finish(x, bias(t, {b[0]}), out);
    }
    if ((x.op == "ew_sub" || x.op == "ew_mult") && x.cs[0] != x.cs[1])
        for (size_t j = 0; j < 2; j++)
            if (x.cs[j] != x.o) { const i64 n = x.o / x.cs[j]; T[j] = gather({T[j]}, out, [&](i64 a, i64 b_, i64 c) { return (a / n * x.ho + b_) * x.wo + c; }); }
    if (x.op == "ew_mult" && wide) {
        const int t = add(EWMAC, T, out, {0, i64(x.at("zero_point_in_0")), i64(x.at("zero_point_in_1"))});
        return finish(x, bias(t, i64(b.size()) == x.o ? b : Ints{b[0]}), out);
    }
    if (x.op == "ew_mult") {
        for (size_t j = 0; j < 2; j++) {
            const char* n = j ? "b" : "a";
            T[j] = add(MOCK, {T[j]}, out, {x.o, s, A, 1, 1}, {{i64(x.at(Str("kernel_") + n))}});
            T[j] = add(BIAS, {T[j]}, out, {x.o, 9, 1, 1}, {{i64(x.at(Str("bias_in_") + n))}});
        }
        return finish(x, add(EWMULT, T, out, {i64(x.at("ew_mult_apu_shift")), 16, 1, 0}), out);
    }
    Ints K = ints(x.P.at("kernel"));
    int t;
    if (x.op == "gap") {
        t = add(AVGPOOL, T, out, {x.c, x.h, x.w, x.h, x.w, x.h, x.w, s, A, 1, 1}, {{K[0]}});
        return sums ? t : finish(x, bias(t, {b[0]}), out);
    }
    if (x.op == "conv" || x.op == "dw") {
        const i64 zp = wide ? i64(x.at("zp_kernel", 0)) : 0, ci = i64(K.size()) / (x.k * x.k * x.o), kk = x.k * x.k;
        const i64 g = ci == x.c ? 1 : x.c / ci, q = x.k / 2 * x.d, e = x.d * (x.k - 1) + 1;
        Ints w(K.size());  // [o, ci, k, k]; dw constants are stored as [k, k, c, 1]
#pragma omp parallel for schedule(static) if (i64(K.size()) > 65536)
        for (i64 o0 = 0; o0 < x.o; o0 += 16) for (i64 a = 0; a < kk; a++) for (i64 i = 0; i < ci; i++) for (i64 o = o0; o < std::min(x.o, o0 + 16); o++) w[size_t((o * ci + i) * kk + a)] = K[size_t((a * ci + i) * x.o + o)] - zp;
        const Ints P = x.pads.empty() ? Ints{q, std::max<i64>((x.ho - 1) * x.s + e - q - x.h, 0), q, std::max<i64>((x.wo - 1) * x.across() + e - q - x.w, 0)} : x.pads;
        t = add(CONV, {T[0]}, out, {x.c, x.h, x.w, x.o, x.k, x.k, x.s, x.across(), x.d, x.d, P[0], P[1], P[2], P[3], i64(x.at("padding_const_value", x.at("zero_point_in", 0))), g, s, A, 1, 1}, {w});
    } else if (x.op == "ew_add" || x.op == "ew_sub") {
        const auto h = K.begin() + i64(K.size() / 2);
        t = add(EWADD, T, out, {x.o, s, A, 1, 1}, {Ints(K.begin(), h), Ints(h, K.end())});
    } else if (x.op == "activation") {
        t = add(MOCK, T, out, {x.o, s, A, 1, 1}, {K});
    } else throw std::runtime_error("no integer form of " + x.op);
    if (sums) return t;
    return finish(x, bias(t, b.size() == 1 || i64(b.size()) == x.o ? b : Ints{b[0]}), out);
}

std::vector<IMap> Plan::run(const std::vector<const IMap*>& X) const {
    const i64 n = X[0]->n;
    std::vector<IMap> R;
    for (auto& q : p.outputs) R.emplace_back(n, q.dims[1], q.dims[2], q.dims[0]);
    std::exception_ptr bad;
#pragma omp parallel for schedule(dynamic, 1) if (n * 2 > omp_get_max_threads())
    for (i64 i = 0; i < n; i++) try {
        std::vector<std::vector<int32_t>> in(X.size());
        for (size_t j = 0; j < X.size(); j++) {
            const IMap& x = *X[j];
            const i64 P = x.h * x.w;
            in[j].resize(size_t(P * x.c));
            const int32_t* v = x.at(i * P);
            int32_t* u = in[j].data();
#pragma omp parallel for schedule(static) if (P * x.c > 65536)
            for (i64 q0 = 0; q0 < P; q0 += 16) for (i64 c = 0, q1 = std::min(P, q0 + 16); c < x.c; c++) for (i64 q = q0; q < q1; q++) u[c * P + q] = v[q * x.c + c];  // 16 places at a time stay in the cache
        }
        const auto o = p.run(std::move(in));
        for (size_t j = 0; j < R.size(); j++) {
            IMap& y = R[j];
            const i64 P = y.h * y.w;
            const int32_t* u = o[j].data();
            int32_t* v = &y.v[size_t(i * P * y.c)];
#pragma omp parallel for schedule(static) if (P * y.c > 65536)
            for (i64 q0 = 0; q0 < P; q0 += 16) for (i64 c = 0, q1 = std::min(P, q0 + 16); c < y.c; c++) for (i64 q = q0; q < q1; q++) v[q * y.c + c] = u[c * P + q];
        }
    } catch (...) {
#pragma omp critical
        bad = std::current_exception();
    }
    if (bad) std::rethrow_exception(bad);
    return R;
}

IMap one(const Q& x, const std::vector<const IMap*>& X, bool sums) {
    Plan p;
    std::vector<int> T;
    for (size_t j = 0; j < X.size(); j++) T.push_back(p.source("i" + str(i64(j)), {X[j]->c, X[j]->h, X[j]->w}));
    const int t = p.layer(x, T, sums);
    p.output("y", t);
    return std::move(p.run(X)[0]);
}

Plan build(const IntNet& net) {
    Plan p;
    std::map<Str, int> T;
    for (auto& x : net.L) {
        if (x.op == "input_layer") { T[x.name] = p.source(x.name, {x.o, x.ho, x.wo}); continue; }
        std::vector<int> in;
        for (auto& a : x.inp) in.push_back(T.at(a));
        T[x.name] = p.layer(x, in);
    }
    for (auto& k : net.ends("output_layer")) p.output(k, T.at(k));
    return p;
}

void Plan::save(const Str& path) const {
    std::ofstream f(path, std::ios::binary);
    auto q = [&](i64 v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    auto l = [&](const Ints& v) { q(i64(v.size())); for (i64 x : v) q(x); };
    f.write("HVEPLAN1", 8);
    l(p.size);
    for (auto* s : {&p.inputs, &p.outputs}) {
        q(i64(s->size()));
        for (auto& o : *s) { q(i64(o.name.size())); f.write(o.name.data(), std::streamsize(o.name.size())); q(o.id); l(o.dims); }
    }
    q(i64(p.ops.size()));
    for (auto& o : p.ops) {
        q(o.kind), l(Ints(o.in.begin(), o.in.end())), q(o.out), l(o.p), q(i64(o.a.size()));
        for (auto& a : o.a) { q(i64(a.v.size())); f.write(reinterpret_cast<const char*>(a.v.data()), std::streamsize(a.v.size() * 4)); }
    }
    if (!f) throw std::runtime_error("cannot write " + path);
}

// ---------------------------------------------------------------- container: tar with the layer list (JSON) and the constants (zip of .npy files)
namespace {
uint32_t crc(const Str& s) {
    static const auto T = [] { std::vector<uint32_t> t(256); for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1; t[i] = c; } return t; }();
    uint32_t c = ~0u;
    for (unsigned char b : s) c = T[(c ^ b) & 255] ^ (c >> 8);
    return ~c;
}
void le(Str& o, uint64_t v, int n) { for (int i = 0; i < n; i++) o += char(v >> (8 * i)); }

Str npy(const Arr& a) {
    static const std::map<char, Str> D = {{'b', "|i1"}, {'?', "|b1"}, {'B', "|u1"}, {'h', "<i2"}, {'i', "<i4"}, {'l', "<i8"}, {'f', "<f4"}};
    Str h = "{'descr': '" + D.at(a.type) + "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < a.d.size(); i++) h += str(a.d[i]) + (i + 1 < a.d.size() ? ", " : a.d.size() == 1 ? "," : "");
    h += "), }";
    while ((h.size() + 11) % 64) h += ' ';
    h += '\n';
    Str o("\x93NUMPY\x01\x00", 8);
    le(o, h.size(), 2);
    o += h;
    for (double x : a.v) {
        if (a.type == 'f') { const float f = float(x); uint32_t u; std::memcpy(&u, &f, 4); le(o, u, 4); }
        else le(o, uint64_t(i64(x)), a.type == 'b' || a.type == 'B' || a.type == '?' ? 1 : a.type == 'h' ? 2 : a.type == 'i' ? 4 : 8);
    }
    return o;
}

Str zip(const std::vector<std::pair<Str, Str>>& F) {  // stored, not compressed
    Str o, dir;
    for (auto& [n, d] : F) {
        const uint64_t at = o.size();
        Str h;
        le(h, 20, 2), le(h, 0, 2), le(h, 0, 2), le(h, 0x21u << 16, 4), le(h, crc(d), 4), le(h, d.size(), 4), le(h, d.size(), 4), le(h, n.size(), 2), le(h, 0, 2);
        o += "PK\x03\x04" + h + n + d;
        dir += Str("PK\x01\x02");
        le(dir, 20, 2);
        dir += h;
        le(dir, 0, 2), le(dir, 0, 2), le(dir, 0, 2), le(dir, 0, 4), le(dir, at, 4);
        dir += n;
        if (at > 0xfffffffeull || d.size() > 0xfffffffeull) throw std::runtime_error("constants larger than 4 GB");
    }
    const uint64_t at = o.size();
    o += dir + "PK\x05\x06";
    le(o, 0, 4), le(o, F.size(), 2), le(o, F.size(), 2), le(o, dir.size(), 4), le(o, at, 4), le(o, 0, 2);
    return o;
}

struct Json {  // text of one object
    Str s;
    static Str quote(const Str& x) {
        Str o = "\"";
        for (unsigned char c : x) {
            if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
            else if (c < 32) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
            else o += char(c);
        }
        return o + "\"";
    }
    Json& raw(const Str& k, const Str& v) { s += (s.empty() ? "" : ", ") + quote(k) + ": " + v; return *this; }
    Json& text(const Str& k, const Str& v) { return raw(k, quote(v)); }
    Json& yes(const Str& k, bool v) { return raw(k, v ? "true" : "false"); }
    Json& n(const Str& k, i64 v) { return raw(k, str(v)); }
    Json& l(const Str& k, const Ints& v, bool real = false) { return raw(k, list(v, real)); }
    static Str list(const Ints& v, bool real = false) { Str o; for (i64 x : v) o += (o.empty() ? "" : ", ") + str(x) + (real ? ".0" : ""); return "[" + o + "]"; }
    Str done() const { return "{" + s + "}"; }
};

void tarfile(std::ofstream& f, const Str& name, const Str& data) {
    char h[512] = {};
    std::snprintf(h, 100, "%s", name.c_str());
    std::snprintf(h + 100, 8, "0000644");
    std::snprintf(h + 108, 8, "0000000");
    std::snprintf(h + 116, 8, "0000000");
    if (data.size() < (1ull << 33)) std::snprintf(h + 124, 12, "%011llo", static_cast<unsigned long long>(data.size()));
    else throw std::runtime_error("file too large for the container");
    std::snprintf(h + 136, 12, "00000000000");
    std::memset(h + 148, ' ', 8);
    h[156] = '0';
    std::memcpy(h + 257, "ustar\00000", 8);
    unsigned sum = 0;
    for (unsigned char c : h) sum += c;
    std::snprintf(h + 148, 8, "%06o", sum);
    f.write(h, 512).write(data.data(), std::streamsize(data.size()));
    const Str pad((512 - data.size() % 512) % 512, '\0');
    f.write(pad.data(), std::streamsize(pad.size()));
}
}  // namespace

void save_har(const IntNet& net, const Str& path) {
    auto full = [&](const Str& k) { return net.name + "/" + k; };
    std::vector<std::pair<Str, Str>> Z;
    Json L;
    auto far = [](const Q& x) -> i64 {  // border on every side when the word SAME would mean another one (plan.py: samepad)
        const i64 a = x.d * (x.k - 1) / 2;
        if (!x.pads.empty() || (x.op != "conv" && x.op != "dw") || x.s < 2 || x.k < 2) return 0;
        for (auto [n, o] : {std::pair<i64, i64>{x.h, x.ho}, {x.w, x.wo}}) { const i64 z = std::max<i64>((o - 1) * x.s + 2 * a + 1 - n, 0); if (z != 2 * a && z != 2 * a - 1) return a; }
        return 0;
    };
    auto border = [&](const Q& x) -> Ints {  // border written as a layer of its own
        if (!x.pads.empty()) return std::any_of(x.pads.begin(), x.pads.end(), [](i64 v) { return v != 0; }) ? x.pads : Ints{};
        const i64 a = far(x);
        return a ? Ints(4, a) : Ints{};
    };
    for (auto& x : net.L) {
        Json p;
        const Ints edge = border(x);
        const bool valid = !x.pads.empty() || !edge.empty();
        const Str act = x.act.empty() ? "linear" : x.act;
        if (x.op == "conv" || x.op == "dw") p.l("kernel_shape", {x.k, x.k, x.c, x.op == "dw" ? 1 : x.o}).l("strides", {1, x.s, x.across(), 1}).l("dilations", {1, x.d, x.d, 1}).text("padding", x.k == 1 || valid ? "VALID" : x.s > 1 ? "SAME" : "SAME_TENSORFLOW").n("groups", x.op == "conv" ? x.groups : 1).yes("elementwise_add", x.inp.size() > 1).text("activation", act);
        else if (x.op == "maxpool") p.l("kernel_shape", {1, x.k, x.k, 1}).l("strides", {1, x.s, x.s, 1}).text("padding", x.k == 2 ? "VALID" : x.s == 2 ? "SAME" : "SAME_TENSORFLOW").text("activation", "linear");
        else if (x.op == "concat") p.text("concat_axis", "features");
        else if (x.op == "resize" || x.op == "bcast") p.l("resize_h_ratio_list", {x.op == "bcast" ? x.ho : 2}, true).l("resize_w_ratio_list", {x.op == "bcast" ? x.wo : 2}, true).l("resize_f_ratio_list", {1}, true).text("method", "nearest_neighbor").text("resize_bilinear_pixels_mode", "disabled");
        else if (x.op == "omove") {
            Json m;
            m.text("kind", x.mv.kind);
            if (x.mv.kind == "merge" || x.mv.kind == "split") m.n("k", x.mv.k);
            if (x.mv.kind == "d2s") m.n("sh", x.mv.sh).n("sw", x.mv.sw);
            p.text("conversion_type", "own_move").n("groups", 1).l("spatial_reshape_sizes", {x.ho, x.wo, x.o}).raw("move", m.done());
        }
        else if (x.op == "format_conversion") p.text("conversion_type", "spatial_reshape").n("groups", 1).l("spatial_reshape_sizes", {x.ho, x.wo, x.o}).l("input_windows", {1, 1, 1}).l("output_windows", {1, 1, 1});
        else if (x.op == "matmul") p.yes("dynamic_weights", true).yes("zp_comp_added", x.tr).yes("transpose_matmul_input", x.tr).l("kernel_shape", {1, 1, x.c, x.o}).n("groups", x.groups).l("input_windows", {1, 1, 1}).text("zp_correction_type", x.tr ? "zp_comp_weights" : "zp_comp_none").n("zp_comp_rank", x.tr).text("activation", "linear");
        else if (x.op == "reduce_max" || x.op == "reduce_sum") { p.n("groups", x.groups).l("reduce_axes", {3}); if (x.op == "reduce_sum") p.n("height_groups", 1).text("activation", "inv_pos"); }
        else if (x.op == "ew_sub") p.text("activation", "exp");
        else if (x.op == "gap") p.l("kernel_shape", {1, x.h, x.w, 1}).l("strides", {1, x.h, x.w, 1}).text("padding", "VALID").text("activation", "linear").yes("count_include_pad", true);
        else if (x.op == "space_to_depth") p.l("block_sizes", {x.s, x.s}).text("space_to_depth_type", "serial");
        else if (x.op == "depth_to_space") p.l("block_sizes", {x.s, x.s}).text("depth_to_space_type", "classic_crd");
        else if (x.op == "ew_mult" && x.bits == "a16_w16_a16") p.yes("dynamic_weights", true).text("activation", "linear").yes("is_softmax_mask", false).text("ew_mult_type", "on_mac").n("reduce_sum_groups", x.o);
        else if (x.op == "ew_mult") p.text("activation", "linear").text("ew_mult_type", "on_apu").yes("is_softmax_mask", false);
        else if (x.op == "feature_shuffle") p.n("groups", x.groups).l("groups_slice", {});
        else if (x.op == "ew_add" || x.op == "activation") p.text("activation", act);
        if (x.op == "ew_sub" || (x.op == "ew_mult" && x.cs[0] != x.cs[1])) p.raw("input_repeats", "[" + Json::list({1, 1, x.o / x.cs[0]}) + ", " + Json::list({1, 1, x.o / x.cs[1]}) + "]");
        std::vector<Str> to;
        for (auto& y : net.L) if (std::find(y.inp.begin(), y.inp.end(), x.name) != y.inp.end()) to.push_back(full(y.name + (border(y).empty() ? "" : "_pad")));
        auto names = [&](const std::vector<Str>& v) { Str o; for (auto& a : v) o += (o.empty() ? "" : ", ") + Json::quote(a); return "[" + o + "]"; };
        std::vector<Str> from;
        Str ish, osh;
        const Str pad = x.name + "_pad";
        for (auto& a : x.inp) { from.push_back(full(a)); const Q& i = net.at(a); ish += (ish.empty() ? "" : ", ") + Json::list({-1, i.ho, i.wo, i.o}); }
        const Str me = Json::list({-1, x.ho, x.wo, x.o});
        if (x.op == "input_layer") ish = me;
        if (!edge.empty()) {
            if (x.inp.size() > 1) throw Unsupported("layer " + x.name + ": a border in front of a layer with two inputs");
            const Q& a = net.at(x.inp[0]);
            const Str z = Json::list({-1, x.h + edge[0] + edge[1], x.w + edge[2] + edge[3], x.c});
            Json l, q, e;
            e.l("external_pad_params", {edge[0], edge[1], edge[2], edge[3], 0, 0});
            q.text("precision_mode", a.bits.size() > 3 && a.bits.compare(a.bits.size() - 3, 3, "a16") == 0 ? "a16_w16_a16" : "a8_w8_a8").yes("signed_output", a.sign);
            l.text("type", "external_pad").raw("input", names(from)).raw("output", names({full(x.name)})).raw("input_shapes", "[" + Json::list({-1, x.h, x.w, x.c}) + "]").raw("output_shapes", "[" + z + "]").raw("original_names", names({pad})).raw("params", e.done()).raw("quantization_params", q.done());
            L.raw(full(pad), l.done());
            for (auto* n : {"zero_point_in", "zero_point_out", "padding_const_value"}) Z.emplace_back(full(pad) + "/" + n + ":0.npy", npy(num(x.at("zero_point_in", 0))));
            from = {full(pad)}, ish = z;
        }
        for (size_t i = 0; i < std::max<size_t>(1, to.size()); i++) osh += (i ? ", " : "") + me;
        Json l, q;
        q.text("precision_mode", x.bits).yes("signed_output", x.sign);
        l.text("type", x.op == "gap" ? "avgpool" : x.op == "bcast" ? "resize" : x.op == "omove" ? "format_conversion" : x.op).raw("input", names(from)).raw("output", names(to)).raw("input_shapes", "[" + ish + "]").raw("output_shapes", "[" + osh + "]").raw("original_names", names({x.orig.empty() ? x.name : x.orig})).raw("params", p.done()).raw("quantization_params", q.done());
        L.raw(full(x.name), l.done());
        for (auto& [n, v] : x.P) Z.emplace_back(full(x.name) + "/" + n + ":0.npy", npy(v));
    }
    Json J;
    J.text("name", net.name).raw("layers", L.done());
    std::ofstream f(path, std::ios::binary);
    tarfile(f, net.name + ".hn", J.done());
    tarfile(f, net.name + ".q.npz", zip(Z));
    f.write(Str(10240, '\0').data(), 10240);
    if (!f) throw std::runtime_error("cannot write " + path);
}

}  // namespace oq
