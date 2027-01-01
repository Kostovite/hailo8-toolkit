// onnx.cpp: see onnx.hpp
#include "onnx.hpp"
#include <fstream>
#include <iterator>

namespace oq {
namespace {

struct Span { const uint8_t* p = nullptr; size_t n = 0; Str text() const { return Str(reinterpret_cast<const char*>(p), n); } };
struct Field { int f = 0, w = 0; uint64_t i = 0; Span b; };
using Fields = std::vector<Field>;

[[noreturn]] void bad(const Str& s) { throw std::runtime_error(s); }

uint64_t varint(const Span& b, size_t& i) {
    uint64_t v = 0;
    for (int s = 0; ; s += 7) {
        if (i >= b.n || s > 63) bad("not a protobuf file");
        const uint8_t c = b.p[i++];
        v |= uint64_t(c & 127) << s;
        if (c < 128) return v;
    }
}

Fields fields(const Span& b) {
    Fields o;
    for (size_t i = 0; i < b.n;) {
        const uint64_t k = varint(b, i);
        Field f;
        f.f = int(k >> 3);
        f.w = int(k & 7);
        if (f.w == 0) f.i = varint(b, i);
        else {
            const size_t m = f.w == 2 ? size_t(varint(b, i)) : f.w == 1 ? 8 : f.w == 5 ? 4 : 0;
            if (!m && f.w != 2) bad("not a protobuf file");
            if (m > b.n - i) bad("the file is cut off");
            f.b = {b.p + i, m};
            i += m;
        }
        o.push_back(f);
    }
    return o;
}

const Field* one(const Fields& L, int f) { for (auto& q : L) if (q.f == f) return &q; return nullptr; }
Str text(const Fields& L, int f) { auto q = one(L, f); return q ? q->b.text() : Str(); }

Ints ints(const Fields& L, int f) {
    Ints o;
    for (auto& q : L) {
        if (q.f != f) continue;
        if (q.w == 0) o.push_back(i64(q.i));
        else for (size_t i = 0; i < q.b.n;) o.push_back(i64(varint(q.b, i)));
    }
    return o;
}

template <class T> void raw(const Span& b, Vec& v) {
    for (size_t i = 0; i + sizeof(T) <= b.n; i += sizeof(T)) { T x; std::memcpy(&x, b.p + i, sizeof(T)); v.push_back(double(x)); }
}

double half(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const double v = e == 31 ? (m ? std::nan("") : INF) : e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h >> 15 ? -v : v;
}

std::pair<Str, Nd> tensor(const Span& b) {
    const Fields L = fields(b);
    Nd a;
    a.d = ints(L, 1);
    const auto ty_ = one(L, 2);
    const int ty = ty_ ? int(ty_->i) : 1;
    const auto loc = one(L, 14);
    if (one(L, 13) || (loc && loc->i == 1)) bad("ONNX with weights in extra files: save it as one file");
    a.isint = !(ty == 1 || ty == 10 || ty == 11);
    a.ty = ty;
    if (auto r = one(L, 9)) {
        const Span& q = r->b;
        switch (ty) {
        case 1: raw<float>(q, a.v); break;
        case 2: case 9: raw<uint8_t>(q, a.v); break;
        case 3: raw<int8_t>(q, a.v); break;
        case 4: raw<uint16_t>(q, a.v); break;
        case 5: raw<int16_t>(q, a.v); break;
        case 6: raw<int32_t>(q, a.v); break;
        case 7: raw<int64_t>(q, a.v); break;
        case 10: for (size_t i = 0; i + 2 <= q.n; i += 2) { uint16_t h; std::memcpy(&h, q.p + i, 2); a.v.push_back(half(h)); } break;
        case 11: raw<double>(q, a.v); break;
        case 12: raw<uint32_t>(q, a.v); break;
        case 13: raw<uint64_t>(q, a.v); break;
        default: bad("tensor data type " + str(ty) + " is not supported");
        }
    } else if (ty == 1 || ty == 11) {
        for (auto& q : L) if (q.f == (ty == 1 ? 4 : 10)) { if (ty == 1) raw<float>(q.b, a.v); else raw<double>(q.b, a.v); }
    } else {
        for (i64 v : ints(L, ty == 7 ? 7 : ty == 12 || ty == 13 ? 11 : 5)) a.v.push_back(ty == 10 ? half(uint16_t(v)) : double(v));
    }
    i64 n = 1;
    for (i64 d : a.d) n *= d;
    if (a.v.size() == 1 && n != 1) a.v.assign(size_t(n), a.v[0]);
    if (i64(a.v.size()) != n) bad("a tensor with a wrong number of values");
    return {text(L, 8), a};
}

std::pair<Str, Attr> attribute(const Span& b) {
    const Fields L = fields(b);
    Attr a;
    a.raw = Span(b).text();
    const auto ty = one(L, 20);
    a.kind = ty ? int(ty->i) : 0;
    if (a.kind == 1) { if (auto q = one(L, 2)) { Vec v; raw<float>(q->b, v); a.f = v.at(0); } }
    else if (a.kind == 2) { if (auto q = one(L, 3)) a.i = i64(q->i); }
    else if (a.kind == 3) a.s = text(L, 4);
    else if (a.kind == 4) a.t = tensor(one(L, 5)->b).second;
    else if (a.kind == 6) { for (auto& q : L) if (q.f == 7) raw<float>(q.b, a.fs); }
    else if (a.kind == 7) a.is = ints(L, 8);
    return {text(L, 1), a};
}

Value value(const Span& b) {
    const Fields L = fields(b);
    Value v{text(L, 1), {}, 1, b.text()};
    const auto t = one(L, 2);
    if (!t) return v;
    const Fields T = fields(t->b);
    const auto q = one(T, 1);
    if (!q) return v;
    const Fields Q = fields(q->b);
    if (auto e = one(Q, 1)) v.ty = int(e->i);
    const auto s = one(Q, 2);
    if (!s) return v;
    for (auto& d : fields(s->b)) { const Fields D = fields(d.b); const auto n = one(D, 1); v.dims.push_back(n ? i64(n->i) : -1); }
    return v;
}

}  // namespace

Model read_onnx(const Str& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) bad("cannot open " + path);
    const std::vector<char> B((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const Fields L = fields({reinterpret_cast<const uint8_t*>(B.data()), B.size()});
    const auto g = one(L, 7);
    if (!g) bad(path + " is not an ONNX model");
    Model m;
    std::vector<Value> in;
    if (auto v = one(L, 1)) m.ir = i64(v->i);
    for (auto& q : L) if (q.f == 8) { const Fields O = fields(q.b); const auto v = one(O, 2); m.opsets.push_back({text(O, 1), v ? i64(v->i) : 1}); }
    for (auto& q : fields(g->b)) {
        if (q.f == 5) m.init.insert(tensor(q.b));
        else if (q.f == 11) in.push_back(value(q.b));
        else if (q.f == 12) m.outputs.push_back(value(q.b));
        else if (q.f == 1) {
            Node n;
            for (auto& r : fields(q.b)) {
                if (r.f == 1) n.inp.push_back(r.b.text());
                else if (r.f == 2) n.out.push_back(r.b.text());
                else if (r.f == 3) n.name = r.b.text();
                else if (r.f == 4) n.op = r.b.text();
                else if (r.f == 7) n.domain = r.b.text();
                else if (r.f == 5) n.attr.push_back(attribute(r.b));
            }
            m.nodes.push_back(n);
        }
    }
    for (auto& v : in) if (!m.init.count(v.name)) m.inputs.push_back(v);
    return m;
}

// ---- writing
namespace {

void wvar(Str& o, uint64_t v) { while (v > 127) { o += char((v & 127) | 128); v >>= 7; } o += char(v); }
void wint(Str& o, int f, i64 v) { wvar(o, uint64_t(f) << 3); wvar(o, uint64_t(v)); }
void wstr(Str& o, int f, const Str& s) { wvar(o, uint64_t(f) << 3 | 2); wvar(o, s.size()); o += s; }
void wflt(Str& o, int f, double v) { const float x = float(v); wvar(o, uint64_t(f) << 3 | 5); o.append(reinterpret_cast<const char*>(&x), 4); }

uint16_t tohalf(double v) {
    if (std::isnan(v)) return 0x7e00;
    const uint16_t s = std::signbit(v) ? 0x8000 : 0;
    v = std::fabs(v);
    if (v >= 65520) return s | 0x7c00;
    if (v < std::ldexp(1., -14)) return uint16_t(s | uint16_t(rint2(std::ldexp(v, 24))));
    int e; std::frexp(v, &e);
    const double m = rint2(std::ldexp(v, 11 - e));   // 1024 .. 2048
    return uint16_t(s | uint16_t(((e + 14) << 10) + (m - 1024)));
}

template <class T> void put(const Vec& v, void* to) {
    T* p = static_cast<T*>(to);
    for (size_t i = 0; i < v.size(); i++) {
        if constexpr (std::is_integral_v<T>) p[i] = v[i] >= double(std::numeric_limits<T>::max()) ? std::numeric_limits<T>::max() : v[i] <= double(std::numeric_limits<T>::min()) ? std::numeric_limits<T>::min() : T(v[i]);
        else p[i] = T(v[i]);
    }
}
template <class T> Vec get(const void* q, size_t n) { const T* p = static_cast<const T*>(q); return Vec(p, p + n); }

Str wtensor(const Str& name, const Nd& a) {
    Str o;
    for (i64 d : a.d) wint(o, 1, d);
    wint(o, 2, a.ty);
    if (!name.empty()) wstr(o, 8, name);
    Str r(a.v.size() * type_bytes(a.ty), '\0');
    store(a, a.ty, r.data());
    wstr(o, 9, r);
    return o;
}

Str wattr(const Str& name, const Attr& a) {
    if (!a.raw.empty()) return a.raw;
    Str o;
    wstr(o, 1, name);
    if (a.kind == 1) wflt(o, 2, a.f);
    else if (a.kind == 2) wint(o, 3, a.i);
    else if (a.kind == 3) wstr(o, 4, a.s);
    else if (a.kind == 4) wstr(o, 5, wtensor("", a.t));
    else if (a.kind == 6) for (double v : a.fs) wflt(o, 7, v);
    else if (a.kind == 7) for (i64 v : a.is) wint(o, 8, v);
    else bad("attribute " + name + " cannot be written");
    wint(o, 20, a.kind);
    return o;
}

Str wvalue(const Value& v) {
    if (!v.raw.empty()) return v.raw;
    Str o, t, s;
    wstr(o, 1, v.name);
    if (v.ty < 0) return o;   // name only
    for (i64 d : v.dims) { Str q; if (d >= 0) wint(q, 1, d); wstr(s, 1, q); }
    wint(t, 1, v.ty);
    wstr(t, 2, s);
    Str y; wstr(y, 1, t); wstr(o, 2, y);
    return o;
}

}  // namespace

size_t type_bytes(int ty) {
    switch (ty) { case 1: case 6: case 12: return 4; case 2: case 3: case 9: return 1; case 4: case 5: case 10: return 2; case 7: case 11: case 13: return 8; default: bad("tensor data type " + str(ty) + " is not supported"); }
}

void store(const Nd& a, int ty, void* to) {
    switch (ty) {
    case 1: put<float>(a.v, to); break;
    case 2: put<uint8_t>(a.v, to); break;
    case 9: for (size_t i = 0; i < a.v.size(); i++) static_cast<uint8_t*>(to)[i] = a.v[i] != 0; break;
    case 3: put<int8_t>(a.v, to); break;
    case 4: put<uint16_t>(a.v, to); break;
    case 5: put<int16_t>(a.v, to); break;
    case 6: put<int32_t>(a.v, to); break;
    case 7: put<int64_t>(a.v, to); break;
    case 10: for (size_t i = 0; i < a.v.size(); i++) static_cast<uint16_t*>(to)[i] = tohalf(a.v[i]); break;
    case 11: put<double>(a.v, to); break;
    case 12: put<uint32_t>(a.v, to); break;
    case 13: put<uint64_t>(a.v, to); break;
    default: bad("tensor data type " + str(ty) + " is not supported");
    }
}

Vec fetch(const void* q, size_t n, int ty) {
    switch (ty) {
    case 1: return get<float>(q, n);
    case 2: case 9: return get<uint8_t>(q, n);
    case 3: return get<int8_t>(q, n);
    case 4: return get<uint16_t>(q, n);
    case 5: return get<int16_t>(q, n);
    case 6: return get<int32_t>(q, n);
    case 7: return get<int64_t>(q, n);
    case 10: { Vec o(n); for (size_t i = 0; i < n; i++) o[i] = half(static_cast<const uint16_t*>(q)[i]); return o; }
    case 11: return get<double>(q, n);
    case 12: return get<uint32_t>(q, n);
    case 13: return get<uint64_t>(q, n);
    default: bad("tensor data type " + str(ty) + " is not supported");
    }
}

Str pack_onnx(const std::vector<Node>& nodes, const Tensors& init, const std::vector<Value>& in, const std::vector<Value>& out, const std::vector<std::pair<Str, i64>>& opsets, i64 ir) {
    Str g, o;
    for (auto& n : nodes) {
        Str q;
        for (auto& t : n.inp) wstr(q, 1, t);
        for (auto& t : n.out) wstr(q, 2, t);
        if (!n.name.empty()) wstr(q, 3, n.name);
        wstr(q, 4, n.op);
        for (auto& a : n.attr) wstr(q, 5, wattr(a.first, a.second));
        if (!n.domain.empty()) wstr(q, 7, n.domain);
        wstr(g, 1, q);
    }
    wstr(g, 2, "g");
    for (auto& t : init.v) wstr(g, 5, wtensor(t.first, *t.second));
    for (auto& v : in) wstr(g, 11, wvalue(v));
    for (auto& v : out) wstr(g, 12, wvalue(v));
    wint(o, 1, ir);
    wstr(o, 7, g);
    for (auto& s : opsets) { Str q; if (!s.first.empty()) wstr(q, 1, s.first); wint(q, 2, s.second); wstr(o, 8, q); }
    return o;
}

}  // namespace oq
