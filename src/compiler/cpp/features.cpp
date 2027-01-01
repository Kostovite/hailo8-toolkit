#include "features.hpp"

#include <deque>
#include <mutex>
#include <shared_mutex>

namespace owncc {
namespace {
struct Names { std::shared_mutex m; std::unordered_map<std::string, int> ix; std::deque<std::string> v; };
Names& names() { static Names n; return n; }
}  // namespace
int sym(const std::string& s) {
    Names& n = names();
    { std::shared_lock<std::shared_mutex> g(n.m); auto i = n.ix.find(s); if (i != n.ix.end()) return i->second; }
    std::unique_lock<std::shared_mutex> g(n.m);
    auto r = n.ix.emplace(s, int(n.v.size()));
    if (r.second) n.v.push_back(s);
    return r.first->second;
}
const std::string& name_of(int id) { Names& n = names(); std::shared_lock<std::shared_mutex> g(n.m); return n.v[size_t(id)]; }
i64 code(const std::string& s) { return (i64(1) << 40) + sym(s); }

#define F(n, v) e.f.set(SYM(n), i64(v))
#define X(n, v) e.X.set(SYM(n), i64(v))
#define T(n, v) e.T.set(SYM(n), i64(v))
namespace {
// all flag names of the libraries exist; those a layer kind does not set are 0
void default_flags(Spec& e) {
    static const std::vector<int> ids = [] {
        std::vector<int> o;
        for (const char* s : {"bz", "no", "odd", "pf", "pz", "fr", "i1p", "i1f", "i11", "br", "ip", "op", "if_", "of_", "i1", "o1", "hs", "Gc", "Rm", "N", "wr", "Wc", "ho2", "od", "Wo", "of2", "anyrow", "or_", "cr", "W1", "in1", "on1", "c4", "V1", "sp", "ceq", "C3", "K3", "Cb", "crn", "c2", "k2", "k1r", "i1h", "od2", "Vc", "vr", "wh"}) o.push_back(sym(s));
        return o;
    }();
    for (int i : ids) if (!e.f.has(i)) e.f.set(i, i64(0));
}
i64 form(const Buf& b) { return b.row ? CODE("row") : CODE("cons"); }
void numbers(Spec& e, const Layer& x) {
    int bz = 0;
    if (auto b = x.get("bias")) {
        int lo = 0, hi = 0;
        if (b->size()) { lo = *std::min_element(b->v.begin(), b->v.end()); hi = *std::max_element(b->v.begin(), b->v.end()); }
        bz = lo == 0 && hi == 0 ? 0 : hi > lo ? 1 : 2;
    }
    F("bz", bz);
    e.fr = x.num("elementwise_addition/feed_repeat", 0); F("fr", e.fr);
    e.br = x.num("bias_feed_repeat", 1); F("br", e.br);
    F("sh", x.num("output_stage/mult_shift", 0));
    e.pz = x.num("padding_const_value", 0) != 0; F("pz", e.pz);
    F("zi", x.num("zero_point_in", 0) != 0);
}
// pieces along the image width: what they need of the full source row
void strip_terms(Spec& e, const Layer& x, i64 W, i64 V, i64 G, i64 R, i64 LN) {
    const Strip& s = x.sd;
    const i64 C = up(x.c, LN), WF = s.WF;
    F("sp", s.sp);
    X("x0", s.x0); X("WF", WF);
    T("x0", s.x0); T("WF", WF); T("WFc", WF * x.c); T("WFC", WF * C * 8); T("WWc", (WF - W) * x.c); T("W1c", (W + 1) * x.c); T("W1C", (W + 1) * C * 8); T("Wp", W + 1); T("Wp2", W + 2); T("W2c", (W + 2) * x.c);
    T("accF", 16 * C * (2 * WF + 1)); T("accG", 16 * G * R * (2 * WF + 1)); T("WF21", 2 * WF + 1); T("WF2", 2 * WF); T("V2s", std::max<i64>(2 * V - (s.sp == 0 ? 4 : 2), 0)); T("WFW", WF - W); T("WFx", WF - s.x0);
    T("WcG", (W + 1) * x.c * G); T("W2cG", (W + 2) * x.c * G);
}
// classes used by the program keys only
void classes(Spec& e, i64 W, i64 V, const Layer& x) {
    F("hv", (up(x.wo, 4) % 2) * std::min<i64>(up(x.wo, 8), 4)); F("W4", std::min<i64>(W, 4)); F("W4p", W < 4 ? W : 4 + W % 2); F("R3", std::min<i64>(e.R, 3)); F("N2", std::min<i64>(e.nsc, 2)); F("V3", std::min<i64>(V, 3)); F("V4", std::min<i64>(V, 4)); F("c5", std::min<i64>(e.c, 5));
    F("ho3", std::min<i64>(x.ho, 3)); F("ho4", std::min<i64>(x.ho, 4));
}
}  // namespace

Spec conv_spec(const Layer& x, const Bufs& I0, const Bufs& O0, i64 n, const Variant& v, const Unit& u) {
    Spec e;
    const i64 LN = u.LN, LO = u.LO;
    Bufs I = I0, O = O0;
    numbers(e, x);
    const i64 W = up(x.w, LN), V = up(x.wo, LN), O8 = up(x.o, LN), OL = O8, C = up(x.c, LN), G = v.G, R = up(OL, n * G), c = x.c, o = x.o, m = n;
    e.ho = x.ho; e.V = V; e.R = R; e.G = G; e.c = c; e.w = x.w; e.h = x.h; e.nsc = n; e.LN = LN; e.od = v.od; e.ip = I[0].p; e.op = O[0].p;
    const i64 VO = up(x.wo, LO), oO = up(o, LO) * LO, VN = (e.op ? 1 : VO) * LN * m * G * R;
    for (Buf& b : O) if (b.n > 1 && !b.row) b.S = VN;
    const i64 wr = x.w % LN * 8 / LN, vr = x.wo % LN * 8 / LN, Goo = up(o - LN * G * m * (R - 1), LN);
    F("h", x.h); F("w", x.w); F("c", c); F("ho", x.ho); F("wo", x.wo); F("o", o); F("nsc", n); F("k", x.k);
    F("W", W); F("V", V); F("O8", O8); F("OL", OL); F("G", G); F("R", R); F("C", C); F("dup", 0); F("Wc", W < 8 ? W : 8 + W % 2); F("wr", wr); F("vr", vr); F("ho2", x.h % 2); F("N", std::min<i64>(n, 3));
    F("ip", e.ip); F("op", e.op); F("hs", I[0].host); F("if_", form(I[0])); F("of_", form(O[0]));
    e.f.set(SYM("od"), code(v.od)); e.f.set(SYM("odd"), {code(v.od), 0});
    F("W2k", std::min<i64>(W, 2)); F("W3", std::min<i64>(W, 3)); F("R2", std::min<i64>(R, 2)); F("c5", std::min<i64>(c, 5)); F("pf", OL % (m * G) != 0); F("wl", (x.w - 1) % LN * 8 / LN / 2); F("fu", I.size() > 1);
    F("i1p", I.back().p); F("i1f", form(I.back())); F("i11", I.back().n == 1); F("no", O.size()); F("Go", std::min<i64>(Goo, 9)); F("Gc", std::min<i64>(G, 4)); F("Rm", std::min<i64>(R, 3) - 1); F("Wo", W % 2); F("i1", I[0].n == 1); F("o1", O[0].n == 1);
    bool any = false;
    for (Buf& b : O) any |= b.row;
    F("anyrow", any); F("or_", o % 8); F("cr", c % 8); F("W1", std::min<i64>(W, 2)); F("V1", std::min<i64>(V, 2)); F("in1", std::min<i64>(I[0].n, 6)); F("on1", std::min<i64>(O[0].n, 6)); F("c4", std::min<i64>(c, 9)); F("ho3", std::min<i64>(x.ho, 3));
    e.f.set(SYM("of2"), {e.op, form(O[0]), O[0].n == 1});
    X("c", c); X("C", C); X("c8", LN * C); X("o", o); X("O8", O8); X("o8", LN * O8); X("h", x.h); X("w", x.w); X("w8", LN * W); X("W", W); X("wo", x.wo); X("V", V); X("ho", x.ho); X("G", G); X("G8", LN * G); X("OL", OL); X("R", R); X("GR", G * R); X("n", n);
    X("U", I[0].u); X("T", I[0].S); X("nr", I[0].n); X("Q", O[0].u); X("X", O[0].S); X("m", O[0].n); X("cG", c * G); X("cG1", c * (G - 1)); X("cR", c * R); X("cGR", c * G * R); X("G81", LN * (G - 1)); X("GR8", LN * G * R); X("R1", R - 1); X("wr", wr); X("vr", vr);
    X("o0", std::min(LN * G * R, o)); X("oN", LN * m * G * R); X("oV", (e.op ? 1 : V) * LN * O8); X("cW", (e.ip ? 1 : W) * c); X("oR", (e.op ? 1 : V) * LN * m * G * R); X("G8n", LN * G * m); X("oL", o - LN * m * G * (R - 1)); X("W2", W / 2); X("Go", Goo); X("Go8", LN * Goo); X("H2", x.h / 2); X("C1", c - 1);
    X("Vo", (e.op ? 1 : V) * o); X("no2", (i64(1) << (O.size() + 1)) - 2); X("no", O.size()); X("VO", VO); X("oO", oO); X("VN", VN); X("VN1", VN - (e.op ? 1 : V)); X("V11", V + 1); X("W21", 2 * W + 1); X("WR1", W * R - 1); X("WGN", W * LN * G * m); X("WGN1", W * LN * G * m - W); X("WGNR", W * LN * G * m * (R - 1));
    if (I.size() > 1) { X("U1", I[1].u); X("n1", I[1].n); X("T1", I[1].S); X("fr", e.fr); X("K1", (I[1].n - 1) * I[1].S); }
    T("wr1", c * G * (R - 1) * x.k * x.k); T("wl", up(c * G * R * x.k * x.k, 8));
    if (x.sd.piece) { F("fu", 2 + (I.size() > 1)); strip_terms(e, x, W, V, G, R, LN); }
    const i64 q = 16 * G * R;
    T("acc", q * (2 * W + 1)); T("acc1", q); T("acc4", 16 * G * (R * W - 1)); T("accv", q * (2 * V + 1));   // room for partial sums inside the subcluster (of 2048)
    default_flags(e);
    classes(e, W, V, x);
    return e;
}

Spec simple_spec(const Layer& x, const Bufs& I0, const Bufs& O0, const Variant& v, const Unit& u) {
    Spec e;
    const i64 LN = u.LN, LI = u.LI, LO = u.LO;
    Bufs I = I0, O = O0;
    numbers(e, x);
    const i64 W = up(x.w, LN), V = up(x.wo, LN), c = x.cs.at(0), o = x.o, c1 = x.cs.size() > 1 ? x.cs[1] : 0, C = up(c, LN), C1 = up(c1, LN), O8 = up(o, LN);
    e.ho = x.ho; e.V = V; e.c = c; e.w = x.w; e.h = x.h; e.LN = LN; e.od = v.od; e.ip = I[0].p; e.op = O[0].p;
    const i64 ev = o > 4 ? o + o % 2 : 8, VN = u.plain() ? (e.op ? 1 : V) * ev : (e.op ? 1 : up(x.wo, LO)) * (o > 4 ? up(o, 4) * 4 : 8);
    for (Buf& b : O) if (b.n > 1 && !b.row) b.S = VN;
    const i64 wr = x.w % LN, vr = x.wo % LN, cr = c % LN;
    F("h", x.h); F("w", x.w); F("o", o); F("ho", x.ho); F("wo", x.wo); F("k", x.k);
    F("W", W); F("V", V); F("C", C); F("O8", O8); F("c", c); F("ip", e.ip); F("op", e.op); F("hs", I[0].host); F("if_", form(I[0])); F("of_", form(O[0])); F("i1p", I.back().p); F("i1f", form(I.back())); F("i1h", I.back().host); F("i11", I.back().n == 1); F("i1", I[0].n == 1); F("o1", O[0].n == 1);
    F("no", O.size()); F("Wc", W < 8 ? W : 8 + W % 2); F("W2k", std::min<i64>(W, 2)); F("wr", wr); F("vr", vr); F("ho2", x.h % 2); F("ho3", std::min<i64>(x.ho, 3)); F("C3", std::min<i64>(C, 3)); F("K3", std::min<i64>(C1, 3)); F("cr", cr); F("k1r", c1 % LN); F("or_", o % LN); F("Wo", W % 2); F("wh", x.w % 8 >= 1 && x.w % 8 <= 4);
    F("W1", std::min<i64>(W, 2)); F("V1", std::min<i64>(V, 2)); F("c4", std::min<i64>(c, 9));
    bool any = false;
    for (Buf& b : O) any |= b.row;
    F("anyrow", any); F("od2", o % 2); F("in1", std::min<i64>(I[0].n, 6)); F("on1", std::min<i64>(O[0].n, 6)); F("Cb", C > 1); F("crn", cr > 0); F("c2", c % 2); F("k2", c1 % 2); F("Vc", std::min<i64>(V, 3)); F("nsc", 1); F("fu", 0); F("G", 1); F("R", 1); F("Go", 0); F("Rm", 0); F("N", 1); F("Gc", 1); F("R2", 0);
    F("Vo", V < 8 ? V : 8 + V % 2); F("ceq", (C == C1) * (1 + (cr > 0))); e.f.set(SYM("od"), code(v.od));
    X("c", c); X("C", C); X("c8", LN * C); X("o", o); X("O8", O8); X("o8", LN * O8); X("h", x.h); X("w", x.w); X("w8", LN * W); X("W", W); X("wo", x.wo); X("V", V); X("ho", x.ho); X("U", I[0].u); X("T", I[0].S); X("nr", I[0].n); X("Q", O[0].u); X("X", O[0].S); X("m", O[0].n); X("VN", VN);
    X("ce", c + c % 2); X("oe", o + o % 2); X("ev", ev); X("W2", W / 2); X("C1", c - 1); X("no", O.size()); X("no2", (i64(1) << (O.size() + 1)) - 2); X("VN1", VN - (e.op ? 1 : V)); X("wr", wr); X("vr", vr); X("V11", V + 1); X("cr", cr); X("C81", C - 1); X("W11", W - 1); X("G", 1);
    X("wq", LN * C + 4 * up(x.k * x.k * LN * C, 64)); X("hW", x.ho * W); X("cW_", c * W);
    if (x.sd.join) { const i64 Wb = x.sd.Wb; X("Wb", Wb); X("Wab", Wb + W); F("Wb3", std::min<i64>(Wb, 3)); F("Wa3", std::min<i64>(W, 3)); }
    X("kC1", x.k * x.k * (C - 1));
    const i64 VO = up(x.wo, LO), oO = up(o, LO) * LO, WI = up(x.w, LI), cI = up(c, LI) * LI;
    X("WI", WI); X("VO", VO); X("oO", oO); X("cI", cI); X("VoO", VO * oO); X("Vo_", VO * o); X("WcI", WI * cI); X("Wc_", WI * c);
    if (I.size() > 1) { X("kW_", c1 * W); X("c1", c1); X("K8", C1); X("k8", LN * C1); X("U1", I[1].u); X("n1", I[1].n); X("T1", I[1].S); X("K1", (I[1].n - 1) * I[1].S); X("c1e", c1 + c1 % 2); X("Wc1", (I[1].p ? 1 : W) * c1); X("k1r", c1 % LN); X("c88", LN * C + LN * C1); }
    const i64 Vp = e.op ? 1 : V, Wp = e.ip ? 1 : W, ce = c + c % 2, k8 = LN * C1;
    T("cW", Wp * c); T("cW8", Wp * LN * C); T("ceW", Wp * ce); T("oV", Vp * o); T("o8V", Vp * LN * O8); T("evV", VN); T("oV1", Vp * (o - 1)); T("o8V1", Vp * (LN * O8 - 1)); T("evV1", Vp * (ev - 1)); T("cW1", Wp * (c - 1)); T("c8W1", Wp * (LN * C - 1)); T("oV8", Vp * (LN * O8 - LN)); T("cW8m", Wp * (LN * C - LN));
    if (x.sd.join) {
        const i64 w = x.sd.Wb;
        T("cWb", c * w); T("c8Wb", LN * C * w); T("evWb", ev * w); T("Wb1", w - 1); T("cWb1", w * (c - 1)); T("c8Wb1", w * (LN * C - 1)); T("evWb1", w * (ev - 1)); T("evWa", ev * W); T("evWa1", W * (ev - 1)); T("c8W7", W * (LN * C - LN)); T("c8Wb7", w * (LN * C - LN)); T("Wc8", W * LN * C);
    }
    if (I.size() > 1) { T("c1W", Wp * c1); T("k8W", Wp * k8); T("c1W1", Wp * (c1 - 1)); T("k8W1", Wp * (k8 - 1)); T("c1V", Vp * c1); T("cV", Vp * c); T("c8V", Vp * LN * C); }
    T("W_2", std::max<i64>(W - 2, 0)); T("V_2", std::max<i64>(V - 2, 0)); T("W_3", std::max<i64>(W - 3, 0));
    if (x.sd.piece) { strip_terms(e, x, W, V, 1, 1, LN); F("fu", 2); }
    default_flags(e);
    F("cr3", cr);
    classes(e, W, V, x);
    return e;
}
#undef F
#undef X
#undef T

namespace {
bool isname(const std::string& s) { if (s.empty()) return false; for (char c : s) if (!isalnum(static_cast<unsigned char>(c)) && c != '_') return false; return true; }
bool isnum(const std::string& s) { if (s.empty()) return false; for (char c : s) if (!isdigit(static_cast<unsigned char>(c))) return false; return true; }
[[noreturn]] void unknown(const std::string& s) { fail("library term not understood: " + s); }
// "(a-1)" -> a, 1
bool less(const std::string& s, std::string* a, i64* i) {
    if (s.size() < 5 || s[0] != '(' || s.back() != ')') return false;
    auto p = split(s.substr(1, s.size() - 2), "-");
    if (p.size() != 2 || !isname(p[0]) || !isnum(p[1])) return false;
    *a = p[0]; *i = std::stoll(p[1]);
    return true;
}
}  // namespace
Term Term::word(const std::string& s) {
    Term t;
    if (isname(s)) { t.a = sym(s); return t; }
    if ((starts(s, "up(") || starts(s, "dn(")) && s.back() == ')') {
        auto p = split(s.substr(3, s.size() - 4), "/");
        if (p.size() == 2 && isname(p[0]) && isnum(p[1])) { t.k = s[0] == 'u' ? UPD : DND; t.a = sym(p[0]); t.d = std::stoll(p[1]); return t; }
        unknown(s);
    }
    auto q = split(s, "//");
    if (q.size() == 2 && isname(q[0]) && isnum(q[1])) { t.k = DIV; t.a = sym(q[0]); t.d = std::stoll(q[1]); return t; }
    q = split(s, "*");
    if (q.size() != 2 || !isname(q[0])) unknown(s);
    t.a = sym(q[0]);
    if (isname(q[1])) { t.k = MUL; t.b = sym(q[1]); return t; }
    std::string b;
    if (!less(q[1], &b, &t.i) || t.i != 1) unknown(s);
    t.k = MULM; t.b = sym(b);
    return t;
}
i64 Term::word(const Spec& e) const {
    switch (k) {
        case NAME: return e.T.has(a) ? e.T.get(a) : e.X.get(a);
        case MUL: return e.X.get(a) * e.X.get(b);
        case MULM: return e.X.get(a) * (e.X.get(b) - 1);
        case UPD: return up(e.X.get(a), d);
        case DND: case DIV: return fdiv(e.X.get(a), d);
        default: fail("term");
    }
}
Term Term::counter(const std::string& s) {
    Term t;
    if (s == "const") { t.k = CONST; return t; }
    if (starts(s, "2*")) { t.k = TWICE; t.a = sym(s.substr(2)); return t; }
    if (starts(s, "up") && ends(s, "/2") && isname(s.substr(2, s.size() - 4))) { t.k = UPHALF; t.a = sym(s.substr(2, s.size() - 4)); return t; }
    std::string a, b;
    if (s[0] == '(') {
        auto h = split(s, ")//2*");
        if (h.size() == 2) { if (!less(h[0] + ")", &a, &t.i) || !isname(h[1])) unknown(s); t.k = HALFM; t.a = sym(a); t.b = sym(h[1]); return t; }
        auto q = split(s, "*");
        if (q.size() != 2 || !less(q[0], &a, &t.i) || !less(q[1], &b, &t.j)) unknown(s);
        t.k = LESS; t.a = sym(a); t.b = sym(b);
        return t;
    }
    auto q = split(s, "//");
    if (q.size() > 2 || (q.size() == 2 && !isnum(q[1]))) unknown(s);
    if (q.size() == 2) t.d = std::stoll(q[1]);
    t.k = PROD;
    for (auto& p : split(q[0], "*")) { if (!isname(p)) unknown(s); t.m.push_back(sym(p)); }
    return t;
}
i64 Term::counter(const Spec& e) const {
    // join along the width: the second loop runs over the strips of the second input
    auto x = [&](int id) { return id == SYM("V") && e.X.has(SYM("Wb")) ? e.X.get(SYM("Wb")) : e.X.get(id); };
    switch (k) {
        case TWICE: return 2 * x(a);
        case UPHALF: return up(x(a), 2);
        case HALFM: return fdiv(x(a) - i, 2) * x(b);
        case LESS: return (x(a) - i) * (x(b) - j);
        case PROD: { i64 v = 1; for (int q : m) v *= x(q); return fdiv(v, d); }
        default: fail("term");
    }
}
}  // namespace owncc
