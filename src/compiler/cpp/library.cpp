#include "library.hpp"

#include <cmath>
#include <cstdlib>

namespace owncc {
// ---- coded JSON
const Coded* Coded::get(const char* k) const { const int id = sym(k); for (auto& p : m) if (p.first.t == TEXT && p.first.s == id) return &p.second; return nullptr; }
const Coded& Coded::at(const char* k) const { auto p = get(k); if (!p) fail(std::string("library without ") + k); return *p; }
Seq Coded::seq() const { if (t == TREE) return tree; if (t == LIST && a.empty()) return nothing(); fail("library: program expected"); }
void Coded::key(Key& k) const {
    switch (t) {
        case NUL: k.push_back(CODE("none")); break;
        case INT: k.push_back(i); break;
        case REAL: k.push_back(i64(d)); break;
        case TEXT: k.push_back(code(name_of(s))); break;
        case LIST: for (auto& x : a) x.key(k); break;
        default: fail("library: key expected");
    }
}
namespace {
struct Reader {
    const char *p, *e;
    std::unordered_map<u64, std::vector<Seq>> pool;   // equal trees are kept once
    std::unordered_map<std::string, int> names;
    [[noreturn]] void bad() { fail("library: broken file"); }
    char cur() { if (p >= e) bad(); return *p; }
    void eat(char c) { if (cur() != c) bad(); p++; }
    bool lit(const char* w) { size_t n = strlen(w); if (size_t(e - p) < n || memcmp(p, w, n)) return false; p += n; return true; }
    Seq share(std::vector<Node> v) {
        Seq s = ::owncc::seq(std::move(v));
        auto& l = pool[s->h];
        for (auto& x : l) if (same(x, s)) return x;
        l.push_back(s);
        return s;
    }
    u32 word() { u64 v = 0; if (!isdigit(static_cast<unsigned char>(cur()))) bad(); while (p < e && *p >= '0' && *p <= '9') v = v * 10 + u64(*p++ - '0'); return u32(v); }
    Node node() {
        Node n;
        if (lit("{\"t\":[\"r\",")) {
            n.a = word();
            if (!lit(",{\"t\":[")) bad();
            n.w[0] = word(); eat(','); n.w[1] = word(); eat(','); n.w[2] = word();
            if (!lit("]}]}")) bad();
            return n;
        }
        if (!lit("{\"t\":[\"l\",")) bad();
        n.t = Node::LOOP;
        if (cur() != '{') { n.a = word(); eat(','); }
        if (!lit("{\"t\":[")) bad();
        n.b = nodes();
        if (!lit("]}")) bad();
        return n;
    }
    Seq nodes() {   // after {"t":[
        std::vector<Node> v;
        if (cur() != ']') for (;;) { v.push_back(node()); if (cur() == ',') p++; else break; }
        if (!lit("]}")) bad();
        return share(std::move(v));
    }
    std::string text() {
        eat('"');
        std::string s;
        while (cur() != '"') { if (*p == '\\') p++; s += cur(); p++; }
        p++;
        return s;
    }
    void list(Coded& c) { if (cur() == ']') { p++; return; } for (;;) { c.a.push_back(value()); if (cur() == ',') { p++; continue; } eat(']'); return; } }
    Coded value() {
        Coded c;
        if (cur() == '{') {
            if (e - p > 16 && (!memcmp(p, "{\"t\":[{\"t\":[\"r\",", 16) || !memcmp(p, "{\"t\":[{\"t\":[\"l\",", 16))) { p += 6; c.t = Coded::TREE; c.tree = nodes(); return c; }
            p++; eat('"');
            char k = cur(); p++;
            eat('"'); eat(':');
            if (k == 'b') { text(); eat('}'); return c; }
            eat('[');
            if (k == 't' || k == 's' || k == 'f') { c.t = Coded::LIST; list(c); eat('}'); return c; }
            if (k != 'd' && k != 'c') bad();
            c.t = Coded::DICT;
            if (cur() == ']') p++;
            else for (;;) { eat('['); Coded a = value(); eat(','); Coded b = value(); eat(']'); c.m.emplace_back(std::move(a), std::move(b)); if (cur() == ',') { p++; continue; } eat(']'); break; }
            eat('}');
            return c;
        }
        if (cur() == '[') { p++; c.t = Coded::LIST; list(c); return c; }
        if (cur() == '"') { std::string s = text(); auto i = names.find(s); if (i == names.end()) i = names.emplace(s, sym(s)).first; c.t = Coded::TEXT; c.s = i->second; return c; }
        if (lit("null")) return c;
        c.t = Coded::INT;
        if (lit("true")) { c.i = 1; return c; }
        if (lit("false")) return c;
        const char* q = p;
        bool f = false;
        while (q < e && (isdigit(static_cast<unsigned char>(*q)) || *q == '-' || *q == '+' || *q == '.' || *q == 'e' || *q == 'E')) { f |= *q == '.' || *q == 'e' || *q == 'E'; q++; }
        if (q == p) bad();
        std::string s(p, q);
        p = q;
        if (f) { c.t = Coded::REAL; c.d = strtod(s.c_str(), nullptr); } else c.i = strtoll(s.c_str(), nullptr, 10);
        return c;
    }
};
double real(const Coded& c) { return c.t == Coded::REAL ? c.d : double(c.i); }

Formula leaf(const Coded& c) {
    Formula f;
    const std::string k = c.a.at(0).text();
    if (k == "c") { f.k = Formula::CONST; f.c = c.a.at(1).i; }
    else if (k == "t") { f.k = Formula::LINE; f.t1 = Term::word(c.a.at(1).text()); f.a1 = real(c.a.at(2)); f.c0 = real(c.a.at(3)); }
    else if (k == "2") { f.k = Formula::TWO; f.t1 = Term::word(c.a.at(1).text()); f.a1 = real(c.a.at(2)); f.t2 = Term::word(c.a.at(3).text()); f.a2 = real(c.a.at(4)); f.c0 = real(c.a.at(5)); }
    else fail("library: formula " + k);
    return f;
}
Formula formula(const Coded& c) {
    Formula f;
    if (c.t == Coded::NUL) return f;
    if (c.t == Coded::TEXT) { f.k = Formula::CORE; return f; }   // written by the core (credits, base offsets)
    const std::string k = c.a.at(0).text();
    if (k == "f") return leaf(c.a.at(1));
    if (k != "s" && k != "d") fail("library: formula " + k);
    f.k = k == "s" ? Formula::FLAG : Formula::DEEP;
    if (c.a.at(1).t == Coded::LIST) for (auto& x : c.a[1].a) f.flags.push_back(x.s); else f.flags.push_back(c.a[1].s);
    for (auto& p : c.a.at(2).m) { Key q; p.first.key(q); f.by[q] = std::make_shared<Formula>(k == "s" ? leaf(p.second) : formula(p.second)); }
    return f;
}
}  // namespace
Coded read_coded(const Bytes& b) { Reader r{b.data(), b.data() + b.size(), {}, {}}; return r.value(); }

u32 Formula::value(const Spec& e) const {
    double v;
    switch (k) {
        case NONE: throw Refused("no formula");
        case CORE: return 0;
        case CONST: return u32(c);
        case FLAG: case DEEP: {
            Key q;
            for (int f : flags) { auto& x = e.f.all(f); q.insert(q.end(), x.begin(), x.end()); }
            auto i = by.find(q);
            if (i == by.end()) { std::vector<std::string> n; for (int f : flags) n.push_back(name_of(f)); throw Refused("flag " + join(n, ", ") + ": this value was never seen"); }
            return i->second->value(e);
        }
        case LINE: v = a1 * double(t1.word(e)) + c0; break;
        default: v = a1 * double(t1.word(e)) + a2 * double(t2.word(e)) + c0;
    }
    if (v != std::trunc(v)) throw Refused("a table word is not whole");
    return u32(i64(v));
}
const Phrases& Book::at(const std::string& k) const { auto i = kind.find(k); if (i == kind.end()) throw Refused("phrase " + k); return i->second; }

std::shared_ptr<Library> Library::read(const Bytes& text, const Unit&) {
    Coded c = read_coded(text);
    auto M = std::make_shared<Library>();
    const Coded& P = c.at("P");
    for (auto& k : P.at("K").a) M->key.push_back(k.s);
    std::unordered_map<Seq, int, SeqHash, SeqEq> ix;
    for (auto& p : P.at("tpl").m) {
        Template t;
        t.t = p.first.seq();
        for (auto& q : p.second.at("q").a) {
            t.q.emplace_back();
            for (auto& z : q.a) { Counter n; n.t = Term::counter(z.a.at(0).text()); n.k = z.a.at(1).i; t.q.back().push_back(std::move(n)); }
        }
        ix[t.t] = int(M->tpl.size());
        M->tpl.push_back(std::move(t));
    }
    for (auto& p : P.at("map").m) { Key k; p.first.key(k); M->map[k] = p.second.m.size() == 1 ? ix.at(p.second.m[0].first.seq()) : -1; }
    for (auto& p : c.at("W").m) { std::vector<Formula> v; for (auto& f : p.second.a) v.push_back(formula(f)); M->words.emplace_back(u32(p.first.i), std::move(v)); }
    for (auto& s : c.at("seen").a) M->seen.insert({code(s.a.at(0).text()), s.a.at(1).i, std::min<i64>(s.a.at(2).i, 4)});
    M->labels = size_t(c.at("cc").i);
    const Coded* B = c.get("B");
    if (B && B->t == Coded::DICT && !B->m.empty()) {
        M->book = std::make_shared<Book>();
        for (auto& a : B->m) { Phrases& q = M->book->kind[a.first.text()]; for (auto& p : a.second.m) { Key k; p.first.key(k); q.set(k, p.second.seq()); } }
    }
    return M;
}
Form predict(const Library& M, const Spec& e, const Unit& u, bool tables) {
    if (!M.seen.count({code(e.od), std::min<i64>(e.G, 9), std::min<i64>(e.R, 4)})) throw Refused("order / groups never seen");
    Form f;
    for (auto& p : M.words) {
        if (!tables) { for (auto& q : p.second) if (q.k != Formula::CONST) q.value(e); continue; }
        Words w;
        w.reserve(p.second.size());
        for (auto& q : p.second) w.push_back(q.value(e));
        f.L.emplace_back(p.first, std::move(w));
    }
    if (tables) f.L.emplace_back(0xcc, Words(M.labels, 0));
    if (M.book && e.od == "r1" && e.c > 1) {
        try { f.program = u.LN == 4 ? gen_rows16(*M.book, e) : gen_rows(*M.book, e); return f; } catch (const Refused&) {}
    }
    try { f.program = canonical(M, e); } catch (const Refused&) {
        if (!M.col || e.od != "col" || e.ip || e.op) throw;
        f.program = gen_columns(*M.col, e);
        if (holds(f.program, 0, 2560, 0)) throw Refused("start phrase not proven");   // right for some sizes only: wrong data on the chip for one group and one round
    }
    return f;
}
}  // namespace owncc
