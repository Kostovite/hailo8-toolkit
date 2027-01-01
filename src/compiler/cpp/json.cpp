#include "json.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace owncc {
namespace {
struct P {
    const char *p, *e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) p++; }
    char need() { ws(); if (p >= e) fail("json: text ends early"); return *p; }
    void eat(char c) { if (need() != c) fail(std::string("json: expected ") + c); p++; }
    static void utf8(std::string& s, u32 v) {
        if (v < 0x80) s += char(v);
        else if (v < 0x800) { s += char(0xc0 | v >> 6); s += char(0x80 | (v & 63)); }
        else if (v < 0x10000) { s += char(0xe0 | v >> 12); s += char(0x80 | (v >> 6 & 63)); s += char(0x80 | (v & 63)); }
        else { s += char(0xf0 | v >> 18); s += char(0x80 | (v >> 12 & 63)); s += char(0x80 | (v >> 6 & 63)); s += char(0x80 | (v & 63)); }
    }
    u32 hex4() { if (e - p < 4) fail("json: broken escape"); u32 v = u32(strtoul(std::string(p, 4).c_str(), nullptr, 16)); p += 4; return v; }
    std::string text() {
        eat('"');
        std::string s;
        while (p < e && *p != '"') {
            if (*p != '\\') { s += *p++; continue; }
            if (++p >= e) break;
            char c = *p++;
            switch (c) {
                case 'n': s += '\n'; break;
                case 't': s += '\t'; break;
                case 'r': s += '\r'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'u': {
                    u32 v = hex4();
                    if (v >= 0xd800 && v < 0xdc00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') { p += 2; v = 0x10000 + ((v - 0xd800) << 10) + (hex4() - 0xdc00); }
                    utf8(s, v);
                    break;
                }
                default: s += c;
            }
        }
        if (p >= e) fail("json: text ends early");
        p++;
        return s;
    }
    bool lit(const char* w) { size_t n = strlen(w); if (size_t(e - p) < n || strncmp(p, w, n)) return false; p += n; return true; }
    Json value() {
        char c = need();
        Json j;
        if (c == '{') {
            j.t = Json::OBJ; p++;
            if (need() == '}') { p++; return j; }
            for (;;) { ws(); std::string k = text(); eat(':'); j.o.emplace_back(std::move(k), value()); if (need() == ',') { p++; continue; } eat('}'); return j; }
        }
        if (c == '[') {
            j.t = Json::ARR; p++;
            if (need() == ']') { p++; return j; }
            for (;;) { j.a.push_back(value()); if (need() == ',') { p++; continue; } eat(']'); return j; }
        }
        if (c == '"') { j.t = Json::STR; j.s = text(); return j; }
        if (lit("true")) return Json(true);
        if (lit("false")) return Json(false);
        if (lit("null")) return j;
        if (lit("NaN")) return Json(std::numeric_limits<double>::quiet_NaN());
        if (lit("Infinity")) return Json(std::numeric_limits<double>::infinity());
        if (lit("-Infinity")) return Json(-std::numeric_limits<double>::infinity());
        const char* q = p;
        bool f = false;
        while (q < e && (isdigit(static_cast<unsigned char>(*q)) || *q == '-' || *q == '+' || *q == '.' || *q == 'e' || *q == 'E')) { f |= *q == '.' || *q == 'e' || *q == 'E'; q++; }
        if (q == p) fail("json: unexpected character");
        std::string s(p, q);
        p = q;
        if (f) return Json(strtod(s.c_str(), nullptr));
        return Json(i64(strtoll(s.c_str(), nullptr, 10)));
    }
};
void quote(const std::string& s, std::string& o) {
    o += '"';
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (static_cast<unsigned char>(c) < 32) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    o += '"';
}
void put(const Json& j, std::string& o) {
    switch (j.t) {
        case Json::NUL: o += "null"; break;
        case Json::BOOL: o += j.i ? "true" : "false"; break;
        case Json::INT: o += std::to_string(j.i); break;
        case Json::DBL: o += str(j.d); break;
        case Json::STR: quote(j.s, o); break;
        case Json::ARR: o += '['; for (size_t i = 0; i < j.a.size(); i++) { if (i) o += ", "; put(j.a[i], o); } o += ']'; break;
        case Json::OBJ: o += '{'; for (size_t i = 0; i < j.o.size(); i++) { if (i) o += ", "; quote(j.o[i].first, o); o += ": "; put(j.o[i].second, o); } o += '}'; break;
    }
}
}  // namespace
Json Json::parse(const std::string& s) { P p{s.data(), s.data() + s.size()}; Json j = p.value(); p.ws(); if (p.p != p.e) fail("json: text after the end"); return j; }
std::string Json::dump() const { std::string o; put(*this, o); return o; }
}  // namespace owncc
