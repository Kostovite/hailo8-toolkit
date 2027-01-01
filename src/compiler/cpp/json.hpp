// Small JSON reader / writer. Objects keep their order.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "base.hpp"

namespace owncc {
struct Json {
    enum T { NUL, BOOL, INT, DBL, STR, ARR, OBJ } t = NUL;
    i64 i = 0;
    double d = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;
    Json() = default;
    Json(bool v) : t(BOOL), i(v) {}
    Json(int v) : t(INT), i(v) {}
    Json(i64 v) : t(INT), i(v) {}
    Json(double v) : t(DBL), d(v) {}
    Json(const char* v) : t(STR), s(v) {}
    Json(std::string v) : t(STR), s(std::move(v)) {}
    static Json arr() { Json j; j.t = ARR; return j; }
    static Json obj() { Json j; j.t = OBJ; return j; }
    static Json parse(const std::string& text);
    std::string dump() const;
    const Json* get(const std::string& k) const { for (auto& p : o) if (p.first == k) return &p.second; return nullptr; }
    const Json& at(const std::string& k) const { auto p = get(k); if (!p) fail("json: no field " + k); return *p; }
    Json& add(const std::string& k, Json v) { o.emplace_back(k, std::move(v)); return *this; }
    void push(Json v) { a.push_back(std::move(v)); }
    bool null() const { return t == NUL; }
    i64 num() const { return t == DBL ? i64(d) : i; }
    double real() const { return t == DBL ? d : double(i); }
};
}  // namespace owncc
