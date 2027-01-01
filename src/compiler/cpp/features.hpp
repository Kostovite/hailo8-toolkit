// Names and values the learned libraries speak about: every table word is a formula over named sizes of the layer, every program a template chosen by a key of named flags.
#pragma once
#include "layer.hpp"

namespace owncc {
int sym(const std::string& s);                // number of a name
const std::string& name_of(int id);
i64 code(const std::string& s);               // a text as a value (never equal to a size)
#define SYM(x) ([] { static const int id = ::owncc::sym(x); return id; }())
#define CODE(x) ([] { static const ::owncc::i64 id = ::owncc::code(x); return id; }())

// sparse table name -> values
class Env {
public:
    void set(int id, i64 v) { grow(id); at_[size_t(id)] = 1; v_[size_t(id)] = {v}; }
    void set(int id, std::vector<i64> v) { grow(id); at_[size_t(id)] = 1; v_[size_t(id)] = std::move(v); }
    bool has(int id) const { return size_t(id) < at_.size() && at_[size_t(id)]; }
    i64 get(int id) const { if (!has(id)) throw Refused(name_of(id) + " not known"); return v_[size_t(id)][0]; }
    const std::vector<i64>& all(int id) const { if (!has(id)) throw Refused(name_of(id) + " not known"); return v_[size_t(id)]; }
private:
    void grow(int id) { if (size_t(id) >= at_.size()) { at_.resize(size_t(id) + 64); v_.resize(size_t(id) + 64); } }
    std::vector<char> at_;
    std::vector<std::vector<i64>> v_;
};
// a layer in the terms of the libraries
struct Spec {
    Env f;                                     // flags and classes
    Env X;                                     // sizes
    Env T;                                     // further terms with a name of their own
    i64 ho = 0, V = 0, R = 1, G = 1, c = 0, w = 0, h = 0, nsc = 1, fr = 0, br = 0, LN = 8;
    bool pz = false, ip = false, op = false;
    std::string od;
};
Spec conv_spec(const Layer& x, const Bufs& I, const Bufs& O, i64 nsc, const Variant& v, const Unit& u);
Spec simple_spec(const Layer& x, const Bufs& I, const Bufs& O, const Variant& v, const Unit& u);   // layers without a full kernel

// term of a formula, read once from its name
struct Term {
    enum K { NAME, MUL, MULM, UPD, DND, DIV, CONST, TWICE, HALFM, LESS, PROD, UPHALF } k = NAME;
    int a = 0, b = 0;
    std::vector<int> m;
    i64 i = 0, j = 0, d = 1;
    static Term word(const std::string& s);      // names of the table words
    static Term counter(const std::string& s);   // names of the loop counts
    i64 word(const Spec& e) const;
    i64 counter(const Spec& e) const;
};
}  // namespace owncc
