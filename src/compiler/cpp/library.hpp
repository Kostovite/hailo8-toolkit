// Learned libraries: one file per layer family and precision (data/json/l2_OP_K_S_FORM[.BITS].json.gz, written by export.py of the Python reference).
//   P = canonical programs: class key -> loop tree template, every loop count = formula of the sizes
//   B = phrase book of the program generators (order r1), COL = phrase book of order col, W = formulas of the table words, seen = proven (order, groups, rounds)
#pragma once
#include <map>
#include <mutex>
#include <set>

#include "features.hpp"
#include "tree.hpp"

namespace owncc {
// value of the coded JSON of export.py; tuples of program nodes are read as shared trees at once
struct Coded {
    enum T { NUL, INT, REAL, TEXT, LIST, DICT, TREE } t = NUL;   // BOOL = INT, tuples and sets = LIST, counters = DICT
    i64 i = 0; double d = 0; int s = 0;                          // TEXT: number of the name
    std::vector<Coded> a;
    std::vector<std::pair<Coded, Coded>> m;
    Seq tree;
    const Coded* get(const char* k) const;
    const Coded& at(const char* k) const;
    Seq seq() const;
    std::string text() const { return name_of(s); }
    void key(Key& k) const;                                      // flattened
};
Coded read_coded(const Bytes& text);

struct Formula {
    enum K { NONE, CORE, CONST, LINE, TWO, FLAG, DEEP } k = NONE;
    i64 c = 0;
    Term t1, t2;
    double a1 = 0, a2 = 0, c0 = 0;
    std::vector<int> flags;                                      // FLAG, DEEP: the formula depends on these flags
    std::unordered_map<Key, std::shared_ptr<Formula>, KeyHash> by;
    u32 value(const Spec& e) const;                              // Refused when a flag value was never seen
};

// phrases of a generator: kind -> key -> phrase
struct Phrases {
    std::vector<std::pair<Key, Seq>> v;
    std::unordered_map<Key, size_t, KeyHash> ix;
    void set(const Key& k, Seq s) { auto r = ix.emplace(k, v.size()); if (r.second) v.emplace_back(k, std::move(s)); else v[r.first->second].second = std::move(s); }
    const Seq* get(const Key& k) const { auto i = ix.find(k); return i == ix.end() ? nullptr : &v[i->second].second; }
};
class Book {
public:
    std::map<std::string, Phrases> kind;
    const Phrases& at(const std::string& k) const;
    Seq look(const std::string& a, const Key& k) const;          // also phrases that follow from the known ones; Refused
    Seq look16(const std::string& a, const Key& k) const;        // rules of the 16-bit book
private:
    mutable std::mutex m;
    mutable std::map<std::pair<std::string, Key>, Seq> memo;
    mutable std::map<i64, std::shared_ptr<Book>> tails;
};
// order col: phrase + its counts: 'k' constant, 'c' channels + k, 'N' subclusters + k, '3' 3 x channels + k, '?' known for one channel number only, 0 = open
struct ColCount { char t = 0; i64 k = 0, c = 0; };
struct ColPhrase { Seq t; std::vector<ColCount> n; };
class ColBook {
public:
    struct Kind { std::vector<std::pair<Key, ColPhrase>> v; std::unordered_map<Key, size_t, KeyHash> ix; };
    std::map<std::string, Kind> kind;
    Seq phrase(const std::string& kind, const Key& k, const Spec& e) const;
private:
    Seq derive(const std::string& kind, const Key& k, const Spec& e, bool deep) const;
    const Phrases& known(const std::string& kind, const Spec& e) const;
    mutable std::recursive_mutex m;
    mutable std::map<std::pair<std::string, Key>, std::shared_ptr<Phrases>> memo;
    mutable std::map<std::tuple<std::string, Key, Key>, Seq> found;
};

struct Counter { Term t; i64 k = 0; i64 value(const Spec& e) const { return t.k == Term::CONST ? k : t.counter(e) + k; } };
struct Library {
    struct Template { Seq t; std::vector<std::vector<Counter>> q; };
    std::vector<int> key;
    std::vector<Template> tpl;
    std::unordered_map<Key, int, KeyHash> map;                   // class -> template, -1 = not decided
    std::vector<std::pair<u32, std::vector<Formula>>> words;
    std::set<std::tuple<i64, i64, i64>> seen;                    // order, groups (at most 9), rounds (at most 4)
    size_t labels = 20;
    std::shared_ptr<Book> book;
    std::shared_ptr<ColBook> col;
    static std::shared_ptr<Library> read(const Bytes& text, const Unit& u);
};
struct Form { Seq program; std::vector<std::pair<u32, Words>> L; };
// program and tables of a layer; tables = false: only the program (words are still checked)
Form predict(const Library& M, const Spec& e, const Unit& u, bool tables);

// generators (gen_*.cpp)
Seq canonical(const Library& M, const Spec& e);
Seq gen_rows(const Book& B, const Spec& e);                      // order r1, 8 bit
Seq gen_rows16(const Book& B, const Spec& e);                    // order r1, 16 bit
Seq gen_columns(const ColBook& B, const Spec& e);                // order col, 3x3
// helpers shared by the generators
Seq line(const std::vector<std::pair<i64, Seq>>& known, i64 G);  // same tree at two or more other values, counts linear in the value; null = no
void corner(const Phrases& d, bool tail, const Key& k, size_t e, std::vector<Seq>& r);   // parallelogram of three known phrases; all different results
}  // namespace owncc
