// Small helpers shared by every part of the compiler.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace owncc {
using i64 = std::int64_t;
using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;
using Bytes = std::string;            // raw bytes
using Words = std::vector<u32>;

// "this net / layer is not covered": the only error a user should ever see. layer = the layer that has to be written in another form
struct Unsupported : std::runtime_error {
    std::string layer;
    explicit Unsupported(const std::string& m, std::string l = "") : std::runtime_error(m), layer(std::move(l)) {}
};
// a library / generator does not know this layer form (the search goes on with another form)
struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };
// something does not fit (a table, a lane, a block): another placement or split is tried
struct NoRoom : std::runtime_error { using std::runtime_error::runtime_error; };
// broken input or internal fault
[[noreturn]] void fail(const std::string& m);

inline i64 fdiv(i64 a, i64 b) { i64 q = a / b; return q - ((a % b != 0) && ((a < 0) != (b < 0))); }   // floor
inline i64 up(i64 a, i64 b) { return -fdiv(-a, b); }                                                    // ceiling
inline bool starts(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
inline bool ends(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }
std::vector<std::string> split(const std::string& s, const std::string& sep);
std::string join(const std::vector<std::string>& v, const std::string& sep);
std::string str(double x);            // shortest text
Bytes read_file(const std::string& path);
void write_file(const std::string& path, const Bytes& b);
bool exists(const std::string& path);
Bytes gunzip(const Bytes& z);
inline void put32(Bytes& b, u32 v) { char c[4] = {char(v), char(v >> 8), char(v >> 16), char(v >> 24)}; b.append(c, 4); }
inline Bytes pack(const Words& w) { Bytes b; b.reserve(4 * w.size()); for (u32 v : w) put32(b, v); return b; }

inline u64 mix(u64 h, u64 v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); h *= 0xff51afd7ed558ccdull; return h ^ (h >> 32); }
using Key = std::vector<i64>;
struct KeyHash { size_t operator()(const Key& k) const { u64 h = k.size(); for (i64 v : k) h = mix(h, u64(v)); return h; } };

// map that keeps the order of insertion
template <class V> class OMap {
public:
    std::vector<std::pair<std::string, V>> v;
    bool has(const std::string& k) const { return ix.count(k) > 0; }
    V* find(const std::string& k) { auto i = ix.find(k); return i == ix.end() ? nullptr : &v[i->second].second; }
    const V* find(const std::string& k) const { auto i = ix.find(k); return i == ix.end() ? nullptr : &v[i->second].second; }
    V& at(const std::string& k) { V* p = find(k); if (!p) fail("no entry " + k); return *p; }
    const V& at(const std::string& k) const { const V* p = find(k); if (!p) fail("no entry " + k); return *p; }
    void set(const std::string& k, V x) { auto i = ix.find(k); if (i != ix.end()) v[i->second].second = std::move(x); else { ix[k] = v.size(); v.emplace_back(k, std::move(x)); } }
    void erase(const std::string& k) { auto i = ix.find(k); if (i == ix.end()) return; v.erase(v.begin() + i64(i->second)); index(); }
    void insert(size_t at, const std::vector<std::pair<std::string, V>>& q) { v.insert(v.begin() + i64(at), q.begin(), q.end()); index(); }
    size_t pos(const std::string& k) const { return ix.at(k); }
    size_t size() const { return v.size(); }
    bool empty() const { return v.empty(); }
    auto begin() { return v.begin(); }
    auto end() { return v.end(); }
    auto begin() const { return v.begin(); }
    auto end() const { return v.end(); }
private:
    void index() { ix.clear(); for (size_t i = 0; i < v.size(); i++) ix[v[i].first] = i; }
    std::unordered_map<std::string, size_t> ix;
};

// run f(0 .. n-1) on up to `threads` threads
void parallel(size_t n, int threads, const std::function<void(size_t)>& f);
}  // namespace owncc
