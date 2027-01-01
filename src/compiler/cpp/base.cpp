#include "base.hpp"

#include <sys/stat.h>
#include <zlib.h>

#include <atomic>
#include <cstdio>
#include <exception>
#include <mutex>
#include <thread>

namespace owncc {
void fail(const std::string& m) { throw std::runtime_error(m); }
std::vector<std::string> split(const std::string& s, const std::string& sep) {
    std::vector<std::string> o;
    size_t a = 0;
    for (;;) {
        size_t b = s.find(sep, a);
        if (b == std::string::npos) { o.push_back(s.substr(a)); return o; }
        o.push_back(s.substr(a, b - a));
        a = b + sep.size();
    }
}
std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); i++) o += (i ? sep : "") + v[i];
    return o;
}
std::string str(double x) {
    char b[40];
    for (int p = 1; p < 18; p++) { snprintf(b, sizeof b, "%.*g", p, x); if (strtod(b, nullptr) == x) break; }
    return b;
}
bool exists(const std::string& p) { struct stat s; return stat(p.c_str(), &s) == 0; }
Bytes read_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) fail("cannot read " + path);
    Bytes b;
    char q[65536];
    for (size_t n; (n = fread(q, 1, sizeof q, f)) > 0;) b.append(q, n);
    bool ok = !ferror(f);
    fclose(f);
    if (!ok) fail("cannot read " + path);
    return b;
}
void write_file(const std::string& path, const Bytes& b) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) fail("cannot write " + path);
    bool ok = fwrite(b.data(), 1, b.size(), f) == b.size();
    ok = fclose(f) == 0 && ok;
    if (!ok) fail("cannot write " + path);
}
Bytes gunzip(const Bytes& z) {
    z_stream s{};
    if (inflateInit2(&s, 47) != Z_OK) fail("zlib");
    Bytes o;
    o.resize(std::max<size_t>(z.size() * 6, 1 << 16));
    s.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(z.data()));
    s.avail_in = uInt(z.size());
    size_t n = 0;
    for (;;) {
        if (n == o.size()) o.resize(o.size() * 2);
        size_t room = std::min<size_t>(o.size() - n, 1u << 30);
        s.next_out = reinterpret_cast<Bytef*>(&o[n]);
        s.avail_out = uInt(room);
        int r = inflate(&s, Z_NO_FLUSH);
        n += room - s.avail_out;
        if (r == Z_STREAM_END) break;
        if (r != Z_OK) { inflateEnd(&s); fail("broken compressed data"); }
    }
    inflateEnd(&s);
    o.resize(n);
    return o;
}
void parallel(size_t n, int threads, const std::function<void(size_t)>& f) {
    if (threads <= 1 || n <= 1) { for (size_t i = 0; i < n; i++) f(i); return; }
    std::atomic<size_t> next{0};
    std::exception_ptr err;
    std::mutex m;
    auto work = [&] {
        for (size_t i; (i = next++) < n;) {
            try { f(i); } catch (...) { std::lock_guard<std::mutex> g(m); if (!err) err = std::current_exception(); }
        }
    };
    std::vector<std::thread> T;
    for (size_t i = 1; i < std::min<size_t>(n, size_t(threads)); i++) T.emplace_back(work);
    work();
    for (auto& t : T) t.join();
    if (err) std::rethrow_exception(err);
}
}  // namespace owncc
