// tune.cpp: every layer gets one of three settings: 8 bit; 16 bit; 16 bit with its curve in two tables.  The same method as tune.py:
// the harm of a cheaper setting is measured at the output, one layer at a time, against the best net; the way from all cheap to all best is walked by gain per extra work;
// points on it are measured on images that were not used for the fit.  Work = multiplications, 16 bit counted 4 times: an estimate, not the frame rate.
#include "tune.hpp"
#include <cstdio>

namespace oq {
namespace {
const int S[3][2] = {{8, 1}, {16, 1}, {16, 2}};
double inf() { return std::numeric_limits<double>::infinity(); }

double work(const Net& net, const Setting& P) {
    auto parts = [&](const Str& k) { auto i = P.find(k); return i == P.end() ? 1 : S[i->second][1]; };
    double w = 0;
    for (auto& x : net.L) {
        const auto i = P.find(x.name);
        const int s = i == P.end() ? 0 : i->second;
        int in = 1;
        if (x.op == "conv") for (auto& a : x.inp) in = std::max(in, parts(a));  // a curve in two tables is two maps for its readers
        const double mac = x.W.empty() ? double(x.ho * x.wo * x.o) : double(x.W.size()) * double(x.ho * x.wo);
        w += mac * (S[s][0] == 16 ? 4 : 1) * S[s][1] * in;
    }
    return w;
}
}  // namespace

IntNet make(const Net& net, const FMap& img, const Setting& P, const Opt& o, const Log& log) {
    Bits b;
    Parts m;
    b.list = true;
    for (auto& [k, s] : P) { b.of[k] = S[s][0]; if (S[s][1] > 1) m.of[k] = S[s][1]; }
    return quantize(net, img, b, o, m, log);
}

std::vector<Point> tune(const Net& net, const FMap& calib, const Opt& o, bool centred, const Log& log, double enough, int points) {
    FMap fit = calib, held = calib;
    if (calib.n > 1) {
        const i64 n = std::max<i64>(1, calib.n / 4), r = calib.h * calib.w * calib.c;
        fit = FMap(calib.n - n, calib.h, calib.w, calib.c), held = FMap(n, calib.h, calib.w, calib.c);
        std::copy_n(calib.v.begin(), fit.v.size(), fit.v.begin());
        std::copy_n(calib.v.begin() + (calib.n - n) * r, held.v.size(), held.v.begin());
    }
    auto errors = [&](const std::vector<Setting>& P) {  // the nets do not depend on each other: one per thread
        Vec e(P.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < P.size(); i++) {
            try {
                double s = 0;
                const Vec v = score(net, make(net, fit, P[i], o), held, centred);
                for (double d : v) s += std::pow(10., -d / 10);
                e[i] = s / double(v.size());
            } catch (const std::exception&) { e[i] = inf(); }  // a setting the net can not have
        }
        return e;
    };
    std::vector<Str> K;
    std::map<Str, int> can;
    Setting low, top;
    for (auto& x : net.L) if (x.op == "conv" || x.op == "dw" || x.op == "ew_add" || x.op == "mul") K.push_back(x.name), low[x.name] = 0, top[x.name] = can[x.name] = x.act && !x.act->homog && x.op != "mul" ? 2 : 1;  // products too: left out they would stay at 8 bits
    std::vector<Setting> Q{low, top};
    std::vector<std::pair<Str, int>> T;
    for (auto& k : K) for (int s = 0; s < can[k]; s++) { T.push_back({k, s}); Q.push_back(top); Q.back()[k] = s; }
    Vec E = errors(Q);
    std::map<std::pair<Str, int>, double> harm;
    for (size_t i = 0; i < T.size(); i++) harm[T[i]] = std::max(E[i + 2] - E[1], 0.);
    const double W0 = work(net, low);
    std::vector<Setting> path{low};
    for (Setting P = low;;) {  // best step: most harm removed per extra work
        double best = 0;
        Str bk;
        int bs = 0;
        const double w = work(net, P);
        for (auto& k : K) for (int s = P[k] + 1; s <= can[k]; s++) {
            const double a = harm[{k, P[k]}], b = harm.count({k, s}) ? harm[{k, s}] : 0;
            if (std::isinf(a) && std::isinf(b)) continue;
            Setting q = P;
            q[k] = s;
            const double g = (a - b) / std::max(work(net, q) - w, 1e-9 * W0);
            if (g > best) best = g, bk = k, bs = s;
        }
        if (!(best > 0)) break;
        P[bk] = bs;
        path.push_back(P);
    }
    std::vector<size_t> at;
    for (double v : linspace(0, double(path.size() - 1), points)) { const size_t i = size_t(lrint2(v)); if (at.empty() || at.back() != i) at.push_back(i); }
    Q.clear();
    for (size_t i : at) Q.push_back(path[i]);
    Q.push_back(top);
    E = errors(Q);
    for (size_t i = 0; i + 1 < at.size(); i++) {  // a closer look at the stretch where the wanted quality is reached
        auto db = [&](size_t j) { return std::isfinite(E[j]) ? -10 * std::log10(E[j]) : -INF; };
        if (!(db(i) < enough && db(i + 1) >= enough) || at[i + 1] - at[i] < 2) continue;
        std::vector<Setting> more;
        i64 last = i64(at[i]);
        for (double v : linspace(double(at[i]), double(at[i + 1]), points + 2)) { const i64 j = lrint2(v); if (j > last && j < i64(at[i + 1])) more.push_back(path[size_t(j)]), last = j; }
        const Vec e = errors(more);
        Q.insert(Q.end(), more.begin(), more.end());
        E.insert(E.end(), e.begin(), e.end());
        break;
    }
    std::vector<Point> F, front;
    for (size_t i = 0; i < Q.size(); i++) if (std::isfinite(E[i])) F.push_back({-10 * std::log10(E[i]), work(net, Q[i]) / W0, Q[i]});
    std::stable_sort(F.begin(), F.end(), [](const Point& a, const Point& b) { return a.work < b.work; });
    for (auto& f : F) if (front.empty() || f.db > front.back().db) front.push_back(f);
    if (front.empty()) throw Unsupported("no setting of the layers gives a net");
    if (log) for (auto& f : front) {
        int c[3] = {0, 0, 0};
        for (auto& [k, s] : f.P) c[s]++;
        char t[160];
        std::snprintf(t, sizeof t, "  %6.2f dB  work x%-6.2f layers 8 / 16 / 16x2: %d / %d / %d", f.db, f.work, c[0], c[1], c[2]);
        log(t);
    }
    return front;
}

const Point& pick(const std::vector<Point>& front, const Str& mode, double within, double most, double gain, double enough) {
    std::vector<const Point*> ok;
    for (auto& f : front) if (f.work <= most) ok.push_back(&f);
    if (ok.empty()) ok.push_back(&front[0]);
    const Point *best = ok[0], *bal = ok[0];
    for (auto* f : ok) {
        if (f->db > best->db) best = f;
        if (std::min(f->db, enough) - gain * std::log2(f->work) > std::min(bal->db, enough) - gain * std::log2(bal->work)) bal = f;
    }
    if (mode == "speed") return front[0];
    if (mode == "accuracy") return *best;
    if (mode == "balanced") return *bal;
    if (mode == "auto") for (auto* f : ok) if (f->db >= std::min(best->db - within, enough)) return *f;
    throw std::runtime_error("--mode: speed, balanced, accuracy or auto");
}
}  // namespace oq
