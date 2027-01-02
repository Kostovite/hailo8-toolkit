// forms.cpp: see forms.hpp
#include "forms.hpp"
#include <future>
#include <omp.h>

namespace oq {
namespace {

std::vector<Tn> images(const FMap& x) {
    std::vector<Tn> o;
    for (i64 i = 0; i < x.n; i++) {
        float* p;
        o.push_back(floats({1, x.c, x.h, x.w}, p));
        const float* q = x.at(i * x.h * x.w);
        for (i64 c = 0; c < x.c; c++) for (i64 j = 0; j < x.h * x.w; j++) *p++ = q[j * x.c + c];
    }
    for (auto& m : x.more) for (auto& t : images(m)) o.push_back(t);   // all images of input 1, then of input 2 ..
    return o;
}

Str words(std::vector<Str> v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); Str s; for (auto& t : v) s += (s.empty() ? "" : " ") + t; return s; }

Graph written(Graph g, const std::vector<Tn>& X, const Str& form, int bits, std::vector<Str>& log) {
    if (form != "direct") log = lower(g, X, form == "fine", form == "atoms" || form == "free", {bits == 16, form == "free"}).log;
    if (bits == 16 && form != "direct") tiles(g);
    return g;
}

double worst(const Vec& v) { return *std::min_element(v.begin(), v.end()); }

}  // namespace

Graph rewritten_as(const Model& m, const FMap& calib, const Str& form, int bits, std::vector<Str>* log) {
    const std::vector<Tn> X = images(calib);
    Graph g = graph_of(m);
    std::vector<Str> l;
    simple(g, X);
    if (bits == 16) tiles(g);
    g = written(g, X, form, bits, l);
    if (log) *log = l;
    return g;
}

std::vector<Best> best(const Model& m, const FMap& calib, const FMap& held, int bits, double target, const Str& forms, const Str& mode, const Str& name, const Opt& o, const Log& say) {
    const double want = target > 0 ? target : bits == 16 ? 55 : 32, low = bits == 16 ? 45 : 20;
    const std::vector<Tn> X = images(calib);
    const Graph g0 = [&] { Graph g = graph_of(m); simple(g, X); if (bits == 16) tiles(g); return g; }();
    bool soft = false;
    for (auto& n : g0.nodes) soft |= n.op == "Softmax";
    std::vector<Best> T;
    std::map<Str, Str> why;
    const int all = omp_get_max_threads();
    auto net_of = [&](const Graph& g) { Net net = build(model_of(g)); net.name = name; return net; };
    using Job = std::pair<Str, std::function<Best()>>;
    auto together = [&](const std::vector<Job>& J, bool talk = true) {   // side by side -> the ones that worked
        std::vector<std::future<Best>> F;
        const int each = std::max(1, all / int(std::max<size_t>(1, J.size())));
        for (auto& j : J) F.push_back(std::async(std::launch::async, [&f = j.second, each] { omp_set_num_threads(each); return f(); }));
        std::vector<Best> R;
        for (size_t i = 0; i < J.size(); i++) {
            try { R.push_back(F[i].get()); R.back().form = J[i].first; if (talk) say(J[i].first + ": " + std::to_string(R.back().db) + " dB" + (R.back().log.empty() ? "" : "   " + words(R.back().log))); }
            catch (const std::exception& e) { why[J[i].first] = e.what(); say(J[i].first + ": " + e.what()); }
        }
        return R;
    };
    auto top = [&] { double d = -99; for (auto& t : T) d = std::max(d, t.db); return d; };
    const std::vector<Str> groups[2] = {{"direct", "lower", "fine"}, {"atoms", "free"}};
    bool plain = false;   // the model as it is can be read
    for (auto& G : groups) {
        std::vector<Job> J;
        for (auto& f : G) {   // first the rewriting ..
            if (forms != "auto" && forms != f) continue;
            if (forms == "auto" && ((f == "atoms" && top() >= low) || (f == "free" && !(bits == 16 && soft && top() < 45)))) continue;
            J.push_back({f, [&, f] { Best b; b.g = written(g0, X, f, bits, b.log); net_of(b.g); return b; }});
        }
        auto R = together(J, false);
        J.clear();
        for (auto& r : R) plain |= r.form == "direct";
        for (auto& r : R) {   // .. then the numbers, only for forms that are really different
            if (forms == "auto" && r.log.empty() && ((r.form == "lower" && plain) || r.form == "fine")) { why[r.form] = "same as direct"; continue; }
            J.push_back({r.form, [&, r] {
                Best b = r;
                Bits B;
                B.all = bits;
                b.q = quantize(net_of(b.g), calib, B, o, Parts());
                b.db = worst(score(net_of(b.g), b.q, held, true));
                return b;
            }});
        }
        for (auto& t : together(J)) T.push_back(std::move(t));
        if (top() >= want) break;
    }
    if (T.empty()) throw Unsupported(why.count("lower") ? why["lower"] : why.count("direct") ? why["direct"] : why.empty() ? "no form named " + forms : why.begin()->second);
    size_t first = T.size();   // the simplest form that is good enough
    for (size_t i = T.size(); i--;) if (T[i].db >= want) first = i;
    if (first == T.size()) for (size_t i = first = 0; i < T.size(); i++) if (T[i].db > T[first].db) first = i;
    Best b = std::move(T[first]);
    T.erase(T.begin() + i64(first));
    std::stable_sort(T.begin(), T.end(), [](auto& x, auto& y) { return x.db > y.db; });
    auto better = [&](IntNet q, double d, const Str& form) {   // the plain form stays behind it
        Best n;
        n.g = b.g; n.log = b.log; n.q = std::move(q); n.db = d; n.form = form;
        T.insert(T.begin(), std::move(b));
        b = std::move(n);
    };
    std::vector<Job> J;
    const Graph g = b.g;
    if (mode.empty() || mode == "speed") {
        if (bits == 16 && b.db < 50) for (int n : {2, 3, 4, 6, 8}) J.push_back({b.form + "*" + str(n), [&, n] {   // curves are the weakest part of a 16-bit net: several tables per curve, added up
            Best t;
            const Net net = net_of(g);
            Bits B;
            B.all = 16;
            Parts p;
            p.all = n;
            t.q = quantize(net, calib, B, o, p);
            t.db = worst(score(net, t.q, held, true));
            return t;
        }});
        if (bits == 8 && b.db < 25) J.push_back({b.form + "+16", [&] {   // weak at 8 bits: the fewest 16-bit layers that reach 28 dB
            Best t;
            const Net net = net_of(g);
            for (double want = 28, before = -INF; want < 46;) {   // the search judges on a few images of its own: when the others fall short of it, once more with a higher aim
                Bits B;
                IntNet q = choose(net, calib, want, o, Parts(), B, {}, true, 12);
                const double d = worst(score(net, q, held, true));
                if (d > t.db) { t.q = std::move(q); t.db = d; }
                if (d >= 27.5 || d < before + 1) break;  // good, or more 16-bit layers no longer help
                before = d;
                want += clip(28 - d, 3, 8);
            }
            return t;
        }});
        for (auto& t : together(J)) if (b.db < 50 && t.db > b.db + (bits == 16 ? 2 : 1)) better(std::move(t.q), t.db, t.form);
    } else {
        const Net net = net_of(g);
        const auto front = tune(net, calib, o, true, say);
        const Point& p = pick(front, mode, 1, 1e300, Parts().gain, 45);
        IntNet q = make(net, calib, p.P, o);
        const double d = worst(score(net, q, held, true));
        if (mode != "accuracy" || d > b.db) better(std::move(q), d, b.form + ":" + mode);
    }
    T.insert(T.begin(), std::move(b));
    return T;
}

}  // namespace oq
