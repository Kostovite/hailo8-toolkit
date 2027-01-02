// ownquant NET.onnx OUT.har [options]: ONNX + calibration images -> integer net for the Hailo-8 (container for the compiler owncc, plan for the exact engine)
#include "forms.hpp"
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <omp.h>
#include <sstream>
#ifdef __GLIBC__
#include <malloc.h>
#endif

using namespace oq;

namespace {
FMap load_npy(const Str& path, const Layer& in) {  // float32 / float64 / uint8 / int32, C order, [n, h, w, c] or [n, c, h, w]
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    const Str s((std::istreambuf_iterator<char>(f)), {});
    if (s.size() < 12 || s.compare(1, 5, "NUMPY")) throw std::runtime_error(path + " is not a .npy file");
    const bool v1 = s[6] == 1;
    size_t n = size_t(uint8_t(s[8])) | size_t(uint8_t(s[9])) << 8;
    if (!v1) n |= size_t(uint8_t(s[10])) << 16 | size_t(uint8_t(s[11])) << 24;
    const size_t at = v1 ? 10 : 12;
    if (s.size() < at + n) throw std::runtime_error(path + " is cut off");
    const Str h = s.substr(at, n);
    if (h.find("'fortran_order': False") == Str::npos) throw std::runtime_error(path + ": only C order");
    const size_t d = h.find("'descr': '") + 10, a = h.find('(') + 1;
    const Str type = h.substr(d, h.find('\'', d) - d);
    Ints dim;
    std::stringstream t(h.substr(a, h.find(')') - a));
    for (Str x; std::getline(t, x, ',');) if (x.find_first_of("0123456789") != Str::npos) dim.push_back(std::stoll(x));
    if (dim.size() == 3) dim.insert(dim.begin(), 1);
    if (dim.size() != 4) throw std::runtime_error(path + ": images need 4 dimensions");
    const Ints hwc{in.h, in.w, in.c}, chw{in.c, in.h, in.w}, got(dim.begin() + 1, dim.end());
    const bool last = got == hwc;
    if (!last && got != chw) throw std::runtime_error("images have shape " + str(got[0]) + " x " + str(got[1]) + " x " + str(got[2]) + ", the net needs " + str(in.h) + " x " + str(in.w) + " x " + str(in.c));
    FMap y(dim[0], in.h, in.w, in.c);
    const size_t w = type == "<f4" || type == "<i4" ? 4 : type == "<f8" ? 8 : type == "|u1" ? 1 : 0, N = y.v.size();
    if (!w) throw std::runtime_error(path + ": type " + type + " not supported");
    if (s.size() < at + n + N * w) throw std::runtime_error(path + " is cut off");
    const char* p = s.data() + at + n;
    std::vector<float> v(N);
    for (size_t i = 0; i < N; i++) {
        if (type == "<f4") std::memcpy(&v[i], p + 4 * i, 4);
        else if (type == "<f8") { double q; std::memcpy(&q, p + 8 * i, 8); v[i] = float(q); }
        else if (type == "<i4") { int32_t q; std::memcpy(&q, p + 4 * i, 4); v[i] = float(q); }
        else v[i] = float(uint8_t(p[i]));
    }
    if (last) { y.v = std::move(v); return y; }
    const i64 P = in.h * in.w;
    for (i64 i = 0; i < y.n; i++) for (i64 c = 0; c < y.c; c++) for (i64 q = 0; q < P; q++) y.at(i * P + q)[c] = v[size_t((i * y.c + c) * P + q)];
    return y;
}

FMap noise(const Layer& in, i64 j, i64 n = 8) {  // smooth random images 0 .. 1; j: start of the random numbers
    FMap y(n, in.h, in.w, in.c);
    Vec v(y.v.size(), 0.);
    for (i64 s : {4, 8, 16, 32, 64})
        for (i64 i = 0; i < n; i++) {
            Vec g(size_t(s * s * in.c));
            for (auto& e : g) { double t = 0; for (int q = 0; q < 4; q++) t += double(bits(j++)) / 4294967296. - .5; e = t; }
            for (i64 r = 0; r < in.h; r++) for (i64 q = 0; q < in.w; q++) for (i64 c = 0; c < in.c; c++) v[size_t(((i * in.h + r) * in.w + q) * in.c + c)] += g[size_t((r * s / in.h * s + q * s / in.w) * in.c + c)] / std::sqrt(double(s) / 4);
        }
    const size_t one = v.size() / size_t(n);
    for (size_t i = 0; i < size_t(n); i++) {
        const auto a = v.begin() + i64(i * one), b = a + i64(one);
        const double lo = *std::min_element(a, b), hi = *std::max_element(a, b);
        for (size_t q = 0; q < one; q++) y.v[i * one + q] = float((v[i * one + q] - lo) / (hi - lo + 1e-6));
    }
    return y;
}

const char* HELP = "use: ownquant NET.onnx OUT.har [--calib IMAGES.npy] [--bits 8|16] [--high LAYER,LAYER ..] [--target DB] [--parts N|auto] [--gain DB] [--cap FACTOR] [--plan OUT.hve] [--score IMAGES.npy] [--set option=value ..] [-v]\n"
    "  --calib  float images as the net gets them, (n, height, width, channels) or (n, channels, height, width); without it smooth random images are used and the ranges are only a guess. A net with several inputs: one file per input, A.npy,B.npy, in the order of the ONNX\n"
    "  --high   layers with 16 bits, the others have --bits;   --target: 8 bits except the fewest layers that must have 16 to reach DB dB on calibration images left out of the fit\n"
    "  --parts  curves (silu, gelu, ..) as the sum of N tables, or auto: more tables where they pay (--gain dB for twice the work, at most --cap times the work)\n"
    "  --mode   accuracy (default: the most accurate model) | auto | balanced | speed: every layer gets 8 bit, 16 bit or 16 bit with two tables, by measurement.  auto: the cheapest net with --enough dB (45), or within --within dB (1) of the best where that is out of reach; --max-work X: at most X times the 8-bit work\n"
    "  Plain 8 bits for all layers: --bits 8.   Outputs have a step per channel; one step for all: --set out=0\n"
    "  --forms auto | direct | lower | fine | atoms | free: rewrites operators the chip does not have (needs ONNX Runtime); auto: the form with the most dB (measured on --score, else on the calibration images)\n"
    "  --rewritten OUT.onnx: writes the rewritten model;   --only: .. and nothing else;   --others: every other form that worked is written too (OUT.2.har, OUT.2.onnx ..), best first\n"
    "  --most N layers judged one by one with --target (larger nets: in groups);   --centred: the mean of every channel does not count as signal\n";
FMap images(const Str& files, const std::vector<Layer>& in) {   // one file per input of the net, separated by commas, in the order of the ONNX; no file: random images
    std::vector<Str> f;
    std::stringstream s(files);
    for (Str k; std::getline(s, k, ',');) f.push_back(k);
    if (!f.empty() && f.size() != in.size()) throw std::runtime_error(str(i64(f.size())) + " files of images, the net has " + str(i64(in.size())) + " inputs (separate the files by commas)");
    FMap y;
    for (size_t k = 0; k < in.size(); k++) {
        FMap a = f.empty() ? noise(in[k], i64(k) * 1000003) : load_npy(f[k], in[k]);
        if (k && a.n != y.n) throw std::runtime_error(f[k] + ": " + str(a.n) + " images, the first input has " + str(y.n));
        if (k) y.more.push_back(std::move(a)); else y = std::move(a);
    }
    return y;
}

}  // namespace


#include <malloc.h>
int main(int n, char** v) {
    mallopt(M_MMAP_MAX, 0), mallopt(M_TRIM_THRESHOLD, 1 << 30), mallopt(M_TOP_PAD, 64 << 20);  // keep freed memory: new pages for every layer cost more than the work

#ifdef __GLIBC__
    mallopt(M_MMAP_THRESHOLD, 1 << 30), mallopt(M_TRIM_THRESHOLD, 2000000000);  // large buffers are used again instead of being given back and cleared by the system every time
#endif
    std::vector<Str> pos;
    Str calib, plan, test, high;
    Opt o;
    Parts parts;
    Bits bits;
    double target = 0, within = 1, work = 1e300, enough = 45;
    i64 most = 1 << 30;
    Str mode;
    bool asked = false, out_set = false, talk = false, centred = false, only = false, others = false;
    Str forms, rewritten;
    const std::map<Str, double Opt::*> F{{"out", &Opt::out}, {"pos", &Opt::pos}, {"room", &Opt::room}, {"wide", &Opt::wide}, {"floor", &Opt::floor}, {"clip", &Opt::clip}, {"wclip", &Opt::wclip}, {"perch", &Opt::perch}, {"refit", &Opt::refit}, {"ridge", &Opt::ridge}, {"second", &Opt::second}, {"maxd", &Opt::maxd}, {"biasfix", &Opt::biasfix}, {"shrink", &Opt::shrink}, {"levels", &Opt::levels}, {"gains", &Opt::gains}, {"small16", &Opt::small16}};
    try {
        for (int i = 1; i < n; i++) {
            const Str a = v[i];
            auto next = [&]() -> Str { if (++i >= n) throw std::runtime_error(a + " needs a value"); return v[i]; };
            if (a == "-h" || a == "--help") { std::fputs(HELP, stdout); return 0; }
            else if (a == "-v") talk = true;
            else if (a == "--centred") centred = true;
            else if (a == "--calib") calib = next();
            else if (a == "--forms") forms = next();
            else if (a == "--rewritten") rewritten = next();
            else if (a == "--only") only = true;
            else if (a == "--others") others = true;
            else if (a == "--plan") plan = next();
            else if (a == "--score") test = next();
            else if (a == "--high") high = next();
            else if (a == "--target") target = std::stod(next());
            else if (a == "--most") most = std::stoll(next());
            else if (a == "--mode") mode = next();
            else if (a == "--within") within = std::stod(next());
            else if (a == "--enough") enough = std::stod(next());
            else if (a == "--max-work") work = std::stod(next());
            else if (a == "--gain") parts.gain = std::stod(next());
            else if (a == "--cap") parts.cap = std::stod(next());
            else if (a == "--bits") { bits.all = std::stoi(next()); if (bits.all != 8 && bits.all != 16) throw std::runtime_error("--bits: 8 or 16"); }
            else if (a == "--parts") { const Str p = next(); parts.pick = p == "auto"; parts.all = parts.pick ? 1 : std::stoi(p); }
            else if (a == "--set") { while (i + 1 < n && std::strchr(v[i + 1], '=')) { const Str p = v[++i]; const size_t e = p.find('='); if (!F.count(p.substr(0, e))) throw std::runtime_error("unknown option " + p); o.*F.at(p.substr(0, e)) = std::stod(p.substr(e + 1)); } }
            else if (a[0] == '-') throw std::runtime_error("unknown option " + a);
            else pos.push_back(a);
        }
        if (pos.size() != 2) { std::fputs(HELP, stderr); return 2; }
        // nothing asked about the width of the layers: the most accurate model (--mode accuracy), outputs with a step per channel
        for (int i = 1; i < n; i++) for (const char* k : {"--mode", "--bits", "--high", "--target", "--parts"}) if (Str(v[i]) == k) asked = true;
        if (!asked) mode = "accuracy";
        for (int i = 1; i < n; i++) if (!std::strncmp(v[i], "out=", 4)) out_set = true;
        if (!out_set) o.out = 1;
        if (forms.empty()) try { build(pos[0]); } catch (const Unsupported& e) { std::fprintf(stderr, "not direct: %s; operators are rewritten (--forms auto)\n", e.what()); forms = "auto"; }
        if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::min(mode.empty() && !target ? 12 : 24, omp_get_max_threads()));  // one net: more threads only wait for each other (measured: 12 fastest)
        const auto t0 = std::chrono::steady_clock::now();
        const Log log = talk ? Log([](const Str& s) { std::printf("%s\n", s.c_str()); std::fflush(stdout); }) : Log();
        WIDE = bits.all == 16;
        const size_t sl = pos[1].rfind('/') + 1;
        const Str name = pos[1].substr(sl, pos[1].rfind('.') == Str::npos || pos[1].rfind('.') < sl ? Str::npos : pos[1].rfind('.') - sl);
        Net net;
        if (!forms.empty()) {
            Model m = read_onnx(pos[0]);
            std::vector<Layer> in;
            for (auto& v : m.inputs) {
                const Ints& d = v.dims;
                if (d.size() != 4 || *std::min_element(d.begin() + 1, d.end()) < 1) throw Unsupported("input " + v.name + ": only inputs (batch, channels, height, width) of a fixed size");
                in.emplace_back();
                in.back().c = d[1]; in.back().h = d[2]; in.back().w = d[3];
            }
            if (in.empty()) throw Unsupported("a net without an input");
            const FMap x = images(calib, in), y = test.empty() ? x : images(test, in);
            const auto say = [&](const Str& s) { if (talk) std::printf("%s\n", s.c_str()); std::fflush(stdout); };
            if (only) { Graph g = rewritten_as(m, x, forms, bits.all, nullptr); save(g, rewritten); return 0; }
            const auto L = best(m, x, y, bits.all, target, forms, mode, name, o, say);
            const Str stem = pos[1].substr(0, pos[1].size() - (pos[1].size() > 4 && pos[1].compare(pos[1].size() - 4, 4, ".har") == 0 ? 4 : 0));
            for (size_t i = 0; i < L.size() && (i == 0 || others); i++) {
                const Str f = i ? stem + "." + str(i64(i) + 1) : stem;
                save_har(L[i].q, i ? f + ".har" : pos[1]);
                if (i == 0 && !rewritten.empty()) save(L[0].g, rewritten);
                if (others) save(L[i].g, f + ".onnx");
                Str log;
                for (auto& s : std::set<Str>(L[i].log.begin(), L[i].log.end())) log += " " + s;
                if (others) std::printf("form %s %.2f %s%s\n", L[i].form.c_str(), L[i].db, f.c_str(), log.c_str());
            }
            if (!plan.empty()) build(L[0].q).save(plan);
            if (talk) std::printf("%.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::printf("%s %.2f dB\n", L[0].form.c_str(), L[0].db);
            return 0;
        }
        net = build(pos[0]);
        net.name = name;
        std::vector<Layer> in;
        for (auto& l : net.L) if (l.op == "input") in.push_back(l);
        if (calib.empty()) std::fputs("warning: no calibration images, ranges are a guess\n", stderr);
        const FMap x = images(calib, in);
        if (!high.empty()) {
            const int low = bits.all;
            bits.list = true;
            for (auto& l : net.L) bits.of[l.name] = low;
            std::stringstream s(high);
            for (Str k; std::getline(s, k, ',');) { net.at(k); bits.of[k] = 16; }
        }
        std::vector<Point> front;
        const Point* pt = nullptr;
        if (!mode.empty()) {
            front = tune(net, x, o, centred, [](const Str& s) { std::printf("%s\n", s.c_str()); }, enough);
            for (const char* m : {"speed", "balanced", "auto", "accuracy"}) { const Point& f = pick(front, m, within, work, parts.gain, enough); std::printf("%-9s %6.2f dB  work x%.2f%s\n", m, f.db, f.work, mode == m ? "   <- written" : ""); }
            pt = &pick(front, mode, within, work, parts.gain, enough);
        }
        const IntNet q = pt ? make(net, x, pt->P, o, log) : target ? choose(net, x, target, o, parts, bits, log, centred, most) : quantize(net, x, bits, o, parts, log);
        if (target) { Str t; for (auto& [k, b] : bits.of) if (b == 16) t += " " + k; std::printf("16 bit:%s\n", t.empty() ? " none" : t.c_str()); }
        save_har(q, pos[1]);
        if (!plan.empty()) build(q).save(plan);
        if (talk) std::printf("%.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (!test.empty()) { for (double d : score(net, q, images(test, in), centred)) std::printf("%.2f dB ", d); std::printf("\n"); }
    } catch (const Unsupported& e) { std::fprintf(stderr, "not supported: %s\n", e.what()); return 1; }
    catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
