// rewrite.hpp: an ONNX model that is changed (constants shared, not copied) and the small writers every rewriting step uses
#pragma once
#include <set>
#include "ort.hpp"

namespace oq {

using Cst = std::shared_ptr<const Nd>;
using Shp = std::vector<Ints>;
using Atts = std::vector<std::pair<Str, Attr>>;
using Strs = std::vector<Str>;

struct Graph {
    std::vector<Node> nodes;
    std::map<Str, Cst> init;
    std::vector<Value> in, out;
    std::vector<std::pair<Str, i64>> opsets;
    i64 ir = 8;
    i64 ops() const { for (auto& o : opsets) if (o.first.empty() || o.first == "ai.onnx") return o.second; return 13; }
};
Graph graph_of(const Model& m);
Model model_of(const Graph& g);
Str pack(const Graph& g);
void save(const Graph& g, const Str& path);

using Vals = std::map<Str, std::vector<Tn>>;                    // tensor -> its value for every image
std::vector<Tn> first_images(const Graph& g, const std::vector<Tn>& images, size_t n);  // n images of every input
Vals values(const Graph& g, const std::vector<Tn>& images);     // knows our own nodes Curve and Move
Tn moved(const Node& n, const Tn& a);
Vec interp(const Vec& x, const Vec& xs, const Vec& ys);

// attributes
Attr ai(i64 v); Attr af(double v); Attr as(const Str& v); Attr aii(const Ints& v); Attr aff(const Vec& v);

// arrays
i64 prod(const Ints& d);
Nd arr(const Ints& d, Vec v = {}, int ty = 1);          // no values: zeros
Nd list(const Ints& v);                                 // whole numbers
Nd num(double v);                                       // one number, no axes
Mat eye(i64 n); Mat diag(const Vec& v); Mat ones(i64 r, i64 c); Mat mul(Mat a, double f); Mat flip(const Mat& a);  // flip: rows <-> columns
Mat rows(const Mat& a, const Ints& idx); Mat below(const Mat& a, const Mat& b); Mat beside(const Mat& a, const Mat& b); Mat sub(const Mat& a, const Mat& b);
Nd turn(const Nd& a, const Ints& p);                    // axes in the order p
Nd bcast(const Nd& a, const Ints& d);
Mat mat(const Nd& a);                                   // two axes
Vec line(double a, double b, i64 n);                    // evenly spaced numbers
Vec neg(Vec v); Vec back(Vec v);                        // other sign; other order
i64 mod(i64 a, i64 b);
i64 up(i64 a, i64 b);                                   // a / b, rounded up
Ints range(i64 a, i64 b, i64 s = 1);

struct Build {  // writes nodes and constants
    std::vector<Node> out;
    std::map<Str, Cst> init;
    i64 k = 0;
    Str mark = "l__";
    Str name(const Str& p) { return p + mark + str(++k); }
    Str cst(Nd a);                                        // float numbers -> float32, all others -> int64
    Str op(const Str& t, Strs inp, const Str& y = "", Atts a = {}, const Str& domain = "");
    Str point(const Str& x, const Mat& W, Vec b = {}, const Str& y = "", Atts a = {});    // 1 x 1 convolution
    Str conv(const Str& x, const Nd& W, const Vec* b, Atts a = {}, const Str& y = "");
    Str deep(const Str& x, i64 c, const Mat& K, const Str& y = "", Atts a = {});          // the same window for every channel
};
void prune(Graph& g, std::vector<Node>& out, const std::map<Str, Cst>& init);   // keeps what the outputs need

struct Forms { bool wide = false, free = false; };       // wide: 16 bit; free: attention as plain products
bool simple(Graph& g, const std::vector<Tn>& images);    // simple.py
bool tiles(Graph& g);                                    // tiles.py
struct Different : std::runtime_error { using std::runtime_error::runtime_error; };
struct Lowered { std::vector<Str> log; double worst = 0; Str note; };
Lowered lower(Graph& g, const std::vector<Tn>& images, bool fine, bool every, const Forms& f);   // lower.py
i64 views(Graph& g, const Vals& V, const std::map<Str, Cst>& C);     // views.py
void atoms(Graph& g, const Vals& V, const std::map<Str, Cst>& C, bool free);   // atoms.py
bool passes(Graph& g, const std::vector<Tn>& images);    // frontend/passes.py

extern const std::set<Str> UN, BI;
inline bool has(const std::set<Str>& s, const Str& k) { return s.count(k) > 0; }

}  // namespace oq
