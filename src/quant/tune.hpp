// tune.hpp: accuracy against speed, layer by layer; see tune.cpp
#pragma once
#include "num.hpp"
#include "quant.hpp"

namespace oq {
using Setting = std::map<Str, int>;  // layer -> 0: 8 bit, 1: 16 bit, 2: 16 bit and two tables
struct Point { double db, work; Setting P; };
IntNet make(const Net& net, const FMap& img, const Setting& P, const Opt& o, const Log& log = {});
std::vector<Point> tune(const Net& net, const FMap& calib, const Opt& o, bool centred, const Log& log, double enough = 45, int points = 10);
const Point& pick(const std::vector<Point>& front, const Str& mode, double within, double most, double gain, double enough);  // enough: more dB than this are worth nothing to balanced and auto
}  // namespace oq
