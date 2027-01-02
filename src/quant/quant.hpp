// quant.hpp: float net + calibration images -> integer net; see quant.py
#pragma once
#include "curves.hpp"
#include "plan.hpp"

namespace oq {

struct Opt { double out = 0 /* outputs: 0 one step for all channels, 1 a step per channel, 2 16 bits */, pos = 4096, room = 1.5, wide = 1.5, floor = .3, clip = 1, wclip = 1, perch = 1, refit = 1, ridge = 1, second = 1, maxd = 2400, biasfix = 1, shrink = 8, levels = 6, gains = 1, small16 = 1; };
struct Parts { bool pick = false; int all = 1; double gain = 3, cap = 3; Count of; };  // of: tables of single layers

IntNet quantize(const Net& net, const FMap& calib, const Bits& bits, const Opt& o = {}, const Parts& parts = {}, const Log& log = {});
Vec score(const Net& net, const IntNet& q, const FMap& img, bool centred = false);  // dB per output
IntNet choose(const Net& net, const FMap& calib, double target, const Opt& o, const Parts& parts, Bits& used, const Log& log = {}, bool centred = false, i64 most = 1 << 30);

}  // namespace oq
