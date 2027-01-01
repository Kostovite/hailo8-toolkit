// forms.hpp: the ways to write a model for the chip, and the choice of the best one (reference: fast.py, prep.py)
#pragma once
#include "rewrite.hpp"
#include "tune.hpp"

namespace oq {
struct Best { double db = -99; Str form; Graph g; IntNet q; std::vector<Str> log; };
// best: the chosen one first, then the others (for a compiler that refuses it)
// form: direct (as it is) | lower | fine (as lower, more exact) | atoms (tensors of any rank) | free (.. attention as plain products)
Graph rewritten_as(const Model& m, const FMap& calib, const Str& form, int bits, std::vector<Str>* log);
std::vector<Best> best(const Model& m, const FMap& calib, const FMap& held, int bits, double target, const Str& forms, const Str& mode, const Str& name, const Opt& o, const Log& say);
}  // namespace oq
