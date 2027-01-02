// Programs of a layer as loop trees. A node is a program word (sync bits + three data words), a loop (count + body) or a call.
// Sequences are immutable and shared; equality compares contents (hash first).
#pragma once
#include "base.hpp"

namespace owncc {
struct SeqRep;
using Seq = std::shared_ptr<const SeqRep>;
struct Node {
    enum T : u8 { WORD, LOOP, CALL } t = WORD;
    u32 a = 0;                 // WORD, CALL: sync bits; LOOP: count (templates: 0, or the number of the count)
    u32 w[3] = {0, 0, 0};      // data words
    u32 lab = 0;               // CALL: label
    Seq b;                     // LOOP: body
    static Node word(u32 sync, u32 w1, u32 w2, u32 w3) { Node n; n.a = sync; n.w[0] = w1; n.w[1] = w2; n.w[2] = w3; return n; }
    static Node loop(i64 count, Seq body) { Node n; n.t = LOOP; n.a = u32(count); n.b = std::move(body); return n; }
    bool isword(u32 w1, u32 w2, u32 w3) const { return t == WORD && w[0] == w1 && w[1] == w2 && w[2] == w3; }
};
struct SeqRep { std::vector<Node> v; u64 h = 0; };
u64 hash(const Node& n);
bool operator==(const Node& a, const Node& b);
inline bool operator!=(const Node& a, const Node& b) { return !(a == b); }
bool same(const Seq& a, const Seq& b);
Seq seq(std::vector<Node> v);
const Seq& nothing();          // the empty sequence
inline void add(std::vector<Node>& o, const Seq& s) { o.insert(o.end(), s->v.begin(), s->v.end()); }
struct SeqHash { size_t operator()(const Seq& s) const { return s->h; } };
struct SeqEq { bool operator()(const Seq& a, const Seq& b) const { return same(a, b); } };

i64 steps(const Seq& s);       // clock cycles of one frame: every word one cycle, loops written out (its first field is a code: 2, 4 = wait for a row, not a time)
i64 rows(const Seq& s);        // program rows without subroutines
Seq strip(const Seq& s, std::vector<i64>* counts);   // tree without counts + the counts in reading order
Seq runs(const std::vector<Seq>& l);                 // neighbours that are equal become one loop
bool holds(const Seq& s, u32 w1, u32 w2, u32 w3);    // is this word anywhere in the tree?
}  // namespace owncc
