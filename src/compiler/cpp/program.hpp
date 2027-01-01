// Loop tree <-> program memory of a layer controller.
// One row = 16 bytes: word 0 = sequencing, words 1..3 = data, byte 15 = check byte.
//   word 0: 0-3 sync, 4-7 level of the row, 8 L (loops start here), 9 / 26 E (one / a second loop ends after this row), 10 B (first row on its own
//   level: bits 11-25 hold repeats - 1), 27 call, 28 return, 29-31 (+ word 1 bit 0) label number; the label table is 0xcc of the layer.
#pragma once
#include "tree.hpp"

namespace owncc {
struct Program { Bytes code; Words labels; i64 rows = 0; };
u8 check_byte(const u8* row15);
Program encode(const Seq& tree, i64 limit = 300);          // above `limit` rows repeated pieces become subroutines
Seq decode(const Bytes& code, const Words& labels);
}  // namespace owncc
