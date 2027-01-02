/* cfgz.c: compression of configuration images (RULES 37). gcc -O2 -shared -fPIC -o libcfgz.so cfgz.c
 * D = 62 words, D[1..56] = byte values, most frequent first. 1 iii | 01 iiii | 001 iiiii | 000 bbbbbbbb 0, bits LSB first */
#include <stdint.h>
#include <string.h>
long enc(const uint8_t* p, long n, const uint32_t* D, uint8_t* o, long cap) {
  uint32_t code[256]; int len[256];
  for (int b = 0; b < 256; b++) { code[b] = (uint32_t)b << 3; len[b] = 12; }
  for (int k = 56; k > 0; k--) {   /* 5 index bits reach entry 56, stock leaves 57 .. 61 empty */
    int b = D[k] & 255; if (b == 0 && k > 1 && D[k - 1] == 0) continue;   /* empty tail of the table */
    if (k < 9) { code[b] = 1 | (uint32_t)(k - 1) << 1; len[b] = 4; } else if (k < 25) { code[b] = 2 | (uint32_t)(k - 9) << 2; len[b] = 6; } else { code[b] = 4 | (uint32_t)(k - 25) << 3; len[b] = 8; }
  }
  uint64_t acc = 0; int nb = 0; long k = 0;
  for (long i = 0; i < n; i++) { acc |= (uint64_t)code[p[i]] << nb; nb += len[p[i]]; while (nb >= 8) { if (k >= cap) return -1; o[k++] = (uint8_t)acc; acc >>= 8; nb -= 8; } }
  if (nb) { if (k >= cap) return -1; o[k++] = (uint8_t)acc; }
  while (k & 7) { if (k >= cap) return -1; o[k++] = 0; }
  return k;
}
long dec(const uint8_t* c, long nb, const uint32_t* D, uint8_t* o, long cap) {
  long i = 0, n = nb * 8, k = 0;
  while (i + 4 <= n && k < cap) {
    uint32_t w = 0; for (int j = 0; j < 4; j++) if ((i >> 3) + j < nb) w |= (uint32_t)c[(i >> 3) + j] << (8 * j);
    w >>= (i & 7);
    if (w & 1) { o[k++] = D[1 + (w >> 1 & 7)]; i += 4; } else if (w & 2) { o[k++] = D[9 + (w >> 2 & 15)]; i += 6; }
    else if (w & 4) { int x = 25 + (w >> 3 & 31); if (x > 61) return -1; o[k++] = D[x]; i += 8; } else { if (w >> 11 & 1) return -1; o[k++] = w >> 3; i += 12; }
  }
  return k;
}
