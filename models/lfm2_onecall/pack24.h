// LFM2.5-24B-A2B expert packing at load time (experimental): GGUF Q4_0 expert rows -> rotated basis -> per-row int2 / int4
// (MSE scale search) -> p1 blob of the rotated expert program, placed with a g6map.
//   gate/up rows: w' = H2048 (d1 * w) / sqrt(2048)   (the mixer feeds x' = H2048 (d1 * x) / sqrt(2048))
//   down rows   : w' = blockdiag(H256) w / 16        (the program rotates the activation in-graph by blockdiag(H256) / 16)
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct pk24_map pk24_map;
pk24_map *pk24_load(const char *path);
void pk24_free(pk24_map *m);
size_t pk24_p1_size(const pk24_map *m);
int pk24_bits(const pk24_map *m);
const int8_t *pk24_d1(const pk24_map *m);
// One expert: gate, up = Q4_0 [1536 rows x 2048], down = Q4_0 [2048 rows x 1536]. dst: p1_size bytes.
// deq (optional, TEST): the quantized rotated weights as floats, w13 [3072 x 2048] then w2 [2048 x 1536].
int pk24_expert_q40(void *dst, const pk24_map *m, const void *gate, const void *up, const void *down, float *deq);
// Trained int2 expert (x2 file record): codes already in the rotated basis, offset binary q + 2, 4 per byte (element k
// at bits 2 (k % 4) of byte k / 4); w13 codes [3072][512] + s13 f32[3072], w2 codes [2048][384] + s2 f32[2048]. int2 maps only.
#define PK24_X2_REC ((size_t)3072 * 512 + 3072 * 4 + (size_t)2048 * 384 + 2048 * 4)
int pk24_expert_x2(void *dst, const pk24_map *m, const uint8_t *rec);
// XOR the phone's own deterministic RTN int2 codes (pack24 row_scale + round half even) into the code fields of an x2 record, in
// place: trained -> delta (compact: ~90 % of trained codes equal RTN) and delta -> trained (the same call). Scales untouched.
void pk24_x2_xor_rtn(uint8_t *rec, const pk24_map *m, const void *gate, const void *up, const void *down);
