/*
 * Copyright © 2026 Omamobile Contributors
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vulkan/volcanic/pvr_volcanic_twiddle.h"

static int failures;

#define CHECK(cond)                                                       \
   do {                                                                   \
      if (!(cond)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         failures++;                                                      \
      }                                                                   \
   } while (0)

/* Every block of a power-of-two level maps to a distinct index below the
 * allocation size.
 */
static void check_2d_bijective(uint32_t w, uint32_t h)
{
   bool *seen = calloc((size_t)w * h, sizeof(*seen));
   for (uint32_t y = 0; y < h; y++) {
      for (uint32_t x = 0; x < w; x++) {
         uint64_t i = pvr_volcanic_twiddle_index_2d(x, y, w, h);
         CHECK(i < (uint64_t)w * h);
         if (i < (uint64_t)w * h) {
            CHECK(!seen[i]);
            seen[i] = true;
         }
      }
   }
   free(seen);
}

static void check_3d_bijective(uint32_t w, uint32_t h, uint32_t d)
{
   /* 3D levels are allocated in whole 4x4x4 cubes. */
   const uint32_t aw = w < 4 ? 4 : w, ah = h < 4 ? 4 : h, ad = d < 4 ? 4 : d;
   bool *seen = calloc((size_t)aw * ah * ad, sizeof(*seen));
   for (uint32_t z = 0; z < ad; z++) {
      for (uint32_t y = 0; y < ah; y++) {
         for (uint32_t x = 0; x < aw; x++) {
            uint64_t i = pvr_volcanic_twiddle_index_3d(x, y, z, w, h, d);
            CHECK(i < (uint64_t)aw * ah * ad);
            if (i < (uint64_t)aw * ah * ad) {
               CHECK(!seen[i]);
               seen[i] = true;
            }
         }
      }
   }
   free(seen);
}

int main(void)
{
   /* 2D: x in bit 0, y in bit 1 (Rogue's order is the other way round). */
   CHECK(pvr_volcanic_twiddle_index_2d(1, 0, 4, 4) == 1);
   CHECK(pvr_volcanic_twiddle_index_2d(0, 1, 4, 4) == 2);
   CHECK(pvr_volcanic_twiddle_index_2d(2, 0, 4, 4) == 4);
   CHECK(pvr_volcanic_twiddle_index_2d(0, 2, 4, 4) == 8);
   CHECK(pvr_volcanic_twiddle_index_2d(3, 3, 4, 4) == 15);
   /* The longer side's remaining bits follow the interleaved ones. */
   CHECK(pvr_volcanic_twiddle_index_2d(6, 1, 8, 2) == 0xe);
   CHECK(pvr_volcanic_twiddle_index_2d(1, 6, 2, 8) == 0xd);
   CHECK(pvr_volcanic_twiddle_index_2d(7, 0, 8, 1) == 7);
   CHECK(pvr_volcanic_twiddle_index_2d(0, 7, 1, 8) == 7);

   /* 3D: x0 y0 x1 y1 z0 z1 inside the 4x4x4 cube, then x, y, z per level. */
   CHECK(pvr_volcanic_twiddle_index_3d(1, 0, 0, 4, 4, 4) == 1);
   CHECK(pvr_volcanic_twiddle_index_3d(0, 1, 0, 4, 4, 4) == 2);
   CHECK(pvr_volcanic_twiddle_index_3d(2, 0, 0, 4, 4, 4) == 4);
   CHECK(pvr_volcanic_twiddle_index_3d(0, 2, 0, 4, 4, 4) == 8);
   CHECK(pvr_volcanic_twiddle_index_3d(0, 0, 3, 4, 4, 4) == 48);
   CHECK(pvr_volcanic_twiddle_index_3d(4, 0, 0, 8, 8, 8) == 64);
   CHECK(pvr_volcanic_twiddle_index_3d(0, 4, 0, 8, 8, 8) == 128);
   CHECK(pvr_volcanic_twiddle_index_3d(0, 0, 4, 8, 8, 8) == 256);
   /* An axis with one cube takes no bits. */
   CHECK(pvr_volcanic_twiddle_index_3d(0, 0, 4, 4, 4, 8) == 64);

   for (uint32_t w = 1; w <= 256; w <<= 1)
      for (uint32_t h = 1; h <= 256; h <<= 1)
         check_2d_bijective(w, h);
   for (uint32_t w = 1; w <= 32; w <<= 1)
      for (uint32_t h = 1; h <= 32; h <<= 1)
         for (uint32_t d = 1; d <= 32; d <<= 1)
            check_3d_bijective(w, h, d);

   if (failures)
      fprintf(stderr, "%d failures\n", failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
