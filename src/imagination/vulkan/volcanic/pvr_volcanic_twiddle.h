/*
 * Copyright © 2026 Omamobile Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_TWIDDLE_H
#define PVR_VOLCANIC_TWIDDLE_H

#include <assert.h>
#include <stdint.h>

/* Block order of Volcanic twiddled images, the order the texture unit and
 * the PBE address and the stock driver's CPU copies use
 * (GetUntwiddleCoords2D, GetUntwiddleCoords3D).
 *
 * Coordinates and sizes count format blocks. The sizes are the power-of-two
 * allocation of the mip level: the image's power-of-two extent shifted right
 * by the level, not the power of two of the level's own extent. The result
 * is a block index; multiply by the block size for a byte offset.
 *
 * These helpers know no Vulkan objects so that copies, host image copies and
 * tests can share them.
 */

/* Spreads the low 16 bits of v to the even bits of the result. */
static inline uint32_t pvr_volcanic_twiddle_spread(uint32_t v)
{
   v &= 0xffffU;
   v = (v | (v << 8)) & 0x00ff00ffU;
   v = (v | (v << 4)) & 0x0f0f0f0fU;
   v = (v | (v << 2)) & 0x33333333U;
   v = (v | (v << 1)) & 0x55555555U;
   return v;
}

/* 2D (and 1D): x takes bit 0, y bit 1, and so on for as many bits as the
 * shorter side has. The remaining bits of the longer side follow above.
 */
static inline uint64_t pvr_volcanic_twiddle_index_2d(uint32_t x,
                                                     uint32_t y,
                                                     uint32_t width,
                                                     uint32_t height)
{
   assert(width && !(width & (width - 1U)));
   assert(height && !(height & (height - 1U)));
   assert(x < width && y < height);

   const uint32_t shorter = width < height ? width : height;
   const uint32_t common = (uint32_t)__builtin_ctz(shorter);
   const uint32_t mask = shorter - 1U;

   assert(common <= 16U);
   return (uint64_t)(pvr_volcanic_twiddle_spread(x & mask) |
                     (pvr_volcanic_twiddle_spread(y & mask) << 1)) |
          ((uint64_t)((x | y) >> common) << (2U * common));
}

/* 3D: a 4x4x4 cube of 64 blocks first (bit 0 x0, bit 1 y0, bit 2 x1,
 * bit 3 y1, bits 4-5 z[1:0]), then the cubes: per level the next bit of
 * x, y and z, for each axis that still has more than one cube left.
 */
static inline uint64_t pvr_volcanic_twiddle_index_3d(uint32_t x,
                                                     uint32_t y,
                                                     uint32_t z,
                                                     uint32_t width,
                                                     uint32_t height,
                                                     uint32_t depth)
{
   assert(width && !(width & (width - 1U)));
   assert(height && !(height & (height - 1U)));
   assert(depth && !(depth & (depth - 1U)));

   uint64_t index = (x & 1U) | ((y & 1U) << 1) | ((x & 2U) << 1) |
                    ((y & 2U) << 2) | ((z & 3U) << 4);

   const uint32_t cubes_x = width >> 2, cubes_y = height >> 2;
   const uint32_t cubes_z = depth >> 2;
   const uint32_t cx = x >> 2, cy = y >> 2, cz = z >> 2;
   unsigned shift = 6;

   for (unsigned i = 0; (cubes_x >> i) > 1U || (cubes_y >> i) > 1U ||
                        (cubes_z >> i) > 1U;
        i++) {
      if ((cubes_x >> i) > 1U)
         index |= (uint64_t)((cx >> i) & 1U) << shift++;
      if ((cubes_y >> i) > 1U)
         index |= (uint64_t)((cy >> i) & 1U) << shift++;
      if ((cubes_z >> i) > 1U)
         index |= (uint64_t)((cz >> i) & 1U) << shift++;
   }

   return index;
}

#endif /* PVR_VOLCANIC_TWIDDLE_H */
