/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_binary_volcanic.c
 *
 * \brief Clean-room PowerVR Volcanic USC ISA encoder, decoder, and PCO IR
 *        backend emitter for DXT-48-1536 and CXTP-48-1536 targets.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Complete 128-entry Volcanic Special Constant (SC) table (bank 8)
 * ========================================================================= */

const uint32_t pco_volcanic_sc_table[PCO_VOLCANIC_SC_COUNT] = {
   /*   0..  3 */ 0x00000000U, 0x3f800000U, 0x40003c00U, 0x42003800U,
   /*   4..  7 */ 0x34000000U, 0x1c000400U, 0xbc004000U, 0x49004400U,
   /*   8.. 11 */ 0x4c005bf8U, 0x3e004600U, 0xbc004500U, 0x48004d00U,
   /*  12.. 15 */ 0x3c000000U, 0x5c002c00U, 0x80000000U, 0x38003c00U,
   /*  16.. 19 */ 0xc4804900U, 0x30000001U, 0x42485800U, 0x3b461c04U,
   /*  20.. 23 */ 0x10002e66U, 0x3a003266U, 0xb8004700U, 0x389e0100U,
   /*  24.. 27 */ 0x54000102U, 0x28005640U, 0x344a3c00U, 0x8000c248U,
   /*  28.. 31 */ 0x33f83c00U, 0xc0002000U, 0x211f3555U, 0x410021b0U,
   /*  32.. 35 */ 0x02041001U, 0x00000001U, 0x000000ffU, 0x00001000U,
   /*  36.. 39 */ 0xffffffffU, 0x3f13cd3aU, 0x38d1b717U, 0x00000010U,
   /*  40.. 43 */ 0x40000000U, 0xfd400803U, 0x3f000000U, 0x3f3504f3U,
   /*  44.. 47 */ 0x3ed105ecU, 0x00000002U, 0x00000008U, 0x3dcccccdU,
   /*  48.. 51 */ 0x00000018U, 0x3e4ccccdU, 0x00000003U, 0x3a83126fU,
   /*  52.. 55 */ 0x0000ffffU, 0x3b808081U, 0x3f5105ecU, 0x20803c0cU,
   /*  56.. 59 */ 0x3e99999aU, 0x3c008081U, 0xbf800000U, 0x00000007U,
   /*  60.. 63 */ 0x3d4ccccdU, 0x00000004U, 0x3c23d70aU, 0x3eaaaaabU,
   /*  64.. 67 */ 0x3d6147aeU, 0x3ed55555U, 0x414eb852U, 0x3f870a3dU,
   /*  68.. 71 */ 0x3b4d2e1cU, 0x41700000U, 0x3e800000U, 0x41800000U,
   /*  72.. 75 */ 0x42a00000U, 0x501890a0U, 0x3f333333U, 0x48804480U,
   /*  76.. 79 */ 0x3f19999aU, 0x000000c8U, 0x0000001fU, 0x00000006U,
   /*  80.. 83 */ 0x00000005U, 0x3fb8aa3bU, 0x3fb33333U, 0x40400000U,
   /*  84.. 87 */ 0x3ea8f5c3U, 0x3ecccccdU, 0x4019999aU, 0x3e19999aU,
   /*  88.. 91 */ 0x3f72a76fU, 0x3d9e8391U, 0x3d55891aU, 0x3d25aee6U,
   /*  92.. 95 */ 0x3cbc2d0dU, 0x3c37457cU, 0x3bee0683U, 0x3b85da0aU,
   /*  96.. 99 */ 0x3b46fca9U, 0x3b2dd769U, 0x3affffffU, 0x7fffffffU,
   /* 100..103 */ 0x0730601cU, 0x4b80e000U, 0x00000f60U, 0x400ccccdU,
   /* 104..107 */ 0x40a00000U, 0x3fc90fdbU, 0xfe281470U, 0x41000000U,
   /* 108..111 */ 0x40c90fdbU, 0x3aa94f9aU, 0x477fff00U, 0x0000000fU,
   /* 112..115 */ 0x3ccccccdU, 0x3f4ccccdU, 0x49800006U, 0x00010000U,
   /* 116..119 */ 0x40490fdbU, 0x358637bdU, 0x6424067cU, 0x3cbd9b6cU,
   /* 120..123 */ 0x3c9cf09cU, 0x3c460b7dU, 0x3c163b8bU, 0x3bd3097dU,
   /* 124..127 */ 0x3bcfdf10U, 0x3b9dafbeU, 0x3b357a76U, 0x3b09aa38U,
};

int pco_volcanic_sc_lookup(uint32_t val)
{
   for (unsigned i = 0; i < PCO_VOLCANIC_SC_COUNT; ++i) {
      if (pco_volcanic_sc_table[i] == val)
         return (int)i;
   }
   return -1;
}

bool pco_volcanic_sc_lookup_u8(uint32_t val, uint16_t *sc_idx_out, uint8_t *elem_out)
{
   if (val > 0xffU)
      return false;
   for (unsigned i = 0; i < PCO_VOLCANIC_SC_COUNT; ++i) {
      uint32_t v = pco_volcanic_sc_table[i];
      for (unsigned e = 0; e < 4U; ++e) {
         if (((v >> (e * 8U)) & 0xffU) == val) {
            if (sc_idx_out)
               *sc_idx_out = (uint16_t)i;
            if (elem_out)
               *elem_out = (uint8_t)e;
            return true;
         }
      }
   }
   return false;
}

/* =========================================================================
 * Bit scatter/gather helpers
 * ========================================================================= */

struct vbit_pos {
   uint8_t word;
   uint8_t bit;
};

static inline void
vbit_set(uint32_t w[4], unsigned wi, unsigned bit, uint32_t val)
{
   if (val & 1U)
      w[wi] |= (1U << bit);
   else
      w[wi] &= ~(1U << bit);
}

static inline uint32_t
vbit_get(const uint32_t w[4], unsigned wi, unsigned bit)
{
   return (w[wi] >> bit) & 1U;
}

static inline void
vbits_put(uint32_t w[4], const struct vbit_pos *map, unsigned count, uint32_t val)
{
   for (unsigned i = 0; i < count; ++i)
      vbit_set(w, map[i].word, map[i].bit, (val >> i) & 1U);
}

static inline uint32_t
vbits_get(const uint32_t w[4], const struct vbit_pos *map, unsigned count)
{
   uint32_t val = 0;
   for (unsigned i = 0; i < count; ++i)
      val |= vbit_get(w, map[i].word, map[i].bit) << i;
   return val;
}

/* Swapped 2-bit CC encoding used by FOP, INT, BIT, MOV, ITR, SMP, AF32:
 * 0->0x0 (ALWAYS), 1->0x2 (EXEC_MASK), 2->0x1 (!p0), 3->0x3 (p0).
 */
static inline uint32_t cc_encode_swapped(enum pco_volcanic_cc cc)
{
   static const uint8_t tbl[4] = { 0x0, 0x2, 0x1, 0x3 };
   return tbl[cc & 3U];
}

static inline enum pco_volcanic_cc cc_decode_swapped(uint32_t raw)
{
   static const enum pco_volcanic_cc tbl[4] = {
      PCO_VOLCANIC_CC_ALWAYS,
      PCO_VOLCANIC_CC_NOT_P0,
      PCO_VOLCANIC_CC_EXEC_MASK,
      PCO_VOLCANIC_CC_P0,
   };
   return tbl[raw & 3U];
}

/* Standard 2-bit SF encoding: 0->0x2, 1->0x1, 2(NONE)->0x0, 3(ALT)->0x3. */
static inline uint32_t sf_encode_std(enum pco_volcanic_sf sf)
{
   static const uint8_t tbl[4] = { 0x2, 0x1, 0x0, 0x3 };
   return tbl[sf & 3U];
}

static inline enum pco_volcanic_sf sf_decode_std(uint32_t raw)
{
   static const enum pco_volcanic_sf tbl[4] = {
      PCO_VOLCANIC_SF_NONE,
      PCO_VOLCANIC_SF_1,
      PCO_VOLCANIC_SF_0,
      PCO_VOLCANIC_SF_ALT,
   };
   return tbl[raw & 3U];
}

/* FOP 2-bit SF encoding: 0->0x1, 1->0x2, 2(NONE)->0x0, 3(ALT)->0x3. */
static inline uint32_t sf_encode_fop(enum pco_volcanic_sf sf)
{
   static const uint8_t tbl[4] = { 0x1, 0x2, 0x0, 0x3 };
   return tbl[sf & 3U];
}

static inline enum pco_volcanic_sf sf_decode_fop(uint32_t raw)
{
   static const enum pco_volcanic_sf tbl[4] = {
      PCO_VOLCANIC_SF_NONE,
      PCO_VOLCANIC_SF_0,
      PCO_VOLCANIC_SF_1,
      PCO_VOLCANIC_SF_ALT,
   };
   return tbl[raw & 3U];
}

/* =========================================================================
 * Family prefix classification, defaults, and bit-31 EOI framing
 * ========================================================================= */

enum pco_volcanic_family pco_volcanic_classify_w0(uint32_t w0)
{
   uint32_t p7 = w0 & 0x7fU;
   if (p7 & 1U)
      return PCO_VOLCANIC_FAM_FOP;

   if ((p7 & 0x0fU) == 0x00U)
      return PCO_VOLCANIC_FAM_INT;
   if ((p7 & 0x0fU) == 0x06U)
      return PCO_VOLCANIC_FAM_BIT_LUT32;

   if (p7 == 0x3aU)
      return PCO_VOLCANIC_FAM_EMI;
   if (p7 == 0x3eU)
      return PCO_VOLCANIC_FAM_SMP;
   if (p7 == 0x3cU)
      return PCO_VOLCANIC_FAM_TAP;

   switch (p7 & 0x3fU) {
   case 0x18U:
      return PCO_VOLCANIC_FAM_DOT8;
   case 0x38U:
      return PCO_VOLCANIC_FAM_BIT_LUT16;
   case 0x0aU:
      return PCO_VOLCANIC_FAM_MOV;
   case 0x0cU:
      return PCO_VOLCANIC_FAM_ITR;
   case 0x0eU:
      return PCO_VOLCANIC_FAM_DMA;
   case 0x02U:
      return PCO_VOLCANIC_FAM_RSTORE;
   case 0x2aU:
      return PCO_VOLCANIC_FAM_PSB_WR;
   case 0x2cU:
      return PCO_VOLCANIC_FAM_PSB_RD;
   case 0x12U:
      return PCO_VOLCANIC_FAM_RLOAD;
   case 0x1aU:
      return PCO_VOLCANIC_FAM_AF32;
   case 0x08U:
      return PCO_VOLCANIC_FAM_CTRL_BP;
   case 0x1cU:
      return PCO_VOLCANIC_FAM_CTRL;
   case 0x1eU:
      return PCO_VOLCANIC_FAM_COND;
   default:
      return PCO_VOLCANIC_FAM_INVALID;
   }
}

unsigned pco_volcanic_family_max_words(enum pco_volcanic_family fam)
{
   switch (fam) {
   case PCO_VOLCANIC_FAM_FOP:
   case PCO_VOLCANIC_FAM_DOT8:
   case PCO_VOLCANIC_FAM_ITR:
   case PCO_VOLCANIC_FAM_PSB_WR:
      return 3U;
   case PCO_VOLCANIC_FAM_INT:
   case PCO_VOLCANIC_FAM_BIT_LUT32:
   case PCO_VOLCANIC_FAM_BIT_LUT16:
   case PCO_VOLCANIC_FAM_MOV:
   case PCO_VOLCANIC_FAM_DMA:
   case PCO_VOLCANIC_FAM_SMP:
   case PCO_VOLCANIC_FAM_CTRL_BP:
   case PCO_VOLCANIC_FAM_CTRL:
   case PCO_VOLCANIC_FAM_COND:
      return 4U;
   case PCO_VOLCANIC_FAM_EMI:
   case PCO_VOLCANIC_FAM_RSTORE:
   case PCO_VOLCANIC_FAM_PSB_RD:
   case PCO_VOLCANIC_FAM_RLOAD:
   case PCO_VOLCANIC_FAM_AF32:
   case PCO_VOLCANIC_FAM_TAP:
      return 2U;
   default:
      return 0U;
   }
}

void pco_volcanic_family_defaults(enum pco_volcanic_family fam, uint32_t def[4])
{
   def[0] = 0;
   def[1] = 0;
   def[2] = 0;
   def[3] = 0;

   switch (fam) {
   case PCO_VOLCANIC_FAM_FOP:
      def[1] = 0x00400808U;
      def[2] = 0x00000400U;
      break;
   case PCO_VOLCANIC_FAM_DOT8:
      def[1] = 0x04048010U;
      break;
   case PCO_VOLCANIC_FAM_INT:
      def[1] = 0x01902008U;
      def[2] = 0x040c0a98U;
      break;
   case PCO_VOLCANIC_FAM_BIT_LUT32:
      def[1] = 0x78040a61U;
      def[2] = 0x4060080fU;
      def[3] = 0x01840301U;
      break;
   case PCO_VOLCANIC_FAM_BIT_LUT16:
      def[1] = 0x25b60800U;
      def[2] = 0x1a008240U;
      def[3] = 0x00000200U;
      break;
   case PCO_VOLCANIC_FAM_MOV:
      def[1] = 0x00000800U;
      def[2] = 0x00400030U;
      break;
   case PCO_VOLCANIC_FAM_ITR:
      def[1] = 0x21000080U;
      def[2] = 0x00002000U;
      break;
   case PCO_VOLCANIC_FAM_EMI:
      def[1] = 0x0000304aU;
      break;
   case PCO_VOLCANIC_FAM_PSB_WR:
      def[1] = 0x00010030U;
      def[2] = 0x00001008U;
      break;
   case PCO_VOLCANIC_FAM_SMP:
      def[1] = 0x42400008U;
      def[2] = 0x000c0100U;
      break;
   case PCO_VOLCANIC_FAM_AF32:
      def[1] = 0x00000200U;
      break;
   case PCO_VOLCANIC_FAM_COND:
      def[1] = 0x00000020U;
      break;
   case PCO_VOLCANIC_FAM_TAP:
      def[1] = 0x00040024U;
      break;
   default:
      break;
   }
}

unsigned pco_volcanic_packet_len(const uint32_t *words, unsigned max_avail)
{
   unsigned limit = MIN2(max_avail, PCO_VOLCANIC_MAX_WORDS);
   for (unsigned i = 0; i < limit; ++i) {
      if (words[i] & PCO_VOLCANIC_EOI_BIT)
         return i + 1U;
   }
   return 0U;
}

unsigned pco_volcanic_pack_elide(enum pco_volcanic_family fam,
                                 const uint32_t w[4],
                                 unsigned min_words,
                                 uint32_t out[4])
{
   unsigned max_w = pco_volcanic_family_max_words(fam);
   if (max_w == 0)
      return 0;

   uint32_t def[4];
   pco_volcanic_family_defaults(fam, def);

   unsigned floor_w = MAX2(1U, MIN2(min_words, max_w));
   unsigned len = max_w;
   while (len > floor_w && (w[len - 1] & PCO_VOLCANIC_PAYLOAD_MASK) == def[len - 1])
      len--;

   for (unsigned i = 0; i < len; ++i)
      out[i] = w[i] & PCO_VOLCANIC_PAYLOAD_MASK;

   out[len - 1] |= PCO_VOLCANIC_EOI_BIT;
   return len;
}

bool pco_volcanic_unpack_words(const uint32_t *words,
                               unsigned max_avail,
                               enum pco_volcanic_family *fam_out,
                               uint32_t w_out[4],
                               unsigned *len_out)
{
   if (!words || max_avail == 0)
      return false;

   enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[0]);
   if (fam == PCO_VOLCANIC_FAM_INVALID)
      return false;

   unsigned len = pco_volcanic_packet_len(words, max_avail);
   unsigned max_w = pco_volcanic_family_max_words(fam);
   if (len == 0 || len > max_w)
      return false;

   uint32_t def[4];
   pco_volcanic_family_defaults(fam, def);
   for (unsigned i = 0; i < 4; ++i)
      w_out[i] = (i < len) ? (words[i] & PCO_VOLCANIC_PAYLOAD_MASK) : def[i];

   if (fam_out)
      *fam_out = fam;
   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * Unified linear bank-offset operand slot codecs
 * ========================================================================= */

struct vslot_range {
   enum pco_volcanic_bank bank;
   uint16_t base;
   uint16_t max_idx; /* inclusive */
};

static bool
vslot_encode(const struct vslot_range *ranges,
             unsigned num_ranges,
             struct pco_volcanic_reg reg,
             uint32_t *packed_out)
{
   for (unsigned i = 0; i < num_ranges; ++i) {
      if (ranges[i].bank == reg.bank && reg.index <= ranges[i].max_idx) {
         *packed_out = (uint32_t)ranges[i].base + (uint32_t)reg.index;
         return true;
      }
   }
   return false;
}

static bool
vslot_decode(const struct vslot_range *ranges,
             unsigned num_ranges,
             uint32_t packed,
             struct pco_volcanic_reg *reg_out)
{
   for (unsigned i = 0; i < num_ranges; ++i) {
      if (packed >= ranges[i].base &&
          packed <= (uint32_t)ranges[i].base + (uint32_t)ranges[i].max_idx) {
         reg_out->bank = ranges[i].bank;
         reg_out->index = (uint16_t)(packed - ranges[i].base);
         return true;
      }
   }
   return false;
}

/* =========================================================================
 * 1. ISA_CTRL (0x1c)
 * ========================================================================= */

static const struct vbit_pos ctrl_imm_map[32] = {
   /*  0.. 7 */ {0,16}, {0,14}, {0,13}, {0,15}, {0,17}, {0,18}, {0,28}, {1, 7},
   /*  8..15 */ {1, 9}, {1,12}, {1,11}, {1, 8}, {1, 6}, {1, 5}, {1, 4}, {1, 3},
   /* 16..23 */ {0,30}, {0,29}, {0,26}, {0,19}, {0,21}, {0,24}, {0,23}, {0,22},
   /* 24..31 */ {0,20}, {0,27}, {0,25}, {1, 0}, {1, 2}, {1, 1}, {1,17}, {1,19},
};

unsigned pco_volcanic_encode_ctrl(const struct pco_volcanic_ctrl *in,
                                  uint32_t out[4])
{
   if (in->op > PCO_VOLCANIC_CTRL_WGBARRIER || in->op == 8 ||
       in->bcc > 6 || in->dst > 15 || in->fence_wait > 3 || in->fence_set > 7)
      return 0;

   uint32_t w[4] = { 0x1cU, 0, 0, 0 };
   w[0] |= ((uint32_t)in->op & 0xfU) << 6;
   w[0] |= ((uint32_t)in->fence_wait & 0x3U) << 10;
   vbit_set(w, 0, 12, (in->bcc >> 1) & 1U);
   vbit_set(w, 1, 10, in->bcc & 1U);
   vbit_set(w, 1, 15, (in->bcc >> 2) & 1U);

   vbits_put(w, ctrl_imm_map, 32, in->imm);

   vbit_set(w, 1, 13, in->link ? 1U : 0U);
   vbit_set(w, 1, 14, in->dst & 1U);
   vbit_set(w, 1, 16, (in->dst >> 1) & 1U);
   vbit_set(w, 1, 18, in->fence_set & 1U);
   w[1] |= (((uint32_t)in->fence_set >> 1) & 0x3U) << 20;
   vbit_set(w, 1, 22, in->phas_end ? 1U : 0U);
   vbit_set(w, 1, 23, in->flag_b ? 1U : 0U);
   w[1] |= ((uint32_t)in->mutex_id & 0xfU) << 24;
   vbit_set(w, 1, 28, in->flag_a ? 1U : 0U);
   vbit_set(w, 1, 29, in->trigger ? 1U : 0U);
   vbit_set(w, 1, 30, in->phase_rate ? 1U : 0U);

   w[2] |= ((uint32_t)in->dst >> 2) & 0x3U;

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_CTRL, w, in->min_words, out);
}

bool pco_volcanic_decode_ctrl(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_ctrl *out,
                              unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_CTRL)
      return false;

   uint32_t op = (w[0] >> 6) & 0xfU;
   if (op > 13 || op == 8)
      return false;
   uint32_t bcc = vbit_get(w, 1, 10) | (vbit_get(w, 0, 12) << 1) |
                  (vbit_get(w, 1, 15) << 2);
   if (bcc > 6)
      return false;
   if ((w[2] >> 2) != 0 || w[3] != 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_ctrl_op)op;
   out->fence_wait = (w[0] >> 10) & 0x3U;
   out->fence_set = vbit_get(w, 1, 18) | (((w[1] >> 20) & 0x3U) << 1);
   out->bcc = bcc;
   out->dst = vbit_get(w, 1, 14) | (vbit_get(w, 1, 16) << 1) |
              ((w[2] & 0x3U) << 2);
   out->link = vbit_get(w, 1, 13) != 0;
   out->phas_end = vbit_get(w, 1, 22) != 0;
   out->flag_b = vbit_get(w, 1, 23) != 0;
   out->mutex_id = (w[1] >> 24) & 0xfU;
   out->flag_a = vbit_get(w, 1, 28) != 0;
   out->trigger = vbit_get(w, 1, 29) != 0;
   out->phase_rate = vbit_get(w, 1, 30) != 0;
   out->imm = vbits_get(w, ctrl_imm_map, 32);
   out->min_words = len;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 2. ISA_COND (0x1e)
 * ========================================================================= */

unsigned pco_volcanic_encode_cond(const struct pco_volcanic_cond *in,
                                  uint32_t out[4])
{
   if (in->op > PCO_VOLCANIC_COND_CNDLTB || in->p0 > 6 || in->p1 > 6 ||
       in->sf > 5 || in->adj > 2047 || in->fence_wait > 3 || in->fence_set > 7)
      return 0;

   uint32_t w[4] = { 0x1eU, 0, 0, 0 };
   vbit_set(w, 0, 6, in->cc2 & 1U);
   vbit_set(w, 0, 14, (in->cc2 >> 1) & 1U);

   vbit_set(w, 0, 10, in->op & 1U);
   vbit_set(w, 0, 15, (in->op >> 1) & 1U);
   vbit_set(w, 0, 7, (in->op >> 2) & 1U);

   vbit_set(w, 0, 8, in->sf & 1U);
   w[1] |= (((uint32_t)in->sf >> 1) & 0x3U) << 4;

   vbit_set(w, 0, 9, in->fence_wait & 1U);
   vbit_set(w, 0, 11, (in->fence_wait >> 1) & 1U);

   w[0] |= ((uint32_t)in->p0 & 0x3U) << 12;
   vbit_set(w, 0, 20, (in->p0 >> 2) & 1U);
   vbit_set(w, 0, 16, in->neg0 ? 1U : 0U);
   vbit_set(w, 0, 17, in->neg1 ? 1U : 0U);
   vbit_set(w, 0, 18, in->p1 & 1U);
   w[0] |= (((uint32_t)in->p1 >> 1) & 0x3U) << 22;

   vbit_set(w, 0, 21, in->adj & 1U);
   vbit_set(w, 0, 19, (in->adj >> 1) & 1U);
   w[0] |= (((uint32_t)in->adj >> 2) & 0x1fU) << 24;
   w[1] |= ((uint32_t)in->adj >> 7) & 0xfU;

   w[0] |= ((uint32_t)in->cc & 0x3U) << 29;
   w[1] |= ((uint32_t)in->fence_set & 0x7U) << 6;

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_COND, w, in->min_words, out);
}

bool pco_volcanic_decode_cond(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_cond *out,
                              unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_COND)
      return false;

   uint32_t op = vbit_get(w, 0, 10) | (vbit_get(w, 0, 15) << 1) |
                 (vbit_get(w, 0, 7) << 2);
   uint32_t p0 = ((w[0] >> 12) & 0x3U) | (vbit_get(w, 0, 20) << 2);
   uint32_t p1 = vbit_get(w, 0, 18) | (((w[0] >> 22) & 0x3U) << 1);
   uint32_t sf = vbit_get(w, 0, 8) | (((w[1] >> 4) & 0x3U) << 1);
   if (op > 5 || p0 > 6 || p1 > 6 || sf > 5 || (w[1] >> 9) != 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_cond_op)op;
   out->cc = (enum pco_volcanic_cc)((w[0] >> 29) & 0x3U);
   out->cc2 = vbit_get(w, 0, 6) | (vbit_get(w, 0, 14) << 1);
   out->sf = sf;
   out->fence_wait = vbit_get(w, 0, 9) | (vbit_get(w, 0, 11) << 1);
   out->fence_set = (w[1] >> 6) & 0x7U;
   out->p0 = p0;
   out->p1 = p1;
   out->neg0 = vbit_get(w, 0, 16) != 0;
   out->neg1 = vbit_get(w, 0, 17) != 0;
   out->adj = vbit_get(w, 0, 21) | (vbit_get(w, 0, 19) << 1) |
              (((w[0] >> 24) & 0x1fU) << 2) | ((w[1] & 0xfU) << 7);
   out->min_words = len;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 3. ISA_FOP (odd W0)
 * ========================================================================= */

static const struct vslot_range fop_dst0_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP,     0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,       0x100, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x180,  15 },
   { PCO_VOLCANIC_BANK_NONE,     0x1a0,   0 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x1c0,   7 },
};

static const struct vslot_range fop_src_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,       0x000, 511 },
   { PCO_VOLCANIC_BANK_VI,       0x200, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x300,  15 },
   { PCO_VOLCANIC_BANK_TEMP,     0x400, 255 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x500,   7 },
   { PCO_VOLCANIC_BANK_SC,       0x600, 127 },
};

static const struct vbit_pos fop_dst0_bits[9] = {
   {0,4}, {0,16}, {0,24}, {1,1}, {1,10}, {1,13}, {0,18}, {0,8}, {0,5},
};
static const struct vbit_pos fop_src0_bits[11] = {
   {0,6}, {0,12}, {0,20}, {0,19}, {0,29}, {0,28}, {1,14}, {2,0}, {0,30}, {0,11}, {0,15},
};
static const struct vbit_pos fop_src1_bits[11] = {
   {0,22}, {1,0}, {1,6}, {1,8}, {1,18}, {1,26}, {2,7}, {2,18}, {1,2}, {0,1}, {1,11},
};
static const struct vbit_pos fop_src2_bits[11] = {
   {0,14}, {0,21}, {0,25}, {0,27}, {1,5}, {1,7}, {1,19}, {2,2}, {1,4}, {0,2}, {1,3},
};
static const struct vbit_pos fop_op_bits[4] = { {0,7}, {0,13}, {0,17}, {1,30} };
static const struct vbit_pos fop_cc_bits[2] = { {1,27}, {2,10} };
static const struct vbit_pos fop_sf_bits[2] = { {0,23}, {1,9} };
static const struct vbit_pos fop_fset_bits[3] = { {2,1}, {2,4}, {2,5} };
static const struct vbit_pos fop_fwait_bits[2] = { {1,23}, {1,24} };
static const struct vbit_pos fop_tst_bits[3] = { {1,12}, {1,16}, {1,17} };
static const struct vbit_pos fop_cmp_bits[2] = { {1,21}, {1,29} };
static const struct vbit_pos fop_d0fmt_bits[2] = { {0,3}, {2,8} };
static const struct vbit_pos fop_d1fmt_bits[2] = { {2,9}, {2,12} };
static const struct vbit_pos fop_s0fmt_bits[2] = { {0,9}, {2,17} };
static const struct vbit_pos fop_s1fmt_bits[2] = { {0,10}, {2,16} };
static const struct vbit_pos fop_s2fmt_bits[2] = { {0,26}, {2,15} };

static const uint8_t fop_op_to_raw[12] = {
   0x0, 0x1, 0x2, 0x3, 0x8, 0x9, 0xa, 0xb, 0x4, 0x5, 0x6, 0x7,
};
static const uint8_t fop_raw_to_op[12] = {
   0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7,
};
static const uint8_t fop_fmt_swap[4] = { 0x0, 0x2, 0x1, 0x3 };
static const uint8_t fop_tst_swap[8] = { 0x0, 0x2, 0x1, 0x3, 0x4, 0x6, 0x5, 0x7 };

unsigned pco_volcanic_encode_fop(const struct pco_volcanic_fop *in,
                                 uint32_t out[4])
{
   if ((unsigned)in->op >= ARRAY_SIZE(fop_op_to_raw))
      return 0;

   uint32_t d0, s0, s1, s2;
   if (!vslot_encode(fop_dst0_ranges, ARRAY_SIZE(fop_dst0_ranges), in->dst0, &d0) ||
       !vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), in->src0, &s0) ||
       !vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), in->src1, &s1) ||
       !vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), in->src2, &s2))
      return 0;

   uint32_t w[4] = { 1U, 0, 0, 0 };
   vbits_put(w, fop_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, fop_sf_bits, 2, sf_encode_fop(in->sf));
   vbits_put(w, fop_fset_bits, 3, in->fence_set);
   vbits_put(w, fop_fwait_bits, 2, in->fence_wait);
   vbits_put(w, fop_op_bits, 4, fop_op_to_raw[in->op]);
   vbits_put(w, fop_tst_bits, 3, fop_tst_swap[in->tst_type & 7U]);
   vbits_put(w, fop_cmp_bits, 2, in->cmp_mode & 3U);

   vbits_put(w, fop_d0fmt_bits, 2, fop_fmt_swap[in->dst0_fmt & 3U]);
   vbits_put(w, fop_d1fmt_bits, 2, in->dst1_fmt & 3U);
   vbits_put(w, fop_s0fmt_bits, 2, fop_fmt_swap[in->src0_fmt & 3U]);
   vbits_put(w, fop_s1fmt_bits, 2, fop_fmt_swap[in->src1_fmt & 3U]);
   vbits_put(w, fop_s2fmt_bits, 2, fop_fmt_swap[in->src2_fmt & 3U]);

   vbit_set(w, 2, 11, in->sat ? 1U : 0U);
   vbit_set(w, 2, 22, in->rtz ? 1U : 0U);

   vbit_set(w, 1, 28, in->src0_neg ? 1U : 0U);
   vbit_set(w, 1, 15, in->src0_abs ? 1U : 0U);
   vbit_set(w, 2, 14, in->src0_flr ? 1U : 0U);

   vbit_set(w, 2, 6, in->src2_neg ? 1U : 0U);
   vbit_set(w, 1, 20, in->src2_abs ? 1U : 0U);
   vbit_set(w, 1, 25, in->src2_flr ? 1U : 0U);

   vbits_put(w, fop_dst0_bits, 9, d0);
   if (in->dst1.bank == PCO_VOLCANIC_BANK_NONE) {
      vbit_set(w, 1, 22, 1U);
   } else if (in->dst1.bank == PCO_VOLCANIC_BANK_INTERNAL && in->dst1.index < 8) {
      vbit_set(w, 1, 22, 0U);
      vbit_set(w, 2, 3, in->dst1.index & 1U);
      w[2] |= (((uint32_t)in->dst1.index >> 1) & 0x3U) << 19;
   } else {
      return 0;
   }

   vbits_put(w, fop_src0_bits, 11, s0);
   vbits_put(w, fop_src1_bits, 11, s1);
   vbits_put(w, fop_src2_bits, 11, s2);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_FOP, w, 1, out);
}

bool pco_volcanic_decode_fop(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_fop *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_FOP)
      return false;

   uint32_t op_raw = vbits_get(w, fop_op_bits, 4);
   if (op_raw >= ARRAY_SIZE(fop_raw_to_op))
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_fop_op)fop_raw_to_op[op_raw];
   out->cc = cc_decode_swapped(vbits_get(w, fop_cc_bits, 2));
   out->sf = sf_decode_fop(vbits_get(w, fop_sf_bits, 2));
   out->fence_set = vbits_get(w, fop_fset_bits, 3);
   out->fence_wait = vbits_get(w, fop_fwait_bits, 2);
   out->tst_type = fop_tst_swap[vbits_get(w, fop_tst_bits, 3) & 7U];
   out->cmp_mode = vbits_get(w, fop_cmp_bits, 2);

   out->dst0_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_d0fmt_bits, 2)];
   out->dst1_fmt = vbits_get(w, fop_d1fmt_bits, 2);
   out->src0_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_s0fmt_bits, 2)];
   out->src1_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_s1fmt_bits, 2)];
   out->src2_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_s2fmt_bits, 2)];
   out->sat = vbit_get(w, 2, 11) != 0;
   out->rtz = vbit_get(w, 2, 22) != 0;

   out->src0_neg = vbit_get(w, 1, 28) != 0;
   out->src0_abs = vbit_get(w, 1, 15) != 0;
   out->src0_flr = vbit_get(w, 2, 14) != 0;
   out->src2_neg = vbit_get(w, 2, 6) != 0;
   out->src2_abs = vbit_get(w, 1, 20) != 0;
   out->src2_flr = vbit_get(w, 1, 25) != 0;

   if (!vslot_decode(fop_dst0_ranges, ARRAY_SIZE(fop_dst0_ranges),
                     vbits_get(w, fop_dst0_bits, 9), &out->dst0) ||
       !vslot_decode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges),
                     vbits_get(w, fop_src0_bits, 11), &out->src0) ||
       !vslot_decode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges),
                     vbits_get(w, fop_src1_bits, 11), &out->src1) ||
       !vslot_decode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges),
                     vbits_get(w, fop_src2_bits, 11), &out->src2))
      return false;

   if (vbit_get(w, 1, 22)) {
      out->dst1 = pco_vreg_none();
   } else {
      uint16_t idx = (uint16_t)(vbit_get(w, 2, 3) | (((w[2] >> 19) & 0x3U) << 1));
      out->dst1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
   }

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 4. ISA_AF32 (0x1a)
 * ========================================================================= */

static const struct vslot_range af32_reg_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
   { PCO_VOLCANIC_BANK_SLOT, 0x180,  15 },
};

static const struct vbit_pos af32_dst_bits[9] = {
   {0,7}, {0,8}, {0,16}, {0,20}, {0,30}, {1,2}, {1,6}, {0,26}, {0,23},
};
static const struct vbit_pos af32_src_bits[9] = {
   {0,9}, {0,13}, {0,19}, {0,22}, {1,1}, {1,4}, {1,7}, {0,29}, {0,27},
};
static const struct vbit_pos af32_op_bits[4] = { {0,11}, {0,17}, {0,25}, {1,0} };
static const struct vbit_pos af32_cc_bits[2] = { {1,5}, {1,9} };
static const struct vbit_pos af32_sf_bits[2] = { {0,14}, {1,11} };
static const struct vbit_pos af32_fset_bits[3] = { {0,21}, {0,24}, {0,28} };
static const struct vbit_pos af32_fwait_bits[2] = { {0,10}, {0,15} };
static const struct vbit_pos af32_dfmt_bits[2] = { {0,18}, {1,12} };

static const uint8_t af32_op_to_raw[13] = {
   0x0, 0x2, 0x4, 0x6, 0x8, 0xa, 0xc, 0xe, 0x1, 0x3, 0x5, 0x7, 0x9,
};

unsigned pco_volcanic_encode_af32(const struct pco_volcanic_af32 *in,
                                  uint32_t out[4])
{
   if ((unsigned)in->op >= ARRAY_SIZE(af32_op_to_raw))
      return 0;

   /* BRN73233: AF32 FSIN/FCOS must not fold abs/neg directly onto the op. */
   if ((in->op == PCO_VOLCANIC_AF32_FSIN || in->op == PCO_VOLCANIC_AF32_FSIN_HP ||
        in->op == PCO_VOLCANIC_AF32_FCOS || in->op == PCO_VOLCANIC_AF32_FCOS_HP) &&
       (in->src_abs || in->src_neg))
      return 0;

   uint32_t d, s;
   if (!vslot_encode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges), in->dst, &d) ||
       !vslot_encode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges), in->src, &s))
      return 0;

   uint32_t w[4] = { 0x1aU, 0, 0, 0 };
   vbits_put(w, af32_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, af32_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, af32_fset_bits, 3, in->fence_set);
   vbits_put(w, af32_fwait_bits, 2, in->fence_wait);
   vbits_put(w, af32_dfmt_bits, 2, in->dst_fmt & 3U);
   vbit_set(w, 0, 6, in->src_f16 ? 1U : 0U);
   vbit_set(w, 1, 10, (in->src_f16 && in->src_elem_hi) ? 1U : 0U);
   vbit_set(w, 1, 3, in->src_abs ? 1U : 0U);
   vbit_set(w, 1, 8, in->src_neg ? 1U : 0U);
   vbits_put(w, af32_op_bits, 4, af32_op_to_raw[in->op]);
   vbits_put(w, af32_dst_bits, 9, d);
   vbits_put(w, af32_src_bits, 9, s);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_AF32, w, 1, out);
}

bool pco_volcanic_decode_af32(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_af32 *out,
                              unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_AF32)
      return false;

   uint32_t op_raw = vbits_get(w, af32_op_bits, 4);
   int op = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(af32_op_to_raw); ++i) {
      if (af32_op_to_raw[i] == op_raw) {
         op = (int)i;
         break;
      }
   }
   if (op < 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_af32_op)op;
   out->cc = cc_decode_swapped(vbits_get(w, af32_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, af32_sf_bits, 2));
   out->fence_set = vbits_get(w, af32_fset_bits, 3);
   out->fence_wait = vbits_get(w, af32_fwait_bits, 2);
   out->dst_fmt = (enum pco_volcanic_fop_fmt)vbits_get(w, af32_dfmt_bits, 2);
   out->src_f16 = vbit_get(w, 0, 6) != 0;
   out->src_elem_hi = vbit_get(w, 1, 10) != 0;
   out->src_abs = vbit_get(w, 1, 3) != 0;
   out->src_neg = vbit_get(w, 1, 8) != 0;

   if (!vslot_decode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges),
                     vbits_get(w, af32_dst_bits, 9), &out->dst) ||
       !vslot_decode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges),
                     vbits_get(w, af32_src_bits, 9), &out->src))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 5. ISA_INT (W0[3:0] = 0x0)
 * ========================================================================= */

static const struct vslot_range int_dst0_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,       0x000, 511 },
   { PCO_VOLCANIC_BANK_TEMP,     0x200, 255 },
   { PCO_VOLCANIC_BANK_VI,       0x300, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x380,  15 },
   { PCO_VOLCANIC_BANK_NONE,     0x3a0,   0 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x3c0,   7 },
};

static const struct vslot_range int_dst1_ranges[] = {
   { PCO_VOLCANIC_BANK_SLOT,         0x00, 15 },
   { PCO_VOLCANIC_BANK_INTERNAL,     0x10,  7 },
   { PCO_VOLCANIC_BANK_BIT_PRED_DST, 0x18,  0 },
   { PCO_VOLCANIC_BANK_NONE,         0x1c,  0 },
};

static const struct vslot_range int_src01_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,       0x000, 511 },
   { PCO_VOLCANIC_BANK_VI,       0x200, 127 },
   { PCO_VOLCANIC_BANK_SR,       0x300,  63 },
   { PCO_VOLCANIC_BANK_TEMP,     0x400, 255 },
   { PCO_VOLCANIC_BANK_SLOT,     0x500,  15 },
   { PCO_VOLCANIC_BANK_SC,       0x600, 127 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x700,   7 },
};

/* INT.src2 with hi = {w1[2], w1[23]}:
 * hi=0: TEMP(0..127), hi=1: VI(0..127), hi=2: SC(0..127),
 * hi=3: SR(0..63), SLOT(0x40..0x4f), INT(0x60..0x67).
 */
static const struct vslot_range int_src2_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP,     0x000, 127 },
   { PCO_VOLCANIC_BANK_VI,       0x080, 127 },
   { PCO_VOLCANIC_BANK_SC,       0x100, 127 },
   { PCO_VOLCANIC_BANK_SR,       0x180,  63 },
   { PCO_VOLCANIC_BANK_SLOT,     0x1c0,  15 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x1e0,   7 },
};

static const struct vslot_range int_src3_ranges[] = {
   { PCO_VOLCANIC_BANK_SLOT,     0x00, 15 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x10,  7 },
   { PCO_VOLCANIC_BANK_SC,       0x18,  0 },
};

static const struct vbit_pos int_dst0_bits[10] = {
   {0,19}, {1,9}, {1,21}, {1,27}, {2,6}, {1,14}, {1,11}, {0,9}, {0,4}, {2,3},
};
static const struct vbit_pos int_dst1_bits[5] = {
   {2,28}, {3,0}, {1,24}, {2,4}, {2,11},
};
static const struct vbit_pos int_src0_bits[11] = {
   {0,6}, {0,16}, {0,17}, {1,4}, {1,16}, {0,27}, {2,14}, {2,24}, {0,24}, {0,7}, {0,28},
};
static const struct vbit_pos int_src1_bits[11] = {
   {0,15}, {1,6}, {1,5}, {1,8}, {1,15}, {1,22}, {2,2}, {2,12}, {0,30}, {0,5}, {0,20},
};
static const struct vbit_pos int_src2_bits[9] = {
   {1,10}, {1,29}, {1,25}, {2,10}, {2,5}, {0,22}, {1,19}, {1,2}, {1,23},
};
static const struct vbit_pos int_src3_bits[5] = {
   {2,25}, {3,5}, {3,25}, {2,7}, {2,19},
};
static const struct vbit_pos int_cc_bits[2] = { {2,1}, {2,26} };
static const struct vbit_pos int_sf_bits[2] = { {0,18}, {1,13} };
static const struct vbit_pos int_fset_bits[3] = { {2,22}, {2,23}, {2,30} };
static const struct vbit_pos int_fwait_bits[2] = { {0,29}, {1,7} };
static const struct vbit_pos int_op_bits[4] = { {0,8}, {0,25}, {1,26}, {1,30} };
static const struct vbit_pos int_movc_bits[3] = { {3,3}, {3,17}, {3,18} };
static const struct vbit_pos int_alumode_bits[2] = { {0,12}, {0,21} };
static const struct vbit_pos int_resfmt_bits[3] = { {0,13}, {1,3}, {3,21} };
static const struct vbit_pos int_opfmt_bits[3] = { {0,11}, {1,12}, {2,18} };
static const struct vbit_pos int_submode_bits[2] = { {3,11}, {3,16} };
static const struct vbit_pos int_s0fmt_bits[3] = { {0,10}, {2,8}, {2,9} };
static const struct vbit_pos int_s1fmt_bits[3] = { {0,14}, {0,23}, {2,13} };
static const struct vbit_pos int_s2fmt_bits[3] = { {1,0}, {2,0}, {2,27} };
static const struct vbit_pos int_s3fmt_bits[3] = { {2,16}, {2,17}, {3,8} };
static const struct vbit_pos int_s0elem_bits[2] = { {3,1}, {3,7} };
static const struct vbit_pos int_s1elem_bits[2] = { {3,6}, {3,10} };
static const struct vbit_pos int_s2elem_bits[2] = { {3,12}, {3,15} };

static const uint8_t int_s12fmt_enc[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
static const uint8_t int_s12fmt_dec[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };
static const uint8_t int_s3fmt_enc[6] = { 0, 1, 4, 5, 2, 3 };
static const uint8_t int_s3fmt_dec[6] = { 0, 1, 4, 5, 2, 3 };
static const uint8_t int_movc_enc[5] = { 0x0, 0x4, 0x1, 0x5, 0x2 };

unsigned pco_volcanic_encode_int(const struct pco_volcanic_int *in,
                                 uint32_t out[4])
{
   if ((unsigned)in->op > 11 || in->movc > 4 || (unsigned)in->res_fmt > 5 ||
       (unsigned)in->src0_fmt > 7 || (unsigned)in->src1_fmt > 7 ||
       (unsigned)in->src2_fmt > 5 || (unsigned)in->src3_fmt > 5)
      return 0;

   uint32_t d0, d1, s0, s1, s2, s3;
   if (!vslot_encode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges), in->dst0, &d0) ||
       !vslot_encode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges), in->dst1, &d1) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src0, &s0) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src1, &s1) ||
       !vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), in->src2, &s2) ||
       !vslot_encode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges), in->src3, &s3))
      return 0;

   uint32_t w[4] = { 0, 0, 0, 0 }; /* W0[3:0] = 0x0 prefix */
   vbits_put(w, int_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, int_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, int_fset_bits, 3, in->fence_set);
   vbits_put(w, int_fwait_bits, 2, in->fence_wait);
   vbits_put(w, int_op_bits, 4, in->op);
   vbits_put(w, int_movc_bits, 3, int_movc_enc[in->movc]);
   vbits_put(w, int_alumode_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->alu_mode));
   vbits_put(w, int_resfmt_bits, 3, in->res_fmt);
   /* Hardware INT destination/op format ({W0[11], W1[12], W2[18]}),
    * dest_mask (W1[20]), and predicate output enable (W1[18]).
    */
   vbits_put(w, int_opfmt_bits, 3, in->dst_fmt & 7U);
   vbit_set(w, 1, 20, in->dest_mask ? 1U : 0U);
   vbit_set(w, 1, 18, in->pred_out_en ? 1U : 0U);
   vbit_set(w, 3, 13, in->sat ? 1U : 0U);
   vbit_set(w, 2, 15, in->carry_sel ? 1U : 0U);
   vbits_put(w, int_submode_bits, 2, in->sub_mode & 3U);

   vbits_put(w, int_s0fmt_bits, 3, in->src0_fmt);
   vbits_put(w, int_s0elem_bits, 2, in->src0_elem & 3U);
   vbit_set(w, 2, 29, in->src0_neg ? 1U : 0U);
   vbit_set(w, 2, 21, in->src0_abs ? 1U : 0U);

   vbits_put(w, int_s1fmt_bits, 3, int_s12fmt_enc[in->src1_fmt]);
   vbits_put(w, int_s1elem_bits, 2, in->src1_elem & 3U);
   vbit_set(w, 3, 4, in->src1_neg ? 1U : 0U);
   vbit_set(w, 2, 20, in->src1_abs ? 1U : 0U);

   vbits_put(w, int_s2fmt_bits, 3, int_s12fmt_enc[in->src2_fmt]);
   vbits_put(w, int_s2elem_bits, 2, in->src2_elem & 3U);
   vbit_set(w, 3, 9, in->src2_neg ? 1U : 0U);
   vbit_set(w, 3, 2, in->src2_abs ? 1U : 0U);

   vbits_put(w, int_s3fmt_bits, 3, int_s3fmt_enc[in->src3_fmt]);

   vbits_put(w, int_dst0_bits, 10, d0);
   vbits_put(w, int_dst1_bits, 5, d1);
   vbits_put(w, int_src0_bits, 11, s0);
   vbits_put(w, int_src1_bits, 11, s1);
   vbits_put(w, int_src2_bits, 9, s2);
   vbits_put(w, int_src3_bits, 5, s3);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_INT, w, 1, out);
}

bool pco_volcanic_decode_int(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_int *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_INT)
      return false;

   uint32_t op = vbits_get(w, int_op_bits, 4);
   if (op > 11)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_int_op)op;
   out->cc = cc_decode_swapped(vbits_get(w, int_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, int_sf_bits, 2));
   out->fence_set = vbits_get(w, int_fset_bits, 3);
   out->fence_wait = vbits_get(w, int_fwait_bits, 2);
   out->alu_mode = (enum pco_volcanic_int_alu_mode)cc_decode_swapped(
      vbits_get(w, int_alumode_bits, 2));
   out->res_fmt = (enum pco_volcanic_int_res_fmt)vbits_get(w, int_resfmt_bits, 3);
   out->dst_fmt = (enum pco_volcanic_int_fmt)vbits_get(w, int_opfmt_bits, 3);
   out->dest_mask = vbit_get(w, 1, 20) != 0;
   out->pred_out_en = vbit_get(w, 1, 18) != 0;
   out->sat = vbit_get(w, 3, 13) != 0;
   out->carry_sel = vbit_get(w, 2, 15) != 0;
   out->sub_mode = vbits_get(w, int_submode_bits, 2);

   uint32_t m_raw = vbits_get(w, int_movc_bits, 3);
   for (unsigned i = 0; i < ARRAY_SIZE(int_movc_enc); ++i) {
      if (int_movc_enc[i] == m_raw) {
         out->movc = i;
         break;
      }
   }

   out->src0_fmt = (enum pco_volcanic_int_fmt)vbits_get(w, int_s0fmt_bits, 3);
   out->src0_elem = vbits_get(w, int_s0elem_bits, 2);
   out->src0_neg = vbit_get(w, 2, 29) != 0;
   out->src0_abs = vbit_get(w, 2, 21) != 0;

   out->src1_fmt = (enum pco_volcanic_int_fmt)int_s12fmt_dec[vbits_get(w, int_s1fmt_bits, 3)];
   out->src1_elem = vbits_get(w, int_s1elem_bits, 2);
   out->src1_neg = vbit_get(w, 3, 4) != 0;
   out->src1_abs = vbit_get(w, 2, 20) != 0;

   out->src2_fmt = (enum pco_volcanic_int_fmt)int_s12fmt_dec[vbits_get(w, int_s2fmt_bits, 3)];
   out->src2_elem = vbits_get(w, int_s2elem_bits, 2);
   out->src2_neg = vbit_get(w, 3, 9) != 0;
   out->src2_abs = vbit_get(w, 3, 2) != 0;

   uint32_t s3f = vbits_get(w, int_s3fmt_bits, 3);
   if (s3f < ARRAY_SIZE(int_s3fmt_dec))
      out->src3_fmt = (enum pco_volcanic_int_fmt)int_s3fmt_dec[s3f];

   if (!vslot_decode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                     vbits_get(w, int_dst0_bits, 10), &out->dst0) ||
       !vslot_decode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges),
                     vbits_get(w, int_dst1_bits, 5), &out->dst1) ||
       !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                     vbits_get(w, int_src0_bits, 11), &out->src0) ||
       !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                     vbits_get(w, int_src1_bits, 11), &out->src1) ||
       !vslot_decode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges),
                     vbits_get(w, int_src2_bits, 9), &out->src2) ||
       !vslot_decode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges),
                     vbits_get(w, int_src3_bits, 5), &out->src3))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 6. ISA_BIT (0x06 full 32-bit LUT & 0x38 decode)
 * ========================================================================= */

static const struct vslot_range bit_src2_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP,     0x000, 255 },
   { PCO_VOLCANIC_BANK_SC,       0x100, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x180,  15 },
   { PCO_VOLCANIC_BANK_VI,       0x200, 127 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x280,   7 },
   { PCO_VOLCANIC_BANK_SR,       0x300,  63 },
};

static const struct vbit_pos bit06_dst0_bits[10] = {
   {1,4}, {1,10}, {1,8}, {1,16}, {1,17}, {0,7}, {0,6}, {1,5}, {1,6}, {1,18},
};
static const struct vbit_pos bit06_src0_bits[11] = {
   {1,2}, {2,23}, {2,24}, {2,25}, {2,26}, {1,3}, {2,27}, {2,28}, {2,29}, {2,30}, {3,0},
};
static const struct vbit_pos bit06_src1_bits[11] = {
   {0,4}, {3,1}, {3,2}, {3,3}, {3,4}, {0,5}, {3,5}, {3,6}, {3,7}, {3,8}, {3,9},
};
static const struct vbit_pos bit06_src2_bits[10] = {
   {3,10}, {3,11}, {3,12}, {3,13}, {3,14}, {3,15}, {3,16}, {3,17}, {3,18}, {3,19},
};
static const struct vbit_pos bit06_src3_bits[5] = {
   {3,20}, {3,21}, {3,22}, {3,23}, {3,24},
};
static const struct vbit_pos bit06_lut_bits[32] = {
   /*  0.. 7 */ {1,19}, {1,20}, {0, 9}, {0,10}, {1,21}, {1,22}, {0,11}, {0,12},
   /*  8..15 */ {1,23}, {1,24}, {0,13}, {0,14}, {1,25}, {1,26}, {0,15}, {0,16},
   /* 16..23 */ {0,17}, {1,27}, {0,18}, {1,28}, {0,19}, {1,29}, {0,20}, {1,30},
   /* 24..31 */ {0,21}, {2, 0}, {0,22}, {2, 1}, {0,23}, {2, 2}, {0,24}, {2, 3},
};
static const struct vbit_pos bit06_cc_bits[2] = { {1,11}, {1,12} };
static const struct vbit_pos bit06_sf_bits[2] = { {0,30}, {1,9} };
static const struct vbit_pos bit06_fset_bits[3] = { {1,7}, {3,26}, {3,27} };
static const struct vbit_pos bit06_fwait_bits[2] = { {1,0}, {1,1} };
static const struct vbit_pos bit06_sft1_bits[4] = { {2,4}, {2,5}, {2,6}, {2,7} };
static const struct vbit_pos bit06_maskm_bits[4] = { {0,25}, {2,8}, {2,9}, {2,10} };
static const struct vbit_pos bit06_sft2_bits[4] = { {2,16}, {2,17}, {2,18}, {2,19} };
static const struct vbit_pos bit06_tst0_bits[3] = { {2,20}, {0,26}, {0,27} };
static const struct vbit_pos bit06_srcsel_bits[2] = { {2,21}, {2,22} };
static const struct vbit_pos bit06_cntop_bits[2] = { {1,14}, {1,15} };
static const struct vbit_pos bit06_shc_bits[3] = { {2,12}, {2,13}, {2,14} };

/* BIT_NO_P0_LUT (0x38) operand/control bitmaps for decode verification. */
static const struct vbit_pos bit38_dst0_bits[10] = {
   {0,8}, {0,14}, {0,19}, {1,1}, {1,9}, {1,10}, {1,8}, {0,20}, {0,16}, {0,6},
};
static const struct vbit_pos bit38_dst1_bits[5] = {
   {3,5}, {3,12}, {2,27}, {2,28}, {3,9},
};
static const struct vbit_pos bit38_src0_bits[11] = {
   {0,13}, {0,17}, {1,2}, {0,29}, {1,3}, {1,7}, {1,16}, {3,2}, {0,7}, {0,9}, {1,20},
};
static const struct vbit_pos bit38_src1_bits[11] = {
   {0,25}, {1,4}, {1,12}, {1,15}, {2,1}, {2,10}, {3,7}, {3,13}, {1,5}, {0,15}, {1,21},
};
static const struct vbit_pos bit38_src2_bits[10] = {
   {1,22}, {1,19}, {1,25}, {2,20}, {2,16}, {2,8}, {3,10}, {2,0}, {1,17}, {2,12},
};
static const struct vbit_pos bit38_src3_bits[5] = {
   {2,19}, {3,1}, {3,21}, {1,29}, {2,15},
};
static const struct vbit_pos bit38_lut_bits[16] = {
   {3,14}, {0,21}, {1, 0}, {1,23}, {2,17}, {0,26}, {0,27}, {1,26},
   {2,24}, {0,22}, {0,30}, {1,24}, {2,14}, {0,28}, {0,24}, {2, 9},
};
static const struct vbit_pos bit38_cc_bits[2] = { {1,14}, {2,6} };
static const struct vbit_pos bit38_sf_bits[2] = { {0,10}, {0,23} };
static const struct vbit_pos bit38_fset_bits[3] = { {2,7}, {2,11}, {2,13} };
static const struct vbit_pos bit38_fwait_bits[2] = { {0,11}, {0,18} };
static const struct vbit_pos bit38_sft1_bits[4] = { {2,2}, {1,30}, {3,3}, {3,8} };
static const struct vbit_pos bit38_maskm_bits[4] = { {2,22}, {2,30}, {1,6}, {1,28} };
static const struct vbit_pos bit38_sft2_bits[4] = { {3,4}, {3,6}, {3,11}, {2,23} };
static const struct vbit_pos bit38_tst0_bits[3] = { {3,20}, {0,12}, {1,27} };
static const struct vbit_pos bit38_srcsel_bits[2] = { {1,18}, {2,25} };
static const struct vbit_pos bit38_cntop_bits[2] = { {2,29}, {3,16} };
static const struct vbit_pos bit38_shc_bits[3] = { {1,13}, {2,21}, {3,0} };
static const struct vbit_pos bit38_tst1_bits[3] = { {3,15}, {3,17}, {3,18} };
static const uint8_t bit38_shc_swap[8] = { 0, 2, 1, 3, 4, 6, 5, 7 };

unsigned pco_volcanic_encode_bit(const struct pco_volcanic_bit *in,
                                 uint32_t out[4])
{
   uint32_t d0, d1 = 0, s0, s1, s2, s3;
   if (!vslot_encode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges), in->dst0, &d0) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src0, &s0) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src1, &s1) ||
       !vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), in->src2, &s2) ||
       !vslot_encode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges), in->src3, &s3))
      return 0;

   if (!in->use_lut32) {
      if (!vslot_encode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges), in->dst1, &d1))
         return 0;

      uint32_t w[4] = { 0x38U, 0, 0, 0 };
      vbits_put(w, bit38_cc_bits, 2, cc_encode_swapped(in->cc));
      vbits_put(w, bit38_sf_bits, 2, sf_encode_std(in->sf));
      vbits_put(w, bit38_fset_bits, 3, in->fence_set);
      vbits_put(w, bit38_fwait_bits, 2, in->fence_wait);

      vbits_put(w, bit38_sft1_bits, 4, in->sft1_mode & 0xfU);
      vbits_put(w, bit38_maskm_bits, 4, in->mask_mode & 0xfU);
      vbit_set(w, 1, 11, in->mask_en ? 1U : 0U);
      vbits_put(w, bit38_sft2_bits, 4, in->sft2_mode & 0xfU);
      vbits_put(w, bit38_tst0_bits, 3, in->tst_op0 & 0x7U);
      vbits_put(w, bit38_srcsel_bits, 2, in->src_sel & 0x3U);
      vbit_set(w, 2, 18, in->flag60 ? 1U : 0U);
      vbit_set(w, 2, 26, in->cnt_en ? 1U : 0U);
      vbits_put(w, bit38_cntop_bits, 2, in->cnt_op & 0x3U);
      vbits_put(w, bit38_shc_bits, 3, bit38_shc_swap[in->sh_c & 0x7U]);
      vbit_set(w, 2, 3, in->flag78 ? 1U : 0U);
      vbit_set(w, 2, 5, in->flag7c ? 1U : 0U);
      vbits_put(w, bit38_tst1_bits, 3, in->tst_op1 & 0x7U);

      vbits_put(w, bit38_lut_bits, 16, in->lut & 0xffffU);
      vbits_put(w, bit38_dst0_bits, 10, d0);
      vbits_put(w, bit38_dst1_bits, 5, d1);
      vbits_put(w, bit38_src0_bits, 11, s0);
      vbits_put(w, bit38_src1_bits, 11, s1);
      vbits_put(w, bit38_src2_bits, 10, s2);
      vbits_put(w, bit38_src3_bits, 5, s3);

      return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_BIT_LUT16, w, 1, out);
   }

   uint32_t w[4] = { 0x06U, 0, 0, 0 };
   vbits_put(w, bit06_cc_bits, 2, in->cc & 3U);
   vbits_put(w, bit06_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, bit06_fset_bits, 3, in->fence_set);
   vbits_put(w, bit06_fwait_bits, 2, in->fence_wait);

   vbits_put(w, bit06_sft1_bits, 4, in->sft1_mode & 0xfU);
   vbits_put(w, bit06_maskm_bits, 4, in->mask_mode & 0xfU);
   vbit_set(w, 2, 11, in->mask_en ? 1U : 0U);
   vbits_put(w, bit06_sft2_bits, 4, in->sft2_mode & 0xfU);
   vbits_put(w, bit06_tst0_bits, 3, in->tst_op0 & 0x7U);
   vbits_put(w, bit06_srcsel_bits, 2, in->src_sel & 0x3U);
   vbit_set(w, 0, 8, in->flag60 ? 1U : 0U);
   vbit_set(w, 1, 13, in->cnt_en ? 1U : 0U);
   vbits_put(w, bit06_cntop_bits, 2, in->cnt_op & 0x3U);
   vbits_put(w, bit06_shc_bits, 3, in->sh_c & 0x7U);
   vbit_set(w, 0, 28, in->flag78 ? 1U : 0U);
   vbit_set(w, 3, 25, in->flag7c ? 1U : 0U);

   vbits_put(w, bit06_lut_bits, 32, in->lut);
   vbits_put(w, bit06_dst0_bits, 10, d0);
   vbits_put(w, bit06_src0_bits, 11, s0);
   vbits_put(w, bit06_src1_bits, 11, s1);
   vbits_put(w, bit06_src2_bits, 10, s2);
   vbits_put(w, bit06_src3_bits, 5, s3);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_BIT_LUT32, w, 1, out);
}

bool pco_volcanic_decode_bit(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_bit *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;

   memset(out, 0, sizeof(*out));
   if (fam == PCO_VOLCANIC_FAM_BIT_LUT32) {
      out->use_lut32 = true;
      out->cc = (enum pco_volcanic_cc)vbits_get(w, bit06_cc_bits, 2);
      out->sf = sf_decode_std(vbits_get(w, bit06_sf_bits, 2));
      out->fence_set = vbits_get(w, bit06_fset_bits, 3);
      out->fence_wait = vbits_get(w, bit06_fwait_bits, 2);
      out->sft1_mode = vbits_get(w, bit06_sft1_bits, 4);
      out->mask_mode = vbits_get(w, bit06_maskm_bits, 4);
      out->mask_en = vbit_get(w, 2, 11) != 0;
      out->sft2_mode = vbits_get(w, bit06_sft2_bits, 4);
      out->tst_op0 = vbits_get(w, bit06_tst0_bits, 3);
      out->src_sel = vbits_get(w, bit06_srcsel_bits, 2);
      out->flag60 = vbit_get(w, 0, 8) != 0;
      out->cnt_en = vbit_get(w, 1, 13) != 0;
      out->cnt_op = vbits_get(w, bit06_cntop_bits, 2);
      out->sh_c = vbits_get(w, bit06_shc_bits, 3);
      out->flag78 = vbit_get(w, 0, 28) != 0;
      out->flag7c = vbit_get(w, 3, 25) != 0;
      out->lut = vbits_get(w, bit06_lut_bits, 32);
      out->dst1 = pco_vreg_none();

      if (!vslot_decode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                        vbits_get(w, bit06_dst0_bits, 10), &out->dst0) ||
          !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                        vbits_get(w, bit06_src0_bits, 11), &out->src0) ||
          !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                        vbits_get(w, bit06_src1_bits, 11), &out->src1) ||
          !vslot_decode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges),
                        vbits_get(w, bit06_src2_bits, 10), &out->src2) ||
          !vslot_decode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges),
                        vbits_get(w, bit06_src3_bits, 5), &out->src3))
         return false;
   } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
      out->use_lut32 = false;
      out->cc = cc_decode_swapped(vbits_get(w, bit38_cc_bits, 2));
      out->sf = sf_decode_std(vbits_get(w, bit38_sf_bits, 2));
      out->fence_set = vbits_get(w, bit38_fset_bits, 3);
      out->fence_wait = vbits_get(w, bit38_fwait_bits, 2);
      out->sft1_mode = vbits_get(w, bit38_sft1_bits, 4);
      out->mask_mode = vbits_get(w, bit38_maskm_bits, 4);
      out->mask_en = vbit_get(w, 1, 11) != 0;
      out->sft2_mode = vbits_get(w, bit38_sft2_bits, 4);
      out->tst_op0 = vbits_get(w, bit38_tst0_bits, 3);
      out->src_sel = vbits_get(w, bit38_srcsel_bits, 2);
      out->flag60 = vbit_get(w, 2, 18) != 0;
      out->cnt_en = vbit_get(w, 2, 26) != 0;
      out->cnt_op = vbits_get(w, bit38_cntop_bits, 2);
      out->sh_c = bit38_shc_swap[vbits_get(w, bit38_shc_bits, 3) & 7U];
      out->flag78 = vbit_get(w, 2, 3) != 0;
      out->flag7c = vbit_get(w, 2, 5) != 0;
      out->tst_op1 = vbits_get(w, bit38_tst1_bits, 3);
      out->lut = vbits_get(w, bit38_lut_bits, 16);

      if (!vslot_decode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                        vbits_get(w, bit38_dst0_bits, 10), &out->dst0) ||
          !vslot_decode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges),
                        vbits_get(w, bit38_dst1_bits, 5), &out->dst1) ||
          !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                        vbits_get(w, bit38_src0_bits, 11), &out->src0) ||
          !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                        vbits_get(w, bit38_src1_bits, 11), &out->src1) ||
          !vslot_decode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges),
                        vbits_get(w, bit38_src2_bits, 10), &out->src2) ||
          !vslot_decode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges),
                        vbits_get(w, bit38_src3_bits, 5), &out->src3))
         return false;
   } else {
      return false;
   }

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 7. ISA_MOV (0x0a)
 * ========================================================================= */

static const struct vslot_range mov_src_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_TEMP, 0x400,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x600,  127 },
   { PCO_VOLCANIC_BANK_SH,   0x800,  511 },
   { PCO_VOLCANIC_BANK_EMC,  0xa00,    0 },
   { PCO_VOLCANIC_BANK_CF,   0xc00,  131 },
};

static const struct vslot_range mov_dst_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_TEMP, 0x400,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x500,  127 },
   { PCO_VOLCANIC_BANK_EMC,  0x580,    0 },
   { PCO_VOLCANIC_BANK_CF,   0x600,  131 },
   { PCO_VOLCANIC_BANK_SLOT, 0x700,   15 },
   { PCO_VOLCANIC_BANK_NONE, 0x780,    0 },
};

static const struct vslot_range mov_bstlen_ranges[] = {
   { PCO_VOLCANIC_BANK_IMM,  0x0000, 28671 },
   { PCO_VOLCANIC_BANK_TEMP, 0x7000,   255 },
   { PCO_VOLCANIC_BANK_NONE, 0x7800,     0 },
};

static const struct vslot_range mov_convfmt_ranges[] = {
   { PCO_VOLCANIC_BANK_IMM,  0x000, 1023 },
   { PCO_VOLCANIC_BANK_SH,   0x400,  511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x600,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x700,  127 },
   { PCO_VOLCANIC_BANK_SLOT, 0x780,   15 },
};

static const struct vslot_range mov_idxaddr_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_IMM,  0x200, 255 },
   { PCO_VOLCANIC_BANK_SLOT, 0x300,  15 },
};

static const struct vslot_range mov_idxmod_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_IMM,  0x200,  63 },
   { PCO_VOLCANIC_BANK_SLOT, 0x300,  15 },
};

static const struct vbit_pos mov_src_bits[12] = {
   {0,18}, {0,22}, {0,21}, {0,25}, {1,7}, {1,18}, {1,26}, {1,28}, {2,0}, {1,19}, {0,7}, {0,13},
};
static const struct vbit_pos mov_dst_bits[11] = {
   {0,9}, {0,10}, {0,23}, {0,24}, {1,15}, {1,24}, {1,27}, {1,29}, {0,14}, {1,5}, {0,30},
};
static const struct vbit_pos mov_bstlen_bits[15] = {
   {0,27}, {0,26}, {0,28}, {1,0}, {1,2}, {1,6}, {1,8}, {1,14}, {1,23}, {1,1}, {1,30}, {0,6}, {0,15}, {0,16}, {0,17},
};
static const struct vbit_pos mov_convfmt_bits[11] = {
   {2,23}, {2,10}, {2,24}, {2,25}, {2,26}, {2,27}, {2,11}, {2,28}, {2,29}, {2,30}, {2,12},
};
static const struct vbit_pos mov_idxaddr_bits[10] = {
   {1,22}, {1,4}, {1,17}, {1,21}, {1,12}, {2,3}, {1,16}, {2,8}, {2,9}, {2,5},
};
static const struct vbit_pos mov_idxmod_bits[10] = {
   {1,11}, {1,25}, {1,20}, {2,16}, {2,17}, {2,18}, {2,19}, {2,20}, {2,21}, {2,22},
};
static const struct vbit_pos mov_cc_bits[2] = { {2,1}, {2,4} };
static const struct vbit_pos mov_sf_bits[3] = { {0,11}, {0,8}, {0,19} };
static const struct vbit_pos mov_fset_bits[3] = { {1,3}, {1,9}, {1,13} };
static const struct vbit_pos mov_fwait_bits[2] = { {0,20}, {0,29} };
static const struct vbit_pos mov_elemsz_bits[2] = { {2,2}, {2,6} };
static const struct vbit_pos mov_mode_bits[2] = { {0,12}, {1,10} };
static const struct vbit_pos mov_tstop_bits[4] = { {2,13}, {2,14}, {3,1}, {3,2} };

unsigned pco_volcanic_encode_mov(const struct pco_volcanic_mov *in,
                                 uint32_t out[4])
{
   if (in->mov_mode > PCO_VOLCANIC_MOV_STMOV || in->elem_size > 2 ||
       in->tst_op > 11 || in->sf > 5)
      return 0;

   uint32_t s, d, bl, cf, ia, im;
   if (!vslot_encode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges), in->src, &s) ||
       !vslot_encode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges), in->dst, &d) ||
       !vslot_encode(mov_bstlen_ranges, ARRAY_SIZE(mov_bstlen_ranges), in->bst_len, &bl) ||
       !vslot_encode(mov_convfmt_ranges, ARRAY_SIZE(mov_convfmt_ranges), in->conv_fmt, &cf) ||
       !vslot_encode(mov_idxaddr_ranges, ARRAY_SIZE(mov_idxaddr_ranges), in->idx_addr, &ia) ||
       !vslot_encode(mov_idxmod_ranges, ARRAY_SIZE(mov_idxmod_ranges), in->idx_mod, &im))
      return 0;

   uint32_t w[4] = { 0x0aU, 0, 0, 0 };
   vbits_put(w, mov_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, mov_sf_bits, 3, (uint32_t)in->sf & 0x7U);
   vbits_put(w, mov_fset_bits, 3, in->fence_set);
   vbits_put(w, mov_fwait_bits, 2, in->fence_wait);
   vbits_put(w, mov_elemsz_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->elem_size));
   vbits_put(w, mov_mode_bits, 2, in->mov_mode);
   vbit_set(w, 2, 7, in->cs_mem_en ? 1U : 0U);
   vbit_set(w, 3, 0, in->pck_dir ? 1U : 0U);
   vbits_put(w, mov_tstop_bits, 4, in->tst_op);

   vbits_put(w, mov_src_bits, 12, s);
   vbits_put(w, mov_dst_bits, 11, d);
   vbits_put(w, mov_bstlen_bits, 15, bl);
   vbits_put(w, mov_convfmt_bits, 11, cf);
   vbits_put(w, mov_idxaddr_bits, 10, ia);
   vbits_put(w, mov_idxmod_bits, 10, im);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_MOV, w, 1, out);
}

bool pco_volcanic_decode_mov(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_mov *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_MOV)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = cc_decode_swapped(vbits_get(w, mov_cc_bits, 2));
   out->sf = (uint8_t)vbits_get(w, mov_sf_bits, 3);
   out->fence_set = vbits_get(w, mov_fset_bits, 3);
   out->fence_wait = vbits_get(w, mov_fwait_bits, 2);
   out->elem_size = (uint8_t)cc_decode_swapped(vbits_get(w, mov_elemsz_bits, 2));
   out->mov_mode = (enum pco_volcanic_mov_mode)vbits_get(w, mov_mode_bits, 2);
   out->cs_mem_en = vbit_get(w, 2, 7) != 0;
   out->pck_dir = vbit_get(w, 3, 0) != 0;
   out->tst_op = vbits_get(w, mov_tstop_bits, 4);

   if (!vslot_decode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges),
                     vbits_get(w, mov_src_bits, 12), &out->src) ||
       !vslot_decode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges),
                     vbits_get(w, mov_dst_bits, 11), &out->dst) ||
       !vslot_decode(mov_bstlen_ranges, ARRAY_SIZE(mov_bstlen_ranges),
                     vbits_get(w, mov_bstlen_bits, 15), &out->bst_len) ||
       !vslot_decode(mov_convfmt_ranges, ARRAY_SIZE(mov_convfmt_ranges),
                     vbits_get(w, mov_convfmt_bits, 11), &out->conv_fmt) ||
       !vslot_decode(mov_idxaddr_ranges, ARRAY_SIZE(mov_idxaddr_ranges),
                     vbits_get(w, mov_idxaddr_bits, 10), &out->idx_addr) ||
       !vslot_decode(mov_idxmod_ranges, ARRAY_SIZE(mov_idxmod_ranges),
                     vbits_get(w, mov_idxmod_bits, 10), &out->idx_mod))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 8. ISA_DMA (0x0e)
 * ========================================================================= */

static const struct vslot_range dma_data_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_SH,   0x400,  511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x600,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x700,  127 },
   { PCO_VOLCANIC_BANK_NONE, 0x780,    0 },
};

static const struct vslot_range dma_idx_ranges[] = {
   { PCO_VOLCANIC_BANK_SLOT, 0x00, 15 },
   { PCO_VOLCANIC_BANK_NONE, 0x10,  0 },
};

static const struct vslot_range dma_addrbase_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,         0x000, 511 },
   { PCO_VOLCANIC_BANK_TEMP,       0x200, 255 },
   { PCO_VOLCANIC_BANK_VI,         0x300, 127 },
   { PCO_VOLCANIC_BANK_SLOT,       0x380,  15 },
   { PCO_VOLCANIC_BANK_NONE,       0x3a0,   0 },
   { PCO_VOLCANIC_BANK_DMA_GLOBAL, 0x3c0,   0 },
};

static const struct vslot_range dma_addroff_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
   { PCO_VOLCANIC_BANK_NONE, 0x180,   0 },
};

static const struct vslot_range dma_dst_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_SH,   0x400,  511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x600,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x700,  127 },
   { PCO_VOLCANIC_BANK_POUT, 0x780,    0 },
   { PCO_VOLCANIC_BANK_NONE, 0x7c0,    0 },
};

static const struct vslot_range dma_stride_ranges[] = {
   { PCO_VOLCANIC_BANK_IMM,  0x000, 2047 },
   { PCO_VOLCANIC_BANK_SH,   0x800,  511 },
   { PCO_VOLCANIC_BANK_VI,   0xa00,  127 },
   { PCO_VOLCANIC_BANK_NONE, 0xb00,    0 },
   { PCO_VOLCANIC_BANK_TEMP, 0xc00,  255 },
   { PCO_VOLCANIC_BANK_SLOT, 0xe00,   15 },
};

static const struct vslot_range dma_aux_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_SLOT, 0x200,  15 },
   { PCO_VOLCANIC_BANK_NONE, 0x300,   0 },
};

unsigned pco_volcanic_encode_dma(const struct pco_volcanic_dma *in,
                                 uint32_t out[4])
{
   if (in->op > PCO_VOLCANIC_DMA_IDF || in->atomop > PCO_VOLCANIC_ATOM_XOR ||
       in->sf > 5 || in->persist > 3 || in->fence_wait > 3 || in->fence_set > 7)
      return 0;

   /* Hardware rule: 64-bit BDA base pair in SH must be even-aligned. */
   if (in->addr_base.bank == PCO_VOLCANIC_BANK_SH && (in->addr_base.index & 1U))
      return 0;

   uint32_t data, idx, base, aoff, dst, stride, burst, ecnt, aux;
   if (!vslot_encode(dma_data_ranges, ARRAY_SIZE(dma_data_ranges), in->data, &data) ||
       !vslot_encode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), in->index, &idx) ||
       !vslot_encode(dma_addrbase_ranges, ARRAY_SIZE(dma_addrbase_ranges), in->addr_base, &base) ||
       !vslot_encode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), in->addr_off, &aoff) ||
       !vslot_encode(dma_dst_ranges, ARRAY_SIZE(dma_dst_ranges), in->dst, &dst) ||
       !vslot_encode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), in->stride_src, &stride) ||
       !vslot_encode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), in->burst_bytes, &burst) ||
       !vslot_encode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), in->elem_count, &ecnt) ||
       !vslot_encode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges), in->aux_state, &aux))
      return 0;

   uint32_t w[4] = { 0x0eU, 0, 0, 0 };
   w[0] |= ((uint32_t)in->cc & 0x3U) << 6;
   w[0] |= ((uint32_t)in->sf & 0x7U) << 8;
   w[0] |= ((uint32_t)in->fence_set & 0x7U) << 11;
   w[0] |= ((uint32_t)in->fence_wait & 0x3U) << 14;
   w[0] |= ((uint32_t)in->op & 0xfU) << 16;
   vbit_set(w, 0, 20, in->op_flag ? 1U : 0U);
   w[0] |= ((uint32_t)in->atomop & 0xfU) << 21;

   /* data: b0..b5 -> w0[30:25], b6..b10 -> w1[4:0] */
   w[0] |= (data & 0x3fU) << 25;
   w[1] |= (data >> 6) & 0x1fU;

   /* index: w1[9:5] */
   w[1] |= (idx & 0x1fU) << 5;
   /* addr_base: w1[19:10] */
   w[1] |= (base & 0x3ffU) << 10;
   /* addr_off (9b): w1[28:20] */
   w[1] |= (aoff & 0x1ffU) << 20;
   /* dst (11b): b0..b1 -> w1[30:29], b2..b10 -> w2[8:0] */
   w[1] |= (dst & 0x3U) << 29;
   w[2] |= (dst >> 2) & 0x1ffU;

   /* stride_src (12b): w2[20:9] */
   w[2] |= (stride & 0xfffU) << 9;
   /* burst_bytes (12b): b0..b9 -> w2[30:21], b10..b11 -> w3[1:0] */
   w[2] |= (burst & 0x3ffU) << 21;
   w[3] |= (burst >> 10) & 0x3U;

   /* elem_count (12b): w3[13:2] */
   w[3] |= (ecnt & 0xfffU) << 2;
   vbit_set(w, 3, 14, in->flag64 ? 1U : 0U);
   vbit_set(w, 3, 15, in->flag65 ? 1U : 0U);
   /* aux_state (10b): w3[25:16] */
   w[3] |= (aux & 0x3ffU) << 16;
   vbit_set(w, 3, 26, in->cache_bypass ? 1U : 0U);
   vbit_set(w, 3, 27, in->cache_coherent ? 1U : 0U);
   w[3] |= ((uint32_t)in->persist & 0x3U) << 28;
   vbit_set(w, 3, 30, in->flag70 ? 1U : 0U);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_DMA, w, 1, out);
}

bool pco_volcanic_decode_dma(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_dma *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_DMA)
      return false;

   uint32_t op = (w[0] >> 16) & 0xfU;
   uint32_t atomop = (w[0] >> 21) & 0xfU;
   if (op > 10 || atomop > 10)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_dma_op)op;
   out->atomop = (enum pco_volcanic_dma_atomop)atomop;
   out->cc = (enum pco_volcanic_cc)((w[0] >> 6) & 0x3U);
   out->sf = (w[0] >> 8) & 0x7U;
   out->fence_set = (w[0] >> 11) & 0x7U;
   out->fence_wait = (w[0] >> 14) & 0x3U;
   out->op_flag = vbit_get(w, 0, 20) != 0;
   out->flag64 = vbit_get(w, 3, 14) != 0;
   out->flag65 = vbit_get(w, 3, 15) != 0;
   out->cache_bypass = vbit_get(w, 3, 26) != 0;
   out->cache_coherent = vbit_get(w, 3, 27) != 0;
   out->persist = (w[3] >> 28) & 0x3U;
   out->flag70 = vbit_get(w, 3, 30) != 0;

   uint32_t data = ((w[0] >> 25) & 0x3fU) | ((w[1] & 0x1fU) << 6);
   uint32_t idx = (w[1] >> 5) & 0x1fU;
   uint32_t base = (w[1] >> 10) & 0x3ffU;
   uint32_t aoff = (w[1] >> 20) & 0x1ffU;
   uint32_t dst = ((w[1] >> 29) & 0x3U) | ((w[2] & 0x1ffU) << 2);
   uint32_t stride = (w[2] >> 9) & 0xfffU;
   uint32_t burst = ((w[2] >> 21) & 0x3ffU) | ((w[3] & 0x3U) << 10);
   uint32_t ecnt = (w[3] >> 2) & 0xfffU;
   uint32_t aux = (w[3] >> 16) & 0x3ffU;

   if (!vslot_decode(dma_data_ranges, ARRAY_SIZE(dma_data_ranges), data, &out->data) ||
       !vslot_decode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), idx, &out->index) ||
       !vslot_decode(dma_addrbase_ranges, ARRAY_SIZE(dma_addrbase_ranges), base, &out->addr_base) ||
       !vslot_decode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), aoff, &out->addr_off) ||
       !vslot_decode(dma_dst_ranges, ARRAY_SIZE(dma_dst_ranges), dst, &out->dst) ||
       !vslot_decode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), stride, &out->stride_src) ||
       !vslot_decode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), burst, &out->burst_bytes) ||
       !vslot_decode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), ecnt, &out->elem_count) ||
       !vslot_decode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges), aux, &out->aux_state))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 9. ISA_EMI (0x3a)
 * ========================================================================= */

static const struct vslot_range emi_src0_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_IMM,  0x200, 255 },
   { PCO_VOLCANIC_BANK_SLOT, 0x300,  15 },
   { PCO_VOLCANIC_BANK_TEMP, 0x400, 255 },
   { PCO_VOLCANIC_BANK_NONE, 0x500,   0 },
   { PCO_VOLCANIC_BANK_VI,   0x600, 127 },
};

static const struct vslot_range emi_src1_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x200, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x300, 127 },
   { PCO_VOLCANIC_BANK_SLOT, 0x380,  15 },
   { PCO_VOLCANIC_BANK_NONE, 0x3c0,   0 },
};

static const struct vbit_pos emi_src0_bits[11] = {
   {0,7}, {0,8}, {0,9}, {0,19}, {0,28}, {1,7}, {1,9}, {1,11}, {1,0}, {1,1}, {1,2},
};
static const struct vbit_pos emi_src1_bits[10] = {
   {0,12}, {0,13}, {0,15}, {0,26}, {0,29}, {1,4}, {0,30}, {0,27}, {0,14}, {0,18},
};
static const struct vbit_pos emi_dst_bits[9] = {
   {1,15}, {1,16}, {1,14}, {1,17}, {1,18}, {1,19}, {1,20}, {1,12}, {1,13},
};
static const struct vbit_pos emi_op_bits[5] = { {0,22}, {0,24}, {0,25}, {1,3}, {1,5} };
static const struct vbit_pos emi_cc_bits[2] = { {1,6}, {1,10} };
static const struct vbit_pos emi_sf_bits[2] = { {0,10}, {1,21} };
static const struct vbit_pos emi_fset_bits[3] = { {0,21}, {0,20}, {0,23} };
static const struct vbit_pos emi_fwait_bits[2] = { {0,16}, {0,17} };

static const uint8_t emi_op_to_raw[21] = {
   0x00, 0x10, 0x02, 0x12, 0x08, 0x18, 0x0a, 0x1a, 0x01, 0x11, 0x03, 0x13,
   0x09, 0x19, 0x0b, 0x1b, 0x04, 0x14, 0x06, 0x16, 0x0c,
};

unsigned pco_volcanic_encode_emi(const struct pco_volcanic_emi *in,
                                 uint32_t out[4])
{
   if ((unsigned)in->op < 12 || (unsigned)in->op >= ARRAY_SIZE(emi_op_to_raw))
      return 0;

   uint32_t s0, s1, d;
   if (!vslot_encode(emi_src0_ranges, ARRAY_SIZE(emi_src0_ranges), in->src0, &s0) ||
       !vslot_encode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), in->src1, &s1) ||
       !vslot_encode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), in->dst, &d))
      return 0;

   uint32_t w[4] = { 0x3aU, 0, 0, 0 };
   vbits_put(w, emi_cc_bits, 2, in->cc & 3U);
   vbits_put(w, emi_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, emi_fset_bits, 3, in->fence_set);
   vbits_put(w, emi_fwait_bits, 2, in->fence_wait);
   vbits_put(w, emi_op_bits, 5, emi_op_to_raw[in->op]);
   w[1] |= ((uint32_t)in->stream_id & 0x3U) << 22;

   vbits_put(w, emi_src0_bits, 11, s0);
   vbits_put(w, emi_src1_bits, 10, s1);
   vbits_put(w, emi_dst_bits, 9, d);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_EMI, w, 1, out);
}

bool pco_volcanic_decode_emi(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_emi *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_EMI)
      return false;

   uint32_t raw_op = vbits_get(w, emi_op_bits, 5);
   int op = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(emi_op_to_raw); ++i) {
      if (emi_op_to_raw[i] == raw_op) {
         op = (int)i;
         break;
      }
   }
   if (op < 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_emi_op)op;
   out->cc = (enum pco_volcanic_cc)vbits_get(w, emi_cc_bits, 2);
   out->sf = sf_decode_std(vbits_get(w, emi_sf_bits, 2));
   out->fence_set = vbits_get(w, emi_fset_bits, 3);
   out->fence_wait = vbits_get(w, emi_fwait_bits, 2);
   out->stream_id = (w[1] >> 22) & 0x3U;

   if (!vslot_decode(emi_src0_ranges, ARRAY_SIZE(emi_src0_ranges),
                     vbits_get(w, emi_src0_bits, 11), &out->src0) ||
       !vslot_decode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges),
                     vbits_get(w, emi_src1_bits, 10), &out->src1) ||
       !vslot_decode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges),
                     vbits_get(w, emi_dst_bits, 9), &out->dst))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 10. ISA_ITR (0x0c)
 * ========================================================================= */

static const struct vslot_range itr_cf_ranges[] = {
   { PCO_VOLCANIC_BANK_CF,   0x00, 131 },
   { PCO_VOLCANIC_BANK_NONE, 0xc0,   0 },
};

static const struct vslot_range itr_sh_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_NONE, 0x200,   0 },
};

static const struct vbit_pos itr_cc_bits[2] = { {0,27}, {0,29} };
static const struct vbit_pos itr_sf_bits[2] = { {0,12}, {0,15} };
static const struct vbit_pos itr_fset_bits[3] = { {0,9}, {0,30}, {1,3} };
static const struct vbit_pos itr_fwait_bits[2] = { {0,19}, {0,28} };
static const struct vbit_pos itr_persp_bits[2] = { {0,8}, {0,16} };
static const struct vbit_pos itr_mode_bits[2] = { {1,1}, {1,8} };
static const struct vbit_pos itr_cnt_bits[4] = { {0,6}, {0,10}, {0,11}, {0,23} };
static const struct vbit_pos itr_csrc_bits[8] = {
   {0,20}, {0,18}, {0,21}, {0,24}, {0,26}, {1,2}, {1,6}, {2,18},
};
static const struct vbit_pos itr_cidx_bits[5] = { {2,14}, {2,15}, {2,16}, {2,17}, {1,7} };
static const struct vbit_pos itr_wcf_bits[8] = {
   {1,10}, {1,11}, {1,12}, {1,30}, {2,0}, {2,1}, {2,2}, {2,3},
};
static const struct vbit_pos itr_widx_bits[5] = { {1,25}, {1,26}, {1,27}, {1,28}, {1,29} };
static const struct vbit_pos itr_dst_bits[9] = {
   {0,14}, {0,13}, {0,17}, {0,25}, {1,0}, {1,5}, {1,9}, {1,13}, {1,14},
};

static inline uint32_t itr_cnt_swap(uint32_t v)
{
   /* bit0 <-> bit1 swap: 0,2,1,3,4,6,5,7,... */
   return (v & ~3U) | ((v & 1U) << 1) | ((v >> 1) & 1U);
}

unsigned pco_volcanic_encode_itr(const struct pco_volcanic_itr *in,
                                 uint32_t out[4])
{
   if (in->count == 0 || in->count > 16 || in->itr_mode > 2)
      return 0;

   uint32_t cs, ci, wc, wi, d, sm, fsc;
   if (!vslot_encode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges), in->coeff_src, &cs) ||
       !vslot_encode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), in->coeff_idx, &ci) ||
       !vslot_encode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges), in->w_coeff, &wc) ||
       !vslot_encode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), in->w_idx, &wi) ||
       !vslot_encode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), in->dst, &d) ||
       !vslot_encode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges), in->sample_mask, &sm) ||
       !vslot_encode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges), in->fsc, &fsc))
      return 0;

   uint32_t w[4] = { 0x0cU, 0, 0, 0 };
   vbits_put(w, itr_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, itr_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, itr_fset_bits, 3, in->fence_set);
   vbits_put(w, itr_fwait_bits, 2, in->fence_wait);
   vbits_put(w, itr_persp_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->persp_mode));
   vbit_set(w, 0, 7, in->sat ? 1U : 0U);
   vbits_put(w, itr_mode_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->itr_mode));
   vbit_set(w, 1, 4, in->flag4c ? 1U : 0U);

   uint32_t cnt_val = (in->count == 16) ? 0U : in->count;
   vbits_put(w, itr_cnt_bits, 4, itr_cnt_swap(cnt_val));

   vbits_put(w, itr_csrc_bits, 8, cs);
   vbits_put(w, itr_cidx_bits, 5, ci);
   vbits_put(w, itr_wcf_bits, 8, wc);
   vbits_put(w, itr_widx_bits, 5, wi);
   vbits_put(w, itr_dst_bits, 9, d);
   w[2] |= (sm & 0x3ffU) << 4;
   w[1] |= (fsc & 0x3ffU) << 15;

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_ITR, w, 1, out);
}

bool pco_volcanic_decode_itr(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_itr *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_ITR)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = cc_decode_swapped(vbits_get(w, itr_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, itr_sf_bits, 2));
   out->fence_set = vbits_get(w, itr_fset_bits, 3);
   out->fence_wait = vbits_get(w, itr_fwait_bits, 2);
   out->persp_mode = (uint8_t)cc_decode_swapped(vbits_get(w, itr_persp_bits, 2));
   out->sat = vbit_get(w, 0, 7) != 0;
   out->itr_mode = (uint8_t)cc_decode_swapped(vbits_get(w, itr_mode_bits, 2));
   out->flag4c = vbit_get(w, 1, 4) != 0;

   uint32_t cnt_val = itr_cnt_swap(vbits_get(w, itr_cnt_bits, 4));
   out->count = (cnt_val == 0) ? 16U : (uint8_t)cnt_val;

   if (!vslot_decode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges),
                     vbits_get(w, itr_csrc_bits, 8), &out->coeff_src) ||
       !vslot_decode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges),
                     vbits_get(w, itr_cidx_bits, 5), &out->coeff_idx) ||
       !vslot_decode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges),
                     vbits_get(w, itr_wcf_bits, 8), &out->w_coeff) ||
       !vslot_decode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges),
                     vbits_get(w, itr_widx_bits, 5), &out->w_idx) ||
       !vslot_decode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges),
                     vbits_get(w, itr_dst_bits, 9), &out->dst) ||
       !vslot_decode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges),
                     (w[2] >> 4) & 0x3ffU, &out->sample_mask) ||
       !vslot_decode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges),
                     (w[1] >> 15) & 0x3ffU, &out->fsc))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 11. ISA_PSB_WR (0x2a) & ISA_PSB_RD (0x2c)
 * ========================================================================= */

static const struct vbit_pos psbwr_src0_bits[10] = {
   {0,24}, {0,15}, {0,25}, {1,3}, {1,17}, {1,30}, {2,0}, {2,1}, {2,2}, {2,3},
};
static const struct vbit_pos psbwr_src1_bits[10] = {
   {2,4}, {2,5}, {1,22}, {2,6}, {2,7}, {2,8}, {2,9}, {2,10}, {1,4}, {1,5},
};
static const struct vbit_pos psbwr_pout_bits[5] = {
   {0,19}, {0,18}, {1,12}, {1,25}, {1,26},
};
static const struct vbit_pos psbwr_cc_bits[2] = { {0,8}, {1,23} };
static const struct vbit_pos psbwr_sf_bits[2] = { {0,7}, {1,28} };
static const struct vbit_pos psbwr_fset_bits[3] = { {0,12}, {0,11}, {0,22} };
static const struct vbit_pos psbwr_fwait_bits[2] = { {0,10}, {0,16} };
static const struct vbit_pos psbwr_mode_bits[2] = { {0,14}, {1,24} };
static const struct vbit_pos psbwr_fmt0_bits[2] = { {2,11}, {2,12} };
static const struct vbit_pos psbwr_fmt1_bits[2] = { {0,9}, {1,27} };
static const struct vbit_pos psbwr_wmask_bits[2] = { {0,17}, {1,16} };

unsigned pco_volcanic_encode_psb_wr(const struct pco_volcanic_psb_wr *in,
                                    uint32_t out[4])
{
   if (in->pout > 31 || in->wr_mode > 3 || in->fmt_src0 > 2 || in->fmt_src1 > 2)
      return 0;

   uint32_t s0, s1;
   if (!vslot_encode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), in->src0, &s0) ||
       !vslot_encode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges), in->src1, &s1))
      return 0;

   uint32_t w[4] = { 0x2aU, 0, 0, 0 };
   vbits_put(w, psbwr_cc_bits, 2, in->cc & 3U);
   vbits_put(w, psbwr_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, psbwr_fset_bits, 3, in->fence_set);
   vbits_put(w, psbwr_fwait_bits, 2, in->fence_wait);
   vbits_put(w, psbwr_mode_bits, 2, in->wr_mode & 3U);
   vbit_set(w, 0, 20, in->is_64bit ? 1U : 0U);
   vbit_set(w, 0, 13, in->end_flag ? 1U : 0U);
   vbits_put(w, psbwr_fmt0_bits, 2, in->fmt_src0 & 3U);
   vbits_put(w, psbwr_fmt1_bits, 2, in->fmt_src1 & 3U);
   vbits_put(w, psbwr_wmask_bits, 2, in->write_mask & 3U);
   vbits_put(w, psbwr_src0_bits, 10, s0);
   vbits_put(w, psbwr_src1_bits, 10, s1);
   vbits_put(w, psbwr_pout_bits, 5, in->pout);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_PSB_WR, w, 1, out);
}

bool pco_volcanic_decode_psb_wr(const uint32_t *words,
                                unsigned max_avail,
                                struct pco_volcanic_psb_wr *out,
                                unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_PSB_WR)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = (enum pco_volcanic_cc)vbits_get(w, psbwr_cc_bits, 2);
   out->sf = sf_decode_std(vbits_get(w, psbwr_sf_bits, 2));
   out->fence_set = vbits_get(w, psbwr_fset_bits, 3);
   out->fence_wait = vbits_get(w, psbwr_fwait_bits, 2);
   out->wr_mode = vbits_get(w, psbwr_mode_bits, 2);
   out->is_64bit = vbit_get(w, 0, 20) != 0;
   out->end_flag = vbit_get(w, 0, 13) != 0;
   out->fmt_src0 = vbits_get(w, psbwr_fmt0_bits, 2);
   out->fmt_src1 = vbits_get(w, psbwr_fmt1_bits, 2);
   out->write_mask = vbits_get(w, psbwr_wmask_bits, 2);
   out->pout = vbits_get(w, psbwr_pout_bits, 5);

   if (!vslot_decode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges),
                     vbits_get(w, psbwr_src0_bits, 10), &out->src0) ||
       !vslot_decode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges),
                     vbits_get(w, psbwr_src1_bits, 10), &out->src1))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


static const struct vslot_range psbrd_dst_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
};
static const struct vbit_pos psbrd_dst_bits[9] = {
   {0,12}, {0,8}, {0,13}, {0,17}, {0,23}, {0,24}, {0,25}, {0,26}, {0,27},
};
static const struct vbit_pos psbrd_pout_bits[5] = {
   {0,15}, {0,14}, {0,20}, {0,28}, {0,29},
};
static const struct vbit_pos psbrd_sf_bits[2] = { {0,7}, {0,30} };
static const struct vbit_pos psbrd_fset_bits[3] = { {0,11}, {0,9}, {0,18} };
static const struct vbit_pos psbrd_fwait_bits[2] = { {0,16}, {0,19} };

unsigned pco_volcanic_encode_psb_rd(const struct pco_volcanic_psb_rd *in,
                                    uint32_t out[4])
{
   if (in->pout > 31)
      return 0;

   uint32_t d;
   if (!vslot_encode(psbrd_dst_ranges, ARRAY_SIZE(psbrd_dst_ranges), in->dst, &d))
      return 0;

   uint32_t w[4] = { 0x2cU, 0, 0, 0 };
   w[0] |= ((uint32_t)in->cc & 0x3U) << 21;
   vbits_put(w, psbrd_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, psbrd_fset_bits, 3, in->fence_set);
   vbits_put(w, psbrd_fwait_bits, 2, in->fence_wait);
   vbit_set(w, 0, 10, in->is_64bit ? 1U : 0U);
   vbits_put(w, psbrd_dst_bits, 9, d);
   vbits_put(w, psbrd_pout_bits, 5, in->pout);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_PSB_RD, w, 1, out);
}

bool pco_volcanic_decode_psb_rd(const uint32_t *words,
                                unsigned max_avail,
                                struct pco_volcanic_psb_rd *out,
                                unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_PSB_RD)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = (enum pco_volcanic_cc)((w[0] >> 21) & 0x3U);
   out->sf = sf_decode_std(vbits_get(w, psbrd_sf_bits, 2));
   out->fence_set = vbits_get(w, psbrd_fset_bits, 3);
   out->fence_wait = vbits_get(w, psbrd_fwait_bits, 2);
   out->is_64bit = vbit_get(w, 0, 10) != 0;
   out->pout = vbits_get(w, psbrd_pout_bits, 5);

   if (!vslot_decode(psbrd_dst_ranges, ARRAY_SIZE(psbrd_dst_ranges),
                     vbits_get(w, psbrd_dst_bits, 9), &out->dst))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * PCO IR -> Volcanic USC Backend Emitter
 * ========================================================================= */

struct vbr_patch {
   uint32_t br_dword;
   const pco_instr *instr;
   uint8_t bcc;
   bool link;
   uint8_t fence_wait;
   enum {
      VBR_TARGET_CF_NODE,
      VBR_TARGET_NEXT_INSTR,
      VBR_TARGET_SKIP_NEXT_INSTR,
   } kind;
};

struct vnode_offset {
   const void *ptr;
   uint32_t dword_offset;
};

struct vssbo_addr {
   bool valid;
   uint16_t sh_base; /* even SH pair index (sh0, sh2, ...) */
   uint16_t off_reg; /* TEMP index holding 32-bit byte offset */
};

struct vsh_copy {
   bool valid;
   uint16_t sh_idx; /* SH register index copied into this TEMP */
};

struct vemit_ctx {
   pco_ctx *pco_ctx;
   pco_shader *shader;
   void *mem_ctx;
   struct util_dynarray dwords;
   struct util_dynarray br_patches;
   struct util_dynarray block_offsets;
   struct util_dynarray instr_offsets;
   /* Volcanic Two-Fence Wait-Fence Scoreboard (per basic block):
    *   0 = no active Wait-Fence, 1 = W0 live, 2 = W1 live.
    * Producers alternate W0 <-> W1 so no instruction ever waits and sets the
    * same Wait-Fence simultaneously, and every TEMP/SLOT/p0 RAW dependency
    * across INT/BIT/FOP/AF32/MOV/DMA/COND is explicitly fenced.
    */
   uint8_t active_wf;
   uint8_t drc_wait_fence_mask; /* retained for DRC tracking */
   uint8_t next_scratch_slot;  /* sl0..sl3 for LIMM / uniform staging (DXT-48-1536 has 4 SLOT regs) */
   uint8_t next_scratch_int;   /* i0..i1 for per-lane scratch */
   uint16_t even_temp_scratch; /* UINT16_MAX until allocated; quad-aligned TEMP pair */
   uint8_t func_dma_st_wait_mask; /* Wait-Fence (1=W0, 2=W1) for CTRL.END after DMA.ST */
   struct vssbo_addr ssbo_addr[256]; /* per-block tracked SH+off32 SSBO pairs */
   struct vsh_copy temp_from_sh[256]; /* elided mbyp r_hi, sh_hi before ADD64_32 */
   bool failed;
};

static inline uint32_t vemit_cur_dword(const struct vemit_ctx *vc)
{
   return util_dynarray_num_elements(&vc->dwords, uint32_t);
}

static uint8_t vemit_consume_wait(struct vemit_ctx *vc)
{
   uint8_t w = vc->active_wf;
   vc->active_wf = 0U;
   return w;
}

static bool vemit_append_words(struct vemit_ctx *vc, const uint32_t w[4], unsigned len)
{
   if (len == 0 || len > 4) {
      vc->failed = true;
      return false;
   }
   for (unsigned i = 0; i < len; ++i)
      util_dynarray_append_typed(&vc->dwords, uint32_t, w[i]);
   return true;
}

static inline enum pco_volcanic_sf vemit_wf_to_std_sf(uint8_t wf)
{
   return (wf == 2U) ? PCO_VOLCANIC_SF_ALT : PCO_VOLCANIC_SF_0;
}

static inline uint8_t vemit_wf_to_dma_sf(uint8_t wf)
{
   return (wf == 2U) ? 5U : 4U;
}

static inline bool vemit_reg_needs_wf(struct pco_volcanic_reg r)
{
   return r.bank != PCO_VOLCANIC_BANK_NONE &&
          r.bank != PCO_VOLCANIC_BANK_INTERNAL;
}

static inline void vemit_wf_step(struct vemit_ctx *vc,
                                 bool produces_wf,
                                 uint8_t *fw_out,
                                 uint8_t *prod_wf_out)
{
   uint8_t prev = vc->active_wf;
   *fw_out = prev;
   if (produces_wf) {
      uint8_t next = (prev == 1U) ? 2U : 1U;
      *prod_wf_out = next;
      vc->active_wf = next;
   } else {
      *prod_wf_out = 0U;
      vc->active_wf = 0U;
   }
}

static bool vemit_ctrl(struct vemit_ctx *vc, struct pco_volcanic_ctrl c)
{
   if (c.op == PCO_VOLCANIC_CTRL_LIMM && c.min_words == 0U) {
      const char *limm_mw = getenv("PVR_VOLCANIC_LIMM_MIN_WORDS");
      if (limm_mw && limm_mw[0] >= '1' && limm_mw[0] <= '3' &&
          limm_mw[1] == '\0') {
         c.min_words = (unsigned)(limm_mw[0] - '0');
      }
   }
   if (c.op != PCO_VOLCANIC_CTRL_LIMM && c.fence_wait == 0)
      c.fence_wait = vemit_consume_wait(vc);
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_ctrl(&c, w);
   if (!vemit_append_words(vc, w, len))
      return false;
   if (c.op == PCO_VOLCANIC_CTRL_LIMM) {
      const char *limm_nop = getenv("PVR_VOLCANIC_LIMM_NOP");
      if (limm_nop && limm_nop[0] == '1' && limm_nop[1] == '\0') {
         static const uint32_t nop_w[4] = { 0x8000029cU, 0U, 0U, 0U };
         if (!vemit_append_words(vc, nop_w, 1U))
            return false;
      }
   }
   return true;
}

static bool vemit_cond(struct vemit_ctx *vc, struct pco_volcanic_cond c)
{
   /* CNDST/CNDSM/CNDLT/CNDLTB ping-pong sf (4=W0, 5=W1) against any incoming
    * fw so wait != set (e.g. fw=1 -> sf=5 W1 -> 0x8001535e for P0_FALSE,
    * 0x8001135e for P0_TRUE), and arm active_wf so the following CTRL.BR waits
    * on CNDST's fence (e.g. fw=2).
    * CNDEND/CNDEF sit at block joins (active_wf already drained) and keep
    * hardware default sf=4, fw=0 without arming active_wf.
    */
   if (c.op != PCO_VOLCANIC_COND_CNDEND && c.op != PCO_VOLCANIC_COND_CNDEF) {
      uint8_t fw = 0U, prod_wf = 0U;
      vemit_wf_step(vc, true, &fw, &prod_wf);
      if (c.fence_wait == 0)
         c.fence_wait = fw;
      c.sf = vemit_wf_to_dma_sf(prod_wf);
   } else {
      if (c.fence_wait == 0)
         c.fence_wait = vemit_consume_wait(vc);
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_cond(&c, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_fop(struct vemit_ctx *vc, struct pco_volcanic_fop f)
{
   bool prod = vemit_reg_needs_wf(f.dst0) ||
               f.op == PCO_VOLCANIC_FOP_FCOMP ||
               vemit_reg_needs_wf(f.dst1);
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, prod, &fw, &prod_wf);
   if (f.fence_wait == 0)
      f.fence_wait = fw;
   f.sf = prod ? vemit_wf_to_std_sf(prod_wf) : PCO_VOLCANIC_SF_NONE;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_fop(&f, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_af32(struct vemit_ctx *vc, struct pco_volcanic_af32 a)
{
   bool prod = vemit_reg_needs_wf(a.dst);
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, prod, &fw, &prod_wf);
   if (a.fence_wait == 0)
      a.fence_wait = fw;
   a.sf = prod ? vemit_wf_to_std_sf(prod_wf) : PCO_VOLCANIC_SF_NONE;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_af32(&a, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_int(struct vemit_ctx *vc, struct pco_volcanic_int i)
{
   bool prod = vemit_reg_needs_wf(i.dst0) || i.pred_out_en ||
               i.dst1.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST ||
               vemit_reg_needs_wf(i.dst1);
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, prod, &fw, &prod_wf);
   if (i.fence_wait == 0)
      i.fence_wait = fw;
   i.sf = prod ? vemit_wf_to_std_sf(prod_wf) : PCO_VOLCANIC_SF_NONE;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_int(&i, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_bit(struct vemit_ctx *vc, struct pco_volcanic_bit b)
{
   bool prod = vemit_reg_needs_wf(b.dst0) ||
               b.dst1.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST ||
               vemit_reg_needs_wf(b.dst1);
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, prod, &fw, &prod_wf);
   if (b.fence_wait == 0)
      b.fence_wait = fw;
   b.sf = prod ? vemit_wf_to_std_sf(prod_wf) : PCO_VOLCANIC_SF_NONE;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_bit(&b, w);
   return vemit_append_words(vc, w, len);
}

/* Volcanic Non-ISA restriction (Error 395 / USC_DESCHED_FENCE_SELF_WAIT):
 * A Desched-Fence instruction (sf in {1=D0, 2=D1, 3=D2}, sf_num = sf - 1)
 * MUST NOT wait on its own fence (((fence_wait >> sf_num) & 1) != 0).
 * When active_wf collides with sf_num, drain active_wf via CTRL.NOP fw first
 * so the Desched-Fence instruction emits with fw=0 and zero RAW hazard.
 */
static bool vemit_drain_desched_conflict(struct vemit_ctx *vc, uint8_t sf)
{
   if (sf >= 1U && sf <= 3U && vc->active_wf != 0U) {
      const uint8_t sf_num = sf - 1U;
      if (((vc->active_wf >> sf_num) & 1U) != 0U) {
         struct pco_volcanic_ctrl nop = {
            .op = PCO_VOLCANIC_CTRL_NOP,
            .fence_wait = vc->active_wf,
         };
         vc->active_wf = 0U;
         return vemit_ctrl(vc, nop);
      }
   }
   return true;
}

static bool vemit_mov(struct vemit_ctx *vc, struct pco_volcanic_mov m)
{
   bool is_wf = (m.sf == 4U || m.sf == 5U);
   if (!is_wf && !vemit_drain_desched_conflict(vc, m.sf))
      return false;
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, is_wf, &fw, &prod_wf);
   if (m.fence_wait == 0)
      m.fence_wait = fw;
   if (is_wf) {
      m.sf = vemit_wf_to_dma_sf(prod_wf);
      m.fence_set = 0U;
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_mov(&m, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_dma(struct vemit_ctx *vc, struct pco_volcanic_dma d)
{
   bool is_wf = (d.sf == 4U || d.sf == 5U);
   if (!is_wf && !vemit_drain_desched_conflict(vc, d.sf))
      return false;
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, is_wf, &fw, &prod_wf);
   if (d.fence_wait == 0)
      d.fence_wait = fw;
   if (is_wf) {
      d.sf = vemit_wf_to_dma_sf(prod_wf);
      d.fence_set = 0U;
      if (d.op == PCO_VOLCANIC_DMA_ST)
         vc->func_dma_st_wait_mask = prod_wf;
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_dma(&d, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_emi(struct vemit_ctx *vc, struct pco_volcanic_emi e)
{
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, false, &fw, &prod_wf);
   if (e.fence_wait == 0)
      e.fence_wait = fw;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_emi(&e, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_itr(struct vemit_ctx *vc, struct pco_volcanic_itr it)
{
   bool prod = vemit_reg_needs_wf(it.dst);
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, prod, &fw, &prod_wf);
   if (it.fence_wait == 0)
      it.fence_wait = fw;
   if (prod) {
      it.sf = vemit_wf_to_std_sf(prod_wf);
      it.fence_set = 0U;
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_itr(&it, w);
   return vemit_append_words(vc, w, len);
}

static bool vemit_psb_wr(struct vemit_ctx *vc, struct pco_volcanic_psb_wr p)
{
   uint8_t fw = 0U, prod_wf = 0U;
   vemit_wf_step(vc, false, &fw, &prod_wf);
   if (p.fence_wait == 0)
      p.fence_wait = fw;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_psb_wr(&p, w);
   return vemit_append_words(vc, w, len);
}

static struct pco_volcanic_reg vemit_alloc_slot(struct vemit_ctx *vc)
{
   /* Volcanic DXT-48-1536 implements only 4 hardware SLOT registers (sl0..sl3).
    * PCO does not pre-allocate PCO_REG_CLASS_SLOT, and next_scratch_slot resets
    * per instruction in vemit_pco_instr(), so sl0..sl3 are strictly safe.
    */
   uint8_t s = vc->next_scratch_slot++ & 3U;
   return pco_vreg(PCO_VOLCANIC_BANK_SLOT, s);
}

static struct pco_volcanic_reg vemit_alloc_int(struct vemit_ctx *vc)
{
   /* Hardware DXT-48-1536 shaders allocate internal scratch regs i0..i1. */
   uint8_t idx = vc->next_scratch_int++ & 1U;
   return pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
}

/* Lazily reserve a dedicated quad-aligned (reg % 4 == 0) TEMP pair
 * (r_quad, r_quad+1) above the PCO-allocated temp range for native U64 IADD
 * and 64-bit DMA TEMP address pairs, updating shader->data.common.temps so
 * DOUTU_SRC0.temps covers it.
 */
static bool vemit_get_even_temp_pair(struct vemit_ctx *vc,
                                     struct pco_volcanic_reg *out)
{
   if (vc->even_temp_scratch == UINT16_MAX) {
      unsigned base = (vc->shader->data.common.temps + 3U) & ~3U;
      if (base + 1U > 255U)
         return false;
      vc->even_temp_scratch = (uint16_t)base;
      vc->shader->data.common.temps = base + 2U;
   }
   *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, vc->even_temp_scratch);
   return true;
}


/* Emit Volcanic FOP.FMOV (op=8): dst0 = [flr/abs/neg]src2, src0=sc0, src1=sc0. */
static bool vemit_fmov_raw(struct vemit_ctx *vc,
                           enum pco_volcanic_cc cc,
                           struct pco_volcanic_reg dst,
                           struct pco_volcanic_reg src,
                           bool neg,
                           bool abs,
                           bool flr)
{
   struct pco_volcanic_fop f = {
      .op = PCO_VOLCANIC_FOP_FMOV,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = src,
      .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src2_neg = neg,
      .src2_abs = abs,
      .src2_flr = flr,
   };
   return vemit_fop(vc, f);
}

static enum pco_volcanic_cc vmap_exec_cnd(enum pco_exec_cnd cnd)
{
   switch (cnd) {
   case PCO_EXEC_CND_EX_ZX:
      return PCO_VOLCANIC_CC_ALWAYS;
   case PCO_EXEC_CND_E1_ZX:
      return PCO_VOLCANIC_CC_EXEC_MASK;
   case PCO_EXEC_CND_E1_Z0:
      return PCO_VOLCANIC_CC_NOT_P0;
   case PCO_EXEC_CND_E1_Z1:
      return PCO_VOLCANIC_CC_P0;
   default:
      return PCO_VOLCANIC_CC_EXEC_MASK;
   }
}

static bool vmap_sr(unsigned pco_sr, uint16_t *volcanic_sr_out)
{
   switch (pco_sr) {
   case PCO_SR_INST_NUM:
      *volcanic_sr_out = PCO_VOLCANIC_SR_INST_NUM;
      return true;
   case PCO_SR_SLOT_NUM:
      *volcanic_sr_out = PCO_VOLCANIC_SR_SLOT_NUM;
      return true;
   case PCO_SR_CLUSTER_NUM:
      *volcanic_sr_out = PCO_VOLCANIC_SR_CLUSTER_NUM;
      return true;
   case PCO_SR_LOCAL_ADDR_INST_NUM:
      *volcanic_sr_out = PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM;
      return true;
   case PCO_SR_FACE_ORIENT:
      *volcanic_sr_out = PCO_VOLCANIC_SR_FACE_ORIENT;
      return true;
   case PCO_SR_TIMER_80NS:
      *volcanic_sr_out = PCO_VOLCANIC_SR_TIMER_LO;
      return true;
   case PCO_SR_X_P:
   case PCO_SR_TILE_X_P:
      *volcanic_sr_out = PCO_VOLCANIC_SR_PIX_X;
      return true;
   case PCO_SR_Y_P:
   case PCO_SR_TILE_Y_P:
      *volcanic_sr_out = PCO_VOLCANIC_SR_PIX_Y;
      return true;
   default:
      return false;
   }
}

/* Materialize a 32-bit constant into Volcanic SC (if present) or SLOT via LIMM. */
static bool vemit_const_u32(struct vemit_ctx *vc,
                            uint32_t val,
                            struct pco_volcanic_reg *out)
{
   int sc = pco_volcanic_sc_lookup(val);
   if (sc >= 0) {
      *out = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
      return true;
   }

   struct pco_volcanic_reg sl = vemit_alloc_slot(vc);
   struct pco_volcanic_ctrl limm = {
      .op = PCO_VOLCANIC_CTRL_LIMM,
      .bcc = 1, /* shipping unconditional CTRL.LIMM (W1[10]=1 -> 0000019c 80000480) */
      .dst = (uint8_t)sl.index,
      .imm = val,
   };
   if (!vemit_ctrl(vc, limm))
      return false;

   *out = sl;
   return true;
}


/* Compute workgroup-ID bank & fence mode (default: verbatim shipping Volcanic
 * sr9/sr56 + DMA.ST/DMA.LD 4 MiB spill buffer in sh4:sh5 with stride sh6=0x800,
 * ZERO ISA_MOV instructions):
 *  - unset / "dma_spill" (default): i0=128*sr9+sr56 (sf=W0); rN=sh6*i0[+4*c] (fw=1,sf=W1);
 *                                   DMA.LD rN <- [sh4:sh5+rN] (4B, sf=1 D0, fset=1, fw=2)
 *  - "ldmov_flat":                  Legacy W2[7]=1 LDMOV D0 with TEMP IDX_ADDR=0x00010000|4*c
 *  - "iidxread":                    Legacy W2[7]=0 IIDXREAD rN <- cs[c+#0] (D0 sf=1,fs=1)
 *  - "iidxread_w0":                 Legacy W2[7]=0 IIDXREAD rN <- cs[c+#0] (W0 sf=4,fs=0)
 *  - "ldmov":                       Legacy untagged flat-local LDMOV rN <- [r0+4*c] (W2[7]=1, D0)
 *  - "ldmov_w0":                    Legacy untagged flat-local LDMOV with Wait-Fence W0
 *  - "zero":                        Diagnostic isolation -> SC0 (FOP.FMOV sf=W0)
 *  - "vi":                          Bank 5 (VI) vi1..vi3 -> INT.IADD r0 = vi1 + sc0 (sf=W0)
 *  - "cf":                          Bank 6 (CF) + Wait-Fence W0 (sf=4, fs=0) -> 0xc00ba0ca
 *  - "cf_d0":                       Bank 6 (CF) + Desched-Fence D0 (sf=1, fs=1) -> 0x4003a8ca 0x80000808
 *  - "cs":                          Direct Bank 9 (CS) + Wait-Fence W0 (sf=4, fs=0) -> 0xc00b804a
 */
enum pco_volcanic_wgid_mode {
   PCO_VOLCANIC_WGID_DMA_SPILL = 0,
   PCO_VOLCANIC_WGID_LDMOV_FLAT = 1,
   PCO_VOLCANIC_WGID_IIDXREAD = 2,
   PCO_VOLCANIC_WGID_IIDXREAD_W0 = 3,
   PCO_VOLCANIC_WGID_LDMOV = 4,
   PCO_VOLCANIC_WGID_LDMOV_W0 = 5,
   PCO_VOLCANIC_WGID_ZERO = 6,
   PCO_VOLCANIC_WGID_VI = 7,
   PCO_VOLCANIC_WGID_CF_W0 = 8,
   PCO_VOLCANIC_WGID_CF_D0 = 9,
   PCO_VOLCANIC_WGID_CS_W0 = 10,
};

static enum pco_volcanic_wgid_mode vget_wgid_mode(void)
{
   const char *env = getenv("PVR_VOLCANIC_WGID_BANK");
   if (!env || !env[0] || strcmp(env, "dma_spill") == 0)
      return PCO_VOLCANIC_WGID_DMA_SPILL;
   if (strcmp(env, "ldmov_flat") == 0)
      return PCO_VOLCANIC_WGID_LDMOV_FLAT;
   if (strcmp(env, "iidxread") == 0)
      return PCO_VOLCANIC_WGID_IIDXREAD;
   if (strcmp(env, "iidxread_w0") == 0)
      return PCO_VOLCANIC_WGID_IIDXREAD_W0;
   if (strcmp(env, "ldmov") == 0)
      return PCO_VOLCANIC_WGID_LDMOV;
   if (strcmp(env, "ldmov_w0") == 0)
      return PCO_VOLCANIC_WGID_LDMOV_W0;
   if (strcmp(env, "zero") == 0)
      return PCO_VOLCANIC_WGID_ZERO;
   if (strcmp(env, "vi") == 0)
      return PCO_VOLCANIC_WGID_VI;
   if (strcmp(env, "cf") == 0)
      return PCO_VOLCANIC_WGID_CF_W0;
   if (strcmp(env, "cf_d0") == 0)
      return PCO_VOLCANIC_WGID_CF_D0;
   if (strcmp(env, "cs") == 0)
      return PCO_VOLCANIC_WGID_CS_W0;
   return PCO_VOLCANIC_WGID_DMA_SPILL;
}

static bool vmap_ref(struct vemit_ctx *vc, pco_ref ref, struct pco_volcanic_reg *out)
{
   if (pco_ref_is_null(ref)) {
      *out = pco_vreg_none();
      return true;
   }

   if (pco_ref_is_imm(ref)) {
      return vemit_const_u32(vc, pco_ref_get_imm(ref), out);
   }

   if (pco_ref_is_pred(ref)) {
      if (ref.val == PCO_PRED_P0) {
         *out = pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0);
         return true;
      }
      return false;
   }

   if (!pco_ref_is_reg(ref))
      return false;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_TEMP:
      if (ref.val > 255)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_VTXIN:
      if (ref.val > 127)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_VI, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_SHARED:
      if (ref.val > 511)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_SH, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_COEFF:
      if (vc->shader->stage == MESA_SHADER_COMPUTE) {
         const enum pco_volcanic_wgid_mode wmode = vget_wgid_mode();
         if (wmode == PCO_VOLCANIC_WGID_ZERO) {
            *out = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            return true;
         }
         if (wmode == PCO_VOLCANIC_WGID_VI) {
            /* Compute workgroup_id.xyz is delivered to Unified Store vi1..vi3
             * (leaving vi0 for local_invocation_index).
             */
            if (ref.val + 1U > 127U)
               return false;
            *out = pco_vreg(PCO_VOLCANIC_BANK_VI, (uint16_t)(ref.val + 1U));
            return true;
         }
         if (wmode == PCO_VOLCANIC_WGID_DMA_SPILL ||
             wmode == PCO_VOLCANIC_WGID_LDMOV_FLAT ||
             wmode == PCO_VOLCANIC_WGID_IIDXREAD ||
             wmode == PCO_VOLCANIC_WGID_IIDXREAD_W0 ||
             wmode == PCO_VOLCANIC_WGID_LDMOV ||
             wmode == PCO_VOLCANIC_WGID_LDMOV_W0 ||
             wmode == PCO_VOLCANIC_WGID_CS_W0) {
            if (ref.val > 1023)
               return false;
            *out = pco_vreg(PCO_VOLCANIC_BANK_CS, (uint16_t)ref.val);
            return true;
         }
      }
      if (ref.val > 131)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_CF, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_SLOT:
      if (ref.val > 15)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_SLOT, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_INTERN:
      if (ref.val > 7)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_PIXOUT:
      if (ref.val > 31)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_POUT, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_SPEC: {
      uint16_t vsr = 0;
      if (!vmap_sr(ref.val, &vsr))
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_SR, vsr);
      return true;
   }

   case PCO_REG_CLASS_CONST: {
      uint32_t val = 0;
      if (!pco_rogue_const_reg_val(ref.val, &val))
         return false;
      return vemit_const_u32(vc, val, out);
   }

   default:
      return false;
   }
}

/* Helper to emit an ISA_MOV copy (CS/CF <-> TEMP/SH/VI).
 * Volcanic Two-Fence Scoreboard rules:
 *  - Copying from Common Store (src.bank == CS) or compute CF in "cf" mode:
 *    MUST use Wait-Fence W0 (sf=4, fence_set=0; 1-dw 0xc00b804a for r0=cs0,
 *    0xc00ba0ca for r0=cf0) and mark W0 pending so the first consumer of dst
 *    emits fence_wait=1.
 *  - Other async ISA_MOV ops (e.g. PCK/UNPCK, CF->TEMP in non-compute or
 *    "cf_d0" mode): emit Desched-Fence D0 (sf=1, fence_set=1; 2-dw
 *    0x4003a8ca 0x80000808 for r0=cf0) with consumer fence_wait=0.
 */
static bool vemit_mov_simple(struct vemit_ctx *vc,
                             enum pco_volcanic_cc cc,
                             struct pco_volcanic_reg dst,
                             struct pco_volcanic_reg src,
                             uint16_t conv_fmt_imm)
{
   if (src.bank == PCO_VOLCANIC_BANK_CS &&
       vc->shader->stage == MESA_SHADER_COMPUTE) {
      const enum pco_volcanic_wgid_mode wmode = vget_wgid_mode();
      if (wmode == PCO_VOLCANIC_WGID_DMA_SPILL) {
         /* Verbatim shipping Volcanic compute WorkGroupID spill load (Option B
          * compact 8-SH layout: sh4:sh5 = 4 MiB spill BO VA, sh6 = 0x800 stride,
          * ZERO ISA_MOV, ZERO extra TEMP registers):
          *   1. i0  = 128*sr9 + sr56           (4 dw, sf=W0, fw=0)
          *   2. dst = sh6 * i0 [+ comp*4]      (3 dw, fw=1 W0, sf=W1)
          *   3. DMA.LD dst <- [sh4:sh5 + dst]  (4 dw, 4B, sf=1 D0, fset=1, fw=2 W1)
          * Note: DMA.LD waits on W1 (fw=2) while setting D0 (sf_num=0):
          * ((2 >> 0) & 1) == 0 -> ZERO Error 395; active_wf ends at 0 so the
          * consumer INT.IMUL emits fw=0.
          */
         if (src.index > 2U || dst.bank != PCO_VOLCANIC_BANK_TEMP)
            return false;
         if (vc->active_wf != 0U) {
            struct pco_volcanic_ctrl nop = {
               .op = PCO_VOLCANIC_CTRL_NOP,
               .fence_wait = vc->active_wf,
            };
            vc->active_wf = 0U;
            if (!vemit_ctrl(vc, nop))
               return false;
         }
         static const uint32_t wgid_slot_imad[4] = {
            0x500042f0U, 0x01d0ad0dU, 0x040c0c98U, 0x80000080U,
         };
         if (!vemit_append_words(vc, wgid_slot_imad, 4U))
            return false;

         struct pco_volcanic_int mul = {
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_ALT, /* W1 */
            .fence_wait = 1U, /* wait W0 (i0) */
            .res_fmt = (src.index == 0U) ? PCO_VOLCANIC_INT_ALU_MUL
                                         : PCO_VOLCANIC_INT_ALU_MAD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_S32,
            .dest_mask = true,
            .pred_out_en = false,
            .dst0 = dst,
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SH, 6), /* 0x800 stride */
            .src1 = (src.index == 0U) ? pco_vreg(PCO_VOLCANIC_BANK_SC, 0) :
                    (src.index == 1U) ? pco_vreg(PCO_VOLCANIC_BANK_SC, 61) : /* 4 */
                                        pco_vreg(PCO_VOLCANIC_BANK_SC, 46),  /* 8 */
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_S32,
            .src1_fmt = (src.index == 0U) ? PCO_VOLCANIC_INT_FMT_U8
                                          : PCO_VOLCANIC_INT_FMT_S32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_S32,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         };
         uint32_t mul_w[4];
         unsigned mul_len = pco_volcanic_encode_int(&mul, mul_w);
         if (!vemit_append_words(vc, mul_w, mul_len))
            return false;

         const char *uncached_env = getenv("PVR_VOLCANIC_SPILL_UNCACHED");
         const bool spill_uncached =
            (uncached_env && uncached_env[0] == '1' && uncached_env[1] == '\0');
         struct pco_volcanic_dma ld = {
            .op = PCO_VOLCANIC_DMA_LD,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = 1U, /* Desched-Fence D0 */
            .fence_set = 1U,
            .fence_wait = 2U, /* wait W1 (dst byte offset) */
            .cache_bypass = spill_uncached,
            .cache_coherent = spill_uncached,
            .data = pco_vreg_none(),
            .index = pco_vreg_none(),
            .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4), /* spill BO VA */
            .addr_off = dst,
            .dst = dst,
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .aux_state = pco_vreg_none(),
         };
         uint32_t ld_w[4];
         unsigned ld_len = pco_volcanic_encode_dma(&ld, ld_w);
         vc->active_wf = 0U;
         return vemit_append_words(vc, ld_w, ld_len);
      }
      if (wmode == PCO_VOLCANIC_WGID_LDMOV_FLAT) {
         /* Materialize flat-local address (0x00010000 | byte_off) into a
          * dedicated dead scratch TEMP via CTRL.LIMM + bitwise-exact ISA_INT
          * IADD (never FOP.FMOV, which flushes denormals < 0x00800000 to 0),
          * then emit W2[7]=1 LDMOV D0 waiting on r_addr's Wait-Fence
          * (fw=1/2 -> sf=1 D0, fence_set=1, consumer fw=0).
          */
         const uint32_t flat_addr = 0x00010000U | ((uint32_t)src.index * 4U);
         struct pco_volcanic_reg sl = vemit_alloc_slot(vc);
         struct pco_volcanic_ctrl limm = {
            .op = PCO_VOLCANIC_CTRL_LIMM,
            .bcc = 1, /* shipping unconditional CTRL.LIMM (W1[10]=1) */
            .dst = (uint8_t)sl.index,
            .imm = flat_addr,
         };
         struct pco_volcanic_reg r_addr;
         if (!vemit_ctrl(vc, limm) ||
             !vemit_get_even_temp_pair(vc, &r_addr))
            return false;
         struct pco_volcanic_int imov = {
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .dest_mask = true,
            .pred_out_en = false,
            .dst0 = r_addr,
            .dst1 = pco_vreg_none(),
            .src0 = sl,
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         };
         if (!vemit_int(vc, imov))
            return false;
         struct pco_volcanic_mov m = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
            .cc = cc,
            .sf = 1U,
            .fence_set = 1U,
            .elem_size = 0U,
            .cs_mem_en = true,
            .dst = dst,
            .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0), /* dummy TEMP[0] */
            .bst_len = r_addr, /* HW IDX_ADDR = TEMP[r_addr] (0x00010000 | byte_off) */
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         return vemit_mov(vc, m);
      }
      if (wmode == PCO_VOLCANIC_WGID_IIDXREAD ||
          wmode == PCO_VOLCANIC_WGID_IIDXREAD_W0) {
         const bool use_d0 = (wmode == PCO_VOLCANIC_WGID_IIDXREAD);
         struct pco_volcanic_mov m = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV, /* mov_mode=1, W2[7]=0 -> IIDXREAD */
            .cc = cc,
            /* Indexed Common Store IIDXREAD (W2[7]=0, Bank 9 CS) defaults to
             * Desched-Fence D0 (sf=1, fence_set=1) with consumer fw=0; opt-in
             * "iidxread_w0" uses Wait-Fence W0 (sf=4, fence_set=0 -> 1-dw elided).
             */
            .sf = use_d0 ? 1U : 4U,
            .fence_set = use_d0 ? 1U : 0U,
            .elem_size = 0U,
            .cs_mem_en = false,
            .dst = dst,
            .src = src,
            .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0), /* HW IDX_ADDR = #0 */
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm), /* HW IDX_MOD = #0 */
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0), /* HW CONV_FMT = 0 (32b) */
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1), /* HW BST_LEN = 1 */
         };
         return vemit_mov(vc, m);
      }
      if (wmode == PCO_VOLCANIC_WGID_LDMOV ||
          wmode == PCO_VOLCANIC_WGID_LDMOV_W0) {
         const bool use_d0 = (wmode == PCO_VOLCANIC_WGID_LDMOV);
         struct pco_volcanic_mov m = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
            .cc = cc,
            /* Legacy flat-local LDMOV (W2[7]=1) kept for A/B diagnostics. */
            .sf = use_d0 ? 1U : 4U,
            .fence_set = use_d0 ? 1U : 0U,
            .elem_size = 0U,
            .cs_mem_en = true,
            .dst = dst,
            .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
            .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(src.index * 4U)),
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         return vemit_mov(vc, m);
      }
   }

   const bool use_w0 =
      (src.bank == PCO_VOLCANIC_BANK_CS) ||
      (src.bank == PCO_VOLCANIC_BANK_CF &&
       vc->shader->stage == MESA_SHADER_COMPUTE &&
       vget_wgid_mode() == PCO_VOLCANIC_WGID_CF_W0);
   struct pco_volcanic_mov m = {
      .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
      .cc = cc,
      .sf = use_w0 ? 4U : 1U,
      .fence_set = use_w0 ? 0U : 1U,
      .elem_size = 0,
      .dst = dst,
      .src = src,
      .bst_len = pco_vreg_none(),
      .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm),
      .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
      .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
   };
   if (src.bank == PCO_VOLCANIC_BANK_CF) {
      m.elem_size = (uint8_t)(src.index % 3U);
      m.src.index = (uint16_t)(src.index / 3U);
   }
   return vemit_mov(vc, m);
}

/* Ensure a source operand is in a bank accepted by the target slot ranges. */
static bool vemit_stage_src(struct vemit_ctx *vc,
                            enum pco_volcanic_cc cc,
                            const struct vslot_range *ranges,
                            unsigned num_ranges,
                            struct pco_volcanic_reg *reg)
{
   uint32_t dummy;
   if (vslot_encode(ranges, num_ranges, *reg, &dummy))
      return true;

   /* CS/CF -> stage via ISA_MOV into a dedicated scratch TEMP. */
   if (reg->bank == PCO_VOLCANIC_BANK_CS || reg->bank == PCO_VOLCANIC_BANK_CF) {
      struct pco_volcanic_reg tmp;
      if (!vemit_get_even_temp_pair(vc, &tmp) ||
          !vemit_mov_simple(vc, cc, tmp, *reg, 0))
         return false;
      *reg = tmp;
      return vslot_encode(ranges, num_ranges, *reg, &dummy);
   }

   /* Uniform SC -> stage via CTRL.LIMM into SLOT if target accepts SLOT. */
   if (reg->bank == PCO_VOLCANIC_BANK_SC && reg->index < PCO_VOLCANIC_SC_COUNT) {
      struct pco_volcanic_reg sl = vemit_alloc_slot(vc);
      if (vslot_encode(ranges, num_ranges, sl, &dummy)) {
         struct pco_volcanic_ctrl limm = {
            .op = PCO_VOLCANIC_CTRL_LIMM,
            .bcc = 1, /* shipping unconditional CTRL.LIMM (W1[10]=1) */
            .dst = (uint8_t)sl.index,
            .imm = pco_volcanic_sc_table[reg->index],
         };
         if (!vemit_ctrl(vc, limm))
            return false;
         *reg = sl;
         return true;
      }
   }

   /* Per-lane SR / SH / SC -> stage into INTERNAL scratch via integer IADD
    * (place SH in src1 so SH never occupies src0 of 32-bit ISA_INT).
    */
   struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
   if (vslot_encode(ranges, num_ranges, tmp, &dummy)) {
      bool sh_src = (reg->bank == PCO_VOLCANIC_BANK_SH);
      struct pco_volcanic_int mv = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .pred_out_en = false,
         .dst0 = tmp,
         .dst1 = pco_vreg_none(),
         .src0 = sh_src ? pco_vreg(PCO_VOLCANIC_BANK_SC, 0) : *reg,
         .src1 = sh_src ? *reg : pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      if (!vemit_int(vc, mv))
         return false;
      *reg = tmp;
      return true;
   }

   return false;
}

/* Stage an operand for 32-bit ISA_INT src0 (never leaves SH in src0, since
 * shipping DXT-48-1536 shaders place SH in src1 of U32 IADD/ICMP or copy SH
 * via IADD(sc0, shN)).
 */
static bool vemit_stage_int32_src0(struct vemit_ctx *vc,
                                   enum pco_volcanic_cc cc,
                                   struct pco_volcanic_reg *reg)
{
   if (reg->bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
      struct pco_volcanic_int mv = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .pred_out_en = false,
         .dst0 = tmp,
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = *reg,
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      if (!vemit_int(vc, mv))
         return false;
      *reg = tmp;
      return true;
   }
   return vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), reg);
}

/* Emit Volcanic ISA_INT 32-bit IADD (alu_op=0: dst = src0 + src1, src2=sc0).
 * Keeps SH and SC operands out of src0 when writing TEMP (DXT-48-1536 hardware
 * requires TEMP/SR/VI/SLOT in src0 and SH/SC in src1 for TEMP-dest IADD, and
 * uses FOP.FMOV for pure SH/SC -> TEMP moves).
 */
static bool vemit_int_add(struct vemit_ctx *vc,
                          enum pco_volcanic_cc cc,
                          enum pco_volcanic_int_fmt fmt,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg a,
                          bool a_neg,
                          bool a_abs,
                          struct pco_volcanic_reg b,
                          bool b_neg,
                          bool b_abs)
{
   bool a_is_sh_or_sc = (a.bank == PCO_VOLCANIC_BANK_SH ||
                         (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                          a.bank == PCO_VOLCANIC_BANK_SC));
   bool b_is_sh_or_sc = (b.bank == PCO_VOLCANIC_BANK_SH ||
                         (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                          b.bank == PCO_VOLCANIC_BANK_SC));
   if (a_is_sh_or_sc && !b_is_sh_or_sc) {
      struct pco_volcanic_reg tr = a; a = b; b = tr;
      bool tn = a_neg; a_neg = b_neg; b_neg = tn;
      bool ta = a_abs; a_abs = b_abs; b_abs = ta;
   }

   if (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
       (a.bank == PCO_VOLCANIC_BANK_SC || a.bank == PCO_VOLCANIC_BANK_SH)) {
      /* Pure SC0 + (SH|SC) -> TEMP with no modifiers lowers to FOP.FMOV. */
      if (a.bank == PCO_VOLCANIC_BANK_SC && a.index == 0U && !a_neg && !a_abs &&
          !b_neg && !b_abs &&
          (b.bank == PCO_VOLCANIC_BANK_SH || b.bank == PCO_VOLCANIC_BANK_SC)) {
         return vemit_fmov_raw(vc, cc, dst, b, false, false, false);
      }
      if (b.bank == PCO_VOLCANIC_BANK_SC && b.index == 0U && !b_neg && !b_abs &&
          !a_neg && !a_abs &&
          (a.bank == PCO_VOLCANIC_BANK_SH || a.bank == PCO_VOLCANIC_BANK_SC)) {
         return vemit_fmov_raw(vc, cc, dst, a, false, false, false);
      }
      /* Non-zero SC/SH + SC/SH -> stage a into a TEMP via FOP.FMOV first so
       * TEMP-dest IADD always has TEMP in src0.
       */
      struct pco_volcanic_reg tmp;
      if (!vemit_get_even_temp_pair(vc, &tmp) ||
          !vemit_fmov_raw(vc, cc, tmp, a, false, false, false))
         return false;
      a = tmp;
   }

   if (!vemit_stage_int32_src0(vc, cc, &a) ||
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &b))
      return false;

   struct pco_volcanic_int add = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = fmt,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = a,
      .src1 = b,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = fmt,
      .src1_fmt = fmt,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src0_neg = a_neg,
      .src0_abs = a_abs,
      .src1_neg = b_neg,
      .src1_abs = b_abs,
   };
   return vemit_int(vc, add);
}

/* Emit Volcanic ISA_INT 32-bit IMUL (alu_op=1: dst = src0 * src2) or
 * IMAD (alu_op=2: dst = src0 * src2 + src1).
 * Respects int_src2_ranges by swapping commutative multiplicands or staging into src2.
 * When b_u8_elem >= 0, b is a U8 sub-byte special constant (SC[idx].b{elem}, e.g. SC[1].b2 = 128).
 */
static bool vemit_int_mul_or_mad_ext(struct vemit_ctx *vc,
                                     enum pco_volcanic_cc cc,
                                     enum pco_volcanic_int_fmt fmt,
                                     struct pco_volcanic_reg dst,
                                     struct pco_volcanic_reg a,
                                     bool a_neg,
                                     bool a_abs,
                                     struct pco_volcanic_reg b,
                                     bool b_neg,
                                     bool b_abs,
                                     int b_u8_elem,
                                     bool is_mad,
                                     struct pco_volcanic_reg c,
                                     bool c_neg,
                                     bool c_abs)
{
   uint32_t dummy;
   if (b_u8_elem < 0 &&
       !vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), b, &dummy)) {
      if (vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), a, &dummy)) {
         struct pco_volcanic_reg tr = a; a = b; b = tr;
         bool tn = a_neg; a_neg = b_neg; b_neg = tn;
         bool ta = a_abs; a_abs = b_abs; b_abs = ta;
      } else {
         if (!vemit_stage_src(vc, cc, int_src2_ranges, ARRAY_SIZE(int_src2_ranges), &b))
            return false;
      }
   }
   if (!vemit_stage_int32_src0(vc, cc, &a))
      return false;
   if (is_mad &&
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &c))
      return false;

   struct pco_volcanic_int inst = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = is_mad ? PCO_VOLCANIC_INT_ALU_MAD : PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = fmt,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = a,
      .src1 = is_mad ? c : pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = b,
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = fmt,
      .src1_fmt = is_mad ? fmt : PCO_VOLCANIC_INT_FMT_U8,
      .src2_fmt = (b_u8_elem >= 0) ? PCO_VOLCANIC_INT_FMT_U8 : fmt,
      .src2_elem = (b_u8_elem >= 0) ? (uint8_t)b_u8_elem : 0U,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src0_neg = a_neg,
      .src0_abs = a_abs,
      .src1_neg = is_mad ? c_neg : false,
      .src1_abs = is_mad ? c_abs : false,
      .src2_neg = b_neg,
      .src2_abs = b_abs,
   };
   return vemit_int(vc, inst);
}

static bool vemit_int_mul_or_mad(struct vemit_ctx *vc,
                                 enum pco_volcanic_cc cc,
                                 enum pco_volcanic_int_fmt fmt,
                                 struct pco_volcanic_reg dst,
                                 struct pco_volcanic_reg a,
                                 bool a_neg,
                                 bool a_abs,
                                 struct pco_volcanic_reg b,
                                 bool b_neg,
                                 bool b_abs,
                                 bool is_mad,
                                 struct pco_volcanic_reg c,
                                 bool c_neg,
                                 bool c_abs)
{
   return vemit_int_mul_or_mad_ext(vc, cc, fmt, dst, a, a_neg, a_abs,
                                   b, b_neg, b_abs, -1,
                                   is_mad, c, c_neg, c_abs);
}

static bool vemit_reg_copy(struct vemit_ctx *vc,
                           enum pco_volcanic_cc cc,
                           struct pco_volcanic_reg dst,
                           struct pco_volcanic_reg src,
                           bool neg,
                           bool abs,
                           bool flr)
{
   /* Pixel output write -> ISA_PSB_WR direct POUTWRITE. */
   if (dst.bank == PCO_VOLCANIC_BANK_POUT) {
      if (neg || abs || flr) {
         struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
         if (!vemit_reg_copy(vc, cc, tmp, src, neg, abs, flr))
            return false;
         src = tmp;
      }
      if (!vemit_stage_src(vc, cc, emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), &src))
         return false;
      struct pco_volcanic_psb_wr wr = {
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .wr_mode = 1, /* direct POUTWRITE */
         .fmt_src0 = 2,
         .fmt_src1 = 2,
         .write_mask = 1,
         .src0 = src,
         .src1 = pco_vreg_none(),
         .pout = (uint8_t)dst.index,
      };
      return vemit_psb_wr(vc, wr);
   }

   /* Float modifiers (neg/abs/flr) -> shipping ISA_FOP FMOV (src2 = src). */
   if (neg || abs || flr) {
      if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &src))
         return false;
      return vemit_fmov_raw(vc, cc, dst, src, neg, abs, flr);
   }

   /* Common-store / coeff destination -> ISA_MOV. */
   if (dst.bank == PCO_VOLCANIC_BANK_CS || dst.bank == PCO_VOLCANIC_BANK_CF) {
      uint32_t dummy;
      if (!vslot_encode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges), src, &dummy)) {
         /* Copy SC/SR/SLOT/INT via INT into a temp? No, stage via ISA_INT -> SH/TEMP
          * isn't possible without a temp; if src is SC/SLOT, ISA_MOV accepts SH/TEMP/VI/CS/CF.
          */
         return false;
      }
      return vemit_mov_simple(vc, cc, dst, src, 0);
   }

   /* CS/CF source -> ISA_MOV directly into dst if mov_dst accepts it. */
   if (src.bank == PCO_VOLCANIC_BANK_CS || src.bank == PCO_VOLCANIC_BANK_CF) {
      uint32_t dummy;
      if (vslot_encode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges), dst, &dummy))
         return vemit_mov_simple(vc, cc, dst, src, 0);
   }

   /* SH/SC -> TEMP copies use FOP.FMOV (op=8, d1=NONE, s0=sc0, s1=sc0, s2=src,
    * sf=NONE) so 32-bit ISA_INT IADD never takes SC in src0 when writing TEMP.
    * IMPORTANT: Do NOT route TEMP -> TEMP copies through FOP.FMOV because
    * DXT-48-1536 FOP.FMOV flushes IEEE-754 exp=0 denormals (< 0x00800000, e.g.
    * small integers, byte offsets, lane IDs) to 0x0! Keep TEMP -> TEMP copies
    * in the bitwise-exact integer pipe (ISA_INT IADD rN, rM, sc0).
    */
   if (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
       (src.bank == PCO_VOLCANIC_BANK_SH || src.bank == PCO_VOLCANIC_BANK_SC)) {
      return vemit_fmov_raw(vc, cc, dst, src, false, false, false);
   }

   /* Non-TEMP SH copy (e.g. SLOT/INTERNAL) -> ISA_INT IADD with SH in src1. */
   if (src.bank == PCO_VOLCANIC_BANK_SH) {
      return vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                           pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false,
                           src, false, false);
   }
   if (!vemit_stage_int32_src0(vc, cc, &src))
      return false;

   struct pco_volcanic_int mv = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = src,
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   return vemit_int(vc, mv);
}

static bool vmap_pck_conv_fmt(enum pco_pck_format fmt,
                              bool scale,
                              bool rtz,
                              bool is_unpack,
                              uint16_t *conv_out)
{
   switch (fmt) {
   case PCO_PCK_FORMAT_U8888:
      if (is_unpack)
         *conv_out = rtz ? 95 : 90;
      else
         *conv_out = scale ? (rtz ? 59 : 53) : 54;
      return true;
   case PCO_PCK_FORMAT_S8888:
      if (is_unpack)
         *conv_out = rtz ? 78 : 70;
      else
         *conv_out = scale ? (rtz ? 41 : 31) : 32;
      return true;
   case PCO_PCK_FORMAT_U1616:
      if (is_unpack)
         *conv_out = rtz ? 93 : 82;
      else
         *conv_out = scale ? (rtz ? 57 : 47) : 48;
      return true;
   case PCO_PCK_FORMAT_S1616:
      if (is_unpack)
         *conv_out = rtz ? 76 : 64;
      else
         *conv_out = scale ? (rtz ? 39 : 25) : 26;
      return true;
   case PCO_PCK_FORMAT_U32:
      *conv_out = is_unpack ? (scale ? 84 : 85) : (scale ? 49 : 50);
      return true;
   case PCO_PCK_FORMAT_S32:
      *conv_out = is_unpack ? (scale ? 66 : 67) : (scale ? 29 : 30);
      return true;
   case PCO_PCK_FORMAT_U1010102:
      if (is_unpack)
         *conv_out = rtz ? 91 : 80;
      else
         *conv_out = scale ? (rtz ? 55 : 43) : 44;
      return true;
   case PCO_PCK_FORMAT_S1010102:
      if (is_unpack)
         *conv_out = rtz ? 74 : 62;
      else
         *conv_out = scale ? (rtz ? 37 : 21) : 22;
      return true;
   case PCO_PCK_FORMAT_F111110:
      *conv_out = is_unpack ? 5 : (scale ? 12 : 13);
      return true;
   case PCO_PCK_FORMAT_F16F16:
      *conv_out = is_unpack ? 6 : (scale ? 14 : 15);
      return true;
   case PCO_PCK_FORMAT_F32:
      *conv_out = 0;
      return true;
   case PCO_PCK_FORMAT_D24S8:
      *conv_out = is_unpack ? (scale ? 3 : 4) : (scale ? 10 : 11);
      return true;
   case PCO_PCK_FORMAT_S8D24:
      *conv_out = is_unpack ? (scale ? 72 : 73) : (scale ? 35 : 36);
      return true;
   default:
      return false;
   }
}

static bool vmap_int_cmp(enum pco_tst_op_main tst_op,
                         enum pco_volcanic_int_op *op_out)
{
   switch (tst_op) {
   case PCO_TST_OP_MAIN_EQUAL:
   case PCO_TST_OP_MAIN_ZERO:
      *op_out = PCO_VOLCANIC_INT_TEST_EQ;
      return true;
   case PCO_TST_OP_MAIN_GREATER:
   case PCO_TST_OP_MAIN_GZERO:
      *op_out = PCO_VOLCANIC_INT_TEST_GT;
      return true;
   case PCO_TST_OP_MAIN_GEQUAL:
   case PCO_TST_OP_MAIN_GEZERO:
      *op_out = PCO_VOLCANIC_INT_TEST_GTE;
      return true;
   case PCO_TST_OP_MAIN_NOTEQUAL:
      *op_out = PCO_VOLCANIC_INT_TEST_NEQ;
      return true;
   case PCO_TST_OP_MAIN_LESS:
      *op_out = PCO_VOLCANIC_INT_TEST_LT;
      return true;
   case PCO_TST_OP_MAIN_LEQUAL:
      *op_out = PCO_VOLCANIC_INT_TEST_LTE;
      return true;
   default:
      return false;
   }
}

static bool vmap_fop_cmp_tst(enum pco_tst_op_main tst_op, uint8_t *tst_out)
{
   switch (tst_op) {
   case PCO_TST_OP_MAIN_EQUAL:
   case PCO_TST_OP_MAIN_ZERO:
      *tst_out = 4; /* EQ */
      return true;
   case PCO_TST_OP_MAIN_NOTEQUAL:
      *tst_out = 5; /* NEQ */
      return true;
   case PCO_TST_OP_MAIN_LESS:
      *tst_out = 1; /* LT */
      return true;
   case PCO_TST_OP_MAIN_LEQUAL:
      *tst_out = 7; /* LTE */
      return true;
   case PCO_TST_OP_MAIN_GREATER:
   case PCO_TST_OP_MAIN_GZERO:
      *tst_out = 6; /* GT */
      return true;
   case PCO_TST_OP_MAIN_GEQUAL:
   case PCO_TST_OP_MAIN_GEZERO:
      *tst_out = 0; /* GTE */
      return true;
   default:
      return false;
   }
}

static bool vmap_tst_type_int_fmt(enum pco_tst_type_main t,
                                  enum pco_volcanic_int_fmt *fmt_out)
{
   switch (t) {
   case PCO_TST_TYPE_MAIN_U8:
      *fmt_out = PCO_VOLCANIC_INT_FMT_U8;
      return true;
   case PCO_TST_TYPE_MAIN_S8:
      *fmt_out = PCO_VOLCANIC_INT_FMT_S8;
      return true;
   case PCO_TST_TYPE_MAIN_U16:
      *fmt_out = PCO_VOLCANIC_INT_FMT_U16;
      return true;
   case PCO_TST_TYPE_MAIN_S16:
      *fmt_out = PCO_VOLCANIC_INT_FMT_S16;
      return true;
   case PCO_TST_TYPE_MAIN_U32:
      *fmt_out = PCO_VOLCANIC_INT_FMT_U32;
      return true;
   case PCO_TST_TYPE_MAIN_S32:
      *fmt_out = PCO_VOLCANIC_INT_FMT_S32;
      return true;
   default:
      return false;
   }
}

static bool vemit_compare_to_p0(struct vemit_ctx *vc,
                                enum pco_volcanic_cc cc,
                                enum pco_tst_type_main tst_type,
                                enum pco_tst_op_main tst_op,
                                struct pco_volcanic_reg s0,
                                bool s0_neg,
                                bool s0_abs,
                                struct pco_volcanic_reg s1,
                                bool s1_neg,
                                bool s1_abs)
{
   if (tst_type == PCO_TST_TYPE_MAIN_F32) {
      uint8_t ftst;
      if (!vmap_fop_cmp_tst(tst_op, &ftst))
         return false;
      if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s0) ||
          !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s1))
         return false;
      /* Volcanic FOP.FCOMP compares (src0, src2) with src1=sc0. */
      struct pco_volcanic_fop f = {
         .op = PCO_VOLCANIC_FOP_FCOMP,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .tst_type = ftst,
         .dst0 = pco_vreg_none(),
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = s1,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_neg = s0_neg,
         .src0_abs = s0_abs,
         .src2_neg = s1_neg,
         .src2_abs = s1_abs,
      };
      return vemit_fop(vc, f);
   }

   enum pco_volcanic_int_fmt ifmt;
   enum pco_volcanic_int_op iop;
   if (!vmap_tst_type_int_fmt(tst_type, &ifmt) || !vmap_int_cmp(tst_op, &iop))
      return false;

   /* Volcanic DXT-48-1536 ICMP (pred_out_en=1) must not read INTERNAL (i0..i1)
    * or SH in src0 (reading i0 immediately after IADD fires a bogus carry on
    * silicon). Stage disallowed banks into dedicated TEMP scratch registers.
    */
   if (s0.bank == PCO_VOLCANIC_BANK_SH || s0.bank == PCO_VOLCANIC_BANK_INTERNAL) {
      struct pco_volcanic_reg tmp;
      if (!vemit_get_even_temp_pair(vc, &tmp) ||
          !vemit_reg_copy(vc, cc, tmp, s0, false, false, false))
         return false;
      s0 = tmp;
   } else if (!vemit_stage_int32_src0(vc, cc, &s0)) {
      return false;
   }
   if (s1.bank == PCO_VOLCANIC_BANK_INTERNAL) {
      struct pco_volcanic_reg pair;
      if (!vemit_get_even_temp_pair(vc, &pair))
         return false;
      struct pco_volcanic_reg tmp = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                                             (uint16_t)(pair.index + 1U));
      if (!vemit_reg_copy(vc, cc, tmp, s1, false, false, false))
         return false;
      s1 = tmp;
   } else if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1)) {
      return false;
   }

   struct pco_volcanic_int cmp = {
      .op = iop,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
      .dst_fmt = ifmt,
      .dest_mask = false,
      .pred_out_en = true,
      .dst0 = pco_vreg_none(),
      .dst1 = pco_vreg_none(),
      .src0 = s0,
      .src1 = s1,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = ifmt,
      .src1_fmt = ifmt,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src0_neg = s0_neg,
      .src0_abs = s0_abs,
      .src1_neg = s1_neg,
      .src1_abs = s1_abs,
   };
   return vemit_int(vc, cmp);
}

/* Emit p0 ? true_val : false_val into dst.
 * Shipping DXT-48-1536 shaders use predicated ISA_INT (cc=P0/NOT_P0) rather
 * than unshipped BIT06 (0x06) CPS; lower via predicated copies whenever the
 * enclosing execution predicate is ALWAYS or EXEC_MASK.
 */
static bool vemit_cps(struct vemit_ctx *vc,
                      enum pco_volcanic_cc cc,
                      struct pco_volcanic_reg dst,
                      struct pco_volcanic_reg true_val,
                      struct pco_volcanic_reg false_val)
{
   if (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) {
      bool dst_is_true = (dst.bank == true_val.bank && dst.index == true_val.index);
      bool dst_is_false = (dst.bank == false_val.bank && dst.index == false_val.index);
      if (dst_is_true && dst_is_false)
         return true;
      if (dst_is_true)
         return vemit_reg_copy(vc, PCO_VOLCANIC_CC_NOT_P0, dst, false_val,
                               false, false, false);
      if (dst_is_false)
         return vemit_reg_copy(vc, PCO_VOLCANIC_CC_P0, dst, true_val,
                               false, false, false);
      /* When selecting (p0 ? SC_k : 0) into TEMP, zero dst via FOP.FMOV then
       * add SC_k under p0 with TEMP in src0 and SC_k in src1 so neither
       * FOP.FMOV(cc=P0, TEMP) nor IADD(d0=TEMP, s0=SC) is ever emitted.
       */
      if (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          false_val.bank == PCO_VOLCANIC_BANK_SC && false_val.index == 0U &&
          true_val.bank == PCO_VOLCANIC_BANK_SC) {
         if (!vemit_fmov_raw(vc, cc, dst, false_val, false, false, false))
            return false;
         return vemit_int_add(vc, PCO_VOLCANIC_CC_P0, PCO_VOLCANIC_INT_FMT_U32,
                              dst, dst, false, false, true_val, false, false);
      }
      if (!vemit_reg_copy(vc, cc, dst, false_val, false, false, false))
         return false;
      return vemit_reg_copy(vc, PCO_VOLCANIC_CC_P0, dst, true_val,
                            false, false, false);
   }

   if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &true_val) ||
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &false_val))
      return false;

   struct pco_volcanic_bit cps = {
      .use_lut32 = true,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .mask_en = true,
      .tst_op0 = 2,
      .src_sel = 3,
      .lut = 0xaaaaccccU,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = true_val,
      .src1 = false_val,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, cps);
}

/* Volcanic DMA 64-bit address pairs in TEMP must be quad-aligned (reg % 4 == 0,
 * e.g. r0:r1, r4:r5, r8:r9) on DXT-48-1536 hardware. Copy any non-quad-aligned
 * TEMP pair into our lazily reserved quad-aligned scratch pair via 1-dw FMOV.
 */
static bool vemit_align_dma_addr(struct vemit_ctx *vc,
                                 enum pco_volcanic_cc cc,
                                 struct pco_volcanic_reg *addr)
{
   if (addr->bank == PCO_VOLCANIC_BANK_TEMP && (addr->index & 3U) != 0U) {
      struct pco_volcanic_reg pair;
      if (!vemit_get_even_temp_pair(vc, &pair))
         return false;
      struct pco_volcanic_reg hi = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                                            (uint16_t)(addr->index + 1U));
      struct pco_volcanic_reg pair_hi = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                                                 (uint16_t)(pair.index + 1U));
      if (!vemit_reg_copy(vc, cc, pair, *addr, false, false, false) ||
          !vemit_reg_copy(vc, cc, pair_hi, hi, false, false, false))
         return false;
      *addr = pair;
   }
   return true;
}


/* Resolve a DMA 64-bit address: if it comes from a folded SH-based SSBO
 * ADD64_32 chain, feed the even SH base pair and 32-bit TEMP offset directly
 * into hardware DMA (addr_base = sh_base, addr_off = r_off), avoiding 64-bit
 * integer address emulation. Otherwise keep addr_off = NONE and quad-align.
 */
static bool vemit_resolve_dma_addr(struct vemit_ctx *vc,
                                   enum pco_volcanic_cc cc,
                                   struct pco_volcanic_reg *addr,
                                   struct pco_volcanic_reg *addr_off)
{
   if (addr->bank == PCO_VOLCANIC_BANK_TEMP &&
       addr->index < ARRAY_SIZE(vc->ssbo_addr) &&
       vc->ssbo_addr[addr->index].valid) {
      *addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                           vc->ssbo_addr[addr->index].off_reg);
      *addr = pco_vreg(PCO_VOLCANIC_BANK_SH,
                       vc->ssbo_addr[addr->index].sh_base);
      return true;
   }
   *addr_off = pco_vreg_none();
   return vemit_align_dma_addr(vc, cc, addr);
}

static void vssbo_invalidate_temp(struct vemit_ctx *vc, uint16_t reg)
{
   if (reg < ARRAY_SIZE(vc->ssbo_addr))
      vc->ssbo_addr[reg].valid = false;
   if (reg < ARRAY_SIZE(vc->temp_from_sh))
      vc->temp_from_sh[reg].valid = false;
   if (reg > 0U && (reg - 1U) < ARRAY_SIZE(vc->ssbo_addr))
      vc->ssbo_addr[reg - 1U].valid = false;
   for (unsigned i = 0; i < ARRAY_SIZE(vc->ssbo_addr); ++i) {
      if (vc->ssbo_addr[i].valid && vc->ssbo_addr[i].off_reg == reg)
         vc->ssbo_addr[i].valid = false;
   }
}

static bool vref_touches_temp(pco_ref ref, uint16_t reg, unsigned min_chans)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
      return false;
   unsigned ref_chans = pco_ref_get_chans(ref);
   unsigned chans = ref_chans > min_chans ? ref_chans : min_chans;
   return reg >= ref.val && reg < ref.val + chans;
}

static unsigned vinstr_dest_chans(const pco_instr *instr, unsigned idx)
{
   unsigned chans = pco_ref_get_chans(instr->dest[idx]);
   if (instr->op == PCO_OP_LD && idx == 0U && pco_ref_is_imm(instr->src[1])) {
      unsigned dwords = pco_ref_get_imm(instr->src[1]);
      if (dwords > chans)
         chans = dwords;
   } else if (pco_instr_has_rpt(instr)) {
      unsigned rpt = pco_instr_get_rpt(instr);
      if (rpt > chans)
         chans = rpt;
   }
   return chans;
}

static unsigned vinstr_src_chans(const pco_instr *instr, unsigned idx)
{
   unsigned chans = pco_ref_get_chans(instr->src[idx]);
   if ((instr->op == PCO_OP_LD && idx == 2U) ||
       (instr->op == PCO_OP_ST32 && idx == 3U) ||
       (instr->op == PCO_OP_IDF && idx == 1U)) {
      if (chans < 2U)
         chans = 2U;
   } else if (instr->op == PCO_OP_ATOMIC && idx == 1U) {
      if (chans < 3U)
         chans = 3U;
   } else if (instr->op == PCO_OP_ST32 && idx == 0U && pco_ref_is_imm(instr->src[2])) {
      unsigned dwords = pco_ref_get_imm(instr->src[2]);
      if (dwords > chans)
         chans = dwords;
   } else if (pco_instr_has_rpt(instr)) {
      unsigned rpt = pco_instr_get_rpt(instr);
      if (rpt > chans)
         chans = rpt;
   }
   return chans;
}

static void vssbo_invalidate_instr_dests(struct vemit_ctx *vc, const pco_instr *instr)
{
   for (unsigned d = 0; d < instr->num_dests; ++d) {
      pco_ref ref = instr->dest[d];
      if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
         continue;
      unsigned chans = vinstr_dest_chans(instr, d);
      for (unsigned c = 0; c < chans; ++c)
         vssbo_invalidate_temp(vc, (uint16_t)(ref.val + c));
   }
}

/* Verify that a TEMP address pair (d0_idx, d1_idx = d0_idx + 1) produced by an
 * SH-based PCO_OP_ADD64_32 is consumed exclusively by DMA address operands
 * (and/or chained PCO_OP_ADD64_32 offsets within the same block) and is never
 * observed as a general 64-bit integer value.
 */
static bool vssbo_can_fold_add64(const pco_instr *instr,
                                 uint16_t d0_idx,
                                 uint16_t d1_idx,
                                 unsigned depth)
{
   if (depth > 4U || d1_idx != d0_idx + 1U || !instr->parent_block)
      return false;

   bool d0_alive = true;
   bool d1_alive = true;
   bool saw_consumer = false;
   bool past_self = false;

   pco_foreach_instr_in_block (next, instr->parent_block) {
      if (!past_self) {
         if (next == instr)
            past_self = true;
         continue;
      }
      if (!d0_alive && !d1_alive)
         break;

      if (next->op == PCO_OP_LD || next->op == PCO_OP_ST32 ||
          next->op == PCO_OP_IDF || next->op == PCO_OP_ATOMIC) {
         unsigned addr_src = (next->op == PCO_OP_LD)   ? 2U :
                             (next->op == PCO_OP_ST32) ? 3U : 1U;
         for (unsigned s = 0; s < next->num_srcs; ++s) {
            if (s == addr_src)
               continue;
            unsigned sc = vinstr_src_chans(next, s);
            if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
                (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc)))
               return false;
         }
         pco_ref aref = next->src[addr_src];
         if (pco_ref_is_reg(aref) &&
             pco_ref_get_reg_class(aref) == PCO_REG_CLASS_TEMP) {
            if (aref.val == d0_idx && d0_alive && d1_alive) {
               saw_consumer = true;
            } else {
               unsigned ac = vinstr_src_chans(next, addr_src);
               if ((d0_alive && vref_touches_temp(aref, d0_idx, ac)) ||
                   (d1_alive && vref_touches_temp(aref, d1_idx, ac)))
                  return false;
            }
         }
      } else if (next->op == PCO_OP_ADD64_32) {
         bool chain_match =
            d0_alive && d1_alive &&
            pco_ref_is_null(next->src[3]) &&
            pco_ref_is_reg(next->src[0]) &&
            pco_ref_get_reg_class(next->src[0]) == PCO_REG_CLASS_TEMP &&
            next->src[0].val == d0_idx &&
            pco_ref_is_reg(next->src[1]) &&
            pco_ref_get_reg_class(next->src[1]) == PCO_REG_CLASS_TEMP &&
            next->src[1].val == d1_idx &&
            !vref_touches_temp(next->src[2], d0_idx, 1U) &&
            !vref_touches_temp(next->src[2], d1_idx, 1U) &&
            !next->src[0].neg && !next->src[0].abs &&
            !next->src[2].neg && !next->src[2].abs &&
            pco_ref_is_reg(next->dest[0]) &&
            pco_ref_get_reg_class(next->dest[0]) == PCO_REG_CLASS_TEMP &&
            pco_ref_is_reg(next->dest[1]) &&
            pco_ref_get_reg_class(next->dest[1]) == PCO_REG_CLASS_TEMP &&
            next->dest[1].val == next->dest[0].val + 1U;
         if (chain_match) {
            enum pco_volcanic_cc ncc =
               pco_instr_has_exec_cnd(next)
                  ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
                  : PCO_VOLCANIC_CC_EXEC_MASK;
            bool ok_cc = (ncc == PCO_VOLCANIC_CC_ALWAYS ||
                          ncc == PCO_VOLCANIC_CC_EXEC_MASK);
            bool ok_s2 = pco_ref_is_imm(next->src[2]) ||
                         (pco_ref_is_reg(next->src[2]) &&
                          (pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_TEMP ||
                           pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_SHARED));
            if (!ok_cc || !ok_s2 ||
                !vssbo_can_fold_add64(next, (uint16_t)next->dest[0].val,
                                      (uint16_t)next->dest[1].val, depth + 1U))
               return false;
            saw_consumer = true;
         } else {
            for (unsigned s = 0; s < next->num_srcs; ++s) {
               if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, 1U)) ||
                   (d1_alive && vref_touches_temp(next->src[s], d1_idx, 1U)))
                  return false;
            }
         }
      } else {
         for (unsigned s = 0; s < next->num_srcs; ++s) {
            unsigned sc = vinstr_src_chans(next, s);
            if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
                (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc)))
               return false;
         }
      }

      for (unsigned d = 0; d < next->num_dests; ++d) {
         unsigned dc = vinstr_dest_chans(next, d);
         if (vref_touches_temp(next->dest[d], d0_idx, dc))
            d0_alive = false;
         if (vref_touches_temp(next->dest[d], d1_idx, dc))
            d1_alive = false;
      }
   }

   if (!saw_consumer)
      return false;

   /* If either half is still live at block exit, verify no subsequent block in
    * the function branches backwards or reads d0_idx/d1_idx.
    */
   if (d0_alive || d1_alive) {
      pco_foreach_block_in_func_from (b, instr->parent_block) {
         pco_foreach_instr_in_block (ni, b) {
            if (ni->op == PCO_OP_BR)
               return false;
            for (unsigned s = 0; s < ni->num_srcs; ++s) {
               unsigned sc = vinstr_src_chans(ni, s);
               if ((d0_alive && vref_touches_temp(ni->src[s], d0_idx, sc)) ||
                   (d1_alive && vref_touches_temp(ni->src[s], d1_idx, sc)))
                  return false;
            }
         }
      }
   }

   return true;
}


/* Verify that a TEMP offset register `off_reg` stays unmodified until every
 * consumer of a folded ADD64_32 pair (d0_idx, d1_idx) in the same block has
 * executed, so we can reference `off_reg` directly with zero TEMP->TEMP copy.
 */
static bool vssbo_can_defer_off_reg(const pco_instr *instr,
                                    uint16_t d0_idx,
                                    uint16_t d1_idx,
                                    uint16_t off_reg)
{
   if (off_reg == d0_idx)
      return true;
   if (!instr->parent_block)
      return false;

   bool d0_alive = true;
   bool d1_alive = true;
   bool off_alive = true;
   bool past_self = false;

   pco_foreach_instr_in_block (next, instr->parent_block) {
      if (!past_self) {
         if (next == instr)
            past_self = true;
         continue;
      }
      if (!d0_alive && !d1_alive)
         break;

      for (unsigned s = 0; s < next->num_srcs; ++s) {
         unsigned sc = vinstr_src_chans(next, s);
         if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
             (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc))) {
            if (!off_alive)
               return false;
         }
      }

      for (unsigned d = 0; d < next->num_dests; ++d) {
         unsigned dc = vinstr_dest_chans(next, d);
         if (vref_touches_temp(next->dest[d], off_reg, dc))
            off_alive = false;
         if (vref_touches_temp(next->dest[d], d0_idx, dc))
            d0_alive = false;
         if (vref_touches_temp(next->dest[d], d1_idx, dc))
            d1_alive = false;
      }
   }

   return true;
}

/* Check whether an `mbyp r_hi, sh_hi` (odd sh_hi) immediately precedes a
 * foldable SH-based `add64_32 (d0, d1) = (sh_lo, r_hi) + off` that overwrites
 * r_hi — allowing us to elide the FOP.FMOV entirely (avoiding FTZ on sh_hi).
 */
static bool vssbo_can_elide_sh_mbyp(const pco_instr *instr,
                                    uint16_t dst_temp,
                                    uint16_t src_sh)
{
   if ((src_sh & 1U) == 0U || !instr->parent_block)
      return false;

   const pco_instr *next = NULL;
   bool past_self = false;
   pco_foreach_instr_in_block (it, instr->parent_block) {
      if (!past_self) {
         if (it == instr)
            past_self = true;
         continue;
      }
      next = it;
      break;
   }
   if (!next || next->op != PCO_OP_ADD64_32 || !pco_ref_is_null(next->src[3]))
      return false;

   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if (ncc != PCO_VOLCANIC_CC_ALWAYS && ncc != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;

   if (!pco_ref_is_reg(next->src[0]) ||
       pco_ref_get_reg_class(next->src[0]) != PCO_REG_CLASS_SHARED ||
       next->src[0].val != src_sh - 1U)
      return false;
   if (!pco_ref_is_reg(next->src[1]) ||
       pco_ref_get_reg_class(next->src[1]) != PCO_REG_CLASS_TEMP ||
       next->src[1].val != dst_temp)
      return false;
   if (vref_touches_temp(next->src[2], dst_temp, 1U) ||
       next->src[0].neg || next->src[0].abs ||
       next->src[2].neg || next->src[2].abs)
      return false;
   if (!pco_ref_is_reg(next->dest[0]) ||
       pco_ref_get_reg_class(next->dest[0]) != PCO_REG_CLASS_TEMP ||
       !pco_ref_is_reg(next->dest[1]) ||
       pco_ref_get_reg_class(next->dest[1]) != PCO_REG_CLASS_TEMP ||
       next->dest[1].val != next->dest[0].val + 1U)
      return false;
   /* Require the ADD64_32 itself to overwrite dst_temp so dst_temp is never
    * observed after the elided mbyp.
    */
   if (next->dest[0].val != dst_temp && next->dest[1].val != dst_temp)
      return false;

   return vssbo_can_fold_add64(next, (uint16_t)next->dest[0].val,
                               (uint16_t)next->dest[1].val, 0U);
}

static bool vmap_atom_op(enum pco_atom_op op, enum pco_volcanic_dma_atomop *out)
{
   switch (op) {
   case PCO_ATOM_OP_ADD:     *out = PCO_VOLCANIC_ATOM_ADD; return true;
   case PCO_ATOM_OP_SUB:     *out = PCO_VOLCANIC_ATOM_SUB; return true;
   case PCO_ATOM_OP_XCHG:    *out = PCO_VOLCANIC_ATOM_XCHG; return true;
   case PCO_ATOM_OP_CMPXCHG: *out = PCO_VOLCANIC_ATOM_CMPXCHG; return true;
   case PCO_ATOM_OP_UMIN:    *out = PCO_VOLCANIC_ATOM_UMIN; return true;
   case PCO_ATOM_OP_IMIN:    *out = PCO_VOLCANIC_ATOM_IMIN; return true;
   case PCO_ATOM_OP_UMAX:    *out = PCO_VOLCANIC_ATOM_UMAX; return true;
   case PCO_ATOM_OP_IMAX:    *out = PCO_VOLCANIC_ATOM_IMAX; return true;
   case PCO_ATOM_OP_AND:     *out = PCO_VOLCANIC_ATOM_AND; return true;
   case PCO_ATOM_OP_OR:      *out = PCO_VOLCANIC_ATOM_OR; return true;
   case PCO_ATOM_OP_XOR:     *out = PCO_VOLCANIC_ATOM_XOR; return true;
   default:                  return false;
   }
}

static uint16_t vmap_logiop_lut16(enum pco_logiop op)
{
   switch (op) {
   case PCO_LOGIOP_AND:  return 0x0008U;
   case PCO_LOGIOP_XOR:  return 0x0006U;
   case PCO_LOGIOP_OR:   return 0x000eU;
   case PCO_LOGIOP_NAND: return 0x0007U;
   case PCO_LOGIOP_NOR:  return 0x0001U;
   case PCO_LOGIOP_XNOR: return 0x0009U;
   default:              return 0x0000U;
   }
}

static bool vemit_pco_instr(struct vemit_ctx *vc, const pco_instr *instr)
{
   vc->next_scratch_slot = 0;
   vc->next_scratch_int = 0;

   struct vnode_offset ioff = { .ptr = instr, .dword_offset = vemit_cur_dword(vc) };
   util_dynarray_append(&vc->instr_offsets, ioff);

   enum pco_volcanic_cc cc = PCO_VOLCANIC_CC_EXEC_MASK;
   if (pco_instr_has_exec_cnd(instr))
      cc = vmap_exec_cnd(pco_instr_get_exec_cnd(instr));

   bool has_end = pco_instr_has_end(instr) && pco_instr_get_end(instr);
   unsigned rpt = pco_instr_has_rpt(instr) ? pco_instr_get_rpt(instr) : 1U;

   switch (instr->op) {
   case PCO_OP_WDF: {
      /* Wait-Fence producers (DMA.ST, DMA.IDF, ITR) already record their live
       * Wait-Fence in vc->active_wf; the next consumer or end-of-block CTRL.NOP
       * drains it automatically, while Desched-Fence producers (DMA.LD,
       * DMA.ATOM32) self-synchronize with active_wf == 0.
       */
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      return true;
   }

   case PCO_OP_NOP:
      if (has_end) {
         uint8_t end_fw =
            vc->active_wf ? vemit_consume_wait(vc) : vc->func_dma_st_wait_mask;
         return vemit_ctrl(vc, (struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_END,
            .fence_wait = end_fw & 0x3U,
         });
      }
      return vemit_ctrl(vc, (struct pco_volcanic_ctrl){
         .op = PCO_VOLCANIC_CTRL_NOP,
      });

   case PCO_OP_MOVI32: {
      struct pco_volcanic_reg dst;
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      uint32_t imm = pco_ref_get_imm(instr->src[0]);
      /* Shipping Volcanic shaders avoid multi-lane CTRL.LIMM and avoid FOP.FMOV
       * FTZ on non-zero exp=0 integer constants (e.g. 1..255). Whenever imm hits
       * a U8 sub-byte of pco_volcanic_sc_table (e.g. 128 -> SC[1].b2), emit the
       * 1-SC-port shipping sequence:
       *   1. FOP.FMOV dst, sc0, sc0, sc0         (dst = 0)
       *   2. INT.IADD dst, SC[idx].b{elem}, dst  (dst = imm + 0, 1 active SC port)
       */
      uint16_t u8_sc_idx = 0U;
      uint8_t u8_sc_elem = 0U;
      bool use_u8_sc = (dst.bank == PCO_VOLCANIC_BANK_TEMP) &&
                       (imm != 0U) &&
                       pco_volcanic_sc_lookup_u8(imm, &u8_sc_idx, &u8_sc_elem);
      bool force_limm = !use_u8_sc &&
                        (dst.bank == PCO_VOLCANIC_BANK_TEMP) &&
                        (imm != 0U) && ((imm & 0x7f800000U) == 0U);
      for (unsigned r = 0; r < rpt; ++r) {
         struct pco_volcanic_reg d = pco_vreg(dst.bank, (uint16_t)(dst.index + r));
         if (use_u8_sc) {
            if (!vemit_fmov_raw(vc, cc, d, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                false, false, false))
               return false;
            struct pco_volcanic_int add_u8 = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .sf = PCO_VOLCANIC_SF_NONE,
               .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .pred_out_en = false,
               .dst0 = d,
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, u8_sc_idx),
               .src1 = d,
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src0_elem = u8_sc_elem,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            if (!vemit_int(vc, add_u8))
               return false;
            continue;
         }
         struct pco_volcanic_reg val_reg;
         if (force_limm) {
            val_reg = vemit_alloc_slot(vc);
            struct pco_volcanic_ctrl limm = {
               .op = PCO_VOLCANIC_CTRL_LIMM,
               .bcc = 1, /* shipping unconditional CTRL.LIMM (W1[10]=1) */
               .dst = (uint8_t)val_reg.index,
               .imm = imm,
            };
            if (!vemit_ctrl(vc, limm))
               return false;
         } else {
            if (!vemit_const_u32(vc, imm, &val_reg))
               return false;
         }
         if (!vemit_reg_copy(vc, cc, d, val_reg, false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_MBYP:
   case PCO_OP_MOVS1: {
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;
      bool neg = instr->src[0].neg;
      bool abs = instr->src[0].abs;
      bool flr = instr->src[0].flr;
      if (rpt == 1U && !neg && !abs && !flr && !has_end &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          src.bank == PCO_VOLCANIC_BANK_SH &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          dst.index < ARRAY_SIZE(vc->temp_from_sh) &&
          vssbo_can_elide_sh_mbyp(instr, dst.index, src.index)) {
         vssbo_invalidate_instr_dests(vc, instr);
         vc->temp_from_sh[dst.index] = (struct vsh_copy){
            .valid = true,
            .sh_idx = src.index,
         };
         return true;
      }
      for (unsigned r = 0; r < rpt; ++r) {
         struct pco_volcanic_reg d = pco_vreg(dst.bank, (uint16_t)(dst.index + r));
         struct pco_volcanic_reg s =
            (src.bank == PCO_VOLCANIC_BANK_SC || src.bank == PCO_VOLCANIC_BANK_SLOT)
               ? src
               : pco_vreg(src.bank, (uint16_t)(src.index + r));
         if (!vemit_reg_copy(vc, cc, d, s, neg, abs, flr))
            return false;
      }
      break;
   }

   case PCO_OP_MBYP2: {
      for (unsigned k = 0; k < 2; ++k) {
         struct pco_volcanic_reg dst, src;
         if (!vmap_ref(vc, instr->dest[k], &dst) || !vmap_ref(vc, instr->src[k], &src))
            return false;
         if (!vemit_reg_copy(vc, cc, dst, src, instr->src[k].neg,
                             instr->src[k].abs, instr->src[k].flr))
            return false;
      }
      break;
   }

   case PCO_OP_PCK:
   case PCO_OP_UNPCK: {
      bool is_unpack = (instr->op == PCO_OP_UNPCK);
      uint16_t conv_fmt = 0;
      if (!vmap_pck_conv_fmt(pco_instr_get_pck_fmt(instr),
                             pco_instr_get_scale(instr),
                             pco_instr_get_roundzero(instr),
                             is_unpack,
                             &conv_fmt))
         return false;
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;
      uint32_t dummy;
      if (!vslot_encode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges), src, &dummy) ||
          !vslot_encode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges), dst, &dummy)) {
         /* If src is SC/SLOT/etc., fail closed unless it's identity F32. */
         if (conv_fmt == 0) {
            if (!vemit_reg_copy(vc, cc, dst, src, false, false, false))
               return false;
            break;
         }
         return false;
      }
      if (!vemit_mov_simple(vc, cc, dst, src, conv_fmt))
         return false;
      break;
   }

   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD: {
      enum pco_volcanic_fop_op fop =
         instr->op == PCO_OP_FADD ? PCO_VOLCANIC_FOP_FADD :
         instr->op == PCO_OP_FMUL ? PCO_VOLCANIC_FOP_FMUL :
                                    PCO_VOLCANIC_FOP_FMAD;
      struct pco_volcanic_reg dst, s0, s1, s2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1))
         return false;
      if (instr->op == PCO_OP_FMAD && !vmap_ref(vc, instr->src[2], &s2))
         return false;

      bool s2_neg = false, s2_abs = false, s2_flr = false;
      if (instr->op == PCO_OP_FADD) {
         /* Volcanic FOP.FADD computes dst0 = src0 + src2 with src1=sc0
          * (matching the FMA datapath where only src0 and src2 carry
          * neg/abs/flr modifiers).
          */
         s2 = s1;
         s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
         s2_neg = instr->src[1].neg;
         s2_abs = instr->src[1].abs;
         s2_flr = instr->src[1].flr;
      } else {
         if (instr->src[1].neg || instr->src[1].abs) {
            struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
            if (!vemit_reg_copy(vc, cc, tmp, s1, instr->src[1].neg, instr->src[1].abs, false))
               return false;
            s1 = tmp;
         }
         if (instr->op == PCO_OP_FMAD) {
            s2_neg = instr->src[2].neg;
            s2_abs = instr->src[2].abs;
            s2_flr = instr->src[2].flr;
         }
      }
      if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s0) ||
          !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s1) ||
          !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s2))
         return false;

      struct pco_volcanic_fop f = {
         .op = fop,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = s2,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .sat = pco_instr_get_sat(instr),
         .src0_neg = instr->src[0].neg,
         .src0_abs = instr->src[0].abs,
         .src0_flr = instr->src[0].flr,
         .src2_neg = s2_neg,
         .src2_abs = s2_abs,
         .src2_flr = s2_flr,
      };
      if (!vemit_fop(vc, f))
         return false;
      break;
   }

   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP: {
      enum pco_volcanic_af32_op aop =
         instr->op == PCO_OP_FRCP ? PCO_VOLCANIC_AF32_FRCP :
         instr->op == PCO_OP_FRSQ ? PCO_VOLCANIC_AF32_FRSQ :
         instr->op == PCO_OP_FEXP ? PCO_VOLCANIC_AF32_FEXP :
                                    PCO_VOLCANIC_AF32_FLOG;
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;
      if (!vemit_stage_src(vc, cc, af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges), &src))
         return false;
      struct pco_volcanic_af32 a = {
         .op = aop,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .dst = dst,
         .src = src,
         .dst_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src_abs = instr->src[0].abs,
         .src_neg = instr->src[0].neg,
      };
      if (!vemit_af32(vc, a))
         return false;
      break;
   }

   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32: {
      /* Carry-in via src[2/3] not needed for standard 32-bit compute ops. */
      unsigned cin_idx = (instr->op == PCO_OP_IMADD32) ? 3U : 2U;
      if (!pco_ref_is_null(instr->src[cin_idx]))
         return false;

      bool is_signed = pco_instr_get_s(instr);
      enum pco_volcanic_int_fmt fmt =
         is_signed ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32;
      struct pco_volcanic_reg dst, s0, s1, s2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      if (instr->op == PCO_OP_IADD32) {
         if (!vmap_ref(vc, instr->src[0], &s0) ||
             !vmap_ref(vc, instr->src[1], &s1))
            return false;
         if (!vemit_int_add(vc, cc, fmt, dst,
                            s0, instr->src[0].neg, instr->src[0].abs,
                            s1, instr->src[1].neg, instr->src[1].abs))
            return false;
         break;
      }
      if (instr->op == PCO_OP_IMADD32 && !vmap_ref(vc, instr->src[2], &s2))
         return false;

      /* If either multiplicand is a non-SC32 immediate hitting a U8 SC sub-byte
       * (e.g. 128 -> SC[1].b2), feed it directly into src2 (U8, elem) without
       * emitting CTRL.LIMM, while keeping at most 1 active SC port.
       */
      int b_u8_elem = -1;
      bool s0_neg = instr->src[0].neg, s0_abs = instr->src[0].abs;
      bool s1_neg = instr->src[1].neg, s1_abs = instr->src[1].abs;
      bool is_mad = (instr->op == PCO_OP_IMADD32);
      bool c_is_sc = is_mad && (s2.bank == PCO_VOLCANIC_BANK_SC);
      if (!c_is_sc) {
         for (unsigned mi = 0; mi < 2U && b_u8_elem < 0; ++mi) {
            pco_ref mref = instr->src[mi];
            uint32_t mval = 0U;
            bool mconst = false;
            if (pco_ref_is_imm(mref)) {
               mval = pco_ref_get_imm(mref);
               mconst = true;
            } else if (pco_ref_is_reg(mref) &&
                       pco_ref_get_reg_class(mref) == PCO_REG_CLASS_CONST) {
               mconst = pco_rogue_const_reg_val(mref.val, &mval);
            }
            if (mconst && pco_volcanic_sc_lookup(mval) < 0) {
               uint16_t sc_i = 0U;
               uint8_t sc_e = 0U;
               if (pco_volcanic_sc_lookup_u8(mval, &sc_i, &sc_e)) {
                  struct pco_volcanic_reg other;
                  if (mi == 0U && vmap_ref(vc, instr->src[1], &other) &&
                      other.bank != PCO_VOLCANIC_BANK_SC) {
                     s0 = other; s0_neg = instr->src[1].neg; s0_abs = instr->src[1].abs;
                     s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, sc_i);
                     s1_neg = instr->src[0].neg; s1_abs = instr->src[0].abs;
                     b_u8_elem = (int)sc_e;
                  } else if (mi == 1U && vmap_ref(vc, instr->src[0], &other) &&
                             other.bank != PCO_VOLCANIC_BANK_SC) {
                     s0 = other; s0_neg = instr->src[0].neg; s0_abs = instr->src[0].abs;
                     s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, sc_i);
                     s1_neg = instr->src[1].neg; s1_abs = instr->src[1].abs;
                     b_u8_elem = (int)sc_e;
                  }
               }
            }
         }
      }
      if (b_u8_elem < 0) {
         if (!vmap_ref(vc, instr->src[0], &s0) ||
             !vmap_ref(vc, instr->src[1], &s1))
            return false;
      }

      if (!vemit_int_mul_or_mad_ext(vc, cc, fmt, dst,
                                    s0, s0_neg, s0_abs,
                                    s1, s1_neg, s1_abs, b_u8_elem,
                                    is_mad,
                                    s2,
                                    is_mad ? instr->src[2].neg : false,
                                    is_mad ? instr->src[2].abs : false))
         return false;
      break;
   }

   case PCO_OP_ADD64_32: {
      /* (dest0, dest1) = (src0_lo, src1_hi) + src2_32
       * Fast path (SSBO DMA folding): when (src0_lo, src1_hi) is an even SH
       * descriptor base pair (or a previously folded SH-based SSBO pair) and
       * (dest0, dest1) is consumed exclusively by DMA address operands (and/or
       * chained ADD64_32 offsets), keep only the 32-bit byte offset in dest0
       * and feed (addr_base = sh_base, addr_off = dest0) directly to hardware
       * DMA — letting the DMA unit perform the 64+32 address addition natively.
       *
       * General fallback: lower via native 64-bit Volcanic ISA_INT U64 IADD
       * (dst0 quad-aligned % 4 == 0, s0=SH, s1=i0 via 1-dw FMOV, s2=TEMP) or
       * 32-bit carry emulation.
       */
      if (!pco_ref_is_null(instr->src[3]))
         return false;

      struct pco_volcanic_reg d0, d1, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &d0) ||
          !vmap_ref(vc, instr->dest[1], &d1) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;

      if (d0.bank == PCO_VOLCANIC_BANK_TEMP &&
          d1.bank == PCO_VOLCANIC_BANK_TEMP &&
          d1.index == d0.index + 1U &&
          (s2.bank == PCO_VOLCANIC_BANK_TEMP || s2.bank == PCO_VOLCANIC_BANK_SH ||
           s2.bank == PCO_VOLCANIC_BANK_SC) &&
          !instr->src[0].neg && !instr->src[0].abs &&
          !instr->src[2].neg && !instr->src[2].abs &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          vssbo_can_fold_add64(instr, d0.index, d1.index, 0U)) {
         bool s1_is_sh_hi =
            (s1.bank == PCO_VOLCANIC_BANK_SH && s1.index == s0.index + 1U) ||
            (s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             s1.index < ARRAY_SIZE(vc->temp_from_sh) &&
             vc->temp_from_sh[s1.index].valid &&
             vc->temp_from_sh[s1.index].sh_idx == s0.index + 1U);
         if (s0.bank == PCO_VOLCANIC_BANK_SH && (s0.index & 1U) == 0U && s1_is_sh_hi) {
            uint16_t off_idx = d0.index;
            if (s2.bank == PCO_VOLCANIC_BANK_TEMP &&
                vssbo_can_defer_off_reg(instr, d0.index, d1.index, s2.index)) {
               off_idx = s2.index;
            } else if (!(s2.bank == PCO_VOLCANIC_BANK_TEMP && s2.index == d0.index)) {
               if (!vemit_reg_copy(vc, cc, d0, s2, false, false, false))
                  return false;
            }
            vssbo_invalidate_instr_dests(vc, instr);
            vc->ssbo_addr[d0.index] = (struct vssbo_addr){
               .valid = true,
               .sh_base = s0.index,
               .off_reg = off_idx,
            };
            return true;
         }
         if (s0.bank == PCO_VOLCANIC_BANK_TEMP &&
             s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             s1.index == s0.index + 1U &&
             s0.index < ARRAY_SIZE(vc->ssbo_addr) &&
             vc->ssbo_addr[s0.index].valid) {
            uint16_t sh_base = vc->ssbo_addr[s0.index].sh_base;
            struct pco_volcanic_reg off_in =
               pco_vreg(PCO_VOLCANIC_BANK_TEMP, vc->ssbo_addr[s0.index].off_reg);
            if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, d0,
                               off_in, false, false, s2, false, false))
               return false;
            vssbo_invalidate_instr_dests(vc, instr);
            vc->ssbo_addr[d0.index] = (struct vssbo_addr){
               .valid = true,
               .sh_base = sh_base,
               .off_reg = d0.index,
            };
            return true;
         }
      }

      bool one_sh_one_temp =
         (s0.bank == PCO_VOLCANIC_BANK_SH && s2.bank == PCO_VOLCANIC_BANK_TEMP) ||
         (s0.bank == PCO_VOLCANIC_BANK_TEMP && s2.bank == PCO_VOLCANIC_BANK_SH);

      if (d0.bank == PCO_VOLCANIC_BANK_TEMP &&
          d1.bank == PCO_VOLCANIC_BANK_TEMP &&
          one_sh_one_temp &&
          (s1.bank == PCO_VOLCANIC_BANK_TEMP || s1.bank == PCO_VOLCANIC_BANK_SH ||
           s1.bank == PCO_VOLCANIC_BANK_SC) &&
          !instr->src[0].neg && !instr->src[0].abs &&
          !instr->src[2].neg && !instr->src[2].abs &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
         struct pco_volcanic_reg sh_lo =
            (s0.bank == PCO_VOLCANIC_BANK_SH) ? s0 : s2;
         struct pco_volcanic_reg tmp_off =
            (s0.bank == PCO_VOLCANIC_BANK_TEMP) ? s0 : s2;

         bool d0_quad_pair = ((d0.index & 3U) == 0U) && (d1.index == d0.index + 1U);
         bool dst_aliases_src =
            (tmp_off.index == d0.index || tmp_off.index == d1.index) ||
            (s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             (s1.index == d0.index || s1.index == d1.index));
         bool direct_dst = d0_quad_pair && !dst_aliases_src;

         struct pco_volcanic_reg dst_pair;
         struct pco_volcanic_reg r_hi = s1;
         bool can_u64 = true;

         if (direct_dst) {
            dst_pair = d0;
            if (r_hi.bank != PCO_VOLCANIC_BANK_TEMP) {
               if (!vemit_get_even_temp_pair(vc, &r_hi) ||
                   !vemit_fmov_raw(vc, cc, r_hi, s1, false, false, false))
                  return false;
            }
         } else {
            if (!vemit_get_even_temp_pair(vc, &dst_pair))
               return false;
            if (r_hi.bank != PCO_VOLCANIC_BANK_TEMP) {
               bool d1_free = (tmp_off.index != d1.index);
               bool d0_free = (tmp_off.index != d0.index);
               if (d1_free) {
                  r_hi = d1;
                  if (!vemit_fmov_raw(vc, cc, r_hi, s1, false, false, false))
                     return false;
               } else if (d0_free) {
                  r_hi = d0;
                  if (!vemit_fmov_raw(vc, cc, r_hi, s1, false, false, false))
                     return false;
               } else {
                  can_u64 = false;
               }
            }
         }

         if (can_u64) {
            if (!vemit_fmov_raw(vc, cc,
                                pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
                                tmp_off, false, false, false))
               return false;

            struct pco_volcanic_int add64 = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .sf = PCO_VOLCANIC_SF_NONE,
               .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U64,
               .dest_mask = true,
               .pred_out_en = false,
               .dst0 = dst_pair,
               .dst1 = pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0),
               .src0 = sh_lo, /* lo32/off32 in SH, U64 */
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0), /* TEMP staged via 1-dw FOP.FMOV, U32 */
               .src2 = r_hi,  /* hi32 in TEMP, U8 */
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U64,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            if (!vemit_int(vc, add64))
               return false;

            if (!direct_dst) {
               struct pco_volcanic_reg dst_hi =
                  pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(dst_pair.index + 1U));
               if (!vemit_reg_copy(vc, cc, d0, dst_pair, false, false, false) ||
                   !vemit_reg_copy(vc, cc, d1, dst_hi, false, false, false))
                  return false;
            }
            break;
         }
      }

      bool d0_direct = (d0.bank == PCO_VOLCANIC_BANK_TEMP) &&
                       !(d0.bank == s0.bank && d0.index == s0.index) &&
                       !(d0.bank == s1.bank && d0.index == s1.index) &&
                       !(d0.bank == d1.bank && d0.index == d1.index);
      struct pco_volcanic_reg lo_tmp;
      if (d0_direct) {
         lo_tmp = d0;
      } else {
         if (!vemit_get_even_temp_pair(vc, &lo_tmp))
            return false;
      }
      if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, lo_tmp,
                         s0, instr->src[0].neg, instr->src[0].abs,
                         s2, instr->src[2].neg, instr->src[2].abs))
         return false;

      if (d1.bank != PCO_VOLCANIC_BANK_NONE) {
         /* carry = (lo_tmp < s0) unsigned; lo_tmp is guaranteed TEMP. */
         if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_LESS, lo_tmp, false, false,
                                  s0, false, false))
            return false;
         if (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) {
            if (d1.bank != s1.bank || d1.index != s1.index) {
               if (!vemit_reg_copy(vc, cc, d1, s1, false, false, false))
                  return false;
            }
            if (!vemit_int_add(vc, PCO_VOLCANIC_CC_P0, PCO_VOLCANIC_INT_FMT_U32,
                               d1, d1, false, false,
                               pco_vreg(PCO_VOLCANIC_BANK_SC, 33), false, false))
               return false;
         } else {
            struct pco_volcanic_reg pair;
            if (!vemit_get_even_temp_pair(vc, &pair))
               return false;
            struct pco_volcanic_reg carry = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                                                     (uint16_t)(pair.index + 1U));
            if (!vemit_cps(vc, cc, carry, pco_vreg(PCO_VOLCANIC_BANK_SC, 33), /* 1 */
                           pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
               return false;
            if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, d1,
                               s1, false, false, carry, false, false))
               return false;
         }
      }
      if (d0.bank != PCO_VOLCANIC_BANK_NONE &&
          (d0.bank != lo_tmp.bank || d0.index != lo_tmp.index)) {
         if (!vemit_reg_copy(vc, cc, d0, lo_tmp, false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_MIN:
   case PCO_OP_MAX: {
      enum pco_tst_type_main t = pco_instr_get_tst_type_main(instr);
      struct pco_volcanic_reg dst, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1))
         return false;

      if (t == PCO_TST_TYPE_MAIN_F32) {
         enum pco_tst_op_main cmp =
            instr->op == PCO_OP_MIN ? PCO_TST_OP_MAIN_LESS : PCO_TST_OP_MAIN_GREATER;
         if (!vemit_compare_to_p0(vc, cc, t, cmp, s0, instr->src[0].neg,
                                  instr->src[0].abs, s1, instr->src[1].neg,
                                  instr->src[1].abs))
            return false;
         if (!vemit_cps(vc, cc, dst, s0, s1))
            return false;
      } else {
         enum pco_volcanic_int_fmt ifmt;
         if (!vmap_tst_type_int_fmt(t, &ifmt))
            return false;
         if (!vemit_stage_int32_src0(vc, cc, &s0) ||
             !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1))
            return false;
         struct pco_volcanic_int mm = {
            .op = instr->op == PCO_OP_MIN ? PCO_VOLCANIC_INT_IMAD64_OR_GT_OR_MIN
                                          : PCO_VOLCANIC_INT_EQ_OR_MAX,
            .alu_mode = PCO_VOLCANIC_INT_MODE_MINMAX,
            .cc = cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
            .dst_fmt = ifmt,
            .dest_mask = true,
            .pred_out_en = false,
            .dst0 = dst,
            .dst1 = pco_vreg_none(),
            .src0 = s0,
            .src1 = s1,
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src0_fmt = ifmt,
            .src1_fmt = ifmt,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src0_neg = instr->src[0].neg,
            .src0_abs = instr->src[0].abs,
            .src1_neg = instr->src[1].neg,
            .src1_abs = instr->src[1].abs,
         };
         if (!vemit_int(vc, mm))
            return false;
      }
      break;
   }

   case PCO_OP_BCMP:
   case PCO_OP_SCMP: {
      enum pco_tst_type_main t =
         instr->op == PCO_OP_SCMP ? PCO_TST_TYPE_MAIN_F32
                                  : pco_instr_get_tst_type_main(instr);
      enum pco_tst_op_main op = pco_instr_get_tst_op_main(instr);
      struct pco_volcanic_reg dst, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1))
         return false;
      if (!vemit_compare_to_p0(vc, cc, t, op, s0, instr->src[0].neg,
                               instr->src[0].abs, s1, instr->src[1].neg,
                               instr->src[1].abs))
         return false;
      struct pco_volcanic_reg tval =
         instr->op == PCO_OP_SCMP ? pco_vreg(PCO_VOLCANIC_BANK_SC, 1)  /* 1.0f */
                                  : pco_vreg(PCO_VOLCANIC_BANK_SC, 36); /* ~0u */
      if (!vemit_cps(vc, cc, dst, tval, pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
         return false;
      break;
   }

   case PCO_OP_TSTZ: {
      /* dest[0] = (src[0] == 0 ? ~0u : 0), dest[1] = p0 */
      enum pco_tst_type_main t = pco_instr_get_tst_type_main(instr);
      struct pco_volcanic_reg dst0, s0;
      if (!vmap_ref(vc, instr->dest[0], &dst0) || !vmap_ref(vc, instr->src[0], &s0))
         return false;
      if (!vemit_compare_to_p0(vc, cc, t, PCO_TST_OP_MAIN_EQUAL, s0, false, false,
                               pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false))
         return false;
      if (dst0.bank != PCO_VOLCANIC_BANK_NONE) {
         if (!vemit_cps(vc, cc, dst0, pco_vreg(PCO_VOLCANIC_BANK_SC, 36),
                        pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
            return false;
      }
      break;
   }

   case PCO_OP_BCSEL:
   case PCO_OP_CSEL: {
      /* BCSEL: src0 == 0 ? src2 : src1  |  CSEL: tst(src0, 0) ? src1 : src2 */
      struct pco_volcanic_reg dst, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;

      if (instr->op == PCO_OP_BCSEL) {
         if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_NOTEQUAL, s0, false, false,
                                  pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false))
            return false;
      } else {
         if (!vemit_compare_to_p0(vc, cc, pco_instr_get_tst_type_main(instr),
                                  pco_instr_get_tst_op_main(instr), s0, false, false,
                                  pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false))
            return false;
      }
      if (instr->src[1].neg || instr->src[1].abs) {
         struct pco_volcanic_reg t = vemit_alloc_int(vc);
         if (!vemit_reg_copy(vc, cc, t, s1, instr->src[1].neg, instr->src[1].abs, false))
            return false;
         s1 = t;
      }
      if (instr->src[2].neg || instr->src[2].abs) {
         struct pco_volcanic_reg t = vemit_alloc_int(vc);
         if (!vemit_reg_copy(vc, cc, t, s2, instr->src[2].neg, instr->src[2].abs, false))
            return false;
         s2 = t;
      }
      if (!vemit_cps(vc, cc, dst, s1, s2))
         return false;
      break;
   }

   case PCO_OP_LOGICAL: {
      /* src[1] op src[3] with optional masks (must be null for simple logical). */
      if (!pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]))
         return false;
      struct pco_volcanic_reg dst, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[1], &s0) ||
          !vmap_ref(vc, instr->src[3], &s1))
         return false;
      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1))
         return false;
      uint16_t lut16 = vmap_logiop_lut16(pco_instr_get_logiop(instr));
      struct pco_volcanic_bit b = {
         .use_lut32 = true,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .src_sel = 3,
         .lut = ((uint32_t)lut16 << 16) | lut16,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_SHIFT: {
      enum pco_shiftop sop = pco_instr_get_shiftop(instr);
      struct pco_volcanic_reg dst, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1))
         return false;

      /* Constant power-of-2 LSL -> exact ISA_INT IMUL (x * (1 << shift)). */
      if (sop == PCO_SHIFTOP_LSL) {
         uint32_t shift_imm = 0;
         bool is_const = false;
         if (pco_ref_is_imm(instr->src[1])) {
            shift_imm = pco_ref_get_imm(instr->src[1]);
            is_const = true;
         } else if (pco_ref_is_reg(instr->src[1]) &&
                    pco_ref_get_reg_class(instr->src[1]) == PCO_REG_CLASS_CONST) {
            is_const = pco_rogue_const_reg_val(instr->src[1].val, &shift_imm);
         }
         if (is_const && shift_imm < 32U) {
            const uint32_t mul_val = 1U << shift_imm;
            struct pco_volcanic_reg mul_c;
            int mul_u8_elem = -1;
            int sc32 = pco_volcanic_sc_lookup(mul_val);
            if (sc32 >= 0) {
               mul_c = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc32);
            } else {
               uint16_t u8_sc = 0U;
               uint8_t u8_el = 0U;
               if (s0.bank != PCO_VOLCANIC_BANK_SC &&
                   pco_volcanic_sc_lookup_u8(mul_val, &u8_sc, &u8_el)) {
                  mul_c = pco_vreg(PCO_VOLCANIC_BANK_SC, u8_sc);
                  mul_u8_elem = (int)u8_el;
               } else if (!vemit_const_u32(vc, mul_val, &mul_c)) {
                  return false;
               }
            }
            if (!vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                                          s0, false, false,
                                          mul_c, false, false, mul_u8_elem,
                                          false, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                          false, false))
               return false;
            break;
         }
      }

      uint8_t sh_c = 0;
      switch (sop) {
      case PCO_SHIFTOP_LSL: sh_c = 1; break;
      case PCO_SHIFTOP_SHR: sh_c = 3; break;
      case PCO_SHIFTOP_ASR_TWB:
      case PCO_SHIFTOP_ASR_PWB:
      case PCO_SHIFTOP_ASR_MTB:
      case PCO_SHIFTOP_ASR_FTB: sh_c = 4; break;
      case PCO_SHIFTOP_ROL: sh_c = 6; break;
      default: return false;
      }

      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
          !vemit_stage_src(vc, cc, bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), &s1))
         return false;

      /* Emit shipping BIT_LUT16 (0x38, BIT_NO_P0_LUT): LUT 0xcccc selects
       * in1 = src1 (value) and post-shift unit sh_c shifts by src2 (shift_amt).
       */
      struct pco_volcanic_bit b = {
         .use_lut32 = false,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .src_sel = 3,
         .lut = 0x0000ccccU,
         .sh_c = sh_c,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = s0,
         .src2 = s1,
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_UBFE:
   case PCO_OP_IBFE: {
      struct pco_volcanic_reg dst, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;
      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1) ||
          !vemit_stage_src(vc, cc, bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), &s2))
         return false;
      struct pco_volcanic_bit b = {
         .use_lut32 = true,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .src_sel = 3,
         .lut = 0x88888888U,
         .sh_c = instr->op == PCO_OP_UBFE ? 2 : 5,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = s2,
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_BFI: {
      struct pco_volcanic_reg dst, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;
      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1) ||
          !vemit_stage_src(vc, cc, bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), &s2))
         return false;
      struct pco_volcanic_bit b = {
         .use_lut32 = true,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .src_sel = 3,
         .lut = 0xd8d8d8d8U,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = s2,
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_LD: {
      /* dest[0] = ld(drc=src[0], burst_dwords=src[1], addr64=src[2]) */
      struct pco_volcanic_reg dst, addr, addr_off;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[2], &addr))
         return false;
      if (!vemit_resolve_dma_addr(vc, cc, &addr, &addr_off))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      unsigned dwords = pco_ref_get_imm(instr->src[1]);
      unsigned bytes = dwords * 4U;
      if (bytes == 0 || bytes > 2048U)
         return false;
      /* Use uncached bypass+coherent DMA (W3[27:26]=0b11) until an explicit
       * CDM MCU flush/invalidate sub-kernel is wired before stream terminate,
       * ensuring host-written SSBO inputs never hit stale MCU cache lines.
       */
      (void)pco_instr_get_mcu_cache_mode_ld(instr);
      struct pco_volcanic_dma ld = {
         .op = PCO_VOLCANIC_DMA_LD,
         .cc = cc,
         /* Volcanic hardware forbids Wait-Fence (sf=4/5) on DMA.LD: emit
          * Desched-Fence (sf=1/2, fence_set=1<<drc) with consumer fw=0.
          */
         .sf = (uint8_t)(1U + (drc & 1U)),
         .fence_set = (uint8_t)(1U << (drc & 1U)),
         .cache_bypass = true,
         .cache_coherent = true,
         .data = pco_vreg_none(),
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = dst,
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(bytes == 2048U ? 0U : bytes)),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, ld))
         return false;
      vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      break;
   }

   case PCO_OP_ST32: {
      /* st32(data=src[0], drc=src[1], burst_dwords=src[2], addr64=src[3], cov=src[4]) */
      if (!pco_ref_is_null(instr->src[4]))
         return false;
      struct pco_volcanic_reg data, addr, addr_off;
      if (!vmap_ref(vc, instr->src[0], &data) || !vmap_ref(vc, instr->src[3], &addr))
         return false;
      if (!vemit_resolve_dma_addr(vc, cc, &addr, &addr_off))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[1]);
      unsigned dwords = pco_ref_get_imm(instr->src[2]);
      unsigned bytes = dwords * 4U;
      if (bytes == 0 || bytes > 2048U)
         return false;
      /* Volcanic FW CDM completion does not flush the MCU cache; force
       * bypass+coherent DMA stores (W3[27:26]=0b11) so SSBO writes reach
       * backing memory directly for host readback until explicit CDM MCU
       * flush sub-kernels are added.
       */
      (void)pco_instr_get_mcu_cache_mode_st(instr);
      struct pco_volcanic_dma st = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = cc,
         /* Volcanic SF=4/5 sets Wait-Fence 0/1; fence_set is desched-wait (0). */
         .sf = (uint8_t)(4U + (drc & 1U)),
         .fence_set = 0U,
         .cache_bypass = true,
         .cache_coherent = true,
         .data = data,
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(bytes == 2048U ? 0U : bytes)),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, st))
         return false;
      /* Volcanic DXT-48-1536 DMA.ST shaders terminate with CTRL.END waiting on
       * the store's Wait-Fence (tracked inside vemit_dma -> func_dma_st_wait_mask).
       */
      vc->drc_wait_fence_mask |= (uint8_t)(1U << (drc & 1U));
      break;
   }

   case PCO_OP_ATOMIC: {
      /* dest[0] = atomic(drc=src[0], addr_data=src[1] -> [addr_lo, addr_hi, data]) */
      struct pco_volcanic_reg dst, addr_data, addr_off;
      enum pco_volcanic_dma_atomop aop;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[1], &addr_data) ||
          !vmap_atom_op(pco_instr_get_atom_op(instr), &aop))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      struct pco_volcanic_reg data =
         pco_vreg(addr_data.bank, (uint16_t)(addr_data.index + 2U));
      struct pco_volcanic_reg addr = addr_data;
      if (!vemit_resolve_dma_addr(vc, cc, &addr, &addr_off))
         return false;
      uint16_t bytes = (aop == PCO_VOLCANIC_ATOM_CMPXCHG) ? 8U : 4U;
      struct pco_volcanic_dma at = {
         .op = PCO_VOLCANIC_DMA_ATOM32,
         .atomop = aop,
         .cc = cc,
         /* Volcanic hardware forbids Wait-Fence (sf=4/5) on DMA.ATOM32: emit
          * Desched-Fence (sf=1/2, fence_set=1<<drc) with consumer fw=0.
          */
         .sf = (uint8_t)(1U + (drc & 1U)),
         .fence_set = (uint8_t)(1U << (drc & 1U)),
         .cache_coherent = true,
         .data = data,
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = dst,
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, bytes),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, at))
         return false;
      vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      break;
   }

   case PCO_OP_IDF: {
      struct pco_volcanic_reg addr, addr_off;
      if (!vmap_ref(vc, instr->src[1], &addr))
         return false;
      if (!vemit_resolve_dma_addr(vc, cc, &addr, &addr_off))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      struct pco_volcanic_dma idf = {
         .op = PCO_VOLCANIC_DMA_IDF,
         .cc = cc,
         /* Volcanic SF=4/5 sets Wait-Fence 0/1; fence_set is desched-wait (0). */
         .sf = (uint8_t)(4U + (drc & 1U)),
         .fence_set = 0U,
         .data = pco_vreg_none(),
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, idf))
         return false;
      vc->drc_wait_fence_mask |= (uint8_t)(1U << (drc & 1U));
      break;
   }

   case PCO_OP_MUTEX: {
      unsigned mid = pco_ref_get_imm(instr->src[0]);
      enum pco_mutex_op mop = pco_instr_get_mutex_op(instr);
      struct pco_volcanic_ctrl mtx = {
         .op = PCO_VOLCANIC_CTRL_MUTEX,
         .bcc = 1,
         .mutex_id = (uint8_t)(mid & 0xfU),
         .flag_a = (mop == PCO_MUTEX_OP_LOCK),
         .flag_b = (mop == PCO_MUTEX_OP_RELEASE_SLEEP ||
                    mop == PCO_MUTEX_OP_RELEASE_WAKEUP),
      };
      if (!vemit_ctrl(vc, mtx))
         return false;
      break;
   }

   case PCO_OP_CNDST:
   case PCO_OP_CNDEF:
   case PCO_OP_CNDSM:
   case PCO_OP_CNDLT:
   case PCO_OP_CNDEND: {
      /* Rogue PCO's pco_emc_ref() emits `cndst always emc, pco_zero, 1` to
       * initialize its explicit EMC temp register. Volcanic uses a hardware
       * execution-mask counter initialized to 0 automatically; emitting a
       * redundant 0x8000101e CNDST ALWAYS before a predicated CNDST leaves two
       * CNDSTs paired with one CNDEND.
       */
      if (instr->op == PCO_OP_CNDST &&
          pco_instr_has_cnd(instr) &&
          pco_instr_get_cnd(instr) == PCO_CND_ALWAYS &&
          pco_ref_is_reg(instr->src[0]) &&
          pco_ref_get_reg_class(instr->src[0]) == PCO_REG_CLASS_CONST)
         break;

      enum pco_volcanic_cond_op cop =
         instr->op == PCO_OP_CNDST ? PCO_VOLCANIC_COND_CNDST :
         instr->op == PCO_OP_CNDEF ? PCO_VOLCANIC_COND_CNDEF :
         instr->op == PCO_OP_CNDSM ? PCO_VOLCANIC_COND_CNDSM :
         instr->op == PCO_OP_CNDLT ? PCO_VOLCANIC_COND_CNDLT :
                                     PCO_VOLCANIC_COND_CNDEND;
      uint16_t emc_adj =
         (instr->op != PCO_OP_CNDSM && pco_ref_is_imm(instr->src[1]))
            ? (uint16_t)pco_ref_get_imm(instr->src[1])
            : 0U;
      if (emc_adj > 6U)
         return false;
      /* Volcanic ISA_COND cc2 ({W0[14], W0[6]}) encodes both predicate select
       * and polarity: 0=ALWAYS, 1=P0_TRUE (p0), 2=NEVER, 3=P0_FALSE (!p0).
       * W0[16] (neg0) is a separate CNDST flag (1 on CNDST, 0 on CNDEND).
       */
      bool neg0 = (cop == PCO_VOLCANIC_COND_CNDST);
      uint8_t cc2 = 0;
      if (pco_instr_has_cnd(instr)) {
         switch (pco_instr_get_cnd(instr)) {
         case PCO_CND_ALWAYS:   cc2 = 0; break;
         case PCO_CND_P0_TRUE:  cc2 = 1; break;
         case PCO_CND_NEVER:    cc2 = 2; break;
         case PCO_CND_P0_FALSE: cc2 = 3; break;
         default:               return false;
         }
      }
      /* Never leak a prior block's pending fence_wait onto a CNDEND/CNDEF join. */
      if (cop == PCO_VOLCANIC_COND_CNDEND || cop == PCO_VOLCANIC_COND_CNDEF) {
         if (vc->active_wf != 0U) {
            if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
                   .op = PCO_VOLCANIC_CTRL_NOP,
                }))
               return false;
         }
      }
      struct pco_volcanic_cond c = {
         .op = cop,
         .cc = cc,
         .cc2 = cc2,
         .sf = 4, /* hardware default */
         .p0 = (uint8_t)emc_adj,
         .p1 = 0,
         .neg0 = neg0,
         .adj = 0,
      };
      if (!vemit_cond(vc, c))
         return false;
      break;
   }

   case PCO_OP_BR:
   case PCO_OP_BR_NEXT:
   case PCO_OP_BR_SKIP_NEXT: {
      uint8_t bcc = 0;
      if (pco_instr_has_branch_cnd(instr)) {
         switch (pco_instr_get_branch_cnd(instr)) {
         case PCO_BRANCH_CND_ALLINST:
            bcc = 2;
            break;
         case PCO_BRANCH_CND_ANYINST:
            bcc = 1;
            break;
         case PCO_BRANCH_CND_EXEC_COND:
            if (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)
               bcc = 0;
            else if (cc == PCO_VOLCANIC_CC_P0)
               bcc = 1;
            else
               return false; /* !p0 branch BCC encoding is [OPEN] */
            break;
         default:
            return false;
         }
      }
      bool link = pco_instr_has_link(instr) && pco_instr_get_link(instr);
      uint8_t fw = vemit_consume_wait(vc);
      struct vbr_patch patch = {
         .br_dword = vemit_cur_dword(vc),
         .instr = instr,
         .bcc = bcc,
         .link = link,
         .fence_wait = fw,
         .kind = instr->op == PCO_OP_BR           ? VBR_TARGET_CF_NODE :
                 instr->op == PCO_OP_BR_NEXT      ? VBR_TARGET_NEXT_INSTR :
                                                    VBR_TARGET_SKIP_NEXT_INSTR,
      };
      util_dynarray_append(&vc->br_patches, patch);
      /* Reserve 2 dwords so any signed 30-bit relative offset patches in-place. */
      if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
             .op = PCO_VOLCANIC_CTRL_BR,
             .bcc = bcc,
             .link = link,
             .fence_wait = fw,
             .imm = 0,
             .min_words = 2,
          }))
         return false;
      break;
   }

   case PCO_OP_UVSW_WRITE:
   case PCO_OP_UVSW_EMIT:
   case PCO_OP_UVSW_ENDTASK:
   case PCO_OP_UVSW_EMIT_ENDTASK:
   case PCO_OP_UVSW_WRITE_EMIT_ENDTASK: {
      enum pco_volcanic_emi_op eop =
         instr->op == PCO_OP_UVSW_WRITE              ? PCO_VOLCANIC_EMI_UVSW_WRITE :
         instr->op == PCO_OP_UVSW_EMIT               ? PCO_VOLCANIC_EMI_UVSW_EMIT :
         instr->op == PCO_OP_UVSW_ENDTASK            ? PCO_VOLCANIC_EMI_UVSW_ENDTASK :
         instr->op == PCO_OP_UVSW_EMIT_ENDTASK       ? PCO_VOLCANIC_EMI_UVSW_EMIT_ENDTASK :
                                                       PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK;
      bool has_write = (instr->op == PCO_OP_UVSW_WRITE ||
                        instr->op == PCO_OP_UVSW_WRITE_EMIT_ENDTASK);
      struct pco_volcanic_reg val = pco_vreg_none();
      uint16_t slot = 0;
      if (has_write) {
         if (!vmap_ref(vc, instr->src[0], &val))
            return false;
         slot = (uint16_t)pco_ref_get_imm(instr->src[1]);
      }
      for (unsigned r = 0; r < rpt; ++r) {
         struct pco_volcanic_reg v =
            has_write && val.bank != PCO_VOLCANIC_BANK_SC && val.bank != PCO_VOLCANIC_BANK_SLOT
               ? pco_vreg(val.bank, (uint16_t)(val.index + r))
               : val;
         if (has_write &&
             !vemit_stage_src(vc, cc, emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), &v))
            return false;
         struct pco_volcanic_emi e = {
            .op = eop,
            .cc = cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .src0 = has_write ? pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(slot + r))
                              : pco_vreg_none(),
            .src1 = v,
            .dst = pco_vreg_none(),
         };
         if (!vemit_emi(vc, e))
            return false;
      }
      break;
   }

   case PCO_OP_FITR:
   case PCO_OP_FITRP: {
      bool persp = (instr->op == PCO_OP_FITRP);
      struct pco_volcanic_reg dst, csrc, wcf = pco_vreg_none();
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[1], &csrc))
         return false;
      if (persp && !vmap_ref(vc, instr->src[2], &wcf))
         return false;
      if (csrc.bank != PCO_VOLCANIC_BANK_CF ||
          (persp && wcf.bank != PCO_VOLCANIC_BANK_CF))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      unsigned cnt = pco_ref_get_imm(instr->src[persp ? 3 : 2]);
      struct pco_volcanic_itr it = {
         .cc = cc,
         .sf = (drc & 1U) ? PCO_VOLCANIC_SF_1 : PCO_VOLCANIC_SF_0,
         .fence_set = 0U,
         .persp_mode = persp ? 1 : 0,
         .sat = pco_instr_get_sat(instr),
         .itr_mode = (uint8_t)pco_instr_get_itr_mode(instr),
         .count = (uint8_t)cnt,
         .coeff_src = pco_vreg(PCO_VOLCANIC_BANK_CF, (uint16_t)(csrc.index / 3U)),
         .coeff_idx = pco_vreg_none(),
         .w_coeff = persp ? pco_vreg(PCO_VOLCANIC_BANK_CF, (uint16_t)(wcf.index / 3U))
                          : pco_vreg_none(),
         .w_idx = pco_vreg_none(),
         .dst = dst,
         .sample_mask = pco_vreg_none(),
         .fsc = pco_vreg_none(),
      };
      if (!vemit_itr(vc, it))
         return false;
      vc->drc_wait_fence_mask |= (uint8_t)(1U << (drc & 1U));
      break;
   }

   case PCO_OP_SAVMSK: {
      /* Volcanic lowers SAVMSK to reading coverage mask special registers sr54/sr55. */
      if (!pco_ref_is_null(instr->dest[0])) {
         struct pco_volcanic_reg d0;
         if (!vmap_ref(vc, instr->dest[0], &d0) ||
             !vemit_reg_copy(vc, cc, d0,
                             pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_COV_MASK0),
                             false, false, false))
            return false;
      }
      if (instr->num_dests > 1 && !pco_ref_is_null(instr->dest[1])) {
         struct pco_volcanic_reg d1;
         if (!vmap_ref(vc, instr->dest[1], &d1) ||
             !vemit_reg_copy(vc, cc, d1,
                             pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_COV_MASK1),
                             false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_EMITPIX: {
      struct pco_volcanic_psb_wr wr = {
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .wr_mode = 1,
         .end_flag = true,
         .fmt_src0 = 2,
         .fmt_src1 = 2,
         .write_mask = 1,
         .src0 = pco_vreg_none(),
         .src1 = pco_vreg_none(),
         .pout = 0,
      };
      if (!vemit_psb_wr(vc, wr))
         return false;
      break;
   }

   case PCO_OP_FLUSH_P0:
      /* Volcanic predicates require no separate pipeline flush instruction. */
      break;

   default:
      /* Fail closed on any op outside the verified Volcanic subset
       * (e.g. [OPEN] BIT cnt_op CBS/FTB, SMP control flag permutations,
       * ISPFEEDBACK sub-op matrix, etc.).
       */
      mesa_loge("pco-volcanic: unsupported PCO op '%s' (failing closed)",
                pco_op_info[instr->op].str);
      return false;
   }

   vssbo_invalidate_instr_dests(vc, instr);

   if (has_end) {
      uint8_t end_fw = vemit_consume_wait(vc) | vc->func_dma_st_wait_mask;
      if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
             .op = PCO_VOLCANIC_CTRL_END,
             .fence_wait = end_fw & 0x3U,
          }))
         return false;
   }

   return true;
}


static bool vfind_offset(const struct util_dynarray *arr,
                         const void *ptr,
                         uint32_t *out)
{
   util_dynarray_foreach (arr, struct vnode_offset, e) {
      if (e->ptr == ptr) {
         *out = e->dword_offset;
         return true;
      }
   }
   return false;
}

static bool vpatch_branches(struct vemit_ctx *vc)
{
   uint32_t *buf = (uint32_t *)vc->dwords.data;
   unsigned num_dwords = vemit_cur_dword(vc);

   util_dynarray_foreach (&vc->br_patches, struct vbr_patch, p) {
      uint32_t target_dword = 0;
      if (p->kind == VBR_TARGET_CF_NODE) {
         const pco_cf_node *target = p->instr->target_cf_node;
         if (!target)
            return false;
         const pco_block *tb = NULL;
         if (target->type == PCO_CF_NODE_TYPE_BLOCK) {
            tb = pco_cf_node_as_block(target);
         } else if (target->type == PCO_CF_NODE_TYPE_FUNC) {
            tb = pco_func_first_block(pco_cf_node_as_func(target));
         } else {
            return false;
         }
         if (!tb || !vfind_offset(&vc->block_offsets, tb, &target_dword))
            return false;
      } else {
         pco_instr *next = pco_next_instr((pco_instr *)p->instr);
         if (p->kind == VBR_TARGET_SKIP_NEXT_INSTR && next)
            next = pco_next_instr(next);
         if (next) {
            if (!vfind_offset(&vc->instr_offsets, next, &target_dword))
               return false;
         } else {
            target_dword = num_dwords;
         }
      }

      int32_t rel = (int32_t)target_dword - (int32_t)p->br_dword;
      if (rel < -(1 << 29) || rel >= (1 << 29))
         return false;

      uint32_t w[4];
      unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
         .op = PCO_VOLCANIC_CTRL_BR,
         .bcc = p->bcc,
         .link = p->link,
         .fence_wait = p->fence_wait,
         .imm = (uint32_t)rel & 0x3fffffffU,
         .min_words = 2,
      }, w);
      if (len != 2 || p->br_dword + 2U > num_dwords)
         return false;

      buf[p->br_dword] = w[0];
      buf[p->br_dword + 1U] = w[1];
   }

   return true;
}


bool pco_encode_volcanic_shader(pco_ctx *ctx, pco_shader *shader)
{
   assert(!shader->is_grouped);

   void *mem_ctx = ralloc_context(NULL);
   struct vemit_ctx vc = {
      .pco_ctx = ctx,
      .shader = shader,
      .mem_ctx = mem_ctx,
      .even_temp_scratch = UINT16_MAX,
   };
   util_dynarray_init(&vc.dwords, mem_ctx);
   util_dynarray_init(&vc.br_patches, mem_ctx);
   util_dynarray_init(&vc.block_offsets, mem_ctx);
   util_dynarray_init(&vc.instr_offsets, mem_ctx);

   bool ok = true;
   pco_foreach_func_in_shader (func, shader) {
      vc.func_dma_st_wait_mask = 0;
      vc.drc_wait_fence_mask = 0;

      /* Align subsequent functions to 16B (4 dwords) via CTRL.NOP. */
      unsigned rem = vemit_cur_dword(&vc) & 3U;
      if (rem != 0) {
         unsigned pad = 4U - rem;
         ok = vemit_ctrl(&vc, (struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_NOP,
            .min_words = (uint8_t)pad,
         });
         if (!ok)
            break;
      }

      unsigned byte_off = vemit_cur_dword(&vc) * sizeof(uint32_t);
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         shader->data.common.preamble_offset = byte_off;
      else if (func->type == PCO_FUNC_TYPE_ENTRYPOINT)
         shader->data.common.entry_offset = byte_off;
      func->enc_offset = byte_off;

      pco_foreach_block_in_func (block, func) {
         memset(vc.ssbo_addr, 0, sizeof(vc.ssbo_addr));
         memset(vc.temp_from_sh, 0, sizeof(vc.temp_from_sh));
         struct vnode_offset boff = {
            .ptr = block,
            .dword_offset = vemit_cur_dword(&vc),
         };
         util_dynarray_append(&vc.block_offsets, boff);

         pco_foreach_instr_in_block (instr, block) {
            if (!vemit_pco_instr(&vc, instr)) {
               ok = false;
               break;
            }
         }
         if (!ok)
            break;

         /* Flush any trailing Wait-Fence inside its originating block via
          * CTRL.NOP so fence_wait never leaks across a branch join onto a
          * subsequent block's CNDEND/CNDEF.
          */
         if (vc.active_wf != 0U) {
            if (!vemit_ctrl(&vc, (struct pco_volcanic_ctrl){
                   .op = PCO_VOLCANIC_CTRL_NOP,
                })) {
               ok = false;
               break;
            }
         }
      }
      if (!ok)
         break;

      /* Ensure every function terminates with CTRL.END (0x8000031c + wait). */
      unsigned n = vemit_cur_dword(&vc);
      bool has_term = false;
      if (n > 0) {
         struct pco_volcanic_ctrl last_c;
         /* Check if the final single-dword packet is CTRL.END. */
         if (pco_volcanic_decode_ctrl((const uint32_t *)vc.dwords.data + (n - 1U),
                                      1U, &last_c, NULL) &&
             last_c.op == PCO_VOLCANIC_CTRL_END) {
            has_term = true;
         }
      }
      if (!has_term) {
         uint8_t end_fw =
            vc.active_wf ? vemit_consume_wait(&vc) : vc.func_dma_st_wait_mask;
         ok = vemit_ctrl(&vc, (struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_END,
            .fence_wait = end_fw & 0x3U,
         });
         if (!ok)
            break;
      }
   }

   if (ok && !vc.failed)
      ok = vpatch_branches(&vc);

   if (ok && !vc.failed && vc.dwords.size > 0) {
      void *dst = util_dynarray_grow_bytes(&shader->binary, 1, vc.dwords.size);
      memcpy(dst, vc.dwords.data, vc.dwords.size);
   } else {
      ok = false;
   }

   ralloc_free(mem_ctx);
   return ok;
}
