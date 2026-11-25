/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_formats.h"
#include "volcanic/pvr_volcanic_csb.h"

int main(void)
{
   /* 1. Volcanic CDM compute kernel packing (128 instances/task in 7-bit field). */
   const struct pvr_volcanic_cdm_kernel_info kinfo = {
      .indirect_present = false,
      .usc_unified_size = 16U,
      .pds_temp_size = 4U,
      .pds_data_size = 8U,
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS,
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x1000)),
      .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x2000)),
      .workgroup_x = 16U,
      .workgroup_y = 8U,
      .workgroup_z = 2U,
      .max_instances = 128U,
      .workgroup_size_x = 128U,
      .workgroup_size_y = 4U,
      .workgroup_size_z = 1U,
   };
   uint32_t cdm_dwords[8] = { 0 };
   pvr_volcanic_pack_cdm_kernel(&kinfo, cdm_dwords);

   struct VOLCANIC_CDMCTRL_KERNEL0 k0 =
      pvr_csb_unpack(&cdm_dwords[0], CDMCTRL_KERNEL0);
   struct VOLCANIC_CDMCTRL_KERNEL1 k1 =
      pvr_csb_unpack(&cdm_dwords[1], CDMCTRL_KERNEL1);
   struct VOLCANIC_CDMCTRL_KERNEL2 k2 =
      pvr_csb_unpack(&cdm_dwords[2], CDMCTRL_KERNEL2);
   struct VOLCANIC_CDMCTRL_KERNEL8 k8 =
      pvr_csb_unpack(&cdm_dwords[6], CDMCTRL_KERNEL8);
   struct VOLCANIC_CDMCTRL_KERNEL9 k9 =
      pvr_csb_unpack(&cdm_dwords[7], CDMCTRL_KERNEL9);

   assert(k0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL);
   assert(k0.usc_unified_size == 16U);
   assert(k0.pds_temp_size == 4U);
   assert(k0.pds_data_size == 8U);
   assert(k1.data_addr.addr == UINT64_C(0x1000));
   assert(k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_PDS);
   assert(k2.code_addr.addr == UINT64_C(0x2000));
   assert(k8.max_instances == 127U); /* 128 instances encoded as max - 1 */
   assert(k9.workgroup_size_x == 127U);
   assert(k9.workgroup_size_y == 3U);
   assert(k9.workgroup_size_z == 0U);

   /* 2. Volcanic CDM stream link & terminate round-trip (40-bit VA). */
   const pvr_dev_addr_t link_addr = PVR_DEV_ADDR(UINT64_C(0x8000012340));
   uint32_t link_dwords[2] = { 0 };
   pvr_volcanic_pack_cdm_stream_link(link_addr, link_dwords);

   struct VOLCANIC_CDMCTRL_STREAM_LINK0 l0 =
      pvr_csb_unpack(&link_dwords[0], CDMCTRL_STREAM_LINK0);
   struct VOLCANIC_CDMCTRL_STREAM_LINK1 l1 =
      pvr_csb_unpack(&link_dwords[1], CDMCTRL_STREAM_LINK1);
   assert(l0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_LINK);
   assert((l0.link_addrmsb.addr | l1.link_addrlsb.addr) == link_addr.addr);

   uint32_t term_word = pvr_volcanic_pack_cdm_terminate();
   struct VOLCANIC_CDMCTRL_STREAM_TERMINATE term =
      pvr_csb_unpack(&term_word, CDMCTRL_STREAM_TERMINATE);
   assert(term.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_TERMINATE);

   /* 3. Volcanic TEXSTATE image & sampler packing. */
   const struct pvr_volcanic_tex_image_info tinfo = {
      .width = 1080U,
      .height = 2424U,
      .depth = 1U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_2D,
      .num_mip_levels = 1U,
      .baselevel = 0U,
      .mipmaps_present = false,
      .texaddr = PVR_DEV_ADDR(UINT64_C(0x8000040000)),
   };
   uint64_t tex_words[3] = { 0 };
   pvr_volcanic_pack_tex_image_words(&tinfo, tex_words);

   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 w0 =
      pvr_csb_unpack(&tex_words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 w1 =
      pvr_csb_unpack(&tex_words[1], TEXSTATE_IMAGE_WORD1);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 w2 =
      pvr_csb_unpack(&tex_words[2], TEXSTATE_IMAGE_WORD2);

   assert(w0.width == 1079U && w0.height == 2423U);
   assert(w0.texformat == VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8);
   assert(w0.textype == VOLCANIC_TEXSTATE_TEXTYPE_2D);
   assert(w1.texaddr.addr == UINT64_C(0x8000040000));
   assert(w2.num_mip_levels == 1U);

   uint64_t smp_word = pvr_volcanic_pack_tex_sampler_point_clamp(true);
   struct VOLCANIC_TEXSTATE_SAMPLER_WORD0 smp =
      pvr_csb_unpack(&smp_word, TEXSTATE_SAMPLER_WORD0);
   assert(smp.addrmode_u == VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE);
   assert(smp.non_normalized_coords);

   /* 4. Volcanic PBESTATE, IPF (32x32 tile define), and format table. */
   uint32_t pbe_word =
      pvr_volcanic_pack_pbe_state_word0(PVR_DEV_ADDR(UINT64_C(0x100000)));
   struct VOLCANIC_PBESTATE_STATE_WORD0 pbe =
      pvr_csb_unpack(&pbe_word, PBESTATE_STATE_WORD0);
   assert(pbe.address_low.addr == UINT64_C(0x100000));

   assert(VOLCANIC_IPF_TILE_SIZE_PIXELS == 32U);
   uint32_t ipf_word =
      pvr_volcanic_pack_ipf_stream_link(PVR_DEV_ADDR(UINT64_C(0x8000)));
   struct VOLCANIC_IPF_CONTROL_STREAM ipf =
      pvr_csb_unpack(&ipf_word, IPF_CONTROL_STREAM);
   assert(ipf.cs_type == VOLCANIC_IPF_CS_TYPE_LINK);
   assert(ipf.cs_link.addr == UINT64_C(0x8000));

   struct pvr_format_table table = pvr_volcanic_get_format_table();
   assert(table.count > PIPE_FORMAT_R8G8B8A8_UNORM);
   assert(table.formats[PIPE_FORMAT_R8G8B8A8_UNORM].tex_format ==
          VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8);
   assert(table.formats[PIPE_FORMAT_ETC2_RGB8].tex_format ==
          VOLCANIC_TEXSTATE_FORMAT_ETC2_RGB);

   printf("PASS: pvr_volcanic_csbgen (CDM/TEXSTATE/PBESTATE/IPF/formats)\n");
   return 0;
}
