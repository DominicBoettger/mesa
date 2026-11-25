/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_device_info.h"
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

   /* 3. Volcanic TEXSTATE image (twiddled + linear stride) & sampler packing. */
   const struct pvr_volcanic_tex_image_info tinfo = {
      .width = 1080U,
      .height = 2424U,
      .depth = 1U,
      .stride = 1088U,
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

   uint64_t stride_words[3] = { 0 };
   pvr_volcanic_pack_tex_stride_image_words(&tinfo, stride_words);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 sw0 =
      pvr_csb_unpack(&stride_words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_STRIDE_IMAGE_WORD1 sw1 =
      pvr_csb_unpack(&stride_words[1], TEXSTATE_STRIDE_IMAGE_WORD1);
   assert(sw0.textype == VOLCANIC_TEXSTATE_TEXTYPE_STRIDE);
   assert(sw1.stride == 1087U);
   assert(sw1.texaddr.addr == UINT64_C(0x8000040000));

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

   /* 5. Verified Volcanic CR offsets & bitfields (Stage G1 pvr_volcanic_defs.h). */
   assert(VOLCANIC_CR_CORE_ID_OFFSET == 0x0020U);
   assert(VOLCANIC_CR_SPU_ENABLE_OFFSET == 0x0050U);
   assert(VOLCANIC_CR_IRQ_OS0_EVENT_STATUS_OFFSET == 0x0BD0U);
   assert(VOLCANIC_CR_IRQ_OS0_EVENT_CLEAR_OFFSET == 0x0BD8U);
   assert(VOLCANIC_CR_FWCORE_ADDR_REMAP_CONFIG0_OFFSET == 0x7020U);
   assert(VOLCANIC_CR_FWCORE_BOOT_OFFSET == 0x70C0U);
   assert(VOLCANIC_CR_JONES_IDLE_OFFSET == 0x8328U);
   assert(VOLCANIC_CR_MMU_CBASE_MAPPING_OFFSET == 0xE148U);

   uint64_t core_id = pvr_volcanic_pack_cr_core_id(71U, 2U, 2448U, 1212U);
   assert(core_id == UINT64_C(0x00470002099004bc));

   uint32_t cbase =
      pvr_volcanic_pack_cr_mmu_cbase_mapping(PVR_DEV_ADDR(UINT64_C(0xbc000000)));
   struct VOLCANIC_CR_MMU_CBASE_MAPPING cbase_u =
      pvr_csb_unpack(&cbase, CR_MMU_CBASE_MAPPING);
   assert(cbase_u.addr.addr == UINT64_C(0xbc000000));

   uint32_t te_screen = pvr_volcanic_pack_cr_te_screen(34U, 76U);
   struct VOLCANIC_CR_TE_SCREEN te_u = pvr_csb_unpack(&te_screen, CR_TE_SCREEN);
   assert(te_u.xmax == 34U && te_u.ymax == 76U);

   uint32_t ppp_screen = pvr_volcanic_pack_cr_ppp_screen(1080U, 2424U);
   struct VOLCANIC_CR_PPP_SCREEN ppp_u =
      pvr_csb_unpack(&ppp_screen, CR_PPP_SCREEN);
   assert(ppp_u.pixxmax == 1080U && ppp_u.pixymax == 2424U);

   uint32_t mtile = pvr_volcanic_pack_cr_isp_mtile_size(16U, 24U);
   struct VOLCANIC_CR_ISP_MTILE_SIZE mtile_u =
      pvr_csb_unpack(&mtile, CR_ISP_MTILE_SIZE);
   assert(mtile_u.x == 16U && mtile_u.y == 24U);

   /* 6. Verified Volcanic KMD_STREAM compute submit stream round-trip. */
   struct pvr_device_info dev_info = { 0 };
   assert(pvr_device_info_init(&dev_info, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0);

   const struct pvr_volcanic_kmd_compute_stream_info kmd_info = {
      .border_color_table_addr = PVR_DEV_ADDR(UINT64_C(0x8000001000)),
      .cdm_ctrl_stream_base = PVR_DEV_ADDR(UINT64_C(0x8000020000)),
      .cdm_context_state_base = PVR_DEV_ADDR(UINT64_C(0x8000030000)),
      .cdm_resume_pds1 = 0x1234U,
      .compute_cluster_mask = 0x3FU,
      .force_linear_morton = true,
   };
   uint8_t kmd_buf[128] = { 0 };
   uint32_t kmd_len = pvr_volcanic_pack_kmd_compute_stream(&dev_info,
                                                           &kmd_info,
                                                           kmd_buf,
                                                           sizeof(kmd_buf));
   assert(kmd_len >= 36U && kmd_len <= sizeof(kmd_buf));

   struct VOLCANIC_KMD_STREAM_HDR hdr =
      pvr_csb_unpack((uint64_t *)&kmd_buf[0], KMD_STREAM_HDR);
   struct VOLCANIC_CR_TPU_BORDER_COLOUR_TABLE_CDM bct =
      pvr_csb_unpack((uint64_t *)&kmd_buf[8], CR_TPU_BORDER_COLOUR_TABLE_CDM);
   struct VOLCANIC_CR_CDM_CTRL_STREAM_BASE cs_base =
      pvr_csb_unpack((uint64_t *)&kmd_buf[16], CR_CDM_CTRL_STREAM_BASE);
   struct VOLCANIC_CR_CDM_CONTEXT_STATE_BASE ctx_base =
      pvr_csb_unpack((uint64_t *)&kmd_buf[24], CR_CDM_CONTEXT_STATE_BASE);

   assert(hdr.length == kmd_len);
   assert(bct.border_colour_table_address.addr == UINT64_C(0x8000001000));
   assert(cs_base.addr.addr == UINT64_C(0x8000020000));
   assert(ctx_base.addr.addr == UINT64_C(0x8000030000));

   printf("PASS: pvr_volcanic_csbgen (CDM/CR/KMD_STREAM/TEXSTATE/PBESTATE/IPF/formats)\n");
   return 0;
}
