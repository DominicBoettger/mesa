/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_volcanic_csb.h"

#include <assert.h>
#include <string.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"

void pvr_volcanic_pack_cdm_kernel(
   const struct pvr_volcanic_cdm_kernel_info *info,
   uint32_t dwords_out[static 8])
{
   assert(info->max_instances > 0U &&
          info->max_instances <= VOLCANIC_MAX_INSTANCES_PER_TASK);

   pvr_csb_pack (&dwords_out[0], CDMCTRL_KERNEL0, k0) {
      k0.block_type = VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL;
      k0.indirect_present = info->indirect_present;
      k0.usc_unified_size = info->usc_unified_size;
      k0.pds_temp_size = info->pds_temp_size;
      k0.pds_data_size = info->pds_data_size;
      k0.usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY;
   }

   pvr_csb_pack (&dwords_out[1], CDMCTRL_KERNEL1, k1) {
      k1.data_addr = info->pds_data_addr;
      k1.sd_type = info->sd_type;
   }

   pvr_csb_pack (&dwords_out[2], CDMCTRL_KERNEL2, k2) {
      k2.code_addr = info->pds_code_addr;
   }

   pvr_csb_pack (&dwords_out[3], CDMCTRL_KERNEL3, k3) {
      k3.workgroup_x = info->workgroup_x;
   }

   pvr_csb_pack (&dwords_out[4], CDMCTRL_KERNEL4, k4) {
      k4.workgroup_y = info->workgroup_y;
   }

   pvr_csb_pack (&dwords_out[5], CDMCTRL_KERNEL5, k5) {
      k5.workgroup_z = info->workgroup_z;
   }

   pvr_csb_pack (&dwords_out[6], CDMCTRL_KERNEL8, k8) {
      k8.max_instances = info->max_instances - 1U;
   }

   pvr_csb_pack (&dwords_out[7], CDMCTRL_KERNEL9, k9) {
      k9.workgroup_size_x = info->workgroup_size_x - 1U;
      k9.workgroup_size_y = info->workgroup_size_y - 1U;
      k9.workgroup_size_z = info->workgroup_size_z - 1U;
   }
}

void pvr_volcanic_pack_cdm_stream_link(pvr_dev_addr_t target_addr,
                                       uint32_t dwords_out[static 2])
{
   pvr_csb_pack (&dwords_out[0], CDMCTRL_STREAM_LINK0, link0) {
      link0.block_type = VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_LINK;
      link0.link_addrmsb = target_addr;
   }

   pvr_csb_pack (&dwords_out[1], CDMCTRL_STREAM_LINK1, link1) {
      link1.link_addrlsb = target_addr;
   }
}

uint32_t pvr_volcanic_pack_cdm_terminate(void)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CDMCTRL_STREAM_TERMINATE, term) {
      term.block_type = VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_TERMINATE;
   }

   return word;
}

void pvr_volcanic_pack_tex_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 3])
{
   assert(info->width > 0U && info->height > 0U);

   pvr_csb_pack (&words_out[0], TEXSTATE_IMAGE_WORD0, w0) {
      w0.width = info->width - 1U;
      w0.height = info->height - 1U;
      w0.texformat = info->texformat;
      w0.textype = info->textype;
      w0.swiz0 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0;
      w0.swiz1 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_1;
      w0.swiz2 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_2;
      w0.swiz3 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_3;
   }

   pvr_csb_pack (&words_out[1], TEXSTATE_IMAGE_WORD1, w1) {
      w1.mipmaps_present = info->mipmaps_present;
      w1.depth = info->depth > 0U ? info->depth - 1U : 0U;
      w1.texaddr = info->texaddr;
   }

   pvr_csb_pack (&words_out[2], TEXSTATE_IMAGE_WORD2, w2) {
      w2.num_mip_levels = info->num_mip_levels;
      w2.twocomp_gamma = VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_OFF;
      w2.baselevel = info->baselevel;
   }
}

void pvr_volcanic_pack_tex_stride_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 3])
{
   assert(info->width > 0U && info->height > 0U);
   assert(info->stride > 0U);

   pvr_csb_pack (&words_out[0], TEXSTATE_IMAGE_WORD0, w0) {
      w0.width = info->width - 1U;
      w0.height = info->height - 1U;
      w0.texformat = info->texformat;
      w0.textype = VOLCANIC_TEXSTATE_TEXTYPE_STRIDE;
      w0.swiz0 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0;
      w0.swiz1 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_1;
      w0.swiz2 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_2;
      w0.swiz3 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_3;
   }

   pvr_csb_pack (&words_out[1], TEXSTATE_STRIDE_IMAGE_WORD1, w1) {
      w1.mipmaps_present = info->mipmaps_present;
      w1.stride = info->stride - 1U;
      w1.texaddr = info->texaddr;
   }

   pvr_csb_pack (&words_out[2], TEXSTATE_IMAGE_WORD2, w2) {
      w2.num_mip_levels = info->num_mip_levels;
      w2.twocomp_gamma = VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_OFF;
      w2.baselevel = info->baselevel;
   }
}

uint64_t pvr_volcanic_pack_tex_sampler_point_clamp(bool non_normalized_coords)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, TEXSTATE_SAMPLER_WORD0, sampler) {
      sampler.addrmode_u = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_v = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_w = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.magfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.minfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_DISABLED;
      sampler.dadjust = VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT;
      sampler.non_normalized_coords = non_normalized_coords;
   }

   return word;
}

uint32_t pvr_volcanic_pack_pbe_state_word0(pvr_dev_addr_t surface_addr)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, PBESTATE_STATE_WORD0, state) {
      state.address_low = surface_addr;
   }

   return word;
}

uint32_t pvr_volcanic_pack_ipf_stream_link(pvr_dev_addr_t next_ctrl_addr)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, IPF_CONTROL_STREAM, ctrl) {
      ctrl.cs_type = VOLCANIC_IPF_CS_TYPE_LINK;
      ctrl.cs_link = next_ctrl_addr;
   }

   return word;
}

uint32_t pvr_volcanic_pack_kmd_compute_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_compute_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity)
{
   uint32_t *stream_ptr = (uint32_t *)stream_out;
   uint32_t *stream_len_ptr = stream_ptr;
   uint32_t stream_len;

   assert(stream_capacity >= 64U);
   memset(stream_out, 0, stream_capacity);

   /* Reserve space for 64-bit KMD_STREAM_HDR. */
   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_TPU_BORDER_COLOUR_TABLE_CDM, v) {
      v.border_colour_table_address = info->border_color_table_addr;
   }
   stream_ptr += pvr_cmd_length(CR_TPU_BORDER_COLOUR_TABLE_CDM);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_CDM_CTRL_STREAM_BASE, v) {
      v.addr = info->cdm_ctrl_stream_base;
   }
   stream_ptr += pvr_cmd_length(CR_CDM_CTRL_STREAM_BASE);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_CDM_CONTEXT_STATE_BASE, v) {
      v.addr = info->cdm_context_state_base;
   }
   stream_ptr += pvr_cmd_length(CR_CDM_CONTEXT_STATE_BASE);

   *stream_ptr++ = info->cdm_resume_pds1;

   if (PVR_HAS_FEATURE(dev_info, compute_morton_capable)) {
      pvr_csb_pack (stream_ptr, CR_CDM_ITEM, v) {
         v.mode = info->force_linear_morton
                     ? VOLCANIC_CR_CDM_ITEM_MODE_FORCE_LINEAR
                     : VOLCANIC_CR_CDM_ITEM_MODE_2D_MORTON;
      }
      stream_ptr += pvr_cmd_length(CR_CDM_ITEM);
   }

   if (PVR_HAS_FEATURE(dev_info, cluster_grouping)) {
      pvr_csb_pack (stream_ptr, CR_COMPUTE_CLUSTER, v) {
         v.mask = info->compute_cluster_mask;
      }
      stream_ptr += pvr_cmd_length(CR_COMPUTE_CLUSTER);
   }

   stream_len = (uint32_t)((uint8_t *)stream_ptr - stream_out);
   assert(stream_len <= stream_capacity);

   pvr_csb_pack ((uint64_t *)stream_len_ptr, KMD_STREAM_HDR, hdr) {
      hdr.length = stream_len;
   }

   return stream_len;
}

uint64_t pvr_volcanic_pack_cr_core_id(uint16_t b,
                                      uint16_t v,
                                      uint16_t n,
                                      uint16_t c)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, CR_CORE_ID, id) {
      id.branch_id = b;
      id.version_id = v;
      id.number_of_scalable_units = n;
      id.config_id = c;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_mmu_cbase_mapping(pvr_dev_addr_t pc_phys_addr)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_MMU_CBASE_MAPPING, reg) {
      reg.addr = pc_phys_addr;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_te_screen(uint32_t xmax_tiles,
                                        uint32_t ymax_tiles)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_TE_SCREEN, reg) {
      reg.xmax = xmax_tiles;
      reg.ymax = ymax_tiles;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_ppp_screen(uint32_t width_px,
                                         uint32_t height_px)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_PPP_SCREEN, reg) {
      reg.pixxmax = width_px;
      reg.pixymax = height_px;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_isp_mtile_size(uint32_t mtile_x,
                                             uint32_t mtile_y)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_ISP_MTILE_SIZE, reg) {
      reg.x = mtile_x;
      reg.y = mtile_y;
   }

   return word;
}
