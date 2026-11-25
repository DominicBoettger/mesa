/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_volcanic_csb.h"

#include <assert.h>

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
