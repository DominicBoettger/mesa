/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_CSB_H
#define PVR_VOLCANIC_CSB_H

#include <stdbool.h>
#include <stdint.h>

#include "pvr_device_info.h"
#include "pvr_types.h"

struct pvr_volcanic_cdm_kernel_info {
   bool indirect_present;
   uint32_t usc_unified_size;
   uint32_t pds_temp_size;
   uint32_t pds_data_size;
   pvr_dev_addr_t pds_data_addr;
   pvr_dev_addr_t pds_code_addr;
   uint32_t sd_type;
   uint32_t workgroup_x;
   uint32_t workgroup_y;
   uint32_t workgroup_z;
   uint32_t max_instances;
   uint32_t workgroup_size_x;
   uint32_t workgroup_size_y;
   uint32_t workgroup_size_z;
};

struct pvr_volcanic_tex_image_info {
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t stride;
   uint32_t texformat;
   uint32_t textype;
   uint32_t num_mip_levels;
   uint32_t baselevel;
   bool mipmaps_present;
   pvr_dev_addr_t texaddr;
};

struct pvr_volcanic_kmd_compute_stream_info {
   pvr_dev_addr_t border_color_table_addr;
   pvr_dev_addr_t cdm_ctrl_stream_base;
   pvr_dev_addr_t cdm_context_state_base;
   uint32_t cdm_resume_pds1;
   uint32_t compute_cluster_mask;
   bool force_linear_morton;
};

void pvr_volcanic_pack_cdm_kernel(
   const struct pvr_volcanic_cdm_kernel_info *info,
   uint32_t dwords_out[static 8]);

void pvr_volcanic_pack_cdm_stream_link(pvr_dev_addr_t target_addr,
                                       uint32_t dwords_out[static 2]);

uint32_t pvr_volcanic_pack_cdm_terminate(void);

void pvr_volcanic_pack_tex_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 3]);

void pvr_volcanic_pack_tex_stride_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 3]);

uint64_t pvr_volcanic_pack_tex_sampler_point_clamp(bool non_normalized_coords);

uint32_t pvr_volcanic_pack_pbe_state_word0(pvr_dev_addr_t surface_addr);

uint32_t pvr_volcanic_pack_ipf_stream_link(pvr_dev_addr_t next_ctrl_addr);

uint32_t pvr_volcanic_pack_kmd_compute_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_compute_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity);

uint64_t pvr_volcanic_pack_cr_core_id(uint16_t b,
                                      uint16_t v,
                                      uint16_t n,
                                      uint16_t c);

uint32_t pvr_volcanic_pack_cr_mmu_cbase_mapping(pvr_dev_addr_t pc_phys_addr);

uint32_t pvr_volcanic_pack_cr_te_screen(uint32_t xmax_tiles,
                                        uint32_t ymax_tiles);

uint32_t pvr_volcanic_pack_cr_ppp_screen(uint32_t width_px,
                                         uint32_t height_px);

uint32_t pvr_volcanic_pack_cr_isp_mtile_size(uint32_t mtile_x,
                                             uint32_t mtile_y);

#endif /* PVR_VOLCANIC_CSB_H */
