/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "volcanic/pvr_volcanic_csb.h"

int main(void)
{
   /* 1. Volcanic CDM compute kernel packing (ext block type, 8b unified, common size). */
   const struct pvr_volcanic_cdm_kernel_info kinfo = {
      .use_ext_block_type = true,
      .indirect_present = false,
      .event_object_present = true,
      .pds_seq_dep = true,
      .wg_mode = 2U,
      .usc_unified_size = 160U, /* > 127: proves 8-bit [19:12] widening */
      .pds_temp_size = 4U,
      .pds_data_size = 8U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS,
      .usc_common_shared = true,
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x1000)),
      .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x2000)),
      .workgroup_x = 16U,
      .workgroup_y = 8U,
      .workgroup_z = 2U,
      .max_instances = 128U,
      .event_type = 1U,
      .usc_common_size = 64U,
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

   assert(k0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL_EXT);
   assert(k0.event_object_present && k0.pds_seq_dep && k0.wg_mode == 2U);
   assert(k0.usc_unified_size == 160U);
   assert(k0.pds_temp_size == 4U);
   assert(k0.pds_data_size == 8U);
   assert(k0.usc_target == VOLCANIC_CDMCTRL_USC_TARGET_ANY);
   assert(k1.data_addr.addr == UINT64_C(0x1000));
   assert(k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_PDS);
   assert(k1.usc_common_shared);
   assert(k2.code_addr.addr == UINT64_C(0x2000));
   assert(k8.max_instances == 0U); /* 128 instances encoded as 0 */
   assert(k8.event_type == 1U);
   assert(k8.usc_common_size == 64U);
   assert(k9.workgroup_size_x == 127U);
   assert(k9.workgroup_size_y == 3U);
   assert(k9.workgroup_size_z == 0U);

   /* 1b. Shared-load kernel uses USC_TARGET_ALL and max_instances=1 encoded as 1. */
   struct pvr_volcanic_cdm_kernel_info sh_info = kinfo;
   sh_info.use_ext_block_type = false;
   sh_info.usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL;
   sh_info.sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE;
   sh_info.max_instances = 1U;
   sh_info.event_type = 0U;
   for (unsigned dep = 0; dep <= 1; dep++) {
      sh_info.pds_seq_dep = dep;
      uint32_t sh_dwords[8] = { 0 };
      pvr_volcanic_pack_cdm_kernel(&sh_info, sh_dwords);
      struct VOLCANIC_CDMCTRL_KERNEL0 sh_k0 =
         pvr_csb_unpack(&sh_dwords[0], CDMCTRL_KERNEL0);
      struct VOLCANIC_CDMCTRL_KERNEL1 sh_k1 =
         pvr_csb_unpack(&sh_dwords[1], CDMCTRL_KERNEL1);
      struct VOLCANIC_CDMCTRL_KERNEL8 sh_k8 =
         pvr_csb_unpack(&sh_dwords[6], CDMCTRL_KERNEL8);
      assert(sh_k0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL);
      assert(sh_k0.usc_target == VOLCANIC_CDMCTRL_USC_TARGET_ALL);
      assert(sh_k0.pds_seq_dep == dep);
      assert(sh_k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_NONE);
      assert(sh_k1.usc_common_shared);
      assert(sh_k8.max_instances == 1U);
   }

   /* 1c. 128-invocation WG compute dispatch sets KERNEL0.wg_mode=1 (BIT(20)). */
   const struct pvr_volcanic_cdm_kernel_info wg128_info = {
      .use_ext_block_type = false,
      .indirect_present = false,
      .event_object_present = false,
      .pds_seq_dep = false,
      .wg_mode = 1U,
      .usc_unified_size = 1U,
      .pds_temp_size = 1U,
      .pds_data_size = 2U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x1080)),
      .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x10a0)),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = false,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = 128U,
      .event_type = 2U,
      .usc_common_size = 0U,
      .workgroup_size_x = 128U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };
   uint32_t wg128_dwords[8] = { 0 };
   pvr_volcanic_pack_cdm_kernel(&wg128_info, wg128_dwords);
   assert(wg128_dwords[0] == 0x00101085U);
   assert(wg128_dwords[6] == 0x00001000U);
   assert(wg128_dwords[7] == 0x07f00000U);

   /* 1d. 128-invocation WG with WorkGroupID (usc_unified_size=2, usc_common_size=1
    *     to trigger CDM IF1 == 1 Coeff-Update pass): KERNEL0=0x00102085, KERNEL8=0x00001001.
    */
   struct pvr_volcanic_cdm_kernel_info wg128_coeff_info = wg128_info;
   wg128_coeff_info.usc_unified_size = 2U;
   wg128_coeff_info.usc_common_size = 1U;
   pvr_volcanic_pack_cdm_kernel(&wg128_coeff_info, wg128_dwords);
   assert(wg128_dwords[0] == 0x00102085U);
   assert(wg128_dwords[6] == 0x00001001U);
   assert(wg128_dwords[7] == 0x07f00000U);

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

   /* 2a. Volcanic primary CDM dealloc-fence-and-terminate block (block_type=3
    * + BIT(28)) and DOUTC fence PDS program (BRA !IF1 +2, HALT, DOUTC, HALT).
    */
   uint32_t fence_code[4] = { 0 };
   uint32_t fence_data[4] = { 0 };
   pvr_volcanic_emit_compute_fence_pds(fence_code, fence_data);
   assert(fence_code[0] == 0xdcb40002U);
   assert(fence_code[1] == 0xd2800000U);
   assert(fence_code[2] == 0xf4001003U);
   assert(fence_code[3] == 0xd2800000U);
   assert(fence_data[0] == 1U && fence_data[1] == 0U &&
          fence_data[2] == 0U && fence_data[3] == 0U);

   uint32_t usc_drain_k[8] = { 0 };
   pvr_volcanic_pack_cdm_usc_drain_kernel(
      PVR_DEV_ADDR(UINT64_C(0x1000)),
      PVR_DEV_ADDR(UINT64_C(0x1010)),
      1U,
      usc_drain_k);
   assert(usc_drain_k[0] == 0x00000002U);
   assert(usc_drain_k[1] == 0x0000100aU);
   assert(usc_drain_k[2] == 0x00001010U);
   assert(usc_drain_k[3] == 0U && usc_drain_k[4] == 0U && usc_drain_k[5] == 0U);
   assert(usc_drain_k[6] == 0x02000000U);
   assert(usc_drain_k[7] == 0U);

   uint32_t fence_k[8] = { 0 };
   pvr_volcanic_pack_cdm_fence_kernel(
      PVR_DEV_ADDR(UINT64_C(0x1000)),
      PVR_DEV_ADDR(UINT64_C(0x1010)),
      1U,
      fence_k);
   assert(fence_k[0] == 0xc8000002U);
   assert(fence_k[1] == 0x00001004U);
   assert(fence_k[2] == 0x00001010U);
   assert(fence_k[3] == 0U && fence_k[4] == 0U && fence_k[5] == 0U);
   assert(fence_k[6] == 0x02000000U);
   assert(fence_k[7] == 0U);

   uint32_t term_k[8] = { 0 };
   pvr_volcanic_pack_cdm_terminate_kernel(
      PVR_DEV_ADDR(UINT64_C(0x1000)),
      PVR_DEV_ADDR(UINT64_C(0x1010)),
      1U,
      term_k);
   assert(term_k[0] == 0xd8000002U);
   assert(term_k[1] == 0x00001006U);
   assert(term_k[2] == 0x00001010U);
   assert(term_k[3] == 0U && term_k[4] == 0U && term_k[5] == 0U);
   assert(term_k[6] == 0x02000000U);
   assert(term_k[7] == 0U);

   /* 2b. Volcanic PDS DOUTU & DOUTD exact bit-layout round-trip (volcanic/pds.xml). */
   uint64_t doutu = pvr_volcanic_pack_pds_doutu_src0(
      PVR_DEV_ADDR(UINT64_C(0x12340)), 7U, true, false, true);
   /* exe_addr >> 2 at [29:0] (NOT Rogue [31:2]!), mode[30]=1, sample_rate[31]=0,
    * instance_rate[32]=1, temps = DIV_ROUND_UP(7, 2) = 4 at [39:33].
    */
   assert((doutu & 0x3fffffffULL) == (UINT64_C(0x12340) >> 2));
   assert(((doutu >> 30) & 1ULL) == 1ULL);
   assert(((doutu >> 31) & 1ULL) == 0ULL);
   assert(((doutu >> 32) & 1ULL) == 1ULL);
   assert(((doutu >> 33) & 0x7fULL) == 4ULL);
   struct VOLCANIC_PDSINST_DOUT_FIELDS_DOUTU_SRC0 doutu_u =
      pvr_csb_unpack(&doutu, PDSINST_DOUT_FIELDS_DOUTU_SRC0);
   assert(doutu_u.exe_addr.addr == UINT64_C(0x12340));
   assert(doutu_u.mode && !doutu_u.sample_rate && doutu_u.instance_rate);
   assert(doutu_u.temps == 4U);

   uint64_t doutd_src0 = 0U;
   uint32_t doutd_src1 = 0U;
   pvr_volcanic_pack_pds_doutd_dma(
      12U,
      4U,
      PVR_DEV_ADDR(UINT64_C(0x8000123456)),
      VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
      true,
      &doutd_src0,
      &doutd_src1);
   /* SRC0: raw 48-bit sbase[47:0] only, upper 16 bits = 0. */
   assert(doutd_src0 == UINT64_C(0x8000123456));
   /* SRC1: last[31]=1, dest[30:28]=1 (COMMON_STORE), doffset[25:13]=12, bsize[11:0]=4. */
   assert(doutd_src1 == (0x80000000U | (1U << 28) | (12U << 13) | 4U));
   /* Compact 8-SH compute shared-load DOUTD (sh0..sh3 SSBO + sh4..sh7 spill BO): 0x90000008. */
   pvr_volcanic_pack_pds_doutd_dma(
      0U,
      8U,
      PVR_DEV_ADDR(UINT64_C(0x8000048000)),
      VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
      true,
      &doutd_src0,
      &doutd_src1);
   assert(doutd_src0 == UINT64_C(0x8000048000) && doutd_src1 == 0x90000008U);
   /* Volcanic DOUT: src1 (9b 32-bit idx) at [19:11], src0 (8b 64-bit idx) at [10:3]. */
   uint32_t doutd_inst = pvr_volcanic_pack_pds_inst_doutd(false, true, 0U, 2U);
   assert(doutd_inst == (0xf0000000U | (1U << 26) | (2U << 11) | (0U << 3)));

   /* 2c. Pure Volcanic compute primary PDS emitter:
    *   - 5-dw shipping IF1 PDS (has_coeff_update=false):
    *     BRA !IF1 +2, DOUTW end=1 wg->data[3]=0x80000347, DOUTW end=0 local->data[4]=0x80000001,
    *     DOUTU cc=1 end=0 (0xf8001002) main_usc, HALT.
    *   - 6-dw 2-stage IF1 PDS (has_coeff_update=true):
    *     BRA !IF1 +3, DOUTW end=0 wg->data[3]=0x80000347, DOUTU end=1 coeff_usc (temps=2, mode=0),
    *     DOUTW end=0 local->data[6]=0x80000001, DOUTU cc=1 end=0 (0xf8001002) main_usc, HALT.
    */
   const uint64_t doutu_nobarrier = pvr_volcanic_pack_pds_doutu_src0(
      PVR_DEV_ADDR(UINT64_C(0x1080)), 6U, false, false, false);
   assert((doutu_nobarrier & 0x3fffffffULL) == (UINT64_C(0x1080) >> 2));
   assert(((doutu_nobarrier >> 30) & 1ULL) == 0ULL); /* mode=false for non-barrier compute */
   assert(((doutu_nobarrier >> 33) & 0x7fULL) == 3ULL); /* temps=6 -> temps_2reg=3 */
   assert((uint32_t)(doutu_nobarrier & 0xffffffffU) == 0x00000420U);
   assert((uint32_t)(doutu_nobarrier >> 32) == 0x00000006U);

   const struct pvr_volcanic_compute_pds_info cpds_ship_info = {
      .doutu_src0 = doutu_nobarrier,
      .has_coeff_update = false,
      .has_local_id = true,
      .local_id_reg = 0U,
      .has_workgroup_id = true,
      .workgroup_id_reg = 0U,
   };
   struct pvr_volcanic_compute_pds_prog cpds_ship = { 0 };
   pvr_volcanic_emit_compute_pds(&cpds_ship_info, &cpds_ship);
   assert(cpds_ship.code_size_dw == 5U);
   assert(cpds_ship.data_size_dw == 8U);
   assert(cpds_ship.temps_used == 4U);
   assert(DIV_ROUND_UP(cpds_ship.temps_used, 4U) == 1U);
   assert(cpds_ship.data[0] == (uint32_t)(doutu_nobarrier & 0xffffffffU));
   assert(cpds_ship.data[1] == (uint32_t)(doutu_nobarrier >> 32));
   assert(cpds_ship.data[2] == 0U);
   assert(cpds_ship.data[3] == 0x80000347U);
   assert(cpds_ship.data[4] == 0x80000001U);
   assert(cpds_ship.code[0] == 0xdcb40002U); /* BRA !IF1, +2 */
   assert(cpds_ship.code[1] == 0xf4001b01U); /* DOUTW cc=0 end=1 wg */
   assert(cpds_ship.code[2] == 0xf0002301U); /* DOUTW cc=0 end=0 local */
   assert(cpds_ship.code[3] == 0xf8001002U); /* DOUTU cc=1 end=0 main USC (shipping) */
   assert(cpds_ship.code[4] == 0xd2800000U); /* HALT */

   const uint64_t coeff_doutu = pvr_volcanic_pack_pds_doutu_src0(
      PVR_DEV_ADDR(UINT64_C(0x40)), 2U, false, false, false);
   assert((coeff_doutu & 0x3fffffffULL) == (UINT64_C(0x40) >> 2));
   assert(((coeff_doutu >> 30) & 1ULL) == 0ULL); /* mode=false */
   assert(((coeff_doutu >> 33) & 0x7fULL) == 1ULL); /* temps=2 -> temps_2reg=1 */

   const struct pvr_volcanic_compute_pds_info cpds_info = {
      .doutu_src0 = doutu_nobarrier,
      .coeff_doutu_src0 = coeff_doutu,
      .has_coeff_update = true,
      .has_local_id = true,
      .local_id_reg = 0U,
      .has_workgroup_id = true,
      .workgroup_id_reg = 0U,
   };
   struct pvr_volcanic_compute_pds_prog cpds_prog = { 0 };
   pvr_volcanic_emit_compute_pds(&cpds_info, &cpds_prog);
   assert(cpds_prog.code_size_dw == 6U);
   assert(cpds_prog.data_size_dw == 8U);
   assert(cpds_prog.temps_used == 4U);
   assert(DIV_ROUND_UP(cpds_prog.temps_used, 4U) == 1U);
   assert(cpds_prog.data[0] == (uint32_t)(doutu_nobarrier & 0xffffffffU));
   assert(cpds_prog.data[1] == (uint32_t)(doutu_nobarrier >> 32));
   assert(cpds_prog.data[2] == 0U);
   assert(cpds_prog.data[3] == 0x80000347U); /* wg.xyz -> Coeff task vi0..2 (dest=0 UNIFIED, last=1) */
   assert(cpds_prog.data[4] == (uint32_t)(coeff_doutu & 0xffffffffU));
   assert(cpds_prog.data[5] == (uint32_t)(coeff_doutu >> 32));
   assert(cpds_prog.data[6] == 0x80000001U); /* local_id -> Main task vi0 (UNIFIED, last=1) */
   assert(cpds_prog.data[7] == 0U);
   assert(cpds_prog.code[0] == 0xdcb40003U); /* BRA !IF1, +3 */
   assert(cpds_prog.code[1] == 0xf0001b01U); /* DOUTW cc=0 end=0 wg -> vi0..2 */
   assert(cpds_prog.code[2] == 0xf4001012U); /* DOUTU cc=0 end=1 c64[2] coeff USC */
   assert(cpds_prog.code[3] == 0xf0003301U); /* DOUTW cc=0 end=0 local -> vi0 */
   assert(cpds_prog.code[4] == 0xf8001002U); /* DOUTU cc=1 end=0 c64[0] main USC (shipping) */
   assert(cpds_prog.code[5] == 0xd2800000U); /* HALT */

   /* Coeff-Update USC at exec_offset=0 (coeff_doutu_src0 == 0ULL) must also emit 6-dw PDS. */
   {
      struct pvr_volcanic_compute_pds_info cpds_zero = cpds_info;
      cpds_zero.coeff_doutu_src0 = pvr_volcanic_pack_pds_doutu_src0(
         PVR_DEV_ADDR(UINT64_C(0)), 0U, false, false, false);
      assert(cpds_zero.coeff_doutu_src0 == 0ULL);
      struct pvr_volcanic_compute_pds_prog zprog = { 0 };
      pvr_volcanic_emit_compute_pds(&cpds_zero, &zprog);
      assert(zprog.code_size_dw == 6U && zprog.data_size_dw == 8U);
      assert(zprog.code[0] == 0xdcb40003U && zprog.code[1] == 0xf0001b01U &&
             zprog.code[2] == 0xf4001012U && zprog.code[3] == 0xf0003301U &&
             zprog.code[4] == 0xf8001002U && zprog.code[5] == 0xd2800000U);
      assert(zprog.data[3] == 0x80000347U && zprog.data[4] == 0U &&
             zprog.data[5] == 0U && zprog.data[6] == 0x80000001U);
   }

   /* Verify opt-in PVR_VOLCANIC_WGID_DEST=1|2|3 override on BOTH 5-dw shipping and 6-dw IF1 PDS. */
   const struct {
      const char *val;
      uint32_t expected_data3;
   } wgid_dest_cases[] = {
      { "1", 0x90000347U },
      { "2", 0xa0000347U },
      { "3", 0xb0000347U },
   };
   for (unsigned di = 0; di < ARRAY_SIZE(wgid_dest_cases); ++di) {
      struct pvr_volcanic_compute_pds_prog dprog = { 0 };
      struct pvr_volcanic_compute_pds_prog dship = { 0 };
      assert(setenv("PVR_VOLCANIC_WGID_DEST", wgid_dest_cases[di].val, 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_ship_info, &dship);
      assert(dship.code_size_dw == 5U);
      assert(dship.code[0] == 0xdcb40002U && dship.code[1] == 0xf4001b01U &&
             dship.code[2] == 0xf0002301U && dship.code[3] == 0xf8001002U &&
             dship.code[4] == 0xd2800000U);
      assert(dship.data[3] == wgid_dest_cases[di].expected_data3);
      assert(dship.data[4] == 0x80000001U);

      pvr_volcanic_emit_compute_pds(&cpds_info, &dprog);
      assert(dprog.code_size_dw == 6U);
      assert(dprog.code[0] == 0xdcb40003U && dprog.code[1] == 0xf0001b01U &&
             dprog.code[2] == 0xf4001012U && dprog.code[3] == 0xf0003301U &&
             dprog.code[4] == 0xf8001002U && dprog.code[5] == 0xd2800000U);
      assert(dprog.data[3] == wgid_dest_cases[di].expected_data3);
      assert(dprog.data[6] == 0x80000001U);
   }
   assert(unsetenv("PVR_VOLCANIC_WGID_DEST") == 0);

   /* Verify opt-in PVR_VOLCANIC_WGID_VI_DIRECT=1 (5-dw PDS data[3]=0x80000d0e). */
   {
      struct pvr_volcanic_compute_pds_prog vprog = { 0 };
      assert(setenv("PVR_VOLCANIC_WGID_VI_DIRECT", "1", 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_ship_info, &vprog);
      assert(vprog.code_size_dw == 5U && vprog.data_size_dw == 8U);
      assert(vprog.code[0] == 0xdcb40002U && vprog.code[1] == 0xf4001b01U &&
             vprog.code[2] == 0xf0002301U && vprog.code[3] == 0xf8001002U &&
             vprog.code[4] == 0xd2800000U);
      assert(vprog.data[3] == 0x80000d0eU && vprog.data[4] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_WGID_VI_DIRECT") == 0);
   }

   /* Verify opt-in PVR_VOLCANIC_PDS_IF1_BRA=<hex> branch word override. */
   {
      struct pvr_volcanic_compute_pds_prog bprog = { 0 };
      assert(setenv("PVR_VOLCANIC_PDS_IF1_BRA", "d4b40003", 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_info, &bprog);
      assert(bprog.code_size_dw == 6U);
      assert(bprog.code[0] == 0xd4b40003U && bprog.code[1] == 0xf0001b01U &&
             bprog.code[2] == 0xf4001012U && bprog.code[3] == 0xf0003301U &&
             bprog.code[4] == 0xf8001002U && bprog.code[5] == 0xd2800000U);
      assert(bprog.data[3] == 0x80000347U && bprog.data[6] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_PDS_IF1_BRA") == 0);
   }

   /* Verify opt-in Retest #47 toggles: PVR_VOLCANIC_WGID_1COMP=1 (0x80000001)
    * and PVR_VOLCANIC_WGID_SRC0_TEMP1=1 (temp64[1] -> 0xf0001b09).
    */
   {
      struct pvr_volcanic_compute_pds_prog p1 = { 0 };
      assert(setenv("PVR_VOLCANIC_WGID_1COMP", "1", 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_info, &p1);
      assert(p1.code_size_dw == 6U && p1.data_size_dw == 8U);
      assert(p1.code[0] == 0xdcb40003U && p1.code[1] == 0xf0001b01U &&
             p1.code[2] == 0xf4001012U && p1.code[3] == 0xf0003301U &&
             p1.code[4] == 0xf8001002U && p1.code[5] == 0xd2800000U);
      assert(p1.data[3] == 0x80000001U && p1.data[6] == 0x80000001U);

      assert(setenv("PVR_VOLCANIC_WGID_SRC0_TEMP1", "1", 1) == 0);
      struct pvr_volcanic_compute_pds_prog p2 = { 0 };
      pvr_volcanic_emit_compute_pds(&cpds_info, &p2);
      assert(p2.code_size_dw == 6U && p2.data_size_dw == 8U);
      assert(p2.code[1] == 0xf0001b09U && p2.code[4] == 0xf8001002U);
      assert(p2.data[3] == 0x80000001U && p2.data[6] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_WGID_1COMP") == 0);

      struct pvr_volcanic_compute_pds_prog p3 = { 0 };
      pvr_volcanic_emit_compute_pds(&cpds_info, &p3);
      assert(p3.code_size_dw == 6U && p3.code[1] == 0xf0001b09U);
      assert(p3.data[3] == 0x80000347U && p3.data[6] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_WGID_SRC0_TEMP1") == 0);
   }

   /* 3. Volcanic TEXSTATE 32K (15b w/h), raw byte VA, smpcnt[7:6], WORD3, SAMPLER_WORD1. */
   const struct pvr_volcanic_tex_image_info tinfo = {
      .width = 32768U, /* proves 15-bit width [41:27] */
      .height = 2424U,
      .depth = 1U,
      .stride = 1088U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_2D,
      .num_mip_levels = 1U,
      .baselevel = 0U,
      .smpcnt = VOLCANIC_TEXSTATE_SMPCNT_4X,
      .fmt_flags = 2U,
      .mipmaps_present = false,
      .srgb_or_aux_flag = true,
      .texaddr = PVR_DEV_ADDR(UINT64_C(0x8000040003)), /* raw byte VA (unaligned!) */
   };
   uint64_t tex_words[3] = { 0 };
   pvr_volcanic_pack_tex_image_words(&tinfo, tex_words);

   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 w0 =
      pvr_csb_unpack(&tex_words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 w1 =
      pvr_csb_unpack(&tex_words[1], TEXSTATE_IMAGE_WORD1);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 w2 =
      pvr_csb_unpack(&tex_words[2], TEXSTATE_IMAGE_WORD2);

   assert(w0.width == 32767U && w0.height == 2423U);
   assert(((tex_words[0] >> 27) & 0x7fffU) == 32767U);
   assert(((tex_words[0] >> 42) & 0x7fffU) == 2423U);
   assert(w0.texformat == VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8);
   assert(w0.textype == VOLCANIC_TEXSTATE_TEXTYPE_2D);
   assert(w1.texaddr.addr == UINT64_C(0x8000040003));
   assert(w1.srgb_or_aux_flag);
   assert(w2.num_mip_levels == 1U);
   assert(w2.smpcnt == VOLCANIC_TEXSTATE_SMPCNT_4X);
   assert(((tex_words[2] >> 6) & 3U) == 2U); /* 4x MSAA */
   assert(w2.fmt_flags == 2U);

   uint64_t stride_words[3] = { 0 };
   pvr_volcanic_pack_tex_stride_image_words(&tinfo, stride_words);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 sw0 =
      pvr_csb_unpack(&stride_words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_STRIDE_IMAGE_WORD1 sw1 =
      pvr_csb_unpack(&stride_words[1], TEXSTATE_STRIDE_IMAGE_WORD1);
   assert(sw0.textype == VOLCANIC_TEXSTATE_TEXTYPE_STRIDE);
   assert(sw1.stride == 1087U);
   assert(sw1.texaddr.addr == UINT64_C(0x8000040003));

   uint64_t tex_w3 = pvr_volcanic_pack_tex_image_word3(
      VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_8X8,
      true,
      3U,
      PVR_DEV_ADDR(UINT64_C(0x8000080001)));
   struct VOLCANIC_TEXSTATE_IMAGE_WORD3 w3 =
      pvr_csb_unpack(&tex_w3, TEXSTATE_IMAGE_WORD3);
   assert(w3.fbc_mode == VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_8X8);
   assert(w3.astc_flag);
   assert(w3.yuv_chroma_flags == 3U);
   assert(w3.plane3_addr_low.addr == UINT64_C(0x8000080001));

   uint64_t smp_word0 = pvr_volcanic_pack_tex_sampler_point_clamp(true);
   struct VOLCANIC_TEXSTATE_SAMPLER_WORD0 smp0 =
      pvr_csb_unpack(&smp_word0, TEXSTATE_SAMPLER_WORD0);
   assert(smp0.addrmode_u == VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE);
   assert(smp0.non_normalized_coords);

   uint64_t smp_word1 = pvr_volcanic_pack_tex_sampler_word1(0x3a5U);
   struct VOLCANIC_TEXSTATE_SAMPLER_WORD1 smp1 =
      pvr_csb_unpack(&smp_word1, TEXSTATE_SAMPLER_WORD1);
   assert(smp1.bordercolor_index == 0x3a5U);

   /* 4. Volcanic PBESTATE (STATE_WORD0..2 raw byte VA + emptytile + REG_WORD0..2). */
   uint32_t pbe_word0 =
      pvr_volcanic_pack_pbe_state_word0(PVR_DEV_ADDR(UINT64_C(0x100003)));
   assert(pbe_word0 == 0x100003U); /* raw byte VA, shift=0 */

   const struct pvr_volcanic_pbe_info empty_pbe = { .emptytile = true };
   uint32_t empty_sw[3] = { 0 };
   pvr_volcanic_pack_pbe_state_words(&empty_pbe, empty_sw);
   assert(empty_sw[0] == 0U && empty_sw[1] == 0x4000U && empty_sw[2] == 0U);

   const struct pvr_volcanic_pbe_info pbe_info = {
      .surface_addr = PVR_DEV_ADDR(UINT64_C(0x8000100005)),
      .packmode = VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8,
      .mrt_index = 2U,
      .source_pos = VOLCANIC_PBESTATE_SOURCE_POS_START_BIT32,
      .source_format = VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL,
      .norm = true,
      .gamma = true,
      .linestride = 2048U,
      .size_x_log2 = 11U,
      .size_y_log2 = 12U,
      .memlayout = VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_2D,
      .tirt_enable = true,
      .fbc_mode = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
      .minclip_x = 0U,
      .maxclip_x = 1079U,
      .minclip_y = 0U,
      .maxclip_y = 2423U,
      .zslice = 3U,
   };
   uint32_t pbe_sw[3] = { 0 };
   uint64_t pbe_rw[3] = { 0 };
   pvr_volcanic_pack_pbe_state_words(&pbe_info, pbe_sw);
   pvr_volcanic_pack_pbe_reg_words(&pbe_info, pbe_rw);

   struct VOLCANIC_PBESTATE_STATE_WORD0 psw0 =
      pvr_csb_unpack(&pbe_sw[0], PBESTATE_STATE_WORD0);
   struct VOLCANIC_PBESTATE_STATE_WORD1 psw1 =
      pvr_csb_unpack(&pbe_sw[1], PBESTATE_STATE_WORD1);
   struct VOLCANIC_PBESTATE_STATE_WORD2 psw2 =
      pvr_csb_unpack(&pbe_sw[2], PBESTATE_STATE_WORD2);
   struct VOLCANIC_PBESTATE_REG_WORD0 prw0 =
      pvr_csb_unpack(&pbe_rw[0], PBESTATE_REG_WORD0);
   struct VOLCANIC_PBESTATE_REG_WORD1 prw1 =
      pvr_csb_unpack(&pbe_rw[1], PBESTATE_REG_WORD1);
   struct VOLCANIC_PBESTATE_REG_WORD2 prw2 =
      pvr_csb_unpack(&pbe_rw[2], PBESTATE_REG_WORD2);

   assert((psw0.address_low.addr | psw1.address_high.addr) ==
          UINT64_C(0x8000100005));
   assert(psw1.gamma && psw1.norm && psw1.mrt_index == 2U);
   assert(psw2.source_pos == VOLCANIC_PBESTATE_SOURCE_POS_START_BIT32);
   assert(prw0.linestride == 2048U && prw0.size_x == 11U && prw0.size_y == 12U);
   assert(prw0.tirt_enable &&
          prw0.fbc_mode == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8);
   assert(prw1.maxclip_x == 1079U && prw1.maxclip_y == 2423U);
   assert(prw2.zslice == 3U);

   /* 5. IPF (32x32 tile define) and format table. */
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

   /* 6. Volcanic 64-bit QWORD DCE (vdm.xml) round-trip. */
   uint64_t handle = pvr_volcanic_pack_dce_handle_entry(
      PVR_DEV_ADDR(UINT64_C(0x100000)), 12U);
   struct VOLCANIC_DCE_HANDLE_ENTRY h_u =
      pvr_csb_unpack(&handle, DCE_HANDLE_ENTRY);
   assert(h_u.qword_count == 12U && h_u.stream_addr.addr == UINT64_C(0x100000));

   uint64_t rdesc[2] = { 0 };
   pvr_volcanic_pack_dce_resident_desc(PVR_DEV_ADDR(UINT64_C(0x8000200000)),
                                       PVR_DEV_ADDR(UINT64_C(0x8000201000)),
                                       rdesc);
   struct VOLCANIC_DCE_RESIDENT_DESC0 rd0 =
      pvr_csb_unpack(&rdesc[0], DCE_RESIDENT_DESC0);
   struct VOLCANIC_DCE_RESIDENT_DESC1 rd1 =
      pvr_csb_unpack(&rdesc[1], DCE_RESIDENT_DESC1);
   assert(rd0.resident_enable &&
          rd0.handle_buf_addr.addr == UINT64_C(0x8000200000));
   assert(rd1.desc_valid && rd1.desc_addr.addr == UINT64_C(0x8000201000));

   uint64_t dce_ppp = pvr_volcanic_pack_dce_ppp_state_update(
      PVR_DEV_ADDR(UINT64_C(0x8000300004)), 23U);
   struct VOLCANIC_DCE_PPP_STATE_UPDATE dce_ppp_u =
      pvr_csb_unpack(&dce_ppp, DCE_PPP_STATE_UPDATE);
   assert(dce_ppp_u.opcode == VOLCANIC_DCE_OPCODE_PPP_STATE_UPDATE);
   assert(dce_ppp_u.word_count == 23U);
   assert(dce_ppp_u.addr.addr == UINT64_C(0x8000300004));

   const struct pvr_volcanic_dce_shader_info dsh = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 128U,
      .vertex_output_stride = 4U,
      .output_size = 4U,
      .input_size = 2U,
      .cam_vertex_count = 32U,
      .cam_size = 0U,
      .usc_unified_size = 8U,
      .pds_data_size = 2U,
      .pds_temp_size = 1U,
      .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x4000)),
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x5000)),
   };
   uint64_t dsh_qws[3] = { 0 };
   pvr_volcanic_pack_dce_shader_state(&dsh, dsh_qws);
   struct VOLCANIC_DCE_SHADER_STATE0 dsh0 =
      pvr_csb_unpack(&dsh_qws[0], DCE_SHADER_STATE0);
   struct VOLCANIC_DCE_SHADER_STATE1 dsh1 =
      pvr_csb_unpack(&dsh_qws[1], DCE_SHADER_STATE1);
   struct VOLCANIC_DCE_SHADER_STATE2 dsh2 =
      pvr_csb_unpack(&dsh_qws[2], DCE_SHADER_STATE2);
   assert(dsh0.opcode == VOLCANIC_DCE_OPCODE_SHADER_STATE_UPDATE);
   assert(dsh0.stage == VOLCANIC_DCE_SHADER_STAGE_VERTEX && dsh0.present);
   assert(dsh0.max_instances_m1 == 127U);
   assert(dsh1.usc_unified_size == 8U &&
          dsh1.pds_code_addr.addr == UINT64_C(0x4000));
   assert(dsh2.pds_data_addr.addr == UINT64_C(0x5000));

   const struct pvr_volcanic_dce_draw_info ddraw = {
      .cut_index = 0xffffffffU,
      .cut_index_enable = true,
      .primitive_topology = VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST,
      .degen_cull_enable = true,
      .indirect_count_present = true,
      .multi_draw_present = true,
      .arg_desc_count = 2U,
      .arg_desc_addr = PVR_DEV_ADDR(UINT64_C(0x8000400000)),
      .split_count = 0xfcU,
      .draw_data_addr = PVR_DEV_ADDR(UINT64_C(0x8000400100)),
      .indirect_count_addr = PVR_DEV_ADDR(UINT64_C(0x8000400200)),
      .draw_stride_bytes = 36U,
      .max_draw_count = 4U,
   };
   uint64_t draw_qws[5] = { 0 };
   assert(pvr_volcanic_pack_dce_draw(&ddraw, draw_qws) == 5U);
   struct VOLCANIC_DCE_DRAW0 dd0 = pvr_csb_unpack(&draw_qws[0], DCE_DRAW0);
   struct VOLCANIC_DCE_DRAW1 dd1 = pvr_csb_unpack(&draw_qws[1], DCE_DRAW1);
   struct VOLCANIC_DCE_DRAW2 dd2 = pvr_csb_unpack(&draw_qws[2], DCE_DRAW2);
   struct VOLCANIC_DCE_DRAW3 dd3 = pvr_csb_unpack(&draw_qws[3], DCE_DRAW3);
   struct VOLCANIC_DCE_DRAW4 dd4 = pvr_csb_unpack(&draw_qws[4], DCE_DRAW4);
   assert(dd0.opcode == VOLCANIC_DCE_OPCODE_DRAW_COMMAND);
   assert(dd0.primitive_topology == VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST);
   assert(dd1.arg_desc_count == 2U &&
          dd1.arg_desc_addr.addr == UINT64_C(0x8000400000));
   assert(dd2.split_count == 0xfcU &&
          dd2.draw_data_addr.addr == UINT64_C(0x8000400100));
   assert(dd3.indirect_count_addr.addr == UINT64_C(0x8000400200));
   assert(dd4.draw_stride_dwords == 9U && dd4.max_draw_count == 4U);

   assert(pvr_volcanic_dce_non_indexed_arg_desc() == UINT64_C(0x1000000000000000));
   uint64_t idx_desc[2] = { 0 };
   pvr_volcanic_dce_indexed_arg_desc(idx_desc);
   assert(idx_desc[0] == 0U && idx_desc[1] == UINT64_C(0x2000000000000004));

   uint64_t db_qws[2] = { 0 };
   pvr_volcanic_pack_dce_depth_bias(1.5f, 2.25f, 0.5f, db_qws);
   struct VOLCANIC_DCE_DEPTH_BIAS0 db0 =
      pvr_csb_unpack(&db_qws[0], DCE_DEPTH_BIAS0);
   struct VOLCANIC_DCE_DEPTH_BIAS1 db1 =
      pvr_csb_unpack(&db_qws[1], DCE_DEPTH_BIAS1);
   assert(db0.opcode == VOLCANIC_DCE_OPCODE_DEPTH_BIAS_UPDATE);
   assert(fabsf(db0.constant_factor - 1.5f) < 1e-6f);
   assert(fabsf(db1.slope_factor - 2.25f) < 1e-6f);
   assert(fabsf(db1.clamp - 0.5f) < 1e-6f);

   uint64_t sm = pvr_volcanic_pack_dce_sample_mask(0x0fU);
   struct VOLCANIC_DCE_SAMPLE_MASK sm_u = pvr_csb_unpack(&sm, DCE_SAMPLE_MASK);
   assert(sm_u.opcode == VOLCANIC_DCE_OPCODE_SAMPLE_MASK_UPDATE &&
          sm_u.sample_mask == 0x0fU);

   uint64_t shdr = pvr_volcanic_pack_dce_scissor_hdr(
      2U, VOLCANIC_DCE_SCISSOR_TABLE_USER);
   uint64_t srect = pvr_volcanic_pack_dce_scissor_rect(0U, 1079U, 0U, 2423U);
   uint64_t semit = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, true, true);
   uint64_t bar = pvr_volcanic_pack_dce_barrier();
   struct VOLCANIC_DCE_SCISSOR_HDR shdr_u =
      pvr_csb_unpack(&shdr, DCE_SCISSOR_HDR);
   struct VOLCANIC_DCE_SCISSOR_RECT srect_u =
      pvr_csb_unpack(&srect, DCE_SCISSOR_RECT);
   struct VOLCANIC_DCE_SCISSOR_DBIAS_EMIT semit_u =
      pvr_csb_unpack(&semit, DCE_SCISSOR_DBIAS_EMIT);
   struct VOLCANIC_DCE_BARRIER bar_u = pvr_csb_unpack(&bar, DCE_BARRIER);
   assert(shdr_u.opcode == VOLCANIC_DCE_OPCODE_SCISSOR_ARRAY &&
          shdr_u.count_m1 == 1U);
   assert(srect_u.max_x == 1079U && srect_u.max_y == 2423U);
   assert(semit_u.opcode == VOLCANIC_DCE_OPCODE_SCISSOR_DBIAS_EMIT &&
          semit_u.dbias_mask_emit && semit_u.scissor_emit);
   assert(bar_u.opcode == VOLCANIC_DCE_OPCODE_BARRIER &&
          bar == UINT64_C(0x0c00000000000000));

   /* 7. Volcanic PPP_STATE (ppp.xml) — exact 0x00ff0d87 23-dword proof vector! */
   const struct pvr_volcanic_ppp_single_vp_info ppp_info = {
      .dce_scissor_active = true,
      .upass = 0xffU,
      .sc_enable = true,
      .objtype = VOLCANIC_TA_OBJTYPE_TRIANGLE,
      .passtype = VOLCANIC_TA_PASSTYPE_OPAQUE,
      .depth_write_disable = true,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 16U,
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x3000)),
      .shader_table_index = 42U,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_2PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .region_clip_left = 0U,
      .region_clip_right = 1023U, /* 10-bit 32K tile max! */
      .region_clip_top = 0U,
      .region_clip_bottom = 1023U,
      .viewport_a = { 540.0f, 540.0f, 1212.0f, 1212.0f, 0.0f, 1.0f },
      .wclamp = 0x29e12e13U,
      .vtxsize = 4U,
      .rhw_pres = true,
      .winding_ccw = true,
      .pres_prim_id_mode = true,
      .clip_mode = true,
      .cullmode = VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   uint32_t ppp_words[23] = { 0 };
   uint32_t ppp_len = pvr_volcanic_pack_ppp_single_viewport_state(
      &ppp_info, ppp_words, ARRAY_SIZE(ppp_words));
   assert(ppp_len == 23U);
   assert(ppp_words[0] == 0x00ff0d87U); /* Exact FreeCS single-VP header! */

   struct VOLCANIC_TA_STATE_ISPCTL ispctl_u =
      pvr_csb_unpack(&ppp_words[1], TA_STATE_ISPCTL);
   struct VOLCANIC_TA_STATE_ISPA ispa_u =
      pvr_csb_unpack(&ppp_words[2], TA_STATE_ISPA);
   struct VOLCANIC_TA_STATE_PDS_DATA_ADDR pds_u =
      pvr_csb_unpack(&ppp_words[4], TA_STATE_PDS_DATA_ADDR);
   struct VOLCANIC_TA_STATE_PDS_SHADER_TABLE_FSR fsr_u =
      pvr_csb_unpack(&ppp_words[5], TA_STATE_PDS_SHADER_TABLE_FSR);
   struct VOLCANIC_TA_REGION_CLIP0 rc0_u =
      pvr_csb_unpack(&ppp_words[6], TA_REGION_CLIP0);
   assert(ispctl_u.dce_scissor_active && ispctl_u.upass == 0xffU);
   assert(ispa_u.objtype == VOLCANIC_TA_OBJTYPE_TRIANGLE &&
          ispa_u.dwritedisable);
   assert(pds_u.pds_data_addr.addr == UINT64_C(0x3000));
   assert(fsr_u.shader_table_index == 42U &&
          fsr_u.fsr_width_log2 == VOLCANIC_TA_FSR_SIZE_2PX);
   assert(rc0_u.right == 1023U);

   uint32_t ppp_term[3] = { 0 };
   pvr_volcanic_pack_ppp_terminate(32768U, 32768U, ppp_term);
   assert(ppp_term[0] == 0x02000000U); /* pres_terminate */
   struct VOLCANIC_TA_STATE_TERMINATE0 pt0 =
      pvr_csb_unpack(&ppp_term[1], TA_STATE_TERMINATE0);
   assert(pt0.clip_right == 1023U && pt0.clip_bottom == 1023U);

   uint64_t ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry(PVR_DEV_ADDR(UINT64_C(0x1000)),
                                              PVR_DEV_ADDR(UINT64_C(0x2000)),
                                              8U,
                                              4U,
                                              128U,
                                              ps_entry);
   struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY0 pse0 =
      pvr_csb_unpack(&ps_entry[0], TA_PIXEL_SHADER_TABLE_ENTRY0);
   struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 pse1 =
      pvr_csb_unpack(&ps_entry[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
   assert(pse0.pds_shader_base.addr == UINT64_C(0x1000));
   assert(pse0.pds_tex_unicode_base.addr == UINT64_C(0x2000));
   assert(pse1.entry_valid_flag && pse1.pds_data_size == 2U &&
          pse1.pds_temp_size == 2U && pse1.usc_unified_size == 2U);

   /* 8. Verified Volcanic CR offsets & bitfields (Stage G2 kernel 92f54631e + FreeCS). */
   assert(VOLCANIC_CR_CORE_ID_OFFSET == 0x0020U);
   assert(VOLCANIC_CR_SPU_ENABLE_OFFSET == 0x0050U);
   assert(VOLCANIC_CR_SOFT_RESET_OFFSET == 0x0100U);
   assert(VOLCANIC_CR_SOFT_RESET2_OFFSET == 0x0108U);
   assert(VOLCANIC_CR_SOFT_RESET_SPU_BANK0_OFFSET == 0x0630U);
   assert(VOLCANIC_CR_SOFT_RESET_SPU_BANK1_OFFSET == 0x0640U);
   assert(VOLCANIC_CR_SOFT_RESET_SPU_BANK2_OFFSET == 0x0650U);
   assert(VOLCANIC_CR_IRQ_OS0_EVENT_STATUS_OFFSET == 0x0BD0U);
   assert(VOLCANIC_CR_IRQ_OS0_EVENT_CLEAR_OFFSET == 0x0BE0U); /* Stage G2 sync! */
   assert(VOLCANIC_CR_FWCORE_ADDR_REMAP_CONFIG0_OFFSET == 0x7020U);
   assert(VOLCANIC_CR_FWCORE_BOOT_OFFSET == 0x70C0U);
   assert(VOLCANIC_CR_JONES_IDLE_OFFSET == 0x8328U);
   assert(VOLCANIC_CR_MMU_CBASE_MAPPING_OFFSET == 0xE148U);
   assert(VOLCANIC_CR_SOFT_RESET_MASKFULL_LO == 0x007bdeffU);
   assert(VOLCANIC_CR_SOFT_RESET_MASKFULL_HI == 0x7fffffe0U);

   uint64_t soft_reset = pvr_volcanic_pack_cr_soft_reset(true);
   assert(soft_reset == UINT64_C(0x0000002000000000)); /* bit 37 = GARTEN_EN */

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

   uint32_t isp_ctl = pvr_volcanic_pack_cr_isp_ctl(0x0010U, 0x7540U);
   struct VOLCANIC_CR_ISP_CTL isp_ctl_u = pvr_csb_unpack(&isp_ctl, CR_ISP_CTL);
   assert(isp_ctl_u.tiles_in_flight_pipe_ctl == 0x0010U &&
          isp_ctl_u.upass_and_mode_ctl == 0x7540U);

   uint32_t xtp = pvr_volcanic_pack_cr_isp_xtp_pipe_enable(
      VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_8DW);
   struct VOLCANIC_CR_ISP_XTP_PIPE_ENABLE xtp_u =
      pvr_csb_unpack(&xtp, CR_ISP_XTP_PIPE_ENABLE);
   assert(xtp_u.pipe_width_mode == VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_8DW);

   uint32_t ispaa = pvr_volcanic_pack_cr_isp_aa(VOLCANIC_CR_ISP_AA_MODE_4X);
   struct VOLCANIC_CR_ISP_AA ispaa_u = pvr_csb_unpack(&ispaa, CR_ISP_AA);
   assert(ispaa_u.mode == VOLCANIC_CR_ISP_AA_MODE_4X);

   const struct pvr_volcanic_zls_v2_info zinfo = {
      .zformat = VOLCANIC_CR_ZLS_FORMAT_D24S8,
      .z_resolve_mode = VOLCANIC_CR_ZLS_RESOLVE_MODE_MIN_SAMPLE0,
      .s_resolve_mode = VOLCANIC_CR_ZLS_RESOLVE_MODE_NONE,
      .zloaden = true,
      .zstoreen = true,
      .size_x_log2 = 11U,
      .size_y_log2 = 12U,
      .twiddled = true,
      .fbcdc_enable = true,
      .min_x = 0U,
      .max_x = 1080U,
      .min_y = 0U,
      .max_y = 2424U,
      .stride_pixels = 1088U,
   };
   uint32_t zlsctl = 0U;
   uint64_t zwords[3] = { 0 };
   pvr_volcanic_pack_cr_zls_v2(&zinfo, &zlsctl, zwords);
   struct VOLCANIC_CR_ISP_ZLSCTL zc_u = pvr_csb_unpack(&zlsctl, CR_ISP_ZLSCTL);
   struct VOLCANIC_CR_ZLS_WORD0 zw0_u = pvr_csb_unpack(&zwords[0], CR_ZLS_WORD0);
   struct VOLCANIC_CR_ZLS_WORD1 zw1_u = pvr_csb_unpack(&zwords[1], CR_ZLS_WORD1);
   struct VOLCANIC_CR_ZLS_WORD2 zw2_u = pvr_csb_unpack(&zwords[2], CR_ZLS_WORD2);
   assert(zc_u.zformat == VOLCANIC_CR_ZLS_FORMAT_D24S8 &&
          zc_u.zloaden && zc_u.zstoreen);
   assert(zw0_u.size_x_log2 == 11U && zw0_u.size_y_log2 == 12U &&
          zw0_u.twiddled && zw0_u.fbcdc_enable);
   assert(zw1_u.max_x_m1 == 1079U && zw1_u.max_y_m1 == 2423U);
   assert(zw2_u.stride_m1 == 1087U);

   /* 9. Verified Volcanic KMD_STREAM compute submit stream round-trip. */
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

   /* Verify force_linear_morton=false (PVR_VOLCANIC_CDM_ITEM=0 -> 2D_MORTON)
    * encodes VOLCANIC_CR_CDM_ITEM_MODE_2D_MORTON when compute_morton_capable.
    */
   struct pvr_device_info dev_morton = dev_info;
   dev_morton.features.has_compute_morton_capable = true;
   struct pvr_volcanic_kmd_compute_stream_info kmd_morton0 = kmd_info;
   kmd_morton0.force_linear_morton = false;
   uint8_t kmd_buf_lin[128] = { 0 };
   uint8_t kmd_buf0[128] = { 0 };
   uint32_t kmd_len_lin = pvr_volcanic_pack_kmd_compute_stream(&dev_morton,
                                                               &kmd_info,
                                                               kmd_buf_lin,
                                                               sizeof(kmd_buf_lin));
   uint32_t kmd_len0 = pvr_volcanic_pack_kmd_compute_stream(&dev_morton,
                                                            &kmd_morton0,
                                                            kmd_buf0,
                                                            sizeof(kmd_buf0));
   assert(kmd_len_lin == kmd_len0 && kmd_len0 >= 40U);
   struct VOLCANIC_CR_CDM_ITEM item_lin =
      pvr_csb_unpack((uint32_t *)&kmd_buf_lin[36], CR_CDM_ITEM);
   struct VOLCANIC_CR_CDM_ITEM item_2d =
      pvr_csb_unpack((uint32_t *)&kmd_buf0[36], CR_CDM_ITEM);
   assert(item_lin.mode == VOLCANIC_CR_CDM_ITEM_MODE_FORCE_LINEAR);
   assert(item_2d.mode == VOLCANIC_CR_CDM_ITEM_MODE_2D_MORTON);

   assert(hdr.length == kmd_len);
   assert(bct.border_colour_table_address.addr == UINT64_C(0x8000001000));
   assert(cs_base.addr.addr == UINT64_C(0x8000020000));
   assert(ctx_base.addr.addr == UINT64_C(0x8000030000));

   printf("PASS: pvr_volcanic_csbgen (CDM/DCE/PPP/CR/SOFT_RESET/ZLSv2/KMD_STREAM/TEXSTATE/PBESTATE/IPF)\n");
   return 0;
}
