/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "pco.h"
#include "pco_internal.h"
#include "pvr_device_info.h"
#include "util/ralloc.h"

int main(void)
{
   struct pvr_device_info rogue_info = { 0 };
   struct pvr_device_info volcanic_info = { 0 };
   struct pvr_device_runtime_info runtime_info = { 0 };
   struct pco_target_info rogue_target = { 0 };
   struct pco_target_info volcanic_target = { 0 };

   assert(pvr_device_info_init(&rogue_info, PVR_BVNC_PACK(36, 53, 104, 796)) == 0);
   assert(pvr_device_info_init(&volcanic_info, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0);

   pco_get_target_info(&rogue_info, &rogue_target);
   pco_get_target_info(&volcanic_info, &volcanic_target);

   /* Rogue BXS-4-64 baseline. */
   assert(rogue_target.arch == PVR_DEVICE_ARCH_ROGUE);
   assert(rogue_target.subgroup_size == 32U);
   assert(rogue_target.ballot_bit_size == 32U);
   assert(rogue_target.ballot_components == 1U);
   assert(rogue_target.max_instances_per_task == 32U);
   assert(rogue_target.tile_size_x == 16U && rogue_target.tile_size_y == 16U);
   assert(rogue_target.mmu_version == 3U);
   assert(!rogue_target.uses_volcanic_usc_isa);
   assert(rogue_target.binary_encoding_supported);
   assert(pco_arch_supports_binary_encoding(&rogue_info));

   /* Volcanic DXT-48-1536 delta. */
   assert(volcanic_target.arch == PVR_DEVICE_ARCH_VOLCANIC);
   assert(volcanic_target.subgroup_size == 128U);
   assert(volcanic_target.ballot_bit_size == 128U);
   assert(volcanic_target.ballot_components == 4U);
   assert(volcanic_target.max_instances_per_task == 128U);
   assert(volcanic_target.num_spus == 2U);
   assert(volcanic_target.num_clusters == 6U);
   assert(volcanic_target.tile_size_x == 32U && volcanic_target.tile_size_y == 32U);
   assert(volcanic_target.mmu_version == 4U);
   assert(volcanic_target.fbcdc_algorithm == 5U);
   assert(volcanic_target.fbcdc_architecture == 6U);
   assert(volcanic_target.uses_volcanic_usc_isa);
   assert(!volcanic_target.binary_encoding_supported);
   assert(!pco_arch_supports_binary_encoding(&volcanic_info));
   assert(!volcanic_target.supports_bda_40bit_global);
   assert(volcanic_target.has_brn65104);
   assert(volcanic_target.has_brn69700);
   assert(volcanic_target.has_brn74812);
   assert(volcanic_target.has_brn77899);

   /* Verify PCO context initializes cleanly for Volcanic DXT-48-1536. */
   pco_ctx *ctx = pco_ctx_create(&volcanic_info, &runtime_info, NULL);
   assert(ctx != NULL);
   assert(ctx->dev_info == &volcanic_info);
   assert(ctx->nir_options.max_samples == 4U);
   assert(ctx->spirv_options.phys_ssbo_addr_format ==
          nir_address_format_2x32bit_global);
   ralloc_free(ctx);

   printf("PASS: pvr_volcanic_compiler (PCO Rogue vs Volcanic DXT-48-1536 delta)\n");
   return 0;
}
