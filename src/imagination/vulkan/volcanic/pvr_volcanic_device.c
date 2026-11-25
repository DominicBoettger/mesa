/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_device.h"

#include <assert.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_utils.h"
#include "pvr_descriptor_set.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "vk_log.h"

VkResult PVR_PER_ARCH(create_device)(struct pvr_physical_device *pdevice,
                                     const VkDeviceCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkDevice *pDevice)
{
   const struct pvr_device_info *dev_info = &pdevice->dev_info;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);

   (void)pAllocator;
   (void)pDevice;

   const uint32_t tile_x = PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, 32U);
   const uint32_t tile_y = PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, 32U);
   const uint32_t num_spus = volcanic_get_num_spus(dev_info);
   const uint32_t num_clusters =
      PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 6U);
   const uint32_t mmu_version =
      PVR_GET_FEATURE_VALUE(dev_info, mmu_version, VOLCANIC_MMU_VERSION);

   pvr_finishme(
      "Volcanic VkDevice creation for %s (%u.%u.%u.%u, %ux%u tiles, "
      "%u SPUs / %u USC clusters, MMUv%u) requires Stage G2/G3 VDM/PPP CSB "
      "emission and Volcanic USC ISA binary encoding in pco.",
      dev_info->ident.public_name,
      dev_info->ident.b,
      dev_info->ident.v,
      dev_info->ident.n,
      dev_info->ident.c,
      tile_x,
      tile_y,
      num_spus,
      num_clusters,
      mmu_version);

   return vk_errorf(pdevice->instance,
                    VK_ERROR_INCOMPATIBLE_DRIVER,
                    "PowerVR Volcanic (%s) device creation is staged for "
                    "live Stage G2/G3 bring-up",
                    dev_info->ident.public_name);
}

void PVR_PER_ARCH(destroy_device)(struct pvr_device *device,
                                  const VkAllocationCallbacks *pAllocator)
{
   (void)device;
   (void)pAllocator;
}

void PVR_PER_ARCH(descriptor_set_write_immutable_samplers)(
   struct pvr_descriptor_set_layout *layout,
   struct pvr_descriptor_set *set)
{
   (void)layout;
   (void)set;
   pvr_finishme("Volcanic immutable sampler descriptor writes pending Stage G3");
}
