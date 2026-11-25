/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_object.h"

VkResult PVR_PER_ARCH(CreateRenderPass2)(
   VkDevice _device,
   const VkRenderPassCreateInfo2 *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkRenderPass *pRenderPass)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_volcanic_render_pass *pass;

   pass = vk_object_zalloc(&device->vk,
                           pAllocator,
                           sizeof(*pass),
                           VK_OBJECT_TYPE_RENDER_PASS);
   if (!pass)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pass->attachment_count = pCreateInfo->attachmentCount;
   pass->subpass_count = pCreateInfo->subpassCount;

   if (pass->attachment_count > 0U) {
      pass->attachment_formats =
         vk_alloc2(&device->vk.alloc,
                   pAllocator,
                   pass->attachment_count * sizeof(*pass->attachment_formats),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pass->attachment_formats) {
         vk_object_free(&device->vk, pAllocator, pass);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      for (uint32_t i = 0; i < pass->attachment_count; i++)
         pass->attachment_formats[i] = pCreateInfo->pAttachments[i].format;
   }

   *pRenderPass = pvr_volcanic_render_pass_to_handle(pass);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyRenderPass)(VkDevice _device,
                                     VkRenderPass _pass,
                                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, _pass);

   if (!pass)
      return;

   vk_free2(&device->vk.alloc, pAllocator, pass->attachment_formats);
   vk_object_free(&device->vk, pAllocator, pass);
}

void PVR_PER_ARCH(GetRenderAreaGranularity)(VkDevice _device,
                                            VkRenderPass renderPass,
                                            VkExtent2D *pGranularity)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   (void)renderPass;

   /* Multi-BVNC Volcanic tile granularity (32x32 on DXT-48-1536). */
   pGranularity->width =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, VOLCANIC_TILE_SIZE_X);
   pGranularity->height =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, VOLCANIC_TILE_SIZE_Y);
}

VkResult PVR_PER_ARCH(CreateFramebuffer)(
   VkDevice _device,
   const VkFramebufferCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkFramebuffer *pFramebuffer)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_volcanic_framebuffer *fb;

   fb = vk_object_zalloc(&device->vk,
                         pAllocator,
                         sizeof(*fb),
                         VK_OBJECT_TYPE_FRAMEBUFFER);
   if (!fb)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   fb->width = pCreateInfo->width;
   fb->height = pCreateInfo->height;
   fb->layers = pCreateInfo->layers;
   fb->attachment_count = pCreateInfo->attachmentCount;

   if (fb->attachment_count > 0U && pCreateInfo->pAttachments) {
      fb->attachments =
         vk_alloc2(&device->vk.alloc,
                   pAllocator,
                   fb->attachment_count * sizeof(*fb->attachments),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!fb->attachments) {
         vk_object_free(&device->vk, pAllocator, fb);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      for (uint32_t i = 0; i < fb->attachment_count; i++) {
         fb->attachments[i] =
            pvr_image_view_from_handle(pCreateInfo->pAttachments[i]);
      }
   }

   *pFramebuffer = pvr_volcanic_framebuffer_to_handle(fb);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyFramebuffer)(VkDevice _device,
                                      VkFramebuffer _fb,
                                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_framebuffer, fb, _fb);

   if (!fb)
      return;

   vk_free2(&device->vk.alloc, pAllocator, fb->attachments);
   vk_object_free(&device->vk, pAllocator, fb);
}
