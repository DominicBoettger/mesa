/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_descriptor_set.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_sampler.h"
#include "vk_descriptor_update_template.h"

static void pvr_volcanic_write_sampler(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_sampler *sampler)
{
   if (!set->mapping || !sampler)
      return;

   uint8_t *dst = (uint8_t *)set->mapping + binding->offset +
                  elem * binding->stride;
   memcpy(dst, &sampler->descriptor, sizeof(sampler->descriptor));
}

void PVR_PER_ARCH(descriptor_set_write_immutable_samplers)(
   struct pvr_descriptor_set_layout *layout,
   struct pvr_descriptor_set *set)
{
   if (!layout || !set || !set->mapping)
      return;

   for (uint32_t b = 0; b < layout->binding_count; b++) {
      const struct pvr_descriptor_set_layout_binding *binding =
         &layout->bindings[b];

      if (!binding->immutable_samplers)
         continue;

      for (uint32_t i = 0; i < binding->immutable_sampler_count; i++) {
         pvr_volcanic_write_sampler(set,
                                    binding,
                                    i,
                                    binding->immutable_samplers[i]);
      }
   }
}

void PVR_PER_ARCH(UpdateDescriptorSets)(
   VkDevice _device,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   uint32_t descriptorCopyCount,
   const VkCopyDescriptorSet *pDescriptorCopies)
{
   (void)_device;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(pvr_descriptor_set, set, write->dstSet);
      const struct pvr_descriptor_set_layout *layout = set->layout;

      if (!set->mapping || write->dstBinding >= layout->binding_count)
         continue;

      const struct pvr_descriptor_set_layout_binding *binding =
         &layout->bindings[write->dstBinding];

      for (uint32_t j = 0; j < write->descriptorCount; j++) {
         uint32_t elem = write->dstArrayElement + j;
         uint8_t *dst = (uint8_t *)set->mapping + binding->offset +
                        elem * binding->stride;

         switch (write->descriptorType) {
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            const VkDescriptorBufferInfo *binfo = &write->pBufferInfo[j];
            VK_FROM_HANDLE(pvr_buffer, buf, binfo->buffer);
            struct pvr_buffer_descriptor desc = { 0 };

            if (buf) {
               desc.addr =
                  PVR_DEV_ADDR_OFFSET(buf->dev_addr, binfo->offset).addr;
               desc.size =
                  (uint32_t)vk_buffer_range(&buf->vk,
                                            binfo->offset,
                                            binfo->range);
               desc.offset = 0U;
               if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
                  fprintf(stderr,
                          "[pvr-volcanic] UpdateDescriptorSets binding=%u elem=%u "
                          "type=%d buf_dev_addr=0x%" PRIx64 " binfo_off=0x%" PRIx64
                          " desc_addr=0x%" PRIx64 " desc_size=%u\n",
                          write->dstBinding,
                          elem,
                          (int)write->descriptorType,
                          buf->dev_addr.addr,
                          (uint64_t)binfo->offset,
                          desc.addr,
                          desc.size);
               }
            }

            if (write->descriptorType ==
                   VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                write->descriptorType ==
                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
               set->dynamic_buffers[binding->dynamic_buffer_idx + elem] = desc;
            } else if (binding->stride >= sizeof(desc)) {
               memcpy(dst, &desc, sizeof(desc));
            }
            break;
         }

         case VK_DESCRIPTOR_TYPE_SAMPLER: {
            VK_FROM_HANDLE(pvr_sampler, sampler, write->pImageInfo[j].sampler);
            pvr_volcanic_write_sampler(set, binding, elem, sampler);
            break;
         }

         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
            VK_FROM_HANDLE(pvr_image_view,
                           iview,
                           write->pImageInfo[j].imageView);
            if (iview && binding->stride >= sizeof(iview->image_state[0])) {
               memcpy(dst,
                      &iview->image_state[PVR_TEXTURE_STATE_SAMPLE],
                      sizeof(iview->image_state[0]));
            }
            break;
         }

         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
            VK_FROM_HANDLE(pvr_image_view,
                           iview,
                           write->pImageInfo[j].imageView);
            VK_FROM_HANDLE(pvr_sampler, sampler, write->pImageInfo[j].sampler);
            if (iview && binding->stride >= sizeof(iview->image_state[0])) {
               memcpy(dst,
                      &iview->image_state[PVR_TEXTURE_STATE_SAMPLE],
                      sizeof(iview->image_state[0]));
            }
            if (sampler &&
                binding->stride >= sizeof(iview->image_state[0]) +
                                      sizeof(sampler->descriptor)) {
               memcpy(dst + sizeof(iview->image_state[0]),
                      &sampler->descriptor,
                      sizeof(sampler->descriptor));
            }
            break;
         }

         default:
            break;
         }
      }
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(pvr_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(pvr_descriptor_set, dst, copy->dstSet);

      if (!src->mapping || !dst->mapping)
         continue;
      if (copy->srcBinding >= src->layout->binding_count ||
          copy->dstBinding >= dst->layout->binding_count)
         continue;

      const struct pvr_descriptor_set_layout_binding *sb =
         &src->layout->bindings[copy->srcBinding];
      const struct pvr_descriptor_set_layout_binding *db =
         &dst->layout->bindings[copy->dstBinding];

      if (sb->stride == db->stride && sb->stride > 0U) {
         memcpy((uint8_t *)dst->mapping + db->offset +
                   copy->dstArrayElement * db->stride,
                (uint8_t *)src->mapping + sb->offset +
                   copy->srcArrayElement * sb->stride,
                copy->descriptorCount * sb->stride);
      }
   }
}

void PVR_PER_ARCH(UpdateDescriptorSetWithTemplate)(
   VkDevice _device,
   VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
   const void *pData)
{
   (void)_device;
   (void)descriptorSet;
   (void)descriptorUpdateTemplate;
   (void)pData;
   pvr_finishme(
      "Volcanic UpdateDescriptorSetWithTemplate pending full descriptor ABI");
}
