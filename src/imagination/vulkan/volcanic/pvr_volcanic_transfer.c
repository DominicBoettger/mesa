/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Volcanic queue-ordered UMA coherent transfers: copies, clears, fills and
 * blits are recorded on a PVR_SUB_CMD_TYPE_TRANSFER sub-command and executed
 * on the CPU at queue-submit time (see pvr_volcanic_queue.c), after waiting
 * for prior GPU work. All Volcanic 1D/2D optimal images are linear, so every
 * image transfer reduces to exact linear row copies via the image plane
 * layouts. Optimal 3D images use twiddled block addresses.
 */

#include "util/rango_submit_trace.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/texcompress_etc.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_format.h"
#include "vk_log.h"

/* ------------------------------------------------------------------ */
/* Record helpers                                                      */
/* ------------------------------------------------------------------ */

static struct pvr_volcanic_transfer_op *
pvr_volcanic_transfer_op_begin(struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                            PVR_SUB_CMD_TYPE_TRANSFER);
   if (!sub_cmd)
      return NULL;
   struct pvr_volcanic_transfer_op *op =
      util_dynarray_grow_zero(&sub_cmd->transfer_ops,
                              struct pvr_volcanic_transfer_op,
                              1);
   if (!op) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   return op;
}

/* The single-layer part of a buffer <-> image region: a TDM job writes
 * one array layer.
 */
static void buffer_image_region_layer(const struct pvr_image *image,
                                      const VkBufferImageCopy2 *region,
                                      uint32_t layer,
                                      VkBufferImageCopy2 *layer_region)
{
   const VkFormat format =
      vk_format_get_aspect_format(image->vk.format,
                                  region->imageSubresource.aspectMask);
   const uint64_t row_blocks =
      DIV_ROUND_UP(region->bufferRowLength ? region->bufferRowLength
                                           : region->imageExtent.width,
                   vk_format_get_blockwidth(format));
   const uint64_t image_rows =
      DIV_ROUND_UP(region->bufferImageHeight ? region->bufferImageHeight
                                             : region->imageExtent.height,
                   vk_format_get_blockheight(format));

   *layer_region = *region;
   layer_region->bufferOffset +=
      layer * row_blocks * image_rows * vk_format_get_blocksize(format);
   layer_region->imageSubresource.baseArrayLayer += layer;
   layer_region->imageSubresource.layerCount = 1U;
}

/* ------------------------------------------------------------------ */
/* Command entrypoints                                                 */
/* ------------------------------------------------------------------ */

void pvr_volcanic_record_copy_buffer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   if (!pCopyBufferInfo || pCopyBufferInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pCopyBufferInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER;
      op->src_buffer = pCopyBufferInfo->srcBuffer;
      op->dst_buffer = pCopyBufferInfo->dstBuffer;
      op->buffer_region = pCopyBufferInfo->pRegions[i];
   }
}

void PVR_PER_ARCH(CmdCopyImage2)(VkCommandBuffer commandBuffer,
                                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pCopyImageInfo || pCopyImageInfo->regionCount == 0U)
      return;
   VK_FROM_HANDLE(pvr_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, pCopyImageInfo->dstImage);
   const bool tdm = cmd_buffer->device->pdevice->dev_info.quirks.has_laguna_tdm;
   for (uint32_t i = 0U; i < pCopyImageInfo->regionCount; i++) {
      const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
      /* A TDM job writes one array layer. 3D images keep one op. */
      const uint32_t layers =
         tdm && src->vk.image_type != VK_IMAGE_TYPE_3D &&
               dst->vk.image_type != VK_IMAGE_TYPE_3D
            ? vk_image_subresource_layer_count(&src->vk,
                                               &region->srcSubresource)
            : 1U;
      for (uint32_t layer = 0U; layer < layers; layer++) {
         struct pvr_volcanic_transfer_op *op =
            pvr_volcanic_transfer_op_begin(cmd_buffer);
         if (!op)
            return;
         op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE;
         op->src_image = pCopyImageInfo->srcImage;
         op->dst_image = pCopyImageInfo->dstImage;
         op->image_region = *region;
         if (!tdm)
            continue;

         if (layers > 1U) {
            op->image_region.srcSubresource.baseArrayLayer += layer;
            op->image_region.srcSubresource.layerCount = 1U;
            op->image_region.dstSubresource.baseArrayLayer += layer;
            op->image_region.dstSubresource.layerCount = 1U;
         }
         op->tdm = pvr_volcanic_tdm_record_image_to_image(
            cmd_buffer, src, dst, &op->image_region, &op->tdm_kick);
         if (cmd_buffer->status != VK_SUCCESS)
            return;
      }
   }
}

void PVR_PER_ARCH(CmdCopyBufferToImage2)(
   VkCommandBuffer commandBuffer,
   const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pCopyBufferToImageInfo || pCopyBufferToImageInfo->regionCount == 0U)
      return;
   RANGO_UPLOAD_CALLER(caller, cmd_buffer, pCopyBufferToImageInfo->regionCount);
   VK_FROM_HANDLE(pvr_buffer, buffer, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(pvr_image, image, pCopyBufferToImageInfo->dstImage);
   const bool tdm = cmd_buffer->device->pdevice->dev_info.quirks.has_laguna_tdm;
   for (uint32_t i = 0U; i < pCopyBufferToImageInfo->regionCount; i++) {
      const VkBufferImageCopy2 *region = &pCopyBufferToImageInfo->pRegions[i];
      /* A TDM job writes one array layer. */
      const uint32_t layers =
         tdm ? vk_image_subresource_layer_count(&image->vk,
                                                &region->imageSubresource)
             : 1U;
      for (uint32_t layer = 0U; layer < layers; layer++) {
         struct pvr_volcanic_transfer_op *op =
            pvr_volcanic_transfer_op_begin(cmd_buffer);
         if (!op)
            return;
         RANGO_PHASE(record, UPLOAD_RECORD, cmd_buffer, i,
                     ((uint64_t)region->imageExtent.width << 32) |
                     region->imageExtent.height);
         op->trace_upload_slot = record;
         op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE;
         op->src_buffer = pCopyBufferToImageInfo->srcBuffer;
         op->dst_image = pCopyBufferToImageInfo->dstImage;
         op->buffer_image_region = *region;
         if (!tdm)
            continue;

         buffer_image_region_layer(image, region, layer,
                                   &op->buffer_image_region);
         op->tdm = pvr_volcanic_tdm_record_buffer_to_image(
            cmd_buffer, buffer, image, &op->buffer_image_region,
            &op->tdm_kick);
         if (cmd_buffer->status != VK_SUCCESS)
            return;
      }
   }
}

void PVR_PER_ARCH(CmdCopyImageToBuffer2)(
   VkCommandBuffer commandBuffer,
   const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pCopyImageToBufferInfo || pCopyImageToBufferInfo->regionCount == 0U)
      return;
   VK_FROM_HANDLE(pvr_image, image, pCopyImageToBufferInfo->srcImage);
   VK_FROM_HANDLE(pvr_buffer, buffer, pCopyImageToBufferInfo->dstBuffer);
   const bool tdm = cmd_buffer->device->pdevice->dev_info.quirks.has_laguna_tdm;
   for (uint32_t i = 0U; i < pCopyImageToBufferInfo->regionCount; i++) {
      const VkBufferImageCopy2 *region = &pCopyImageToBufferInfo->pRegions[i];
      const uint32_t layers =
         tdm ? vk_image_subresource_layer_count(&image->vk,
                                                &region->imageSubresource)
             : 1U;
      for (uint32_t layer = 0U; layer < layers; layer++) {
         struct pvr_volcanic_transfer_op *op =
            pvr_volcanic_transfer_op_begin(cmd_buffer);
         if (!op)
            return;
         op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER;
         op->src_image = pCopyImageToBufferInfo->srcImage;
         op->dst_buffer = pCopyImageToBufferInfo->dstBuffer;
         op->buffer_image_region = *region;
         if (!tdm)
            continue;

         buffer_image_region_layer(image, region, layer,
                                   &op->buffer_image_region);
         op->tdm = pvr_volcanic_tdm_record_image_to_buffer(
            cmd_buffer, image, buffer, &op->buffer_image_region,
            &op->tdm_kick);
         if (cmd_buffer->status != VK_SUCCESS)
            return;
      }
   }
}

void PVR_PER_ARCH(CmdClearColorImage)(VkCommandBuffer commandBuffer,
                                       VkImage image,
                                       VkImageLayout imageLayout,
                                       const VkClearColorValue *pClearColor,
                                       uint32_t rangeCount,
                                       const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_image, dst, image);
   (void)imageLayout;
   if (!image || !pClearColor || rangeCount == 0U)
      return;
   const bool tdm = cmd_buffer->device->pdevice->dev_info.quirks.has_laguna_tdm;
   for (uint32_t i = 0U; i < rangeCount; i++) {
      const VkImageSubresourceRange *range = &pRanges[i];
      if (!tdm) {
         struct pvr_volcanic_transfer_op *op =
            pvr_volcanic_transfer_op_begin(cmd_buffer);
         if (!op)
            return;
         op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE;
         op->dst_image = image;
         op->clear_color = *pClearColor;
         op->clear_range = *range;
         continue;
      }

      /* A TDM job clears one level of one array layer. */
      const uint32_t levels = vk_image_subresource_level_count(&dst->vk, range);
      const uint32_t layers = vk_image_subresource_layer_count(&dst->vk, range);
      for (uint32_t level = 0U; level < levels; level++) {
         for (uint32_t layer = 0U; layer < layers; layer++) {
            struct pvr_volcanic_transfer_op *op =
               pvr_volcanic_transfer_op_begin(cmd_buffer);
            if (!op)
               return;
            op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE;
            op->dst_image = image;
            op->clear_color = *pClearColor;
            op->clear_range = (VkImageSubresourceRange){
               .aspectMask = range->aspectMask,
               .baseMipLevel = range->baseMipLevel + level,
               .levelCount = 1U,
               .baseArrayLayer = range->baseArrayLayer + layer,
               .layerCount = 1U,
            };
            op->tdm = pvr_volcanic_tdm_record_clear_color_image(
               cmd_buffer,
               dst,
               pClearColor,
               &op->clear_range,
               &op->tdm_kick);
            if (cmd_buffer->status != VK_SUCCESS)
               return;
         }
      }
   }
}

void pvr_volcanic_record_fill_buffer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     VkBuffer dstBuffer,
                                     VkDeviceSize dstOffset,
                                     VkDeviceSize fillSize,
                                     uint32_t data)
{
   VK_FROM_HANDLE(pvr_buffer, dst, dstBuffer);
   if (!dst)
      return;
   VkDeviceSize size = vk_buffer_range(&dst->vk, dstOffset, fillSize);
   size &= ~3ULL;
   if (size == 0U)
      return;
   if (!cmd_buffer->device->pdevice->dev_info.quirks.has_laguna_tdm) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER;
      op->dst_buffer = dstBuffer;
      op->fill_offset = dstOffset;
      op->fill_size = size;
      op->fill_data = data;
      return;
   }

   /* One TDM job per block of full rows and one for the last, shorter row;
    * each op still describes its part for the CPU path.
    */
   uint64_t dwords = size / 4U;
   VkDeviceSize offset = dstOffset;
   while (dwords) {
      uint32_t width, rows;
      if (dwords >= PVR_VOLCANIC_TDM_FILL_ROW_DWORDS) {
         width = PVR_VOLCANIC_TDM_FILL_ROW_DWORDS;
         rows = (uint32_t)MIN2(dwords / width, PVR_VOLCANIC_TDM_FILL_MAX_ROWS);
      } else {
         width = (uint32_t)dwords;
         rows = 1U;
      }
      const VkDeviceSize bytes = (VkDeviceSize)width * rows * 4U;

      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER;
      op->dst_buffer = dstBuffer;
      op->fill_offset = offset;
      op->fill_size = bytes;
      op->fill_data = data;
      op->tdm = pvr_volcanic_tdm_record_fill_buffer(cmd_buffer,
                                                    dst,
                                                    offset,
                                                    width,
                                                    rows,
                                                    data,
                                                    &op->tdm_kick);
      if (cmd_buffer->status != VK_SUCCESS)
         return;

      offset += bytes;
      dwords -= (uint64_t)width * rows;
   }
}

void PVR_PER_ARCH(CmdUpdateBuffer)(VkCommandBuffer commandBuffer,
                                   VkBuffer dstBuffer,
                                   VkDeviceSize dstOffset,
                                   VkDeviceSize dataSize,
                                   const void *pData)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pData || dataSize == 0U)
      return;
   struct pvr_volcanic_transfer_op *op = pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER;
   op->dst_buffer = dstBuffer;
   op->update_offset = dstOffset;
   op->update_size = (uint32_t)dataSize;
   op->update_data = vk_alloc(&cmd_buffer->vk.pool->alloc, dataSize, 4,
                              VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!op->update_data) {
      cmd_buffer->status = VK_ERROR_OUT_OF_HOST_MEMORY;
      return;
   }
   memcpy(op->update_data, pData, dataSize);
}

void PVR_PER_ARCH(CmdBlitImage2)(VkCommandBuffer commandBuffer,
                                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pBlitImageInfo || pBlitImageInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pBlitImageInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE;
      op->src_image = pBlitImageInfo->srcImage;
      op->dst_image = pBlitImageInfo->dstImage;
      op->blit_region = pBlitImageInfo->pRegions[i];
      op->blit_filter = pBlitImageInfo->filter;
   }
}

/* A resolve the CPU path can do: a multisampled colour source and a
 * single-sampled destination of the same uncompressed format (the
 * valid-usage rules), the source in the linear layout multisampled images
 * have. Anything else fails its submit, as a render with more than one
 * colour attachment does, and is named for the first few, rather than
 * leaving the destination unwritten.
 */
static bool resolve_supported(struct pvr_device *device,
                              const struct pvr_image *src,
                              const struct pvr_image *dst)
{
   const enum pipe_format pf = vk_format_to_pipe_format(src->vk.format);
   if (src->vk.samples > VK_SAMPLE_COUNT_1_BIT &&
       dst->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
       src->vk.format == dst->vk.format &&
       src->vk.aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
       src->memlayout == PVR_MEMLAYOUT_LINEAR && pf != PIPE_FORMAT_NONE &&
       !util_format_is_compressed(pf) &&
       vk_format_get_blocksize(src->vk.format) <= 16U)
      return true;

   if (p_atomic_inc_return(&device->volcanic_resolve_refusal_logged) <= 4U) {
      mesa_logw("pvr: Volcanic cannot resolve this image pair, resolve "
                "refused: src %s samples=%u memlayout=%u, dst %s samples=%u",
                vk_Format_to_str(src->vk.format), (unsigned)src->vk.samples,
                (unsigned)src->memlayout, vk_Format_to_str(dst->vk.format),
                (unsigned)dst->vk.samples);
   }
   return false;
}

/* Stock resolves through RGXTQPrepare -> TQ_Blit -> TQ_SetupBlitMSAA, a
 * TDM job per region. Until that runs here, the CPU path resolves at
 * submit time (exec_resolve).
 */
void PVR_PER_ARCH(CmdResolveImage2)(VkCommandBuffer commandBuffer,
                                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pResolveImageInfo || pResolveImageInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pResolveImageInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_RESOLVE_IMAGE;
      op->src_image = pResolveImageInfo->srcImage;
      op->dst_image = pResolveImageInfo->dstImage;
      op->resolve_region = pResolveImageInfo->pRegions[i];
   }
}

/* ------------------------------------------------------------------ */
/* Execution                                                           */
/* ------------------------------------------------------------------ */

struct transfer_map {
   struct pvr_winsys_bo *bo;
   struct pvr_image *image;
   bool cached_upload;
   bool cached_upload_strided;
   VkBufferUsageFlags2 buffer_usage;
   uint8_t *data;
   VkDeviceSize size;
};

static VkResult transfer_map(const struct pvr_winsys_ops *ops,
                             VkBuffer buffer_handle,
                             VkImage image_handle,
                             bool write,
                             struct transfer_map *map)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, buffer_handle);
   VK_FROM_HANDLE(pvr_image, image, image_handle);
   if (!image && !buffer)
      return VK_SUCCESS;
   if (buffer && buffer->cached_upload)
      return VK_ERROR_DEVICE_LOST;

   struct pvr_winsys_vma *vma = image ? image->vma : buffer->vma;
   if (!vma || !vma->bo || vma->bo->size > SIZE_MAX ||
       vma->bo_offset > vma->bo->size)
      return VK_ERROR_MEMORY_MAP_FAILED;

   struct pvr_winsys_bo *bo = vma->bo;
   VkResult result = ops->buffer_map(bo, NULL);
   if (result != VK_SUCCESS)
      return result;

   if (ops->buffer_cpu_sync) {
      result = ops->buffer_cpu_sync(bo, true, !write, write);
      if (result != VK_SUCCESS) {
         ops->buffer_unmap(bo, false);
         return result;
      }
   }

   map->bo = bo;
   map->image = image;
   if (buffer)
      map->buffer_usage = buffer->vk.usage;
   map->data = (uint8_t *)bo->map + vma->bo_offset;
   map->size = MIN2(bo->size - vma->bo_offset,
                    image ? image->total_size : buffer->vk.size);
   return VK_SUCCESS;
}

static VkResult transfer_unmap(const struct transfer_map *map, bool write)
{
   if (!map->bo)
      return VK_SUCCESS;

   const struct pvr_winsys_ops *ops = map->bo->ws->ops;
   VkResult sync = VK_SUCCESS;
   if (ops->buffer_cpu_sync)
      sync = ops->buffer_cpu_sync(map->bo, false, !write, write);

   VkResult result = ops->buffer_unmap(map->bo, false);
   return sync != VK_SUCCESS ? sync : result;
}

static bool range_fits(uint64_t offset, uint64_t length, uint64_t size)
{
   return offset <= size && length <= size - offset;
}

/* Both VK_REMAINING_* sentinels are UINT32_MAX. */
static uint32_t bounded_count(uint32_t base, uint32_t count, uint32_t total)
{
   return base < total ? MIN2(count, total - base) : 0;
}

static uint32_t block_count(uint32_t texels, uint32_t block)
{
   return DIV_ROUND_UP((uint64_t)texels, block);
}

/* Coordinates and extents are in format blocks. The whole addressed mip,
 * including the last selected layer, is checked before forming pointers.
 */
struct transfer_surface {
   uint8_t *base;
   VkExtent3D extent;
   uint32_t layers;
   /* A multisampled image keeps the samples of a pixel next to each
    * other (sample s of pixel (x, y) at element (y * row + x) * samples + s,
    * measured on the device in msaa-7 and r7diag-1): its texel is a pixel's
    * samples together, bytes = samples * sample_bytes, and the row and
    * depth pitches span every sample.
    */
   unsigned bw, bh, bytes, copy_bytes, component_offset, samples, sample_bytes;
   uint64_t row_pitch, depth_pitch, layer_pitch, level_size;
   bool twiddled;
};

static bool image_surface(const struct transfer_map *map,
                          const VkImageSubresourceLayers *sub,
                          struct transfer_surface *s)
{
   const struct pvr_image *image = map->image;
   bool packed_ds = image->vk.aspects ==
                    (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
   bool whole_ds = packed_ds && sub->aspectMask == image->vk.aspects;
   if (sub->mipLevel >= image->vk.mip_levels ||
       sub->mipLevel >= ARRAY_SIZE(image->planes[0].mip_levels) ||
       !(sub->aspectMask & image->vk.aspects) ||
       (!whole_ds && !util_is_power_of_two_nonzero(sub->aspectMask)))
      return false;

   s->layers = bounded_count(sub->baseArrayLayer,
                             sub->layerCount,
                             image->vk.array_layers);
   if (!s->layers)
      return false;

   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, sub->aspectMask);
   unsigned plane_idx = plane - image->planes;
   VkFormat fmt = vk_format_get_plane_format(image->vk.format, plane_idx);
   if (vk_format_to_pipe_format(fmt) == PIPE_FORMAT_NONE)
      return false;

   s->bw = vk_format_get_blockwidth(fmt);
   s->bh = vk_format_get_blockheight(fmt);
   s->bytes = vk_format_get_blocksize(fmt);
   if (!s->bw || !s->bh || !s->bytes)
      return false;

   s->copy_bytes = s->bytes;
   s->component_offset = 0;
   if (packed_ds && !whole_ds) {
      unsigned depth_bytes =
         util_format_description(vk_format_to_pipe_format(fmt))->channel[0].size /
         8;
      s->component_offset =
         sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT ? depth_bytes : 0;
      s->copy_bytes =
         sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT ? 1 : depth_bytes;
   }

   s->extent = vk_image_mip_level_extent(&image->vk, sub->mipLevel);
   s->extent.width =
      vk_format_get_plane_width(image->vk.format, plane_idx, s->extent.width);
   s->extent.height =
      vk_format_get_plane_height(image->vk.format, plane_idx, s->extent.height);
   s->extent.width = block_count(s->extent.width, s->bw);
   s->extent.height = block_count(s->extent.height, s->bh);

   VkImageSubresource resource = { sub->aspectMask,
                                   sub->mipLevel,
                                   sub->baseArrayLayer };
   VkSubresourceLayout layout;
   pvr_get_image_subresource_layout(image, &resource, &layout);
   s->samples = image->vk.samples;
   s->sample_bytes = s->bytes;
   s->row_pitch = layout.rowPitch;
   s->depth_pitch = layout.depthPitch;
   s->layer_pitch = layout.arrayPitch;
   s->level_size = layout.size;
   s->twiddled = image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED;
   if (s->samples > 1) {
      if (s->twiddled || s->bw != 1 || s->bh != 1)
         return false;
      s->bytes *= s->samples;
      if (s->copy_bytes == s->sample_bytes)
         s->copy_bytes = s->bytes;
      s->row_pitch *= s->samples;
      s->depth_pitch *= s->samples;
   }

   if (!range_fits(layout.offset, layout.size, map->size) ||
       !layout.arrayPitch || layout.size > layout.arrayPitch ||
       s->layers - 1 >
          (map->size - layout.offset - layout.size) / layout.arrayPitch ||
       (uint64_t)s->extent.width * s->bytes > s->row_pitch || !s->row_pitch ||
       s->extent.height > s->depth_pitch / s->row_pitch || !s->depth_pitch ||
       s->extent.depth > s->level_size / s->depth_pitch)
      return false;

   if (s->twiddled) {
      /* Twiddling rounds each block dimension up to a power of two and
       * allocates a minimum 4x4x4 cube, including for small mips.
       */
      uint64_t width = MAX2(util_next_power_of_two(s->extent.width), 4);
      uint64_t height = MAX2(util_next_power_of_two(s->extent.height), 4);
      uint64_t depth = MAX2(util_next_power_of_two(s->extent.depth), 4);
      if (width * height > s->level_size / s->bytes / depth)
         return false;
   }

   s->base = map->data + layout.offset;
   return true;
}

/* Same ordering as usclib_twiddle3d: 4x4 slices inside a 4x4x4 cube,
 * followed by interleaved cube coordinates on the remaining active axes.
 */
static uint64_t twiddled_block(const struct transfer_surface *s,
                               uint32_t x,
                               uint32_t y,
                               uint32_t z)
{
   uint64_t index = (y & 1) | ((x & 1) << 1) | ((y & 2) << 1) | ((x & 2) << 2) |
                    ((z & 3) << 4);
   unsigned shift = 6;
   for (uint64_t bit = 4;
        bit < MAX3(s->extent.width, s->extent.height, s->extent.depth);
        bit <<= 1) {
      if (bit < s->extent.height)
         index |= (uint64_t)!!(y & bit) << shift++;
      if (bit < s->extent.width)
         index |= (uint64_t)!!(x & bit) << shift++;
      if (bit < s->extent.depth)
         index |= (uint64_t)!!(z & bit) << shift++;
   }
   return index;
}

static uint8_t *surface_ptr(const struct transfer_surface *s,
                            uint32_t layer,
                            uint32_t z,
                            uint32_t y,
                            uint32_t x)
{
   uint64_t offset = s->twiddled ? twiddled_block(s, x, y, z) * s->bytes
                                 : z * s->depth_pitch + y * s->row_pitch +
                                      (uint64_t)x * s->bytes;
   return s->base + layer * s->layer_pitch + offset + s->component_offset;
}

static bool copy_origin(const struct transfer_surface *s,
                        VkOffset3D offset,
                        VkExtent3D extent,
                        VkOffset3D *origin)
{
   if (offset.x < 0 || offset.y < 0 || offset.z < 0 || offset.x % s->bw ||
       offset.y % s->bh)
      return false;
   *origin = (VkOffset3D){ offset.x / s->bw, offset.y / s->bh, offset.z };
   return range_fits(origin->x, extent.width, s->extent.width) &&
          range_fits(origin->y, extent.height, s->extent.height) &&
          range_fits(origin->z, extent.depth, s->extent.depth);
}

static void copy_slice(const struct transfer_surface *src,
                       const struct transfer_surface *dst,
                       VkOffset3D so,
                       VkOffset3D doff,
                       uint32_t sl,
                       uint32_t dl,
                       VkExtent3D extent)
{
   const uint32_t step = src->twiddled || dst->twiddled ||
                               src->copy_bytes != src->bytes ||
                               dst->copy_bytes != dst->bytes
                            ? 1
                            : extent.width;
   for (uint32_t y = 0; y < extent.height; y++) {
      for (uint32_t x = 0; x < extent.width; x += step) {
         memcpy(surface_ptr(dst, dl, doff.z, doff.y + y, doff.x + x),
                surface_ptr(src, sl, so.z, so.y + y, so.x + x),
                (size_t)step * src->copy_bytes);
      }
   }
}

static VkResult exec_image_copy(const VkImageCopy2 *r,
                                const struct transfer_map *src,
                                const struct transfer_map *dst)
{
   struct transfer_surface s, d;
   if (!image_surface(src, &r->srcSubresource, &s) ||
       !image_surface(dst, &r->dstSubresource, &d) ||
       s.copy_bytes != d.copy_bytes || src->image->vk.samples != dst->image->vk.samples)
      return VK_ERROR_UNKNOWN;

   /* The extent is expressed in source texels for size-compatible formats
    * with different block dimensions. A 2D array layer can be a 3D slice.
    */
   VkExtent3D extent = { block_count(r->extent.width, s.bw),
                         block_count(r->extent.height, s.bh),
                         1 };
   bool src_3d = src->image->vk.image_type == VK_IMAGE_TYPE_3D;
   bool dst_3d = dst->image->vk.image_type == VK_IMAGE_TYPE_3D;
   uint32_t slices = src_3d || dst_3d ? r->extent.depth
                                      : MIN2(s.layers, d.layers);
   VkOffset3D so, doff;
   if (!copy_origin(&s, r->srcOffset, extent, &so) ||
       !copy_origin(&d, r->dstOffset, extent, &doff) ||
       slices > (src_3d ? s.extent.depth - so.z : s.layers) ||
       slices > (dst_3d ? d.extent.depth - doff.z : d.layers))
      return VK_ERROR_UNKNOWN;

   /* A whole texel holds every sample; one aspect of a packed
    * depth/stencil texel is copied sample by sample.
    */
   const unsigned passes = s.copy_bytes == s.bytes ? 1 : s.samples;
   const unsigned src_component = s.component_offset;
   const unsigned dst_component = d.component_offset;
   for (unsigned sample = 0; sample < passes; ++sample) {
      s.component_offset = src_component + sample * s.sample_bytes;
      d.component_offset = dst_component + sample * d.sample_bytes;
      for (uint32_t i = 0; i < slices; i++) {
         VkOffset3D src_pos = { so.x, so.y, so.z + (src_3d ? i : 0) };
         VkOffset3D dst_pos = { doff.x, doff.y, doff.z + (dst_3d ? i : 0) };
         copy_slice(&s,
                    &d,
                    src_pos,
                    dst_pos,
                    src_3d ? 0 : i,
                    dst_3d ? 0 : i,
                    extent);
      }
   }
   return VK_SUCCESS;
}

static VkResult exec_buffer_image_copy(const VkBufferImageCopy2 *r,
                                       const struct transfer_map *buffer,
                                       const struct transfer_map *image,
                                       bool to_image)
{
   struct transfer_surface img;
   if (!image_surface(image, &r->imageSubresource, &img))
      return VK_ERROR_UNKNOWN;

   VkExtent3D extent = { block_count(r->imageExtent.width, img.bw),
                         block_count(r->imageExtent.height, img.bh),
                         r->imageExtent.depth };
   VkOffset3D origin;
   if (!extent.width || !extent.height || !extent.depth ||
       !copy_origin(&img, r->imageOffset, extent, &origin))
      return VK_ERROR_UNKNOWN;

   uint32_t width = r->bufferRowLength ? block_count(r->bufferRowLength, img.bw)
                                       : extent.width;
   uint32_t height = r->bufferImageHeight
                        ? block_count(r->bufferImageHeight, img.bh)
                        : extent.height;
   if (!util_is_power_of_two_nonzero(r->imageSubresource.aspectMask))
      return VK_ERROR_UNKNOWN;
   VkFormat buffer_format =
      vk_format_get_aspect_format(image->image->vk.format,
                                  r->imageSubresource.aspectMask);
   unsigned bytes = vk_format_get_blocksize(buffer_format);
   struct transfer_surface buf = {
      .bytes = bytes,
      .copy_bytes = img.copy_bytes,
      .row_pitch = (uint64_t)width * bytes,
   };
   if (!bytes || img.copy_bytes > bytes || width < extent.width ||
       height < extent.height ||
       __builtin_mul_overflow(buf.row_pitch, height, &buf.depth_pitch) ||
       __builtin_mul_overflow(buf.depth_pitch, extent.depth, &buf.layer_pitch))
      return VK_ERROR_UNKNOWN;

   /* The final slice need only contain the copied portion of its last row. */
   uint64_t last_row_end =
      (extent.height - 1) * buf.row_pitch + (uint64_t)extent.width * bytes;
   uint64_t last_layer_end =
      (extent.depth - 1) * buf.depth_pitch + last_row_end;
   if (!range_fits(r->bufferOffset, last_layer_end, buffer->size) ||
       img.layers - 1 >
          (buffer->size - r->bufferOffset - last_layer_end) / buf.layer_pitch)
      return VK_ERROR_UNKNOWN;

   const bool block_copy =
      img.twiddled || img.copy_bytes != img.bytes || img.copy_bytes != buf.bytes;
   const unsigned copy_flags = to_image | (img.twiddled << 1) | (block_copy << 2) |
      (image->bo->is_imported << 3) |
      ((buffer->bo && buffer->bo->is_imported) << 4) | (buffer->cached_upload << 7) |
      (img.copy_bytes << 8) | (buffer->cached_upload_strided << 16);
   RANGO_PHASE(copy, BUFFER_IMAGE_COPY, r, copy_flags,
               ((uint64_t)MIN2(img.row_pitch, UINT32_MAX) << 32) |
               MIN2(buf.row_pitch, UINT32_MAX));
   if (copy) {
      const struct pvr_image *resource = image->image;
      RANGO_PHASE(format, COPY_IMAGE_FORMAT, resource, resource->vk.format,
                  resource->vk.usage);
      rango_submit_end(&format);
      RANGO_PHASE(dimensions, COPY_IMAGE_EXTENT, resource, resource->vk.tiling,
                  ((uint64_t)resource->vk.extent.width << 32) | resource->vk.extent.height);
      rango_submit_end(&dimensions);
      RANGO_PHASE(usage, COPY_BUFFER_USAGE, r, buffer_format, buffer->buffer_usage);
      rango_submit_end(&usage);
   }
   buf.base = buffer->data + r->bufferOffset;
   for (uint32_t layer = 0; layer < img.layers; layer++) {
      for (uint32_t z = 0; z < extent.depth; z++) {
         VkOffset3D io = { origin.x, origin.y, origin.z + z };
         VkOffset3D bo = { 0, 0, z };
         if (to_image)
            copy_slice(&buf, &img, bo, io, layer, layer, extent);
         else
            copy_slice(&img, &buf, io, bo, layer, layer, extent);
      }
   }
   return VK_SUCCESS;
}


__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL
rango_pvr_host_rgba8_upload_v1(VkImage handle, const void *source,
                              size_t pitch, uint32_t x, uint32_t y,
                              uint32_t width, uint32_t height);


extern void rango_pvr_host_reject(uint32_t reason, uint64_t detail)
   __attribute__((weak, visibility("default")));

/* Private v1 bridge for the pinned Zink carrier. The caller owns GPU-use
 * synchronization and supplies the CPU-readable rows of the source.
 */
__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL
rango_pvr_host_rgba8_upload_v1(VkImage handle, const void *source,
                              size_t pitch, uint32_t x, uint32_t y,
                              uint32_t width, uint32_t height)
{
   VK_FROM_HANDLE(pvr_image, image, handle);
   const VkImageUsageFlags2KHR usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   if (!image || !source || !width || !height ||
       image->vk.image_type != VK_IMAGE_TYPE_2D ||
       image->vk.format != VK_FORMAT_R8G8B8A8_UNORM ||
       image->vk.usage != usage || image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.mip_levels != 1 || image->vk.array_layers != 1 ||
       image->plane_count != 1 || image->memlayout != PVR_MEMLAYOUT_LINEAR ||
       image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       !image->vma || !image->vma->bo || image->vma->bo->is_imported ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                 VK_IMAGE_CREATE_PROTECTED_BIT))) {
      if (rango_pvr_host_reject)
         rango_pvr_host_reject(32, image ? image->memlayout : 0);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   if (!range_fits(x, width, image->vk.extent.width) ||
       !range_fits(y, height, image->vk.extent.height)) {
      if (rango_pvr_host_reject)
         rango_pvr_host_reject(33, ((uint64_t)width << 32) | height);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }
   size_t row_bytes;
   if (__builtin_mul_overflow((size_t)width, (size_t)4, &row_bytes) ||
       pitch < row_bytes || height - 1 > (SIZE_MAX - row_bytes) / pitch) {
      if (rango_pvr_host_reject)
         rango_pvr_host_reject(34, pitch);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   struct transfer_map dst = {0};
   VkResult result = transfer_map(image->vma->bo->ws->ops, VK_NULL_HANDLE,
                                  handle, true, &dst);
   if (result != VK_SUCCESS) {
      if (rango_pvr_host_reject)
         rango_pvr_host_reject(35, (uint32_t)result);
      return result;
   }

   struct transfer_surface surface;
   const VkImageSubresourceLayers layer = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
   if (!image_surface(&dst, &layer, &surface)) {
      if (rango_pvr_host_reject)
         rango_pvr_host_reject(36, 0);
      result = VK_ERROR_FEATURE_NOT_PRESENT;
   } else {
      const bool packed = !x && row_bytes == pitch && row_bytes == surface.row_pitch &&
                          row_bytes <= SIZE_MAX / height;
      RANGO_PHASE(upload, BUFFER_IMAGE_COPY, &surface,
                  1 | (packed << 5) | (1 << 6) | (4 << 8),
                  ((uint64_t)MIN2(surface.row_pitch, UINT32_MAX) << 32) |
                  MIN2(pitch, UINT32_MAX));
      if (packed)
         memcpy(surface_ptr(&surface, 0, 0, y, x), source, row_bytes * height);
      else
         for (uint32_t row = 0; row < height; row++)
            memcpy(surface_ptr(&surface, 0, 0, y + row, x),
                   (const uint8_t *)source + row * pitch, row_bytes);
#ifdef __aarch64__
      /* Order writes through the non-cacheable CPU mapping before subsequent
       * CPU/queue handoff to the GPU's outer shareable domain.
       */
      __asm__ volatile("dmb oshst" ::: "memory");
#endif
   }
   const VkResult unmap = transfer_unmap(&dst, true);
   if (unmap != VK_SUCCESS) {
      if (rango_pvr_host_reject)
         rango_pvr_host_reject(37, (uint32_t)unmap);
      return vk_device_set_lost(image->vk.base.device,
                                "private RGBA8 upload failed to end CPU access");
   }
   return result;
}

__attribute__((visibility("default")))
VKAPI_ATTR bool VKAPI_CALL
rango_pvr_cache_upload_v2(VkBuffer staging, VkImage target, const void *source,
                          size_t source_pitch, uint32_t width, uint32_t height);

__attribute__((visibility("default")))
VKAPI_ATTR bool VKAPI_CALL
rango_pvr_cache_upload_v2(VkBuffer staging, VkImage target, const void *source,
                          size_t source_pitch, uint32_t width, uint32_t height)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, staging);
   VK_FROM_HANDLE(pvr_image, image, target);

   size_t row_bytes, size;
   /* The source points at the first pixel of the box and may have the parent
    * buffer's pitch. Read only the box, including on the last row.
    */
   if (!width || !height ||
       __builtin_mul_overflow((size_t)width, (size_t)4, &row_bytes) ||
       __builtin_mul_overflow(row_bytes, (size_t)height, &size) ||
       size > 8 * 1024 * 1024 || source_pitch < row_bytes ||
       (height - 1) > (PTRDIFF_MAX - row_bytes) / source_pitch)
      return false;

   if (!buffer || !image || !source ||
       buffer->cached_upload || buffer->vk.size != size ||
       buffer->vk.base.device != image->vk.base.device ||
       !vk_to_pvr_device(buffer->vk.base.device)->ws->is_volcanic ||
       !(buffer->vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
       !image->vma || !image->vma->bo || image->vma->bo->is_imported ||
       image->memlayout != PVR_MEMLAYOUT_LINEAR ||
       image->vk.format != VK_FORMAT_R8G8B8A8_UNORM ||
       image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.usage != 0x97 || image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.mip_levels != 1 ||
       image->vk.array_layers != 1 || image->plane_count != 1 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                 VK_IMAGE_CREATE_PROTECTED_BIT)))
      return false;

   void *snapshot = malloc(size);
   if (!snapshot)
      return false;

   if (source_pitch == row_bytes) {
      memcpy(snapshot, source, size);
   } else {
      for (uint32_t row = 0; row < height; row++)
         memcpy((uint8_t *)snapshot + row * row_bytes,
                (const uint8_t *)source + row * source_pitch, row_bytes);
   }
   buffer->cached_upload_target = target;
   buffer->cached_upload_row_bytes = row_bytes;
   buffer->cached_upload_strided = source_pitch != row_bytes;
   buffer->cached_upload = snapshot;
   return true;
}

bool pvr_volcanic_pack_clear_texel(VkFormat format,
                                   const VkClearColorValue *color,
                                   uint8_t texel[static 16])
{
   const enum pipe_format fmt = vk_format_to_pipe_format(format);
   if (fmt == PIPE_FORMAT_NONE || util_format_is_compressed(fmt) ||
       vk_format_get_blockwidth(format) != 1 ||
       vk_format_get_blockheight(format) != 1 ||
       !vk_format_get_blocksize(format) ||
       vk_format_get_blocksize(format) > 16U)
      return false;
   const struct util_format_pack_description *pack =
      util_format_pack_description(fmt);
   if (util_format_is_pure_uint(fmt)   ? !pack->pack_rgba_uint
       : util_format_is_pure_sint(fmt) ? !pack->pack_rgba_sint
                                       : !pack->pack_rgba_float)
      return false;
   memset(texel, 0, 16U);
   util_format_pack_rgba(fmt, texel, color, 1);
   return true;
}

static VkResult exec_clear(const struct pvr_volcanic_transfer_op *op,
                           const struct transfer_map *dst)
{
   const struct vk_image *image = &dst->image->vk;
   const VkImageSubresourceRange *range = &op->clear_range;
   alignas(16) uint8_t pixel_bytes[16];
   if (range->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       image->aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
       !pvr_volcanic_pack_clear_texel(image->format,
                                      &op->clear_color,
                                      pixel_bytes))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   uint32_t levels =
      bounded_count(range->baseMipLevel, range->levelCount, image->mip_levels);
   uint32_t layers = bounded_count(range->baseArrayLayer,
                                   range->layerCount,
                                   image->array_layers);
   for (uint32_t m = 0; layers && m < levels; m++) {
      VkImageSubresourceLayers sub = { range->aspectMask,
                                       range->baseMipLevel + m,
                                       range->baseArrayLayer,
                                       layers };
      struct transfer_surface s;
      if (!image_surface(dst, &sub, &s))
         return VK_ERROR_UNKNOWN;
      /* The clear value in every sample of the texel. */
      alignas(16) uint8_t texel[16 * 16];
      if (s.bytes > sizeof(texel) || s.sample_bytes > sizeof(pixel_bytes))
         return VK_ERROR_UNKNOWN;
      for (unsigned i = 0; i < s.samples; i++)
         memcpy(texel + i * s.sample_bytes, pixel_bytes, s.sample_bytes);
      for (uint32_t l = 0; l < layers; l++)
         for (uint32_t z = 0; z < s.extent.depth; z++)
            for (uint32_t y = 0; y < s.extent.height; y++)
               for (uint32_t x = 0; x < s.extent.width; x++)
                  memcpy(surface_ptr(&s, l, z, y, x), texel, s.bytes);
   }
   return VK_SUCCESS;
}

struct blit_axis {
   int32_t first, end, src_min;
   int64_t src_length, dst_length;
   bool reverse;
};

static bool blit_axis_init(struct blit_axis *axis,
                           int32_t s0,
                           int32_t s1,
                           uint32_t src_size,
                           int32_t d0,
                           int32_t d1,
                           uint32_t dst_size)
{
   int64_t sd = (int64_t)s1 - s0, dd = (int64_t)d1 - d0;
   axis->first = MIN2(d0, d1);
   axis->end = MAX2(d0, d1);
   axis->src_min = MIN2(s0, s1);
   axis->src_length = llabs(sd);
   axis->dst_length = llabs(dd);
   axis->reverse = (sd < 0) != (dd < 0);
   return sd && dd && axis->src_min >= 0 && axis->first >= 0 &&
          (uint32_t)MAX2(s0, s1) <= src_size && (uint32_t)axis->end <= dst_size;
}

static uint32_t blit_sample(const struct blit_axis *axis, int32_t dst)
{
   /* Sample at destination texel centers. Valid endpoints are in [0,
    * INT32_MAX]. */
   int64_t i = axis->reverse ? axis->end - 1 - dst : dst - axis->first;
   return axis->src_min +
          (2 * i + 1) * axis->src_length / (2 * axis->dst_length);
}

struct linear_taps {
   uint32_t texel[2];
   float weight[2];
};

static struct linear_taps blit_linear_taps(const struct blit_axis *axis, int32_t dst)
{
   int32_t i = axis->reverse ? axis->end - 1 - dst : dst - axis->first;
   double center = ((double)i + 0.5) * axis->src_length / axis->dst_length - 0.5;
   center = CLAMP(center, 0.0, (double)(axis->src_length - 1));
   uint32_t low = (uint32_t)center;
   float fraction = center - low;
   return (struct linear_taps){
      .texel = { axis->src_min + low, axis->src_min + MIN2(low + 1, axis->src_length - 1) },
      .weight = { 1.0f - fraction, fraction },
   };
}

struct blit_source {
   const struct transfer_surface *surface;
   enum pipe_format stored, decoded;
   const uint8_t *last_block;
   alignas(16) uint8_t block[4 * 4 * 4];
};

static void blit_unpack_pixel(struct blit_source *src, uint32_t layer,
                              uint32_t x, uint32_t y, uint32_t z, void *rgba)
{
   const struct transfer_surface *s = src->surface;
   const uint8_t *p = surface_ptr(s, layer, z, y / s->bh, x / s->bw);
   if (src->stored != src->decoded) {
      unsigned cpp = util_format_get_blocksize(src->decoded);
      if (src->last_block != p) {
         _mesa_unpack_etc2_format(src->block, 4 * cpp, p, s->bytes,
                                  4, 4, src->stored, false);
         src->last_block = p;
      }
      p = src->block + ((y % 4) * 4 + (x % 4)) * cpp;
   }
   util_format_unpack_rgba(src->decoded, rgba, p, 1);
}

static void blit_linear_pixel(struct blit_source *src, uint32_t layer,
                              enum pipe_format dst_format,
                              struct linear_taps x, struct linear_taps y,
                              struct linear_taps z, uint8_t *dst)
{
   float rgba[4] = { 0 };
   for (unsigned k = 0; k < 2; ++k) {
      for (unsigned j = 0; j < 2; ++j) {
         for (unsigned i = 0; i < 2; ++i) {
            float weight = x.weight[i] * y.weight[j] * z.weight[k];
            if (!weight)
               continue;
            float tap[4];
            blit_unpack_pixel(src, layer, x.texel[i], y.texel[j], z.texel[k], tap);
            for (unsigned c = 0; c < 4; ++c)
               rgba[c] += weight * tap[c];
         }
      }
   }
   util_format_pack_rgba(dst_format, dst, rgba, 1);
}

/* Byte map of a blit between plain RGB (not sRGB) formats of 8-bit UNORM
 * channels, one byte per channel and the same texel size: each
 * destination byte is a source byte, zero or 0xff. Unpacking such a texel
 * to float (x / 255) and packing it again (round(x * 255)) reproduces every
 * byte, and a channel the source lacks unpacks to 0 (colour) or 1 (alpha),
 * so the map is the float path's result without the float round trip.
 * Returns false for any other pair.
 */
#define BLIT_BYTE_ZERO 4U
#define BLIT_BYTE_ONE 5U

static bool blit_unorm8_channel(const struct util_format_channel_description *c)
{
   return c->type == UTIL_FORMAT_TYPE_UNSIGNED && c->normalized &&
          !c->pure_integer && c->size == 8;
}

static bool blit_byte_map(enum pipe_format sf, enum pipe_format df,
                          uint8_t map[4])
{
   const struct util_format_description *s = util_format_description(sf);
   const struct util_format_description *d = util_format_description(df);
   if (!s || !d || s->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       d->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       s->block.width != 1 || s->block.height != 1 || s->block.depth != 1 ||
       d->block.width != 1 || d->block.height != 1 || d->block.depth != 1 ||
       s->block.bits != d->block.bits || s->block.bits % 8 ||
       s->block.bits / 8 != s->nr_channels ||
       d->block.bits / 8 != d->nr_channels || d->nr_channels > 4 ||
       s->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       d->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return false;

   for (unsigned i = 0; i < s->nr_channels; i++) {
      if (s->channel[i].type != UTIL_FORMAT_TYPE_VOID &&
          !blit_unorm8_channel(&s->channel[i]))
         return false;
   }

   /* Destination byte i holds the colour component c whose swizzle names
    * channel i; that component comes from the source through the source's
    * swizzle.
    */
   for (unsigned i = 0; i < d->nr_channels; i++) {
      if (!blit_unorm8_channel(&d->channel[i]))
         return false;
      unsigned c = 0;
      while (c < 4 && d->swizzle[c] != PIPE_SWIZZLE_X + i)
         c++;
      if (c == 4)
         return false;
      const unsigned from = s->swizzle[c];
      if (from <= PIPE_SWIZZLE_W) {
         if (s->channel[from].type == UTIL_FORMAT_TYPE_VOID)
            return false;
         map[i] = from;
      } else if (from == PIPE_SWIZZLE_0) {
         map[i] = BLIT_BYTE_ZERO;
      } else if (from == PIPE_SWIZZLE_1) {
         map[i] = BLIT_BYTE_ONE;
      } else {
         return false;
      }
   }
   return true;
}

static void blit_map_texel(uint8_t *dst, const uint8_t *src,
                           const uint8_t map[4], unsigned bytes)
{
   for (unsigned i = 0; i < bytes; i++) {
      dst[i] = map[i] < 4U ? src[map[i]] :
               map[i] == BLIT_BYTE_ONE ? 0xffU : 0U;
   }
}

/* Maps count texels of one row. The source is a mapped GPU buffer, often
 * write-combined: read it in chunks with memcpy (wide loads) and write each
 * chunk with one memcpy, never byte by byte. A negative step walks the source
 * backwards (a mirrored axis).
 */
static void blit_map_row(uint8_t *dst, const uint8_t *src, int step,
                         uint32_t count, const uint8_t map[4], unsigned bytes)
{
   alignas(16) uint8_t in[1024], out[1024];
   const uint32_t chunk = sizeof(in) / bytes;
   while (count) {
      const uint32_t n = MIN2(count, chunk);
      const uint8_t *first = step < 0 ? src - (uint64_t)(n - 1) * bytes : src;
      memcpy(in, first, (size_t)n * bytes);
      for (uint32_t i = 0; i < n; i++) {
         const uint32_t j = step < 0 ? n - 1 - i : i;
         blit_map_texel(out + (size_t)i * bytes, in + (size_t)j * bytes, map, bytes);
      }
      memcpy(dst, out, (size_t)n * bytes);
      dst += (size_t)n * bytes;
      src = step < 0 ? src - (uint64_t)n * bytes : src + (uint64_t)n * bytes;
      count -= n;
   }
}

static VkResult exec_blit(const VkImageBlit2 *r, VkFilter filter,
                          const struct transfer_map *src,
                          const struct transfer_map *dst)
{
   struct transfer_surface s, d;
   if (!image_surface(src, &r->srcSubresource, &s) ||
       !image_surface(dst, &r->dstSubresource, &d))
      return VK_ERROR_UNKNOWN;

   enum pipe_format sf = vk_format_to_pipe_format(src->image->vk.format);
   enum pipe_format df = vk_format_to_pipe_format(dst->image->vk.format);
   struct blit_source source = { .surface = &s, .stored = sf, .decoded = sf };
   VkExtent3D src_extent = s.extent;
   if (util_format_is_compressed(sf)) {
      source.decoded = pvr_volcanic_decoded_blit_format(sf);
      if (source.decoded == PIPE_FORMAT_NONE)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      src_extent = vk_image_mip_level_extent(&src->image->vk, r->srcSubresource.mipLevel);
   }

   bool linear = filter == VK_FILTER_LINEAR;
   bool convert = sf != df || linear;
   if ((!linear && filter != VK_FILTER_NEAREST) ||
       (source.decoded == sf && (s.bw != 1 || s.bh != 1)) || d.bw != 1 || d.bh != 1)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if (convert) {
      const struct util_format_pack_description *pack = util_format_pack_description(df);
      if (r->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          util_format_is_pure_uint(sf) != util_format_is_pure_uint(df) ||
          util_format_is_pure_sint(sf) != util_format_is_pure_sint(df) ||
          (linear && util_format_is_pure_integer(sf)) ||
          !util_format_unpack_description(source.decoded)->unpack_rgba ||
          (util_format_is_pure_uint(df) ? !pack->pack_rgba_uint :
           util_format_is_pure_sint(df) ? !pack->pack_rgba_sint : !pack->pack_rgba_float))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   struct blit_axis ax, ay, az;
   const VkOffset3D *so = r->srcOffsets, *doff = r->dstOffsets;
   if (!blit_axis_init(&ax,
                       so[0].x,
                       so[1].x,
                       src_extent.width,
                       doff[0].x,
                       doff[1].x,
                       d.extent.width) ||
       !blit_axis_init(&ay,
                       so[0].y,
                       so[1].y,
                       src_extent.height,
                       doff[0].y,
                       doff[1].y,
                       d.extent.height) ||
       !blit_axis_init(&az,
                       so[0].z,
                       so[1].z,
                       s.extent.depth,
                       doff[0].z,
                       doff[1].z,
                       d.extent.depth))
      return VK_ERROR_UNKNOWN;

   /* Unscaled, a linear filter samples texel centres with the weights 1
    * and 0, the nearest texel. A convert between plain 8-bit UNORM RGB
    * formats is then a byte map per texel (blit_byte_map): no float round
    * trip. Unscaled between linear surfaces it maps rows in chunks. Hyprland's
    * screen copy (RGBA8 into BGRA8) takes it.
    */
   uint8_t byte_map[4];
   const bool unscaled = ax.src_length == ax.dst_length &&
                         ay.src_length == ay.dst_length &&
                         az.src_length == az.dst_length;
   const bool mapped = convert && source.decoded == sf &&
                       (!linear || unscaled) &&
                       r->srcSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
                       blit_byte_map(sf, df, byte_map);
   if (mapped && unscaled && !s.twiddled && !d.twiddled) {
      for (uint32_t l = 0; l < MIN2(s.layers, d.layers); l++) {
         for (int32_t z = az.first; z < az.end; z++) {
            const uint32_t sz = blit_sample(&az, z);
            for (int32_t y = ay.first; y < ay.end; y++) {
               blit_map_row(surface_ptr(&d, l, z, y, ax.first),
                            surface_ptr(&s, l, sz, blit_sample(&ay, y),
                                        blit_sample(&ax, ax.first)),
                            ax.reverse ? -1 : 1, ax.end - ax.first,
                            byte_map, d.bytes);
            }
         }
      }
      return VK_SUCCESS;
   }
   if (mapped) {
      for (uint32_t l = 0; l < MIN2(s.layers, d.layers); l++) {
         for (int32_t z = az.first; z < az.end; z++) {
            const uint32_t sz = blit_sample(&az, z);
            for (int32_t y = ay.first; y < ay.end; y++) {
               const uint32_t sy = blit_sample(&ay, y);
               for (int32_t x = ax.first; x < ax.end; x++) {
                  uint8_t texel[4];
                  memcpy(texel, surface_ptr(&s, l, sz, sy, blit_sample(&ax, x)), s.bytes);
                  blit_map_texel(surface_ptr(&d, l, z, y, x), texel, byte_map, d.bytes);
               }
            }
         }
      }
      return VK_SUCCESS;
   }

   for (uint32_t l = 0; l < MIN2(s.layers, d.layers); l++) {
      for (int32_t z = az.first; z < az.end; z++) {
         struct linear_taps zt;
         if (linear)
            zt = blit_linear_taps(&az, z);
         else
            zt.texel[0] = blit_sample(&az, z);
         for (int32_t y = ay.first; y < ay.end; y++) {
            struct linear_taps yt;
            if (linear)
               yt = blit_linear_taps(&ay, y);
            else
               yt.texel[0] = blit_sample(&ay, y);
            for (int32_t x = ax.first; x < ax.end; x++) {
               uint8_t *dp = surface_ptr(&d, l, z, y, x);
               if (linear) {
                  blit_linear_pixel(&source, l, df, blit_linear_taps(&ax, x),
                                    yt, zt, dp);
               } else {
                  uint32_t sx = blit_sample(&ax, x);
                  if (convert) {
                     VkClearColorValue rgba;
                     blit_unpack_pixel(&source, l, sx, yt.texel[0], zt.texel[0], &rgba);
                     util_format_pack_rgba(df, dp, &rgba, 1);
                  } else {
                     memcpy(dp, surface_ptr(&s, l, zt.texel[0], yt.texel[0], sx), s.copy_bytes);
                  }
               }
            }
         }
      }
   }
   return VK_SUCCESS;
}

/* Each destination texel is the mean of the source texel's samples
 * (transfer_surface: a multisampled texel holds a pixel's samples), taken
 * through util_format so that sRGB is averaged in linear; an integer
 * format takes sample 0, as the spec allows.
 */
static VkResult exec_resolve(const VkImageResolve2 *r,
                             const struct transfer_map *src,
                             const struct transfer_map *dst)
{
   const enum pipe_format pf = vk_format_to_pipe_format(src->image->vk.format);
   VkImageSubresourceLayers src_sub = r->srcSubresource;
   VkImageSubresourceLayers dst_sub = r->dstSubresource;
   src_sub.aspectMask = dst_sub.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
   struct transfer_surface s, d;
   VkOffset3D so, doff;
   /* Multisampled images are 2D (the valid-usage rules). */
   assert(src->image->vk.image_type == VK_IMAGE_TYPE_2D);
   if (!image_surface(src, &src_sub, &s) || !image_surface(dst, &dst_sub, &d) ||
       s.samples < 2 || d.samples != 1 || s.sample_bytes != d.bytes ||
       s.sample_bytes > 16 || d.twiddled ||
       !copy_origin(&s, r->srcOffset, r->extent, &so) ||
       !copy_origin(&d, r->dstOffset, r->extent, &doff) || s.layers != d.layers)
      return VK_ERROR_UNKNOWN;

   const bool integer = util_format_is_pure_integer(pf);
   for (uint32_t l = 0; l < s.layers; l++) {
      for (uint32_t y = 0; y < r->extent.height; y++) {
         for (uint32_t x = 0; x < r->extent.width; x++) {
            const uint8_t *texel = surface_ptr(&s, l, so.z, so.y + y, so.x + x);
            uint8_t *out = surface_ptr(&d, l, doff.z, doff.y + y, doff.x + x);
            if (integer) {
               memcpy(out, texel, d.bytes);
               continue;
            }
            float sum[4] = { 0 };
            for (unsigned i = 0; i < s.samples; i++) {
               float rgba[4];
               util_format_unpack_rgba(pf, rgba, texel + i * s.sample_bytes, 1);
               for (unsigned c = 0; c < 4; c++)
                  sum[c] += rgba[c];
            }
            for (unsigned c = 0; c < 4; c++)
               sum[c] /= (float)s.samples;
            util_format_pack_rgba(pf, out, sum, 1);
         }
      }
   }
   return VK_SUCCESS;
}

static VkResult execute_op(const struct pvr_volcanic_transfer_op *op,
                           const struct transfer_map *src,
                           const struct transfer_map *dst)
{
   switch (op->kind) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER: {
      const VkBufferCopy2 *r = &op->buffer_region;
      if (!range_fits(r->srcOffset, r->size, src->size) ||
          !range_fits(r->dstOffset, r->size, dst->size))
         return VK_ERROR_UNKNOWN;
      memcpy(dst->data + r->dstOffset, src->data + r->srcOffset, r->size);
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE:
      return exec_image_copy(&op->image_region, src, dst);
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
      return exec_buffer_image_copy(&op->buffer_image_region, src, dst, true);
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER:
      return exec_buffer_image_copy(&op->buffer_image_region, dst, src, false);
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE:
      return exec_clear(op, dst);
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
      if (!range_fits(op->fill_offset, op->fill_size, dst->size) ||
          op->fill_size % 4)
         return VK_ERROR_UNKNOWN;
      for (uint64_t i = 0; i < op->fill_size; i += 4)
         memcpy(dst->data + op->fill_offset + i, &op->fill_data, 4);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
      if (!range_fits(op->update_offset, op->update_size, dst->size))
         return VK_ERROR_UNKNOWN;
      memcpy(dst->data + op->update_offset, op->update_data, op->update_size);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE:
      return exec_blit(&op->blit_region, op->blit_filter, src, dst);
   case PVR_VOLCANIC_TRANSFER_OP_RESOLVE_IMAGE:
      return exec_resolve(&op->resolve_region, src, dst);
   }
   return VK_SUCCESS;
}

static uint64_t
rango_transfer_detail(const struct pvr_volcanic_transfer_op *op)
{
   uint32_t width = 0, height = 0;
   switch (op->kind) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER:
      return op->buffer_region.size;
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
      return op->fill_size;
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
      return op->update_size;
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE:
      width = op->image_region.extent.width;
      height = op->image_region.extent.height;
      break;
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER:
      width = op->buffer_image_region.imageExtent.width;
      height = op->buffer_image_region.imageExtent.height;
      break;
   case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE: {
      const VkOffset3D *offsets = op->blit_region.dstOffsets;
      int64_t dx = (int64_t)offsets[1].x - offsets[0].x;
      int64_t dy = (int64_t)offsets[1].y - offsets[0].y;
      width = dx < 0 ? -dx : dx;
      height = dy < 0 ? -dy : dy;
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_RESOLVE_IMAGE:
      width = op->resolve_region.extent.width;
      height = op->resolve_region.extent.height;
      break;
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE: {
      VK_FROM_HANDLE(pvr_image, image, op->dst_image);
      width = image->vk.extent.width;
      height = image->vk.extent.height;
      break;
   }
   }
   return ((uint64_t)width << 32) | height;
}

VkResult
pvr_volcanic_execute_transfer_op(struct pvr_device *device,
                                 struct pvr_volcanic_sub_cmd *sub_cmd,
                                 const struct pvr_volcanic_transfer_op *op)
{
   RANGO_PHASE(operation, TRANSFER_OPERATION, sub_cmd, op->kind,
               rango_pvr_span_begin ? rango_transfer_detail(op) : 0);
   if (op->kind == PVR_VOLCANIC_TRANSFER_OP_RESOLVE_IMAGE) {
      VK_FROM_HANDLE(pvr_image, src_image, op->src_image);
      VK_FROM_HANDLE(pvr_image, dst_image, op->dst_image);
      if (!resolve_supported(device, src_image, dst_image))
         return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Volcanic resolve of an unsupported image pair");
   }
   struct transfer_map src = { 0 }, dst = { 0 };
   RANGO_PHASE(map_src, TRANSFER_MAP_SOURCE, sub_cmd, op->kind, 0);
   VK_FROM_HANDLE(pvr_buffer, buffer, op->src_buffer);
   VkResult result;
   if (buffer && buffer->cached_upload) {
      const VkBufferImageCopy2 *region = &op->buffer_image_region;
      if (op->kind != PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE ||
          op->dst_image != buffer->cached_upload_target ||
          region->bufferOffset || region->bufferRowLength || region->bufferImageHeight ||
          region->imageExtent.depth != 1 ||
          (uint64_t)region->imageExtent.width * 4 != buffer->cached_upload_row_bytes ||
          region->imageExtent.height != buffer->vk.size / buffer->cached_upload_row_bytes)
         return vk_device_set_lost(&device->vk, "unexpected cached upload consumer");

      src.data = buffer->cached_upload;
      src.size = buffer->vk.size;
      src.buffer_usage = buffer->vk.usage;
      src.cached_upload = true;
      src.cached_upload_strided = buffer->cached_upload_strided;
      result = VK_SUCCESS;
   } else {
      result = transfer_map(device->ws->ops, op->src_buffer,
                            op->src_image, false, &src);
   }
   rango_submit_end(&map_src);
   if (result != VK_SUCCESS)
      return result;
   RANGO_PHASE(map_dst, TRANSFER_MAP_DEST, sub_cmd, op->kind, 0);
   result = transfer_map(device->ws->ops,
                         op->dst_buffer,
                         op->dst_image,
                         true,
                         &dst);
   rango_submit_end(&map_dst);
   if (result == VK_SUCCESS) {
      RANGO_PHASE(execute, TRANSFER_EXECUTE, sub_cmd, op->kind, 0);
      if (op->trace_upload_slot) {
         RANGO_PHASE(record_link, UPLOAD_RECORD_LINK, sub_cmd, 0,
                     op->trace_upload_slot);
      }
      result = execute_op(op, &src, &dst);
#ifdef __aarch64__
      if (result == VK_SUCCESS && src.cached_upload)
         __asm__ volatile("dmb oshst" ::: "memory");
#endif
   }

   RANGO_PHASE(unmap, TRANSFER_UNMAP, sub_cmd, op->kind, 0);
   VkResult dst_result = transfer_unmap(&dst, true);
   VkResult src_result = transfer_unmap(&src, false);
   rango_submit_end(&unmap);
   if (result != VK_SUCCESS)
      return result;
   if (dst_result != VK_SUCCESS)
      return dst_result;
   if (src_result != VK_SUCCESS)
      return src_result;
   return VK_SUCCESS;
}
