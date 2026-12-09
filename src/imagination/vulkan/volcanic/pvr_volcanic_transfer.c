/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Volcanic queue-ordered UMA coherent transfers: copies, clears, fills and
 * blits are recorded on a PVR_SUB_CMD_TYPE_TRANSFER sub-command and executed
 * on the CPU at queue-submit time (see pvr_volcanic_queue.c), after waiting
 * for prior GPU work. Linear images are copied by rows; twiddled images
 * (optimal 1D, 2D and 3D colour images) by block, through the shared block
 * order of pvr_volcanic_twiddle.h.
 */

#include "util/rango_submit_trace.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include <sys/mman.h>

#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"
#include "pvr_volcanic_twiddle.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/texcompress_etc.h"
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
   for (uint32_t i = 0U; i < pCopyImageInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE;
      op->src_image = pCopyImageInfo->srcImage;
      op->dst_image = pCopyImageInfo->dstImage;
      op->image_region = pCopyImageInfo->pRegions[i];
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
   for (uint32_t i = 0U; i < pCopyBufferToImageInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      RANGO_PHASE(record, UPLOAD_RECORD, cmd_buffer, i,
                  ((uint64_t)pCopyBufferToImageInfo->pRegions[i].imageExtent.width << 32) |
                  pCopyBufferToImageInfo->pRegions[i].imageExtent.height);
      op->trace_upload_slot = record;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE;
      op->src_buffer = pCopyBufferToImageInfo->srcBuffer;
      op->dst_image = pCopyBufferToImageInfo->dstImage;
      op->buffer_image_region = pCopyBufferToImageInfo->pRegions[i];
   }
}

void PVR_PER_ARCH(CmdCopyImageToBuffer2)(
   VkCommandBuffer commandBuffer,
   const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pCopyImageToBufferInfo || pCopyImageToBufferInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pCopyImageToBufferInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER;
      op->src_image = pCopyImageToBufferInfo->srcImage;
      op->dst_buffer = pCopyImageToBufferInfo->dstBuffer;
      op->buffer_image_region = pCopyImageToBufferInfo->pRegions[i];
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
   (void)imageLayout;
   if (!image || !pClearColor || rangeCount == 0U)
      return;
   for (uint32_t i = 0U; i < rangeCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE;
      op->dst_image = image;
      op->clear_color = *pClearColor;
      op->clear_range = pRanges[i];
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
   struct pvr_volcanic_transfer_op *op = pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER;
   op->dst_buffer = dstBuffer;
   op->fill_offset = dstOffset;
   op->fill_size = size;
   op->fill_data = data;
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
   /* A sparse image's runs laid out in a reservation (transfer_map_sparse);
    * NULL for a mapping of the whole BO.
    */
   void *sparse_map;
};

/* A sparse image's memory holds only the pages with blocks, back to back.
 * Lay them out for the CPU as the GPU sees them: a reservation of the
 * image's size with each run mapped at its place. The gaps hold no
 * blocks, so the copies never touch them.
 */
static VkResult transfer_map_sparse(const struct pvr_winsys_ops *ops,
                                    struct pvr_image *image,
                                    bool write,
                                    struct transfer_map *map)
{
   struct pvr_winsys_bo *bo = image->sparse.mapped[0].bo;
   VkResult result;

   if (!bo || !ops->buffer_map_fixed || image->total_size > SIZE_MAX)
      return VK_ERROR_MEMORY_MAP_FAILED;

   uint8_t *base = mmap(NULL,
                        image->total_size,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                        -1,
                        0);
   if (base == MAP_FAILED)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   for (uint32_t i = 0; i < image->sparse.run_count; i++) {
      const struct pvr_image_sparse_run *run = &image->sparse.runs[i];

      result = ops->buffer_map_fixed(bo,
                                     image->sparse.mem_offset + run->mem_offset,
                                     run->size,
                                     base + run->vma_offset);
      if (result != VK_SUCCESS)
         goto err_unmap;
   }

   if (ops->buffer_cpu_sync) {
      result = ops->buffer_cpu_sync(bo, true, !write, write);
      if (result != VK_SUCCESS)
         goto err_unmap;
   }

   map->bo = bo;
   map->image = image;
   map->sparse_map = base;
   map->data = base;
   map->size = image->total_size;
   return VK_SUCCESS;

err_unmap:
   munmap(base, image->total_size);
   return result;
}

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

   if (image && image->vma && pvr_image_is_sparse(image))
      return transfer_map_sparse(ops, image, write, map);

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

   if (map->sparse_map) {
      munmap(map->sparse_map, map->size);
      return sync;
   }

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
   unsigned bw, bh, bytes, copy_bytes, component_offset;
   uint64_t row_pitch, depth_pitch, layer_pitch, sample_pitch;
   bool twiddled, twiddled_3d;
   /* Power-of-two allocation of the mip level in blocks (twiddled only). */
   uint32_t tw_width, tw_height, tw_depth;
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
   s->row_pitch = layout.rowPitch;
   s->depth_pitch = layout.depthPitch;
   s->layer_pitch = layout.arrayPitch;
   s->sample_pitch = layout.size / image->vk.samples;
   s->twiddled = image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
                 image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED;
   s->twiddled_3d = image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED;

   if (!range_fits(layout.offset, layout.size, map->size) ||
       !layout.arrayPitch || layout.size > layout.arrayPitch ||
       s->layers - 1 >
          (map->size - layout.offset - layout.size) / layout.arrayPitch ||
       (uint64_t)s->extent.width * s->bytes > s->row_pitch || !s->row_pitch ||
       s->extent.height > s->depth_pitch / s->row_pitch || !s->depth_pitch ||
       s->extent.depth > s->sample_pitch / s->depth_pitch)
      return false;

   if (s->twiddled) {
      /* The level is allocated as the image's power-of-two extent shifted
       * right by the level (pvr_image_plane_init_physical_extent), 3D
       * images in whole 4x4x4 cubes.
       */
      const VkExtent3D phys = plane->physical_extent;
      s->tw_width = block_count(u_minify(phys.width, sub->mipLevel), s->bw);
      s->tw_height = block_count(u_minify(phys.height, sub->mipLevel), s->bh);
      s->tw_depth = u_minify(phys.depth, sub->mipLevel);
      if (!util_is_power_of_two_nonzero(s->tw_width) ||
          !util_is_power_of_two_nonzero(s->tw_height) ||
          !util_is_power_of_two_nonzero(s->tw_depth) ||
          s->extent.width > s->tw_width || s->extent.height > s->tw_height ||
          s->extent.depth > s->tw_depth)
         return false;
      uint64_t width = s->tw_width, height = s->tw_height, depth = s->tw_depth;
      if (s->twiddled_3d) {
         width = align64(width, 4);
         height = align64(height, 4);
         depth = align64(depth, 4);
      }
      if (width * height > s->sample_pitch / s->bytes / depth)
         return false;
   }

   s->base = map->data + layout.offset;
   return true;
}

static uint8_t *surface_ptr(const struct transfer_surface *s,
                            uint32_t layer,
                            uint32_t z,
                            uint32_t y,
                            uint32_t x)
{
   uint64_t offset;
   if (s->twiddled_3d)
      offset = pvr_volcanic_twiddle_index_3d(x, y, z, s->tw_width, s->tw_height,
                                             s->tw_depth) * s->bytes;
   else if (s->twiddled)
      offset = (z * s->depth_pitch) +
               pvr_volcanic_twiddle_index_2d(x, y, s->tw_width, s->tw_height) *
                  s->bytes;
   else
      offset = z * s->depth_pitch + y * s->row_pitch + (uint64_t)x * s->bytes;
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

/* Copies n bytes; constant sizes let the compiler inline the copy. */
static inline void copy_texel(uint8_t *dst, const uint8_t *src, unsigned n)
{
   switch (n) {
   case 1: memcpy(dst, src, 1); break;
   case 2: memcpy(dst, src, 2); break;
   case 4: memcpy(dst, src, 4); break;
   case 8: memcpy(dst, src, 8); break;
   case 16: memcpy(dst, src, 16); break;
   default: memcpy(dst, src, n); break;
   }
}

/* Byte offsets of count blocks from origin along one axis, relative to
 * block (0, 0) of the slice. Every layout here is separable: the linear
 * offset is a sum over the axes, and a twiddled index ORs disjoint bits of
 * x, y and z, so the address of (x, y) is the slice base plus an x term
 * plus a y term. Deriving the terms from surface_ptr() keeps one
 * definition of each layout.
 */
static void axis_offsets(const struct transfer_surface *s,
                         bool y_axis,
                         uint32_t origin,
                         uint32_t count,
                         uint64_t *out)
{
   const uint8_t *base = surface_ptr(s, 0, 0, 0, 0);
   for (uint32_t i = 0; i < count; i++) {
      out[i] = surface_ptr(s, 0, 0, y_axis ? origin + i : 0,
                           y_axis ? 0 : origin + i) -
               base;
   }
}

static void copy_slice(const struct transfer_surface *src,
                       const struct transfer_surface *dst,
                       VkOffset3D so,
                       VkOffset3D doff,
                       uint32_t sl,
                       uint32_t dl,
                       VkExtent3D extent)
{
   const unsigned n = src->copy_bytes;

   if (!src->twiddled && !dst->twiddled && src->copy_bytes == src->bytes &&
       dst->copy_bytes == dst->bytes) {
      for (uint32_t y = 0; y < extent.height; y++) {
         memcpy(surface_ptr(dst, dl, doff.z, doff.y + y, doff.x),
                surface_ptr(src, sl, so.z, so.y + y, so.x),
                (size_t)extent.width * n);
      }
      return;
   }

   /* Twiddled or one component of a packed depth/stencil texel: copy block
    * by block, addressed through per-axis offset tables instead of a full
    * address computation per block.
    */
   const size_t count = 2 * ((size_t)extent.width + extent.height);
   uint64_t *table = malloc(count * sizeof(*table));
   if (!table) {
      for (uint32_t y = 0; y < extent.height; y++) {
         for (uint32_t x = 0; x < extent.width; x++) {
            memcpy(surface_ptr(dst, dl, doff.z, doff.y + y, doff.x + x),
                   surface_ptr(src, sl, so.z, so.y + y, so.x + x),
                   n);
         }
      }
      return;
   }

   uint64_t *sx = table, *dx = sx + extent.width;
   uint64_t *sy = dx + extent.width, *dy = sy + extent.height;
   axis_offsets(src, false, so.x, extent.width, sx);
   axis_offsets(dst, false, doff.x, extent.width, dx);
   axis_offsets(src, true, so.y, extent.height, sy);
   axis_offsets(dst, true, doff.y, extent.height, dy);

   const uint8_t *sbase = surface_ptr(src, sl, so.z, 0, 0);
   uint8_t *dbase = surface_ptr(dst, dl, doff.z, 0, 0);
   for (uint32_t y = 0; y < extent.height; y++) {
      const uint8_t *srow = sbase + sy[y];
      uint8_t *drow = dbase + dy[y];
      for (uint32_t x = 0; x < extent.width; x++)
         copy_texel(drow + dx[x], srow + sx[x], n);
   }

   free(table);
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

   uint8_t *src_base = s.base, *dst_base = d.base;
   for (unsigned sample = 0; sample < src->image->vk.samples; ++sample) {
      s.base = src_base + sample * s.sample_pitch;
      d.base = dst_base + sample * d.sample_pitch;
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


/* ------------------------------------------------------------------ */
/* Host image copies (VK_EXT_host_image_copy)                          */
/* ------------------------------------------------------------------ */

/* The copies run on the calling thread through the same helpers as the
 * queue-ordered CPU transfers, which address linear and twiddled memory;
 * the application guarantees that the device does not access the copied
 * subresources meanwhile.
 */

/* transfer_map() checks the binding: a sparse image's vma is a reservation
 * without a BO of its own.
 */
static VkResult host_image_map(VkImage handle, bool write, struct transfer_map *map)
{
   VK_FROM_HANDLE(pvr_image, image, handle);
   *map = (struct transfer_map){ 0 };
   return transfer_map(vk_to_pvr_device(image->vk.base.device)->ws->ops,
                       VK_NULL_HANDLE,
                       handle,
                       write,
                       map);
}

/* Host memory has no bound; the application sizes it for the regions. */
static struct transfer_map host_memory_map(const void *pointer)
{
   return (struct transfer_map){
      .data = (uint8_t *)pointer,
      .size = UINT64_MAX,
   };
}

static void host_write_done(void)
{
#ifdef __aarch64__
   /* Order writes through the non-cacheable CPU mapping before the device
    * can be told to read them.
    */
   __asm__ volatile("dmb oshst" ::: "memory");
#endif
}

/* VK_HOST_IMAGE_COPY_MEMCPY_BIT: whole subresources in their stored layout,
 * one VkSubresourceHostMemcpySize after the other for successive layers.
 */
static VkResult host_memcpy_subresources(const struct transfer_map *image,
                                         const VkImageSubresourceLayers *sub,
                                         uint8_t *memory,
                                         bool to_image)
{
   struct transfer_surface s;
   if (!image_surface(image, sub, &s))
      return VK_ERROR_UNKNOWN;

   VkImageSubresource resource = { sub->aspectMask,
                                   sub->mipLevel,
                                   sub->baseArrayLayer };
   VkSubresourceLayout layout;
   pvr_get_image_subresource_layout(image->image, &resource, &layout);
   for (uint32_t layer = 0; layer < s.layers; layer++) {
      uint8_t *stored = image->data + layout.offset + layer * layout.arrayPitch;
      uint8_t *packed = memory + layer * layout.size;
      if (to_image)
         memcpy(stored, packed, layout.size);
      else
         memcpy(packed, stored, layout.size);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(CopyMemoryToImage)(VkDevice device,
                                const VkCopyMemoryToImageInfo *info)
{
   struct transfer_map image;
   VkResult result = host_image_map(info->dstImage, true, &image);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t i = 0; i < info->regionCount && result == VK_SUCCESS; i++) {
      const VkMemoryToImageCopy *r = &info->pRegions[i];
      if (info->flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
         result = host_memcpy_subresources(&image, &r->imageSubresource,
                                           (uint8_t *)r->pHostPointer, true);
         continue;
      }
      const VkBufferImageCopy2 copy = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferRowLength = r->memoryRowLength,
         .bufferImageHeight = r->memoryImageHeight,
         .imageSubresource = r->imageSubresource,
         .imageOffset = r->imageOffset,
         .imageExtent = r->imageExtent,
      };
      const struct transfer_map memory = host_memory_map(r->pHostPointer);
      result = exec_buffer_image_copy(&copy, &memory, &image, true);
   }

   host_write_done();
   VkResult unmap = transfer_unmap(&image, true);
   return result != VK_SUCCESS ? result : unmap;
}

VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(CopyImageToMemory)(VkDevice device,
                                const VkCopyImageToMemoryInfo *info)
{
   struct transfer_map image;
   VkResult result = host_image_map(info->srcImage, false, &image);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t i = 0; i < info->regionCount && result == VK_SUCCESS; i++) {
      const VkImageToMemoryCopy *r = &info->pRegions[i];
      if (info->flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
         result = host_memcpy_subresources(&image, &r->imageSubresource,
                                           r->pHostPointer, false);
         continue;
      }
      const VkBufferImageCopy2 copy = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferRowLength = r->memoryRowLength,
         .bufferImageHeight = r->memoryImageHeight,
         .imageSubresource = r->imageSubresource,
         .imageOffset = r->imageOffset,
         .imageExtent = r->imageExtent,
      };
      const struct transfer_map memory = host_memory_map(r->pHostPointer);
      result = exec_buffer_image_copy(&copy, &memory, &image, false);
   }

   VkResult unmap = transfer_unmap(&image, false);
   return result != VK_SUCCESS ? result : unmap;
}

VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(CopyImageToImage)(VkDevice device,
                               const VkCopyImageToImageInfo *info)
{
   const bool same = info->srcImage == info->dstImage;
   struct transfer_map src, dst;
   VkResult result = host_image_map(info->dstImage, true, &dst);
   if (result != VK_SUCCESS)
      return result;
   if (same) {
      src = dst;
   } else {
      result = host_image_map(info->srcImage, false, &src);
      if (result != VK_SUCCESS) {
         transfer_unmap(&dst, true);
         return result;
      }
   }

   for (uint32_t i = 0; i < info->regionCount && result == VK_SUCCESS; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      if (info->flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
         /* Both images store the subresources identically. */
         struct transfer_surface s;
         if (!image_surface(&src, &r->srcSubresource, &s)) {
            result = VK_ERROR_UNKNOWN;
            break;
         }
         VkImageSubresource resource = { r->srcSubresource.aspectMask,
                                         r->srcSubresource.mipLevel,
                                         r->srcSubresource.baseArrayLayer };
         VkSubresourceLayout layout;
         pvr_get_image_subresource_layout(src.image, &resource, &layout);
         for (uint32_t layer = 0; layer < s.layers && result == VK_SUCCESS; layer++) {
            const VkImageSubresourceLayers dst_layer = {
               r->dstSubresource.aspectMask,
               r->dstSubresource.mipLevel,
               r->dstSubresource.baseArrayLayer + layer,
               1,
            };
            result = host_memcpy_subresources(&dst, &dst_layer,
                                              src.data + layout.offset +
                                                 layer * layout.arrayPitch,
                                              true);
         }
         continue;
      }
      result = exec_image_copy(r, &src, &dst);
   }

   host_write_done();
   VkResult src_unmap = same ? VK_SUCCESS : transfer_unmap(&src, false);
   VkResult dst_unmap = transfer_unmap(&dst, true);
   if (result != VK_SUCCESS)
      return result;
   return src_unmap != VK_SUCCESS ? src_unmap : dst_unmap;
}

/* Images keep no layout dependent state on this device. */
VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(TransitionImageLayout)(VkDevice device,
                                    uint32_t transitionCount,
                                    const VkHostImageLayoutTransitionInfo *transitions)
{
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

static VkResult exec_clear(const struct pvr_volcanic_transfer_op *op,
                           const struct transfer_map *dst)
{
   const struct vk_image *image = &dst->image->vk;
   enum pipe_format fmt = vk_format_to_pipe_format(image->format);
   const VkImageSubresourceRange *range = &op->clear_range;
   alignas(16) uint8_t pixel_bytes[16];
   if (fmt == PIPE_FORMAT_NONE ||
       range->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       image->aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
       util_format_is_compressed(fmt) ||
       vk_format_get_blockwidth(image->format) != 1 ||
       vk_format_get_blockheight(image->format) != 1 ||
       !vk_format_get_blocksize(image->format) ||
       vk_format_get_blocksize(image->format) > sizeof(pixel_bytes))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const struct util_format_pack_description *pack =
      util_format_pack_description(fmt);
   if (util_format_is_pure_uint(fmt)   ? !pack->pack_rgba_uint
       : util_format_is_pure_sint(fmt) ? !pack->pack_rgba_sint
                                       : !pack->pack_rgba_float)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   util_format_pack_rgba(fmt, pixel_bytes, &op->clear_color, 1);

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
      uint8_t *base = s.base;
      for (unsigned sample = 0; sample < image->samples; ++sample) {
         s.base = base + sample * s.sample_pitch;
         for (uint32_t l = 0; l < layers; l++)
            for (uint32_t z = 0; z < s.extent.depth; z++)
               for (uint32_t y = 0; y < s.extent.height; y++)
                  for (uint32_t x = 0; x < s.extent.width; x++)
                     memcpy(surface_ptr(&s, l, z, y, x), pixel_bytes, s.bytes);
      }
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
pvr_volcanic_execute_transfer_sub_cmd(struct pvr_device *device,
                                      struct pvr_volcanic_sub_cmd *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->transfer_ops,
                          struct pvr_volcanic_transfer_op,
                          op) {
      RANGO_PHASE(operation, TRANSFER_OPERATION, sub_cmd, op->kind,
                  rango_pvr_span_begin ? rango_transfer_detail(op) : 0);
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
   }
   return VK_SUCCESS;
}
