/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_image.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

#include "drm-uapi/drm_fourcc.h"
#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "util/bitset.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "volcanic/pvr_volcanic_twiddle.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"

/* Volcanic optimal images that stay linear.
 *
 * Images shared through external memory: the only layout their consumers
 * can be told about (DRM_FORMAT_MOD_LINEAR) is linear.
 *
 * Depth/stencil and multisampled images: still linear until the ZLS and
 * the sample order within twiddled memory follow the stock layout. The
 * SPM depth path requires linear depth today.
 */
static bool pvr_volcanic_optimal_image_is_linear(const struct pvr_image *image)
{
   return image->vk.external_handle_types != 0 ||
          (image->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT) ||
          vk_format_is_depth_or_stencil(image->vk.format) ||
          image->vk.samples > VK_SAMPLE_COUNT_1_BIT;
}

static void pvr_image_init_memlayout(struct pvr_device *device,
                                     struct pvr_image *image)
{
   switch (image->vk.tiling) {
   default:
      UNREACHABLE("bad VkImageTiling");
   case VK_IMAGE_TILING_OPTIMAL:
      if (image->vk.wsi_legacy_scanout ||
          vk_format_get_ycbcr_info(image->vk.format))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (device->pdevice->dev_info.ident.arch ==
                  PVR_DEVICE_ARCH_VOLCANIC &&
               image->vk.image_type != VK_IMAGE_TYPE_3D &&
               pvr_volcanic_optimal_image_is_linear(image))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         image->memlayout = PVR_MEMLAYOUT_3DTWIDDLED;
      else
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      break;
   case VK_IMAGE_TILING_LINEAR:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      /* Support only LINEAR now */
      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   }
}

static void pvr_image_plane_init_physical_extent(
   struct pvr_image *image,
   const VkImageCreateInfo *pCreateInfo,
   unsigned pbe_stride_align,
   const struct vk_format_ycbcr_info *ycbcr_info,
   uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   /* clang-format off */
   if (image->vk.mip_levels > 1 ||
      image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
      image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* clang-format on */
      plane->physical_extent.width =
         util_next_power_of_two(image->vk.extent.width);
      plane->physical_extent.height =
         util_next_power_of_two(image->vk.extent.height);
      plane->physical_extent.depth =
         util_next_power_of_two(image->vk.extent.depth);
   } else {
      assert(image->memlayout == PVR_MEMLAYOUT_LINEAR);
      plane->physical_extent = image->vk.extent;

      /* Align the image for being rendered to (written by the PBE). */
      plane->physical_extent.width =
         align(plane->physical_extent.width, pbe_stride_align);

      if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
         if (explicit_mod) {
            const uint32_t bpp =
              vk_format_get_blocksize(image->vk.format);
            plane->physical_extent.width =
               explicit_mod->pPlaneLayouts[i].rowPitch / bpp *
               vk_format_get_blockwidth(image->vk.format);
         }
      }
   }

   if (ycbcr_info) {
      plane->physical_extent.width /=
         ycbcr_info->planes[i].denominator_scales[0];
      plane->physical_extent.height /=
         ycbcr_info->planes[i].denominator_scales[1];
   }
}

static void pvr_image_init_physical_extent(struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           unsigned pbe_stride_align)
{
   assert(image->memlayout != PVR_MEMLAYOUT_UNDEFINED);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(image->vk.format);

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_init_physical_extent(image,
                                           pCreateInfo,
                                           pbe_stride_align,
                                           ycbcr_info,
                                           plane);
   }
}

static void pvr_image_plane_setup_mip_levels(struct pvr_image *image,
                                             VkDeviceSize layer_alignment,
                                             uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   VkFormat plane_format = vk_format_get_plane_format(image->vk.format, i);

   const uint32_t extent_alignment =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 4 : 1;
   const unsigned int cpp = vk_format_get_blocksize(plane_format);
   VkExtent3D extent =
      vk_image_extent_to_elements(&image->vk, plane->physical_extent);

   assert(image->vk.mip_levels <= ARRAY_SIZE(plane->mip_levels));

   plane->layer_size = 0;

   for (uint32_t i = 0; i < image->vk.mip_levels; i++) {
      struct pvr_mip_level *mip_level = &plane->mip_levels[i];

      mip_level->pitch = cpp * align(extent.width, extent_alignment);
      mip_level->height_pitch = align(extent.height, extent_alignment);
      mip_level->size = image->vk.samples * mip_level->pitch *
                        mip_level->height_pitch *
                        align(extent.depth, extent_alignment);
      mip_level->offset = plane->layer_size;

      plane->layer_size += mip_level->size;

      extent.height = u_minify(extent.height, 1);
      extent.width = u_minify(extent.width, 1);
      extent.depth = u_minify(extent.depth, 1);
   }

   if (image->vk.mip_levels > 1) {
      /* The hw calculates layer strides as if a full mip chain up until 1x1x1
       * were present so we need to account for that in the `layer_size`.
       */
      while (extent.height != 1 || extent.width != 1 || extent.depth != 1) {
         const uint32_t height_pitch = align(extent.height, extent_alignment);
         const uint32_t pitch = cpp * align(extent.width, extent_alignment);

         plane->layer_size += image->vk.samples * pitch * height_pitch *
                              align(extent.depth, extent_alignment);

         extent.height = u_minify(extent.height, 1);
         extent.width = u_minify(extent.width, 1);
         extent.depth = u_minify(extent.depth, 1);
      }
   }

   /* TODO: It might be useful to store the alignment in the image so it can be
    * checked (via an assert?) when setting
    * RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN, assuming this is where the
    * requirement comes from.
    */
   if (image->vk.array_layers > 1)
      plane->layer_size = align64(plane->layer_size, layer_alignment);

   plane->size = plane->layer_size * image->vk.array_layers;
}

static void pvr_image_setup_mip_levels(struct pvr_image *image,
                                       VkDeviceSize layer_alignment)
{
   VkDeviceSize offset = 0;
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_setup_mip_levels(image, layer_alignment, plane);

      offset = align(offset, image->alignment);
      image->planes[plane].offset = offset;
      offset += image->planes[plane].size;
   }

   image->total_size = offset;
}

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info);

static VkResult pvr_pick_modifier(const VkImageCreateInfo *pCreateInfo,
                                  unsigned pbe_stride_align,
                                  struct pvr_image *image,
                                  bool volcanic)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);

   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(
         pCreateInfo->pNext,
         IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

   /* Only support LINEAR now */
   if (mod_list) {
      for (unsigned i = 0; i < mod_list->drmFormatModifierCount; i++)
         if (mod_list->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR) {
            image->vk.drm_format_mod = DRM_FORMAT_MOD_LINEAR;
            return VK_SUCCESS;
         }
   }

   if (explicit_mod) {
      const uint32_t bpp = vk_format_get_blocksize(pCreateInfo->format);
      if (explicit_mod->drmFormatModifier != DRM_FORMAT_MOD_LINEAR)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if (explicit_mod->drmFormatModifierPlaneCount != 1 || image->plane_count != 1)
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

      const VkSubresourceLayout *layout = explicit_mod->pPlaneLayouts;
      const uint32_t bw = vk_format_get_blockwidth(pCreateInfo->format);
      const uint32_t bh = vk_format_get_blockheight(pCreateInfo->format);
      const VkDeviceSize row_pitch = layout->rowPitch;
      const VkDeviceSize blocks = row_pitch / bpp;
      /* Linear images expose one mip, layer and sample. The mip layout
       * stores byte sizes in u32. Volcanic STRIDE_IMAGE_WORD1 encodes
       * the physical width minus one in 15 bits. Bind the plane at a page
       * boundary so every consumer can use the VMA base directly.
       */
      if (layout->offset % image->alignment ||
          row_pitch % (bpp * pbe_stride_align) ||
          blocks < DIV_ROUND_UP(pCreateInfo->extent.width, bw) ||
          blocks > UINT32_MAX / bw ||
          (volcanic && blocks * bw > (1U << 15)) ||
          row_pitch > UINT32_MAX / DIV_ROUND_UP(pCreateInfo->extent.height, bh))
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

      image->modifier_offset = layout->offset;
      image->vk.drm_format_mod = DRM_FORMAT_MOD_LINEAR;
      return VK_SUCCESS;
   }

   return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

VkResult pvr_CreateImage(VkDevice _device,
                         const VkImageCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;

   if (wsi_common_is_swapchain_image(pCreateInfo)) {
      return wsi_common_create_swapchain_image(&device->pdevice->wsi_device,
                                               pCreateInfo,
                                               pImage);
   }

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = pvr_image_init(device, pCreateInfo, image);
   if (result != VK_SUCCESS) {
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return vk_error(device, result);
   }

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

void pvr_DestroyImage(VkDevice _device,
                      VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (!image)
      return;

   pvr_image_fini(device, image);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

/* Block index of the block 1 << bit along one axis of a twiddled level. */
static uint64_t pvr_image_twiddle_axis_bit(const struct pvr_image *image,
                                           unsigned axis,
                                           unsigned bit,
                                           const uint32_t tw[3])
{
   uint32_t c[3] = { 0, 0, 0 };
   c[axis] = 1U << bit;
   if (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
      return pvr_volcanic_twiddle_index_3d(c[0], c[1], c[2], tw[0], tw[1],
                                           tw[2]);
   return pvr_volcanic_twiddle_index_2d(c[0], c[1], tw[0], tw[1]);
}

static uint64_t pvr_image_twiddle_index(const struct pvr_image *image,
                                        const uint32_t c[3],
                                        const uint32_t tw[3])
{
   if (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
      return pvr_volcanic_twiddle_index_3d(c[0], c[1], c[2], tw[0], tw[1],
                                           tw[2]);
   return pvr_volcanic_twiddle_index_2d(c[0], c[1], tw[0], tw[1]);
}

/* The extent of a level whose pages are backed, in blocks. The stock
 * driver rounds the width and height it backs up to 32 texels for some
 * formats before it computes the page map; round for all of them, both
 * per level and from the rounded base, so the backed pages include every
 * page the stock driver backs.
 */
static uint32_t pvr_image_sparse_backed_extent(uint32_t extent,
                                               uint32_t physical,
                                               uint32_t level,
                                               unsigned block)
{
   const uint32_t texels = MAX2(align(u_minify(extent, level), 32),
                                align(extent, 32) >> level);

   return DIV_ROUND_UP(MIN2(texels, u_minify(physical, level)), block);
}

/* Marks the pages that hold blocks of one level of one layer. The block
 * index is an OR of disjoint bits of x, y and z, and each axis puts its
 * lower bits in lower index bits. So the blocks that share all index bits
 * from chunk_bits up are the blocks that share all axis bits from a step
 * per axis up: one aligned group of 1 << chunk_bits blocks, contiguous in
 * memory and at most a page long. Visiting each group the level's extent
 * reaches marks every page a block lies in.
 */
static void pvr_image_sparse_mark_level(const struct pvr_image *image,
                                        const struct pvr_image_plane *plane,
                                        uint32_t level,
                                        uint64_t base,
                                        uint64_t level_size,
                                        unsigned cpp,
                                        uint64_t page_size,
                                        BITSET_WORD *pages)
{
   const VkFormat format = image->vk.format;
   const unsigned bw = vk_format_get_blockwidth(format);
   const unsigned bh = vk_format_get_blockheight(format);
   const bool is_3d = image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED;
   uint32_t tw[3] = {
      DIV_ROUND_UP(u_minify(plane->physical_extent.width, level), bw),
      DIV_ROUND_UP(u_minify(plane->physical_extent.height, level), bh),
      is_3d ? u_minify(plane->physical_extent.depth, level) : 1,
   };
   const uint32_t extent[3] = {
      pvr_image_sparse_backed_extent(image->vk.extent.width,
                                     plane->physical_extent.width,
                                     level,
                                     bw),
      pvr_image_sparse_backed_extent(image->vk.extent.height,
                                     plane->physical_extent.height,
                                     level,
                                     bh),
      is_3d ? u_minify(image->vk.extent.depth, level) : 1,
   };
   if (is_3d) {
      for (unsigned a = 0; a < 3; a++)
         tw[a] = align(tw[a], 4);
   }

   const unsigned chunk_bits =
      cpp >= page_size ? 0 : util_logbase2(page_size / cpp);
   const uint64_t chunk_bytes = ((uint64_t)1 << chunk_bits) * cpp;
   uint32_t step[3];
   for (unsigned a = 0; a < 3; a++) {
      unsigned bit = 0;
      while ((1U << bit) < tw[a] &&
             pvr_image_twiddle_axis_bit(image, a, bit, tw) >>
                   chunk_bits ==
                0)
         bit++;
      step[a] = 1U << bit;
   }

   uint32_t c[3];
   for (c[2] = 0; c[2] < extent[2]; c[2] += step[2]) {
      for (c[1] = 0; c[1] < extent[1]; c[1] += step[1]) {
         for (c[0] = 0; c[0] < extent[0]; c[0] += step[0]) {
            const uint64_t chunk = pvr_image_twiddle_index(image, c, tw) >>
                                   chunk_bits;
            const uint64_t start = base + chunk * chunk_bytes;
            /* A level smaller than a chunk ends before the chunk does. */
            const uint64_t end = MIN2(start + chunk_bytes, base + level_size);
            const uint64_t first = start / page_size;
            const uint64_t last = (end - 1) / page_size;
            for (uint64_t p = first; p <= last; p++)
               BITSET_SET(pages, p);
         }
      }
   }
}

/* Twiddled Volcanic images back only the pages that hold blocks, as the
 * stock driver does for NPOT images (CalculateNPOTTwiddleSparsePageMap,
 * DevMemX_BindNPOTSparseImageMemory). A window-sized RGBA8 image at
 * 2152x2076 is laid out at 4096x4096 (64 MiB) but backs 4470 of its
 * 16384 pages (17.5 MiB), in 50 runs.
 */
static VkResult pvr_image_init_sparse(struct pvr_device *device,
                                      struct pvr_image *image)
{
   const struct pvr_winsys_ops *ops = device->ws->ops;
   const uint64_t page_size = device->pdevice->ws->page_size;

   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
       !ops->vma_map_run || !ops->vma_unmap_run || !ops->buffer_map_fixed ||
       (image->memlayout != PVR_MEMLAYOUT_TWIDDLED &&
        image->memlayout != PVR_MEMLAYOUT_3DTWIDDLED) ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT || image->plane_count != 1 ||
       image->modifier_offset || image->vk.external_handle_types ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_PROTECTED_BIT)) ||
       image->alignment % page_size || image->total_size % page_size)
      return VK_SUCCESS;

   const struct pvr_image_plane *plane = &image->planes[0];
   const uint64_t page_count = image->total_size / page_size;
   if (page_count > UINT32_MAX)
      return VK_SUCCESS;

   BITSET_WORD *pages =
      calloc(BITSET_WORDS(page_count), sizeof(BITSET_WORD));
   if (!pages)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const unsigned cpp = vk_format_get_blocksize(image->vk.format);
   for (uint32_t layer = 0; layer < image->vk.array_layers; layer++) {
      for (uint32_t level = 0; level < image->vk.mip_levels; level++) {
         pvr_image_sparse_mark_level(image,
                                     plane,
                                     level,
                                     plane->offset +
                                        layer * plane->layer_size +
                                        plane->mip_levels[level].offset,
                                     plane->mip_levels[level].size,
                                     cpp,
                                     page_size,
                                     pages);
      }
   }

   /* The stock driver also backs the page after each backed page (one
    * pass, so a run grows by one page); do the same.
    */
   for (uint64_t p = page_count - 1; p > 0; p--) {
      if (!BITSET_TEST(pages, p) && BITSET_TEST(pages, p - 1))
         BITSET_SET(pages, p);
   }

   uint32_t backed = 0, runs = 0;
   for (uint32_t p = 0; p < page_count; p++) {
      if (!BITSET_TEST(pages, p))
         continue;
      backed++;
      if (!p || !BITSET_TEST(pages, p - 1))
         runs++;
   }

   if (backed == page_count) {
      free(pages);
      return VK_SUCCESS;
   }

   void *mem = vk_zalloc(&device->vk.alloc,
                         runs * (sizeof(*image->sparse.runs) +
                                 sizeof(*image->sparse.mapped)),
                         8,
                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!mem) {
      free(pages);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   image->sparse.runs = mem;
   image->sparse.mapped =
      (struct pvr_winsys_vma_run *)(image->sparse.runs + runs);

   uint64_t mem_offset = 0;
   uint32_t r = 0;
   for (uint32_t p = 0; p < page_count; p++) {
      if (!BITSET_TEST(pages, p))
         continue;
      if (p && BITSET_TEST(pages, p - 1)) {
         image->sparse.runs[r - 1].size += page_size;
      } else {
         image->sparse.runs[r++] = (struct pvr_image_sparse_run){
            .vma_offset = p * page_size,
            .mem_offset = mem_offset,
            .size = page_size,
         };
      }
      mem_offset += page_size;
   }
   free(pages);

   assert(r == runs && mem_offset == (uint64_t)backed * page_size);
   image->sparse.run_count = runs;
   image->sparse.size = mem_offset;
   simple_mtx_init(&image->sparse.cpu_mtx, mtx_plain);

   return VK_SUCCESS;
}

VkResult pvr_image_init(struct pvr_device *device,
                        const VkImageCreateInfo *pCreateInfo,
                        struct pvr_image *image)
{
   unsigned pbe_stride_align = get_pbe_stride_align(&device->pdevice->dev_info);

   image->plane_count = vk_format_get_plane_count(image->vk.format);
   image->alignment = device->pdevice->ws->page_size;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      VkResult res = pvr_pick_modifier(
         pCreateInfo, pbe_stride_align, image,
         device->pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC);
      if (res != VK_SUCCESS)
         return res;
   }

   pvr_image_init_memlayout(device, image);
   pvr_image_init_physical_extent(image, pCreateInfo, pbe_stride_align);
   /* Volcanic: the texture unit steps through array layers and cube faces
    * by the whole mip chain aligned to 256 bytes, as the stock driver lays
    * them out (ImageGetMipMapOffsetInBytes). The state carries no layer
    * stride, so the layout must match it.
    */
   const VkDeviceSize layer_alignment =
      device->pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC
         ? 256U
         : image->alignment;
   pvr_image_setup_mip_levels(image, layer_alignment);
   if (image->modifier_offset > UINT64_MAX - align64(image->total_size, image->alignment))
      return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

   /* Last: nothing after it may fail, the callers do not fini on error. */
   return pvr_image_init_sparse(device, image);
}

/* Unmaps the runs in reverse and frees the reservation. If a run cannot be
 * unmapped its addresses may still be mapped, so the reservation is kept
 * rather than handed out again.
 */
static void pvr_image_unmap_sparse_runs(struct pvr_device *device,
                                        struct pvr_image *image,
                                        struct pvr_winsys_vma *reservation,
                                        uint32_t count)
{
   const struct pvr_winsys_ops *ops = device->ws->ops;
   bool failed = false;

   while (count--) {
      if (ops->vma_unmap_run(reservation, &image->sparse.mapped[count]) !=
          VK_SUCCESS)
         failed = true;
   }

   if (!failed)
      ops->heap_free(reservation);
}

/* The runs stay mapped until the image is destroyed or its bind fails:
 * only then does the application guarantee that no job uses it.
 */
static VkResult pvr_image_bind_sparse(struct pvr_device *device,
                                      struct pvr_image *image,
                                      struct pvr_device_memory *mem,
                                      VkDeviceSize offset)
{
   const struct pvr_winsys_ops *ops = device->ws->ops;
   struct pvr_winsys_vma *reservation;
   VkResult result;

   if (offset % device->heaps.general_heap->page_size ||
       offset >= mem->bo->size || image->sparse.size > mem->bo->size - offset)
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Image binding exceeds the backing buffer");

   result = ops->heap_alloc(device->heaps.general_heap,
                            image->total_size,
                            image->alignment,
                            &reservation);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t i = 0; i < image->sparse.run_count; i++) {
      const struct pvr_image_sparse_run *run = &image->sparse.runs[i];

      result = ops->vma_map_run(reservation,
                                run->vma_offset,
                                mem->bo,
                                offset + run->mem_offset,
                                run->size,
                                &image->sparse.mapped[i]);
      if (result != VK_SUCCESS) {
         pvr_image_unmap_sparse_runs(device, image, reservation, i);
         return result;
      }
   }

   image->vma = reservation;
   image->dev_addr = reservation->dev_addr;
   image->sparse.mem_offset = offset;

   return VK_SUCCESS;
}

VkResult pvr_image_sparse_cpu_map(struct pvr_image *image, uint8_t **map_out)
{
   VkResult result = VK_SUCCESS;

   if (!pvr_image_is_sparse(image) || !image->vma ||
       image->total_size > SIZE_MAX)
      return VK_ERROR_MEMORY_MAP_FAILED;

   simple_mtx_lock(&image->sparse.cpu_mtx);
   if (image->sparse.cpu_map)
      goto out;

   struct pvr_winsys_bo *bo = image->sparse.mapped[0].bo;
   const struct pvr_winsys_ops *ops = bo->ws->ops;
   uint8_t *base = mmap(NULL,
                        image->total_size,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                        -1,
                        0);
   if (base == MAP_FAILED) {
      result = vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);
      goto out;
   }

   for (uint32_t i = 0; i < image->sparse.run_count; i++) {
      const struct pvr_image_sparse_run *run = &image->sparse.runs[i];

      result = ops->buffer_map_fixed(bo,
                                     image->sparse.mem_offset + run->mem_offset,
                                     run->size,
                                     base + run->vma_offset);
      if (result != VK_SUCCESS) {
         munmap(base, image->total_size);
         goto out;
      }
   }

   image->sparse.cpu_map = base;

out:
   if (result == VK_SUCCESS)
      *map_out = image->sparse.cpu_map;
   simple_mtx_unlock(&image->sparse.cpu_mtx);
   return result;
}

static void pvr_image_unbind(struct pvr_device *device, struct pvr_image *image)
{
   if (!image->vma)
      return;

   if (image->sparse.cpu_map) {
      munmap(image->sparse.cpu_map, image->total_size);
      image->sparse.cpu_map = NULL;
   }

   if (pvr_image_is_sparse(image))
      pvr_image_unmap_sparse_runs(device,
                                  image,
                                  image->vma,
                                  image->sparse.run_count);
   else
      pvr_unbind_memory(device, image->vma);

   image->vma = NULL;
   image->dev_addr = PVR_DEV_ADDR_INVALID;
}

static bool pvr_image_sparse_page_backed(const struct pvr_image *image,
                                         uint64_t page_offset)
{
   uint32_t lo = 0, hi = image->sparse.run_count;

   while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      const struct pvr_image_sparse_run *run = &image->sparse.runs[mid];

      if (page_offset < run->vma_offset)
         hi = mid;
      else if (page_offset - run->vma_offset >= run->size)
         lo = mid + 1;
      else
         return true;
   }

   return false;
}

static uint32_t pvr_image_sparse_check_failures;

/* Checks the blocks in [lo, hi) of a twiddled surface of tw blocks that
 * starts offset bytes into the image. Like the page map, it visits one
 * block per aligned group of up to a page of blocks.
 */
static bool pvr_image_sparse_check_rect(const struct pvr_image *image,
                                        int64_t offset,
                                        unsigned cpp,
                                        bool is_3d,
                                        const uint32_t tw[3],
                                        const uint32_t lo[3],
                                        const uint32_t hi[3],
                                        const char *what,
                                        uint32_t level,
                                        uint32_t layer)
{
   const uint64_t page_size = image->alignment;
   const uint64_t level_size = (uint64_t)tw[0] * tw[1] * tw[2] * cpp;
   const unsigned chunk_bits =
      cpp >= page_size ? 0 : util_logbase2(page_size / cpp);
   const uint64_t chunk_bytes = ((uint64_t)1 << chunk_bits) * cpp;
   uint32_t step[3];

   for (unsigned a = 0; a < 3; a++) {
      unsigned bit = 0;
      while ((1U << bit) < tw[a]) {
         uint32_t c[3] = { 0, 0, 0 };
         c[a] = 1U << bit;
         const uint64_t index =
            is_3d ? pvr_volcanic_twiddle_index_3d(c[0], c[1], c[2], tw[0],
                                                  tw[1], tw[2])
                  : pvr_volcanic_twiddle_index_2d(c[0], c[1], tw[0], tw[1]);
         if (index >> chunk_bits)
            break;
         bit++;
      }
      step[a] = 1U << bit;
   }

   for (unsigned a = 0; a < 3; a++) {
      if (hi[a] > tw[a] || lo[a] >= hi[a]) {
         if (p_atomic_inc_return(&pvr_image_sparse_check_failures) <= 32)
            mesa_loge("pvr-sparse-check: %s level %u layer %u: axis %u "
                      "[%u, %u) outside the %u-block level",
                      what, level, layer, a, lo[a], hi[a], tw[a]);
         return false;
      }
   }

   uint32_t c[3];
   for (c[2] = lo[2] & ~(step[2] - 1); c[2] < hi[2]; c[2] += step[2]) {
      for (c[1] = lo[1] & ~(step[1] - 1); c[1] < hi[1]; c[1] += step[1]) {
         for (c[0] = lo[0] & ~(step[0] - 1); c[0] < hi[0]; c[0] += step[0]) {
            const uint64_t index =
               is_3d ? pvr_volcanic_twiddle_index_3d(c[0], c[1], c[2], tw[0],
                                                     tw[1], tw[2])
                     : pvr_volcanic_twiddle_index_2d(c[0], c[1], tw[0],
                                                     tw[1]);
            const uint64_t start = (index >> chunk_bits) * chunk_bytes;
            const uint64_t end = MIN2(start + chunk_bytes, level_size);
            const int64_t first = offset + (int64_t)start;
            const int64_t last = offset + (int64_t)end - 1;

            for (int64_t p = first < 0 ? first : first & ~(int64_t)(page_size - 1);
                 p <= last;
                 p += page_size) {
               if (p >= 0 && (uint64_t)p < image->total_size &&
                   pvr_image_sparse_page_backed(image, p))
                  continue;
               if (p_atomic_inc_return(&pvr_image_sparse_check_failures) <=
                   32)
                  mesa_loge("pvr-sparse-check: %s level %u layer %u: block "
                            "(%u, %u, %u) of [%u..%u)x[%u..%u) reaches "
                            "unbacked offset 0x%" PRIx64 " (image %ux%u, "
                            "%" PRIu64 " bytes)",
                            what, level, layer, c[0], c[1], c[2], lo[0],
                            hi[0], lo[1], hi[1], (uint64_t)p,
                            image->vk.extent.width, image->vk.extent.height,
                            image->total_size);
               return false;
            }
         }
      }
   }

   return true;
}

static bool pvr_image_sparse_check_wanted(const struct pvr_image *image)
{
   return PVR_IS_DEBUG_SET(SPARSE_CHECK) && pvr_image_is_sparse(image) &&
          image->vma;
}

void pvr_image_sparse_check_texture(const struct pvr_image *image,
                                    pvr_dev_addr_t texaddr,
                                    VkFormat format,
                                    bool is_3d,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t depth,
                                    uint32_t layers,
                                    uint32_t base_level,
                                    uint32_t num_levels,
                                    bool mipmaps_present)
{
   if (!pvr_image_sparse_check_wanted(image))
      return;

   const unsigned bw = vk_format_get_blockwidth(format);
   const unsigned bh = vk_format_get_blockheight(format);
   const unsigned cpp = vk_format_get_blocksize(format);
   const uint32_t pw = util_next_power_of_two(DIV_ROUND_UP(width, bw));
   const uint32_t ph = util_next_power_of_two(DIV_ROUND_UP(height, bh));
   const uint32_t pd = is_3d ? util_next_power_of_two(depth) : 1;

   /* The levels of one layer at power-of-two extents, 3D levels in whole
    * 4x4x4 cubes; the layer stride is the whole chain down to 1x1 when the
    * texture has mipmaps, aligned to 256 bytes for arrays.
    */
   uint64_t level_offset[16];
   uint64_t chain = 0;
   bool chain_done = false;
   for (uint32_t l = 0; l < 16; l++) {
      uint32_t x = MAX2(pw >> l, 1U), y = MAX2(ph >> l, 1U);
      uint32_t z = MAX2(pd >> l, 1U);
      if (is_3d) {
         x = align(x, 4);
         y = align(y, 4);
         z = align(z, 4);
      }
      level_offset[l] = chain;
      if (chain_done || (l && !mipmaps_present))
         continue;
      chain += (uint64_t)x * y * z * cpp;
      chain_done = (pw >> l) <= 1 && (ph >> l) <= 1 && (pd >> l) <= 1;
   }
   const uint64_t layer_stride = layers > 1 ? align64(chain, 256) : chain;
   const int64_t base = (int64_t)(texaddr.addr - image->dev_addr.addr);

   for (uint32_t layer = 0; layer < layers; layer++) {
      for (uint32_t l = base_level; l < MIN2(base_level + num_levels, 16U);
           l++) {
         uint32_t tw[3] = { MAX2(pw >> l, 1U), MAX2(ph >> l, 1U),
                            MAX2(pd >> l, 1U) };
         if (is_3d) {
            for (unsigned a = 0; a < 3; a++)
               tw[a] = align(tw[a], 4);
         }
         const uint32_t lo[3] = { 0, 0, 0 };
         const uint32_t hi[3] = {
            DIV_ROUND_UP(MAX2(width >> l, 1U), bw),
            DIV_ROUND_UP(MAX2(height >> l, 1U), bh),
            is_3d ? MAX2(depth >> l, 1U) : 1,
         };
         if (!pvr_image_sparse_check_rect(image,
                                          base + layer * layer_stride +
                                             level_offset[l],
                                          cpp,
                                          is_3d,
                                          tw,
                                          lo,
                                          hi,
                                          "texture",
                                          l,
                                          layer))
            return;
      }
   }
}

void pvr_image_sparse_check_pbe(const struct pvr_image *image,
                                pvr_dev_addr_t surface_addr,
                                VkFormat format,
                                uint32_t size_x_log2,
                                uint32_t size_y_log2,
                                uint32_t minclip_x,
                                uint32_t maxclip_x,
                                uint32_t minclip_y,
                                uint32_t maxclip_y)
{
   if (!pvr_image_sparse_check_wanted(image))
      return;

   const uint32_t tw[3] = { 1U << size_x_log2, 1U << size_y_log2, 1 };
   const uint32_t lo[3] = { minclip_x, minclip_y, 0 };
   const uint32_t hi[3] = { maxclip_x + 1U, maxclip_y + 1U, 1 };

   pvr_image_sparse_check_rect(image,
                               (int64_t)(surface_addr.addr -
                                         image->dev_addr.addr),
                               vk_format_get_blocksize(format),
                               false,
                               tw,
                               lo,
                               hi,
                               "pbe",
                               0,
                               0);
}

void pvr_image_fini(struct pvr_device *device, struct pvr_image *image)
{
   pvr_image_unbind(device, image);

   if (pvr_image_is_sparse(image))
      simple_mtx_destroy(&image->sparse.cpu_mtx);
   vk_free(&device->vk.alloc, image->sparse.runs);
   image->sparse.runs = NULL;
   image->sparse.mapped = NULL;
   image->sparse.run_count = 0;
}

/* clang-format off */
/* Consider a 4 page buffer object.
 *   _________________________________________
 *  |         |          |         |          |
 *  |_________|__________|_________|__________|
 *                  |
 *                  \__ offset (0.5 page size)
 *
 *                  |___size(2 pages)____|
 *
 *            |__VMA size required (3 pages)__|
 *
 *                  |
 *                  \__ returned dev_addr = vma + offset % page_size
 *
 *   VMA size = align(size + offset % page_size, page_size);
 *
 *   Note: the above handling is currently divided between generic
 *   driver code and winsys layer. Given are the details of how this is
 *   being handled.
 *   * As winsys vma allocation interface does not have offset information,
 *     it can not calculate the extra size needed to adjust for the unaligned
 *     offset. So generic code is responsible for allocating a VMA that has
 *     extra space to deal with the above scenario.
 *   * Remaining work of mapping the vma to bo is done by vma_map interface,
 *     as it contains offset information, we don't need to do any adjustments
 *     in the generic code for this part.
 *
 *  TODO: Look into merging heap_alloc and vma_map into single interface.
 */
/* clang-format on */

VkResult pvr_BindImageMemory2(VkDevice _device,
                              uint32_t bindInfoCount,
                              const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint32_t i;

   for (i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      VkResult result;

#if defined(PVR_USE_WSI_PLATFORM)
      const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
         VkDeviceMemory _swapchain_memory =
            wsi_common_get_memory(swapchain_info->swapchain,
                                  swapchain_info->imageIndex);
         VK_FROM_HANDLE(pvr_device_memory, swapchain_memory, _swapchain_memory);

         mem = swapchain_memory;
         offset = 0;
      }
#endif

      /* Sparse images never take a view of a whole-memory mapping: their
       * runs are mappings of their own.
       */
      if (pvr_image_is_sparse(image))
         result = pvr_image_bind_sparse(device, image, mem, offset);
      else if (__builtin_add_overflow(offset, image->modifier_offset,
                                      &offset) ||
               offset >= mem->bo->size ||
               image->total_size > mem->bo->size - offset)
         result = vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "Image binding exceeds the backing buffer");
      else
         result = pvr_bind_memory(device,
                                  mem,
                                  offset,
                                  image->total_size,
                                  image->alignment,
                                  &image->vma,
                                  &image->dev_addr);
      if (result != VK_SUCCESS) {
         while (i--) {
            VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);

            pvr_image_unbind(device, image);
         }

         return result;
      }
   }

   return VK_SUCCESS;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, subresource->aspectMask);
   const struct pvr_mip_level *mip_level =
      &plane->mip_levels[subresource->mipLevel];

   layout->offset = plane->offset +
                    subresource->arrayLayer * plane->layer_size +
                    mip_level->offset;
   layout->rowPitch = mip_level->pitch;
   layout->depthPitch = mip_level->pitch * mip_level->height_pitch;
   layout->arrayPitch = plane->layer_size;
   layout->size = mip_level->size;
}

void pvr_GetImageSubresourceLayout2(VkDevice device,
                                    VkImage _image,
                                    const VkImageSubresource2 *pSubresource,
                                    VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_image, image, _image);

   pvr_get_image_subresource_layout(image,
                                    &pSubresource->imageSubresource,
                                    &pLayout->subresourceLayout);
   pLayout->subresourceLayout.offset += image->modifier_offset;

   /* A VK_HOST_IMAGE_COPY_MEMCPY_BIT copy moves one subresource as it is
    * stored in the image.
    */
   VkSubresourceHostMemcpySize *memcpy_size =
      vk_find_struct(pLayout->pNext, SUBRESOURCE_HOST_MEMCPY_SIZE);
   if (memcpy_size)
      memcpy_size->size = pLayout->subresourceLayout.size;
}

void pvr_GetDeviceImageSubresourceLayout(
   VkDevice _device,
   const VkDeviceImageSubresourceInfo *pInfo,
   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   if (pvr_image_init(device, pInfo->pCreateInfo, &image) == VK_SUCCESS)
      pvr_GetImageSubresourceLayout2(_device,
                                     pvr_image_to_handle(&image),
                                     pInfo->pSubresource,
                                     pLayout);
   else
      pLayout->subresourceLayout = (VkSubresourceLayout){ 0 };

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_csb.h"

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info)
{
   return PVR_HAS_FEATURE(dev_info, pbe_stride_align_1pixel)
             ? 1
             : ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE;
}
