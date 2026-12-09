/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"
#include "pvr_volcanic_private.h"
#include "vk_alloc.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_object.h"

static uint32_t pvr_volcanic_sampler_filter(VkFilter filter)
{
   switch (filter) {
   case VK_FILTER_NEAREST:
      return VOLCANIC_TEXSTATE_FILTER_POINT;
   case VK_FILTER_LINEAR:
      return VOLCANIC_TEXSTATE_FILTER_LINEAR;
   default:
      return VOLCANIC_TEXSTATE_FILTER_POINT;
   }
}

static uint32_t pvr_volcanic_sampler_addr_mode(VkSamplerAddressMode mode)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return VOLCANIC_TEXSTATE_ADDRMODE_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return VOLCANIC_TEXSTATE_ADDRMODE_FLIP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return VOLCANIC_TEXSTATE_ADDRMODE_FLIP_ONCE_THEN_CLAMP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   default:
      return VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   }
}

static uint32_t pvr_volcanic_smpcnt_from_samples(VkSampleCountFlagBits samples)
{
   switch (samples) {
   case VK_SAMPLE_COUNT_2_BIT:
      return VOLCANIC_TEXSTATE_SMPCNT_2X;
   case VK_SAMPLE_COUNT_4_BIT:
      return VOLCANIC_TEXSTATE_SMPCNT_4X;
   case VK_SAMPLE_COUNT_8_BIT:
      return VOLCANIC_TEXSTATE_SMPCNT_8X;
   case VK_SAMPLE_COUNT_1_BIT:
   default:
      return VOLCANIC_TEXSTATE_SMPCNT_1X;
   }
}

static uint32_t pvr_volcanic_textype_from_view(VkImageViewType view_type,
                                               enum pvr_memlayout memlayout)
{
   if (memlayout == PVR_MEMLAYOUT_LINEAR)
      return VOLCANIC_TEXSTATE_TEXTYPE_STRIDE;

   switch (view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      return VOLCANIC_TEXSTATE_TEXTYPE_1D;
   case VK_IMAGE_VIEW_TYPE_3D:
      return VOLCANIC_TEXSTATE_TEXTYPE_3D;
   case VK_IMAGE_VIEW_TYPE_CUBE:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return VOLCANIC_TEXSTATE_TEXTYPE_CUBE;
   case VK_IMAGE_VIEW_TYPE_2D:
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
   default:
      return VOLCANIC_TEXSTATE_TEXTYPE_2D;
   }
}

static uint8_t pvr_volcanic_pipe_swizzle_to_tex(uint8_t pipe_swiz)
{
   switch (pipe_swiz) {
   case PIPE_SWIZZLE_X:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0;
   case PIPE_SWIZZLE_Y:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_1;
   case PIPE_SWIZZLE_Z:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_2;
   case PIPE_SWIZZLE_W:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_3;
   case PIPE_SWIZZLE_1:
      return VOLCANIC_TEXSTATE_SWIZ_SRC_ONE;
   case PIPE_SWIZZLE_0:
   default:
      return VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO;
   }
}

static void pvr_volcanic_compose_tex_swizzle(VkFormat vk_format,
                                             const VkComponentMapping *mapping,
                                             uint8_t swiz_out[static 4])
{
   uint8_t input_swizzle[4] = {
      PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W,
   };
   if (mapping)
      vk_component_mapping_to_pipe_swizzle(*mapping, input_swizzle);

   enum pipe_format pipe_format = vk_format_to_pipe_format(vk_format);
   if (util_format_is_depth_or_stencil(pipe_format)) {
      switch (pipe_format) {
      case PIPE_FORMAT_S8_UINT:
         pipe_format = PIPE_FORMAT_R8_UINT;
         break;
      case PIPE_FORMAT_Z16_UNORM:
         pipe_format = PIPE_FORMAT_R16_UINT;
         break;
      case PIPE_FORMAT_Z32_FLOAT:
         pipe_format = PIPE_FORMAT_R32_FLOAT;
         break;
      default:
         break;
      }
   }

   const unsigned char *fmt_swizzle =
      util_format_description(pipe_format)->swizzle;
   unsigned char composed[4];
   util_format_compose_swizzles(fmt_swizzle, input_swizzle, composed);

   for (unsigned i = 0; i < 4U; i++)
      swiz_out[i] = pvr_volcanic_pipe_swizzle_to_tex(composed[i]);
}

/* Texture state that fetches one subresource (mip level, array layer) of a
 * colour image in the given texture format; of a multisampled image every
 * sample (the TDM resolve reads them by sample index). Twiddled images
 * keep their mip chain and select the level as base level, as an image view
 * does. With a view format, the state also carries that format's swizzle
 * and sRGB decode; without one (VK_FORMAT_UNDEFINED), it reads raw.
 */
static void pvr_volcanic_subresource_tex_words(const struct pvr_image *image,
                                               uint32_t texformat,
                                               VkFormat view_format,
                                               uint32_t level,
                                               uint32_t layer,
                                               uint64_t words_out[static 4])
{
   const struct pvr_image_plane *plane = &image->planes[0];
   struct pvr_volcanic_tex_image_info info = {
      .depth = 1U,
      .texformat = texformat,
      .num_mip_levels = 1U,
      .smpcnt = pvr_volcanic_smpcnt_from_samples(image->vk.samples),
   };

   if (view_format != VK_FORMAT_UNDEFINED) {
      info.srgb_or_aux_flag = vk_format_is_srgb(view_format);
      info.has_swizzle = true;
      pvr_volcanic_compose_tex_swizzle(view_format, NULL, info.swiz);
   }

   if (image->memlayout == PVR_MEMLAYOUT_LINEAR) {
      const VkImageSubresource resource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = level,
         .arrayLayer = layer,
      };
      VkSubresourceLayout layout;
      pvr_get_image_subresource_layout(image, &resource, &layout);
      info.width = u_minify(image->vk.extent.width, level);
      info.height = u_minify(image->vk.extent.height, level);
      info.stride =
         (uint32_t)(layout.rowPitch / vk_format_get_blocksize(image->vk.format));
      info.textype = VOLCANIC_TEXSTATE_TEXTYPE_STRIDE;
      info.texaddr = PVR_DEV_ADDR_OFFSET(image->dev_addr, layout.offset);
      pvr_volcanic_pack_tex_stride_image_words(&info, words_out);
      return;
   }

   info.width = MAX2(image->vk.extent.width, 1U);
   info.height = MAX2(image->vk.extent.height, 1U);
   info.textype = image->vk.image_type == VK_IMAGE_TYPE_1D
                     ? VOLCANIC_TEXSTATE_TEXTYPE_1D
                     : VOLCANIC_TEXSTATE_TEXTYPE_2D;
   info.num_mip_levels = MIN2(image->vk.mip_levels, 15U);
   info.baselevel = MIN2(level, 15U);
   info.mipmaps_present = image->vk.mip_levels > 1U;
   info.texaddr =
      PVR_DEV_ADDR_OFFSET(image->dev_addr, layer * plane->layer_size);
   pvr_volcanic_pack_tex_image_words(&info, words_out);
}

/* Raw subresource state: the source of the TDM copies. */
void pvr_volcanic_image_subresource_tex_words(const struct pvr_image *image,
                                              uint32_t texformat,
                                              uint32_t level,
                                              uint32_t layer,
                                              uint64_t words_out[static 4])
{
   pvr_volcanic_subresource_tex_words(image, texformat, VK_FORMAT_UNDEFINED,
                                      level, layer, words_out);
}

/* Subresource state read through the image's format, with its swizzle and
 * sRGB decode: the source of the TDM blits that convert or filter.
 */
void pvr_volcanic_image_subresource_view_tex_words(
   const struct pvr_image *image,
   uint32_t level,
   uint32_t layer,
   uint64_t words_out[static 4])
{
   pvr_volcanic_subresource_tex_words(image,
                                      pvr_arch_get_tex_format(image->vk.format),
                                      image->vk.format, level, layer,
                                      words_out);
}

VkResult PVR_PER_ARCH(CreateImageView)(VkDevice _device,
                                       const VkImageViewCreateInfo *pCreateInfo,
                                       const VkAllocationCallbacks *pAllocator,
                                       VkImageView *pView)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_image *image;
   struct pvr_image_view *iview;
   uint64_t words[4] = { 0 };

   iview = vk_image_view_create(&device->vk,
                                pCreateInfo,
                                pAllocator,
                                sizeof(*iview));
   if (!iview)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   image = pvr_image_view_get_image(iview);

   const uint32_t texformat = pvr_arch_get_tex_format(pCreateInfo->format);
   const struct pvr_image_plane *plane = &image->planes[0];
   const uint32_t textype =
      pvr_volcanic_textype_from_view(iview->vk.view_type, image->memlayout);

   /* WORD1.depth is the depth of a 3D image and the layer count of every
    * other view: arrays clamp the layer to it. A cube array counts cubes,
    * a single cube its six faces (stock IMG_vkCreateImageView and
    * RGXPixFmtGetTAGState). Stride states have no depth field.
    */
   uint32_t depth;
   if (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D)
      depth = image->vk.extent.depth;
   else if (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
      depth = iview->vk.layer_count / 6U;
   else
      depth = iview->vk.layer_count;

   struct pvr_volcanic_tex_image_info tex_info = {
      .width = MAX2(image->vk.extent.width, 1U),
      .height = MAX2(image->vk.extent.height, 1U),
      .depth = MAX2(depth, 1U),
      .stride = MAX2(plane->physical_extent.width, 1U),
      .texformat = texformat == VOLCANIC_TEXSTATE_FORMAT_INVALID
                      ? VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8
                      : texformat,
      .textype = textype,
      .num_mip_levels = MIN2(iview->vk.level_count, 15U),
      .baselevel = MIN2(iview->vk.base_mip_level, 15U),
      .smpcnt = pvr_volcanic_smpcnt_from_samples(image->vk.samples),
      .mipmaps_present = image->vk.mip_levels > 1U,
      .srgb_or_aux_flag = vk_format_is_srgb(pCreateInfo->format),
      .has_swizzle = true,
      .texaddr = PVR_DEV_ADDR_OFFSET(image->dev_addr,
                                     iview->vk.base_array_layer *
                                        plane->layer_size),
   };
   pvr_volcanic_compose_tex_swizzle(iview->vk.view_format,
                                    &iview->vk.swizzle,
                                    tex_info.swiz);

   if (image->memlayout == PVR_MEMLAYOUT_LINEAR)
      pvr_volcanic_pack_tex_stride_image_words(&tex_info, words);
   else
      pvr_volcanic_pack_tex_image_words(&tex_info, words);

   /* Volcanic TEXSTATE is 4x64b: WORD0..1 in words[], WORD2..3 in meta[] so
    * the 32-byte descriptor at offset 0 of the mapping is contiguous
    * (image at 0..31 B, sampler at 32..47 B for the FS DOUTD 12-dw copy).
    */
   for (unsigned i = 0; i < PVR_TEXTURE_STATE_MAX_ENUM; i++) {
      iview->image_state[i].words[0] = words[0];
      iview->image_state[i].words[1] = words[1];
      memcpy(iview->image_state[i].meta, &words[2], 16U);
   }

   *pView = pvr_image_view_to_handle(iview);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyImageView)(VkDevice _device,
                                    VkImageView _iview,
                                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image_view, iview, _iview);

   if (!iview)
      return;

   vk_image_view_destroy(&device->vk, pAllocator, &iview->vk);
}

VkResult PVR_PER_ARCH(CreateBufferView)(
   VkDevice _device,
   const VkBufferViewCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkBufferView *pView)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_buffer, buffer, pCreateInfo->buffer);
   struct pvr_buffer_view *bview;

   bview = vk_buffer_view_create(&device->vk,
                                 pCreateInfo,
                                 pAllocator,
                                 sizeof(*bview));
   if (!bview)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const uint32_t texformat = pvr_arch_get_tex_format(pCreateInfo->format);
   const uint32_t elements = MAX2(bview->vk.elements, 1U);
   uint64_t words[4] = { 0 };
   struct pvr_volcanic_tex_image_info tex_info = {
      .width = MIN2(elements, PVR_BUFFER_VIEW_WIDTH),
      .height = DIV_ROUND_UP(elements, PVR_BUFFER_VIEW_WIDTH),
      /* PCO uses 8192 elements per row. This pitch is aligned for every
       * texel size and is unused when all elements fit in a single row.
       */
      .stride = PVR_BUFFER_VIEW_WIDTH,
      .depth = 1U,
      .texformat = texformat == VOLCANIC_TEXSTATE_FORMAT_INVALID
                      ? VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8
                      : texformat,
      .num_mip_levels = 1U,
      .baselevel = 0U,
      .mipmaps_present = false,
      .has_swizzle = true,
      .texaddr = PVR_DEV_ADDR_OFFSET(buffer->dev_addr, pCreateInfo->offset),
   };
   pvr_volcanic_compose_tex_swizzle(pCreateInfo->format, NULL, tex_info.swiz);

   pvr_volcanic_pack_tex_stride_image_words(&tex_info, words);
   bview->image_state.words[0] = words[0];
   bview->image_state.words[1] = words[1];
   memset(bview->image_state.meta, 0, sizeof(bview->image_state.meta));
   bview->image_state.meta[PCO_IMAGE_META_BUFFER_ELEMS] = bview->vk.elements;

   *pView = pvr_buffer_view_to_handle(bview);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyBufferView)(VkDevice _device,
                                     VkBufferView _bview,
                                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_buffer_view, bview, _bview);

   if (!bview)
      return;

   vk_buffer_view_destroy(&device->vk, pAllocator, &bview->vk);
}

/* CP4A Vulkan 88fbb7e1: CreateBorderColorTable (0x17aa38) requests
 * 128-byte alignment. SetBorderTableEntry (0x1aae24) stores 16 raw RGBA
 * bytes at base + index * 16. Both transparent-black enums use row zero.
 */
static const uint8_t builtin_border_slots[] = {
   [VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK] = 0,
   [VK_BORDER_COLOR_INT_TRANSPARENT_BLACK] = 0,
   [VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK] = 1,
   [VK_BORDER_COLOR_INT_OPAQUE_BLACK] = 3,
   [VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE] = 2,
   [VK_BORDER_COLOR_INT_OPAQUE_WHITE] = 4,
};

VkResult pvr_volcanic_init_border_table(struct pvr_device *device)
{
   struct pvr_volcanic_border_table *table =
      vk_alloc(&device->vk.alloc, sizeof(*table), alignof(struct pvr_volcanic_border_table),
               VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!table)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   static_assert(sizeof(VkClearColorValue) == 16);
   VkResult result = pvr_bo_alloc(device,
                                  device->heaps.general_heap,
                                  VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES * sizeof(VkClearColorValue),
                                  VOLCANIC_SLC_CACHE_LINE_SIZE_BYTES,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED | PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                                  &table->bo);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, table);
      return result;
   }

   VkClearColorValue *rows = table->bo->bo->map;
   BITSET_ONES(table->free_slots);
   for (unsigned color = 0; color < ARRAY_SIZE(builtin_border_slots); color++) {
      const unsigned slot = builtin_border_slots[color];
      rows[slot] = vk_border_color_value(color);
      BITSET_CLEAR(table->free_slots, slot);
   }
   pvr_bo_cpu_unmap(device, table->bo);
   simple_mtx_init(&table->lock, mtx_plain);
   device->volcanic_border_table = table;
   return VK_SUCCESS;
}

void pvr_volcanic_finish_border_table(struct pvr_device *device)
{
   struct pvr_volcanic_border_table *table = device->volcanic_border_table;
   if (!table)
      return;

   pvr_bo_free(device, table->bo);
   simple_mtx_destroy(&table->lock);
   vk_free(&device->vk.alloc, table);
   device->volcanic_border_table = NULL;
}

static VkResult pvr_volcanic_set_border_color(struct pvr_device *device,
                                               struct pvr_sampler *sampler)
{
   if (!vk_border_color_is_custom(sampler->vk.border_color)) {
      assert((unsigned)sampler->vk.border_color < ARRAY_SIZE(builtin_border_slots));
      sampler->border_color_table_index = builtin_border_slots[sampler->vk.border_color];
      return VK_SUCCESS;
   }

   struct pvr_volcanic_border_table *table = device->volcanic_border_table;
   simple_mtx_lock(&table->lock);
   unsigned available = BITSET_FFS(table->free_slots);
   if (!available) {
      simple_mtx_unlock(&table->lock);
      return vk_error(device, VK_ERROR_TOO_MANY_OBJECTS);
   }

   VkResult result = pvr_bo_cpu_map_unchanged(device, table->bo);
   if (result == VK_SUCCESS) {
      unsigned slot = available - 1;
      VkClearColorValue *rows = table->bo->bo->map;
      rows[slot] = sampler->vk.border_color_value;
      pvr_bo_cpu_unmap(device, table->bo);
      BITSET_CLEAR(table->free_slots, slot);
      sampler->border_color_table_index = slot;
   }
   simple_mtx_unlock(&table->lock);
   return result;
}

VkResult PVR_PER_ARCH(CreateSampler)(VkDevice _device,
                                     const VkSamplerCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkSampler *pSampler)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_sampler *sampler;

   sampler =
      vk_sampler_create(&device->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (pCreateInfo->compareEnable)
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         pCreateInfo->compareOp;
   else
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         VK_COMPARE_OP_NEVER;

   pvr_csb_pack (&sampler->descriptor.words[0], TEXSTATE_SAMPLER_WORD0, word) {
      /* The LOD clamp is unsigned 4.8 fixed point and the LOD adjust signed
       * 5.8 around ZERO_UINT, as on Rogue. Left at 0, the clamp pins every
       * lookup to the view's base level. Unlike Rogue's BRN 51025 cores, the
       * bounds take no rounding bias: DXT-48-1536 does not list the quirk
       * and rounds NEAREST mip selection after the clamp.
       */
      const float lod_clamp_max =
         (float)((1u << (VOLCANIC_TEXSTATE_CLAMP_INTEGER_BITS +
                         VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS)) -
                 1u) /
         (1u << VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      const float max_dadjust = ((float)(VOLCANIC_TEXSTATE_DADJUST_MAX_UINT -
                                         VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT)) /
                                (1u << VOLCANIC_TEXSTATE_DADJUST_FRACTIONAL_BITS);
      const float min_dadjust = ((float)VOLCANIC_TEXSTATE_DADJUST_MIN_UINT -
                                 (float)VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT) /
                                (1u << VOLCANIC_TEXSTATE_DADJUST_FRACTIONAL_BITS);

      word.magfilter = pvr_volcanic_sampler_filter(pCreateInfo->magFilter);
      word.minfilter = pvr_volcanic_sampler_filter(pCreateInfo->minFilter);
      word.mipfilter =
         (pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR);
      word.addrmode_u =
         pvr_volcanic_sampler_addr_mode(pCreateInfo->addressModeU);
      word.addrmode_v =
         pvr_volcanic_sampler_addr_mode(pCreateInfo->addressModeV);
      word.addrmode_w =
         pvr_volcanic_sampler_addr_mode(pCreateInfo->addressModeW);
      word.dadjust =
         VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT +
         util_signed_fixed(
            CLAMP(pCreateInfo->mipLodBias, min_dadjust, max_dadjust),
            VOLCANIC_TEXSTATE_DADJUST_FRACTIONAL_BITS);
      word.minlod = util_unsigned_fixed(
         CLAMP(pCreateInfo->minLod, 0.0f, lod_clamp_max),
         VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      word.maxlod = util_unsigned_fixed(
         CLAMP(pCreateInfo->maxLod, 0.0f, lod_clamp_max),
         VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_DISABLED;
      if (pCreateInfo->anisotropyEnable) {
         if (pCreateInfo->maxAnisotropy >= 16.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X16;
         else if (pCreateInfo->maxAnisotropy >= 8.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X8;
         else if (pCreateInfo->maxAnisotropy >= 4.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X4;
         else if (pCreateInfo->maxAnisotropy >= 2.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X2;
      }
      word.non_normalized_coords = pCreateInfo->unnormalizedCoordinates;
      word.cemedge_dontfilter =
         (pCreateInfo->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT);
   }

   VkResult result = pvr_volcanic_set_border_color(device, sampler);
   if (result != VK_SUCCESS) {
      vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
      return result;
   }
   sampler->descriptor.words[1] =
      pvr_volcanic_pack_tex_sampler_word1(sampler->border_color_table_index);
   sampler->descriptor.gather_words[0] = sampler->descriptor.words[0];
   sampler->descriptor.gather_words[1] = sampler->descriptor.words[1];

   *pSampler = pvr_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroySampler)(VkDevice _device,
                                  VkSampler _sampler,
                                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_sampler, sampler, _sampler);

   if (!sampler)
      return;

   if (vk_border_color_is_custom(sampler->vk.border_color)) {
      struct pvr_volcanic_border_table *table = device->volcanic_border_table;
      simple_mtx_lock(&table->lock);
      BITSET_SET(table->free_slots, sampler->border_color_table_index);
      simple_mtx_unlock(&table->lock);
   }
   vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
}
