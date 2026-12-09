/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Volcanic transfers on the TDM (transfer data master).
 *
 * Stock Volcanic runs every transfer as a TDM job: the kick names a control
 * stream and an end-of-tile program. Per transfer the stream holds a STATE
 * object (the PBE register words and the PBE state words of the
 * destination), one DRAW object per destination rectangle and a terminator.
 * For every tile of a DRAW rectangle the TDM runs the object's shader-SA PDS
 * program (DMA of the shared registers), then its pixel PDS program (kick of
 * the pixel USC shader); at the end of the tile it runs the end-of-tile PDS
 * and USC programs, which emit the tile through the PBE.
 *
 * The objects follow libsrv_um TQ_Blit, TQ_Objects and TQ_CreateEoTPrograms;
 * the PDS and USC programs are the ones of the Volcanic render path: the
 * pixel shader is the background load shader (texel at the pixel position),
 * the end-of-tile shader the render pass one.
 *
 * Copies are raw: source and destination use the unsigned integer format of
 * the texel size, so no format conversion or swizzle applies, and the PBE
 * writes linear and twiddled destinations alike. Transfers the TDM path does
 * not cover keep the CPU path of pvr_volcanic_transfer.c.
 */

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_defs.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_queue.h"
#include "pvr_volcanic_private.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"

/* Control stream object headers (TQ_Objects, TQ_Fence). */
#define PVR_TDM_STATE_HEADER 0x20000000U
#define PVR_TDM_STATE_ONE_EMIT 0x1U
#define PVR_TDM_STATE_ONE_STATE 0x4U
#define PVR_TDM_STATE_64BPP 0x1000000U
#define PVR_TDM_STATE_128BPP 0x2000000U
/* Samples of the job's tiles: log2 of 2, 4 or 8 (TQ_Blit's table after
 * TQ_SetupBlitMSAA), the PBE then downscales them at the end of tile.
 */
#define PVR_TDM_STATE_SAMPLES_SHIFT 27U
#define PVR_TDM_DRAW_HEADER 0x44000000U
#define PVR_TDM_FILL_HEADER 0x4c000000U
#define PVR_TDM_OBJECT_LAST 0x10000000U
#define PVR_TDM_TERMINATE 0x00000008U

/* Words of an object after its header and rectangle: DRAW the PDS programs
 * (w3..w7), FILL the packed colour (w3..w6).
 */
#define PVR_TDM_DRAW_PAYLOAD_DWORDS 5U
#define PVR_TDM_FILL_PAYLOAD_DWORDS 4U

#define PVR_TDM_STATE_DWORDS (1U + 6U + 3U)
#define PVR_TDM_MAX_STREAM_DWORDS \
   (PVR_TDM_STATE_DWORDS + 3U + PVR_TDM_DRAW_PAYLOAD_DWORDS + 1U)

/* Shared registers of the pixel shader: sh0 = texture state index (image
 * at +2 slots, sampler at +0), sh4 = LOD 0. As the render path's background
 * load.
 */
#define PVR_TDM_PIXEL_SHAREDS 8U
#define PVR_TDM_BLIT_SHAREDS 12U
#define PVR_TDM_PIXEL_TEMPS 6U

/* Point sampling with non-normalised coordinates, clamped; the background
 * load's sampler.
 */
static const uint64_t pvr_tdm_sampler_words[2] = { 0x0112401fffffefffULL,
                                                   0ULL };

/* Size info word of a TDM PDS program (CMDTDM end of tile, DRAW w7): USC
 * shared size in 64-byte units, PDS temps, PDS data size in 4-dword units.
 */
static uint32_t pvr_tdm_pds_info(uint32_t usc_shared_dwords,
                                 uint32_t pds_temps,
                                 uint32_t pds_data_dwords)
{
   return ((pds_temps & 0x3eU) << 16) |
          (((usc_shared_dwords * 4U + 63U) >> 6) & 0x7fU) |
          ((((pds_data_dwords + 3U) >> 2) & 0x1fU) << 27);
}

/* Unsigned integer format of a texel size: the TDM copies raw. */
static bool pvr_tdm_raw_format(uint32_t bytes,
                               VkFormat *vk_format_out,
                               uint32_t *texformat_out)
{
   switch (bytes) {
   case 1:
      *vk_format_out = VK_FORMAT_R8_UINT;
      *texformat_out = VOLCANIC_TEXSTATE_FORMAT_U8;
      return true;
   case 2:
      *vk_format_out = VK_FORMAT_R16_UINT;
      *texformat_out = VOLCANIC_TEXSTATE_FORMAT_U16;
      return true;
   case 4:
      *vk_format_out = VK_FORMAT_R32_UINT;
      *texformat_out = VOLCANIC_TEXSTATE_FORMAT_U32;
      return true;
   case 8:
      *vk_format_out = VK_FORMAT_R32G32_UINT;
      *texformat_out = VOLCANIC_TEXSTATE_FORMAT_U32U32;
      return true;
   case 16:
      *vk_format_out = VK_FORMAT_R32G32B32A32_UINT;
      *texformat_out = VOLCANIC_TEXSTATE_FORMAT_U32U32U32U32;
      return true;
   default:
      return false;
   }
}

static bool
pvr_tdm_track_upload(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                     VkResult result,
                     struct pvr_suballoc_bo *bo)
{
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return false;
   }
   list_addtail(&bo->link, &cmd_buffer->suballoc_bo_list);
   return true;
}

static uint32_t pvr_tdm_usc_offset(const struct pvr_device *device,
                                   const struct pvr_suballoc_bo *bo)
{
   return (uint32_t)(bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
}

/* End-of-tile programs: USC emit with the destination's PBE state words, and
 * the PDS program that kicks it.
 */
static bool pvr_tdm_build_eot(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                              const uint32_t pbe_state_words[3],
                              struct pvr_volcanic_tdm_kick *kick)
{
   struct pvr_device *device = cmd_buffer->device;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   uint32_t usc_words[16];
   const uint32_t usc_dwords =
      pvr_volcanic_build_eot_usc_path_a(pbe_state_words, usc_words);

   struct pvr_suballoc_bo *usc_bo = NULL;
   VkResult result = pvr_gpu_upload_usc(device,
                                        usc_words,
                                        usc_dwords * sizeof(uint32_t),
                                        cache_line_size,
                                        &usc_bo);
   if (!pvr_tdm_track_upload(cmd_buffer, result, usc_bo))
      return false;

   struct pvr_volcanic_compute_pds_prog pds = { 0 };
   pvr_volcanic_emit_eot_pds(PVR_DEV_ADDR(pvr_tdm_usc_offset(device, usc_bo)),
                             0U,
                             &pds);

   struct pvr_pds_upload upload = { 0 };
   result = pvr_gpu_upload_pds(device,
                               pds.data,
                               pds.data_size_dw,
                               16U,
                               pds.code,
                               pds.code_size_dw,
                               16U,
                               16U,
                               &upload);
   if (!pvr_tdm_track_upload(cmd_buffer, result, upload.pvr_bo))
      return false;

   /* One USC shared dword, as stock's single-emit end-of-tile program. */
   kick->eot_pds_info = pvr_tdm_pds_info(1U, pds.temps_used, pds.data_size_dw);
   kick->eot_pds_code_offset = upload.code_offset;
   kick->eot_pds_data_offset = upload.data_offset;
   return true;
}

/* Source of a DRAW object's pixel shader. Copies fetch the texel at the
 * pixel position (background load shader, point sampler with
 * non-normalized coordinates). Blits compute normalized coordinates from
 * the pixel position with the plane coefficients and sample with the
 * blit's filter.
 */
struct pvr_tdm_pixel_src {
   const uint64_t *image_words; /* 4 words */
   uint32_t bytes;
   bool raw;
   bool blit;
   bool linear;
   /* Resolve: runs once per sample and reads that sample (raw). */
   bool resolve;
   float coeffs[4]; /* blit: u = floor(x) * [0] + [1], v = floor(y) * [2] + [3] */
};

/* Pixel programs of a DRAW object: words 3..7 of the object. */
static bool pvr_tdm_build_pixel(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                const struct pvr_tdm_pixel_src *src,
                                uint32_t draw_words[5])
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_winsys_heap *tex_heap = device->heaps.texture_state_heap;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);

   /* Texture state block: sampler at +0x00, image at +0x20. */
   uint64_t tex_block[8] = { 0 };
   if (src->blit)
      tex_block[0] = pvr_volcanic_pack_tex_sampler_clamp(false, src->linear);
   else
      memcpy(&tex_block[0], pvr_tdm_sampler_words,
             sizeof(pvr_tdm_sampler_words));
   memcpy(&tex_block[4], src->image_words, 4U * sizeof(uint64_t));

   pvr_dev_addr_t tex_addr;
   if (!pvr_volcanic_cmd_upload_in_heap(cmd_buffer,
                                        tex_heap,
                                        sizeof(tex_block),
                                        32U,
                                        tex_block,
                                        &tex_addr))
      return false;

   /* sh0: texture state index, sh4: LOD (0, the state's base level),
    * sh8..sh11: blit plane coefficients.
    */
   uint32_t shareds[PVR_TDM_BLIT_SHAREDS] = { 0 };
   const uint32_t shared_count =
      src->blit ? PVR_TDM_BLIT_SHAREDS : PVR_TDM_PIXEL_SHAREDS;
   if (!pvr_volcanic_tex_state_index(cmd_buffer, tex_heap, tex_addr, 0U,
                                     &shareds[0]))
      return false;
   if (src->blit)
      memcpy(&shareds[8], src->coeffs, sizeof(src->coeffs));

   pvr_dev_addr_t sh_addr;
   if (!pvr_volcanic_cmd_upload(cmd_buffer,
                                shared_count * sizeof(uint32_t),
                                16U,
                                shareds,
                                &sh_addr))
      return false;

   struct pvr_volcanic_compute_pds_prog sa_pds = { 0 };
   pvr_volcanic_emit_sh_dma_pds(sh_addr, shared_count, &sa_pds);

   struct pvr_pds_upload sa_upload = { 0 };
   VkResult result = pvr_gpu_upload_pds(device,
                                        sa_pds.data,
                                        sa_pds.data_size_dw,
                                        16U,
                                        sa_pds.code,
                                        sa_pds.code_size_dw,
                                        16U,
                                        16U,
                                        &sa_upload);
   if (!pvr_tdm_track_upload(cmd_buffer, result, sa_upload.pvr_bo))
      return false;

   uint32_t usc_words[40];
   assert(!src->resolve || (src->raw && !src->blit));
   const uint32_t usc_dwords =
      src->blit      ? pvr_volcanic_build_tdm_blit_usc(src->bytes, src->raw,
                                                       usc_words)
      : src->resolve ? pvr_volcanic_build_tdm_resolve_usc(src->bytes,
                                                          usc_words)
                     : pvr_volcanic_build_bgnd_load_usc(src->bytes, src->raw,
                                                        usc_words);
   struct pvr_suballoc_bo *usc_bo = NULL;
   result = pvr_gpu_upload_usc(device,
                               usc_words,
                               usc_dwords * sizeof(uint32_t),
                               cache_line_size,
                               &usc_bo);
   if (!pvr_tdm_track_upload(cmd_buffer, result, usc_bo))
      return false;

   /* Pixel kick program: DOUTU data, code at dword 8, one address. As the
    * background program of the render path; a resolve runs at sample rate.
    */
   struct pvr_volcanic_compute_pds_prog pixel_pds = { 0 };
   pvr_volcanic_emit_fragment_pds(PVR_DEV_ADDR(pvr_tdm_usc_offset(device, usc_bo)),
                                  PVR_TDM_PIXEL_TEMPS,
                                  src->resolve,
                                  &pixel_pds);
   uint32_t pixel_blob[9] = { 0 };
   memcpy(pixel_blob, pixel_pds.data, 3U * sizeof(uint32_t));
   pixel_blob[8] = pixel_pds.code[0];

   struct pvr_pds_upload pixel_upload = { 0 };
   result = pvr_gpu_upload_pds(device,
                               pixel_blob,
                               ARRAY_SIZE(pixel_blob),
                               16U,
                               NULL,
                               0U,
                               0U,
                               16U,
                               &pixel_upload);
   if (!pvr_tdm_track_upload(cmd_buffer, result, pixel_upload.pvr_bo))
      return false;

   draw_words[0] = sa_upload.code_offset & ~0xfU;
   draw_words[1] = pixel_upload.data_offset & ~0xfU;
   /* No varyings: copies fetch at the pixel position, blits compute their
    * coordinates from it in the pixel shader.
    */
   draw_words[2] = 0U;
   draw_words[3] = sa_upload.data_offset & ~0xfU;
   draw_words[4] = pvr_tdm_pds_info(shared_count,
                                    sa_pds.temps_used,
                                    sa_pds.data_size_dw);
   return true;
}

/* Control stream of one transfer: STATE, one DRAW or FILL object over
 * [x0, x1) x [y0, y1) of the destination, terminator.
 */
static bool pvr_tdm_build_stream(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                 const struct pvr_volcanic_pbe_info *pbe_info,
                                 uint32_t bytes,
                                 uint32_t samples,
                                 uint32_t object_header,
                                 const uint32_t *payload,
                                 uint32_t payload_dwords,
                                 uint32_t x0,
                                 uint32_t y0,
                                 uint32_t x1,
                                 uint32_t y1,
                                 struct pvr_volcanic_tdm_kick *kick)
{
   uint32_t pbe_state_words[3];
   uint64_t pbe_reg_words[3];
   pvr_volcanic_pack_pbe_state_words(pbe_info, pbe_state_words);
   pvr_volcanic_pack_pbe_reg_words(pbe_info, pbe_reg_words);

   assert(payload_dwords <= PVR_TDM_DRAW_PAYLOAD_DWORDS);
   uint32_t stream[PVR_TDM_MAX_STREAM_DWORDS];
   uint32_t n = 0U;

   stream[n] = PVR_TDM_STATE_HEADER | PVR_TDM_STATE_ONE_EMIT |
               PVR_TDM_STATE_ONE_STATE;
   if (bytes == 8U)
      stream[n] |= PVR_TDM_STATE_64BPP;
   else if (bytes == 16U)
      stream[n] |= PVR_TDM_STATE_128BPP;
   assert(util_is_power_of_two_nonzero(samples) && samples <= 8U);
   stream[n] |= util_logbase2(samples) << PVR_TDM_STATE_SAMPLES_SHIFT;
   n++;
   memcpy(&stream[n], pbe_reg_words, sizeof(pbe_reg_words));
   n += 6U;
   memcpy(&stream[n], pbe_state_words, sizeof(pbe_state_words));
   n += 3U;

   stream[n++] = object_header | PVR_TDM_OBJECT_LAST;
   stream[n++] = ((x1 - 1U) & 0xffffU) | (x0 << 16);
   stream[n++] = ((y1 - 1U) & 0xffffU) | (y0 << 16);
   memcpy(&stream[n], payload, payload_dwords * sizeof(uint32_t));
   n += payload_dwords;

   stream[n++] = PVR_TDM_TERMINATE;
   assert(n <= PVR_TDM_MAX_STREAM_DWORDS);

   if (!pvr_volcanic_cmd_upload(cmd_buffer,
                                n * sizeof(uint32_t),
                                16U,
                                stream,
                                &kick->ctrl_stream))
      return false;

   if (!pvr_tdm_build_eot(cmd_buffer, pbe_state_words, kick))
      return false;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] TDM stream 0x%" PRIx64 " eot info=%08x"
              " code=%08x data=%08x:",
              kick->ctrl_stream.addr,
              kick->eot_pds_info,
              kick->eot_pds_code_offset,
              kick->eot_pds_data_offset);
      for (uint32_t i = 0U; i < n; i++)
         fprintf(stderr, " %08x", stream[i]);
      fprintf(stderr, "\n");
   }

   return true;
}

/* One DRAW job: run the pixel shader of the given source at each
 * destination pixel of [x0, x1) x [y0, y1), write through the PBE.
 */
static bool pvr_tdm_record_draw(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                const struct pvr_tdm_pixel_src *src,
                                uint32_t bytes,
                                uint32_t samples,
                                const struct pvr_volcanic_pbe_info *pbe_info,
                                uint32_t x0,
                                uint32_t y0,
                                uint32_t x1,
                                uint32_t y1,
                                struct pvr_volcanic_tdm_kick *kick)
{
   uint32_t draw_pds_words[PVR_TDM_DRAW_PAYLOAD_DWORDS];
   if (!pvr_tdm_build_pixel(cmd_buffer, src, draw_pds_words))
      return false;

   return pvr_tdm_build_stream(cmd_buffer, pbe_info, bytes, samples,
                               PVR_TDM_DRAW_HEADER, draw_pds_words,
                               ARRAY_SIZE(draw_pds_words),
                               x0, y0, x1, y1, kick);
}

static bool pvr_tdm_record_copy(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                const uint64_t image_words[4],
                                uint32_t bytes,
                                const struct pvr_volcanic_pbe_info *pbe_info,
                                uint32_t x0,
                                uint32_t y0,
                                uint32_t x1,
                                uint32_t y1,
                                struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_tdm_pixel_src src = {
      .image_words = image_words,
      .bytes = bytes,
      .raw = true,
   };
   return pvr_tdm_record_draw(cmd_buffer, &src, bytes, 1U, pbe_info, x0, y0,
                              x1, y1, kick);
}

bool pvr_volcanic_tdm_record_buffer_to_image(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_buffer *buffer,
   const struct pvr_image *image,
   const VkBufferImageCopy2 *region,
   struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_device *device = cmd_buffer->device;
   const VkImageSubresourceLayers *sub = &region->imageSubresource;

   if (!device->pdevice->dev_info.quirks.has_laguna_tdm ||
       !device->heaps.texture_state_heap)
      return false;

   /* Single-plane, single-sample colour images, one 2D slice. */
   if (sub->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || sub->layerCount != 1U ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.image_type == VK_IMAGE_TYPE_3D ||
       vk_format_get_plane_count(image->vk.format) != 1U ||
       vk_format_is_compressed(image->vk.format) ||
       vk_format_is_depth_or_stencil(image->vk.format) ||
       region->imageOffset.z != 0 || region->imageExtent.depth != 1U ||
       region->imageExtent.width == 0U || region->imageExtent.height == 0U)
      return false;

   const uint32_t bytes = vk_format_get_blocksize(image->vk.format);
   VkFormat raw_format;
   uint32_t texformat;
   if (!pvr_tdm_raw_format(bytes, &raw_format, &texformat))
      return false;

   const uint32_t level = sub->mipLevel;
   const VkExtent3D level_extent = {
      .width = u_minify(image->vk.extent.width, level),
      .height = u_minify(image->vk.extent.height, level),
      .depth = 1U,
   };
   const uint32_t x0 = region->imageOffset.x;
   const uint32_t y0 = region->imageOffset.y;
   const uint32_t x1 = x0 + region->imageExtent.width;
   const uint32_t y1 = y0 + region->imageExtent.height;
   if (region->imageOffset.x < 0 || region->imageOffset.y < 0 ||
       x1 > level_extent.width || y1 > level_extent.height ||
       x1 > 0x10000U || y1 > 0x10000U)
      return false;

   /* Source: the buffer as a stride texture whose texel (x, y) is the
    * region's texel at the destination pixel (x, y), so the pixel shader
    * fetches at the pixel position.
    */
   const uint64_t row_texels =
      region->bufferRowLength ? region->bufferRowLength
                              : region->imageExtent.width;
   const uint64_t layer_offset = region->bufferOffset;
   const uint64_t origin_bytes = ((uint64_t)y0 * row_texels + x0) * bytes;
   const uint64_t last_byte =
      layer_offset +
      (((uint64_t)region->imageExtent.height - 1U) * row_texels +
       region->imageExtent.width) * bytes;
   if (row_texels > 0x8000U || x1 > 0x8000U || y1 > 0x8000U ||
       last_byte > buffer->vk.size ||
       buffer->dev_addr.addr + layer_offset < origin_bytes)
      return false;

   const pvr_dev_addr_t tex_addr =
      PVR_DEV_ADDR(buffer->dev_addr.addr + layer_offset - origin_bytes);
   /* Texel-aligned base, as for any stride texture. */
   if (tex_addr.addr % MIN2(bytes, 16U))
      return false;

   struct pvr_volcanic_tex_image_info tex_info = {
      .width = x1,
      .height = y1,
      .depth = 1U,
      .stride = (uint32_t)row_texels,
      .texformat = texformat,
      .num_mip_levels = 1U,
      .baselevel = 0U,
      .mipmaps_present = false,
      .has_swizzle = false,
      .texaddr = tex_addr,
   };
   uint64_t image_words[4];
   pvr_volcanic_pack_tex_stride_image_words(&tex_info, image_words);

   /* Destination: the subresource through the PBE, clipped to the region. */
   struct pvr_volcanic_pbe_info pbe_info = { 0 };
   pvr_volcanic_pbe_info_for_image(image,
                                   raw_format,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   level,
                                   sub->baseArrayLayer,
                                   level_extent,
                                   x0,
                                   y0,
                                   x1,
                                   y1,
                                   &pbe_info);

   return pvr_tdm_record_copy(cmd_buffer, image_words, bytes, &pbe_info,
                              x0, y0, x1, y1, kick);
}

/* Shared limits of the TDM copies: single-plane, single-sample, colour,
 * uncompressed, a raw format for the texel size, one 2D slice.
 */
static bool pvr_tdm_image_supported(const struct pvr_image *image,
                                    const VkImageSubresourceLayers *sub,
                                    VkFormat *raw_format_out,
                                    uint32_t *texformat_out,
                                    uint32_t *bytes_out)
{
   if (sub->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || sub->layerCount != 1U ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.image_type == VK_IMAGE_TYPE_3D ||
       vk_format_get_plane_count(image->vk.format) != 1U ||
       vk_format_is_compressed(image->vk.format) ||
       vk_format_is_depth_or_stencil(image->vk.format))
      return false;

   *bytes_out = vk_format_get_blocksize(image->vk.format);
   return pvr_tdm_raw_format(*bytes_out, raw_format_out, texformat_out);
}

static bool pvr_tdm_rect_in_level(const struct pvr_image *image,
                                  uint32_t level,
                                  VkOffset3D offset,
                                  VkExtent3D extent)
{
   const uint64_t x1 = (uint64_t)offset.x + extent.width;
   const uint64_t y1 = (uint64_t)offset.y + extent.height;
   return offset.x >= 0 && offset.y >= 0 && offset.z == 0 &&
          extent.depth == 1U && extent.width && extent.height &&
          x1 <= u_minify(image->vk.extent.width, level) &&
          y1 <= u_minify(image->vk.extent.height, level) && x1 <= 0x8000U &&
          y1 <= 0x8000U;
}

bool pvr_volcanic_tdm_record_image_to_buffer(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_image *image,
   const struct pvr_buffer *buffer,
   const VkBufferImageCopy2 *region,
   struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_device *device = cmd_buffer->device;
   const VkImageSubresourceLayers *sub = &region->imageSubresource;
   VkFormat raw_format;
   uint32_t texformat, bytes;

   if (!device->pdevice->dev_info.quirks.has_laguna_tdm ||
       !device->heaps.texture_state_heap ||
       !pvr_tdm_image_supported(image, sub, &raw_format, &texformat, &bytes) ||
       !pvr_tdm_rect_in_level(image, sub->mipLevel, region->imageOffset,
                              region->imageExtent))
      return false;

   const uint32_t x0 = region->imageOffset.x;
   const uint32_t y0 = region->imageOffset.y;
   const uint32_t x1 = x0 + region->imageExtent.width;
   const uint32_t y1 = y0 + region->imageExtent.height;

   /* Destination: the buffer as a linear surface whose pixel (x, y) is the
    * region's texel for source texel (x, y), so the TDM draws in source
    * coordinates and the pixel shader fetches at the pixel position.
    */
   const uint64_t row_texels = region->bufferRowLength
                                  ? region->bufferRowLength
                                  : region->imageExtent.width;
   const uint64_t origin_bytes = ((uint64_t)y0 * row_texels + x0) * bytes;
   const uint64_t last_byte =
      region->bufferOffset +
      (((uint64_t)region->imageExtent.height - 1U) * row_texels +
       region->imageExtent.width) * bytes;
   if (row_texels > 0x8000U || last_byte > buffer->vk.size ||
       buffer->dev_addr.addr + region->bufferOffset < origin_bytes)
      return false;

   const pvr_dev_addr_t surface_addr = PVR_DEV_ADDR(
      buffer->dev_addr.addr + region->bufferOffset - origin_bytes);
   if (surface_addr.addr % MIN2(bytes, 16U))
      return false;

   uint64_t image_words[4];
   pvr_volcanic_image_subresource_tex_words(image,
                                            texformat,
                                            sub->mipLevel,
                                            sub->baseArrayLayer,
                                            image_words);

   struct pvr_volcanic_pbe_info pbe_info = { 0 };
   pvr_volcanic_pbe_info_for_buffer(surface_addr,
                                    raw_format,
                                    (uint32_t)row_texels,
                                    x0,
                                    y0,
                                    x1,
                                    y1,
                                    &pbe_info);

   return pvr_tdm_record_copy(cmd_buffer, image_words, bytes, &pbe_info,
                              x0, y0, x1, y1, kick);
}

static bool pvr_tdm_record_blit(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                const struct pvr_image *src,
                                const struct pvr_image *dst,
                                const VkImageBlit2 *region,
                                VkFilter filter,
                                bool copy,
                                struct pvr_volcanic_tdm_kick *kick);

bool pvr_volcanic_tdm_record_image_to_image(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_image *src,
   const struct pvr_image *dst,
   const VkImageCopy2 *region,
   struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_device *device = cmd_buffer->device;
   VkFormat src_raw, dst_raw;
   uint32_t src_texformat, dst_texformat, src_bytes, dst_bytes;

   if (!device->pdevice->dev_info.quirks.has_laguna_tdm ||
       !device->heaps.texture_state_heap ||
       !pvr_tdm_image_supported(src, &region->srcSubresource, &src_raw,
                                &src_texformat, &src_bytes) ||
       !pvr_tdm_image_supported(dst, &region->dstSubresource, &dst_raw,
                                &dst_texformat, &dst_bytes) ||
       src_bytes != dst_bytes ||
       !pvr_tdm_rect_in_level(src, region->srcSubresource.mipLevel,
                              region->srcOffset, region->extent) ||
       !pvr_tdm_rect_in_level(dst, region->dstSubresource.mipLevel,
                              region->dstOffset, region->extent))
      return false;

   /* The copy shader fetches at the destination pixel position. A linear
    * source can be based so that this is the right texel; a twiddled one at
    * another offset runs as a raw nearest blit, whose shader computes the
    * source position (stock shifts by its coordinates too, never by the
    * twiddled address).
    */
   const int32_t dx = region->dstOffset.x - region->srcOffset.x;
   const int32_t dy = region->dstOffset.y - region->srcOffset.y;
   const uint32_t x0 = region->dstOffset.x;
   const uint32_t y0 = region->dstOffset.y;
   const uint32_t x1 = x0 + region->extent.width;
   const uint32_t y1 = y0 + region->extent.height;
   uint64_t image_words[4];

   if (dx == 0 && dy == 0) {
      pvr_volcanic_image_subresource_tex_words(src,
                                               src_texformat,
                                               region->srcSubresource.mipLevel,
                                               region->srcSubresource.baseArrayLayer,
                                               image_words);
   } else if (src->memlayout == PVR_MEMLAYOUT_LINEAR) {
      const VkImageSubresource resource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = region->srcSubresource.mipLevel,
         .arrayLayer = region->srcSubresource.baseArrayLayer,
      };
      VkSubresourceLayout layout;
      pvr_get_image_subresource_layout(src, &resource, &layout);
      const uint64_t row_texels = layout.rowPitch / src_bytes;
      const int64_t shift = ((int64_t)dy * (int64_t)row_texels + dx) *
                            (int64_t)src_bytes;
      const uint64_t base = src->dev_addr.addr + layout.offset;
      if (row_texels > 0x8000U || (shift > 0 && base < (uint64_t)shift) ||
          (base - shift) % MIN2(src_bytes, 16U))
         return false;
      const struct pvr_volcanic_tex_image_info info = {
         .width = x1,
         .height = y1,
         .depth = 1U,
         .stride = (uint32_t)row_texels,
         .texformat = src_texformat,
         .textype = VOLCANIC_TEXSTATE_TEXTYPE_STRIDE,
         .num_mip_levels = 1U,
         .texaddr = PVR_DEV_ADDR(base - shift),
      };
      pvr_volcanic_pack_tex_stride_image_words(&info, image_words);
   } else {
      const VkImageBlit2 blit = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = region->srcSubresource,
         .srcOffsets = {
            { region->srcOffset.x, region->srcOffset.y, 0 },
            { region->srcOffset.x + (int32_t)region->extent.width,
              region->srcOffset.y + (int32_t)region->extent.height, 1 },
         },
         .dstSubresource = region->dstSubresource,
         .dstOffsets = {
            { region->dstOffset.x, region->dstOffset.y, 0 },
            { region->dstOffset.x + (int32_t)region->extent.width,
              region->dstOffset.y + (int32_t)region->extent.height, 1 },
         },
      };
      return pvr_tdm_record_blit(cmd_buffer, src, dst, &blit,
                                 VK_FILTER_NEAREST, true, kick);
   }

   struct pvr_volcanic_pbe_info pbe_info = { 0 };
   pvr_volcanic_pbe_info_for_image(
      dst,
      dst_raw,
      VK_IMAGE_ASPECT_COLOR_BIT,
      region->dstSubresource.mipLevel,
      region->dstSubresource.baseArrayLayer,
      (VkExtent3D){ u_minify(dst->vk.extent.width,
                             region->dstSubresource.mipLevel),
                    u_minify(dst->vk.extent.height,
                             region->dstSubresource.mipLevel),
                    1U },
      x0,
      y0,
      x1,
      y1,
      &pbe_info);

   return pvr_tdm_record_copy(cmd_buffer, image_words, src_bytes, &pbe_info,
                              x0, y0, x1, y1, kick);
}

/* Destination formats a converting blit writes: four 8-bit normalized
 * channels with an 8-bit accumulator, which the shared background load
 * output packs as U8888 (the PBE applies the format's channel order).
 */
static bool pvr_tdm_blit_dst_converts(VkFormat format)
{
   return vk_format_get_blocksize(format) == 4U &&
          vk_format_get_nr_components(format) == 4U &&
          pvr_rogue_get_pbe_accum_format(format) == PVR_PBE_ACCUM_FORMAT_U8 &&
          pvr_vk_format_is_fully_normalized(format);
}

/* Plane coefficients of one blit axis for the pixel shader's
 * u = floor(p) * a + c: the pixel centre p + 0.5 maps linearly from
 * [d0, d1) onto [s0, s1) (reversed ranges mirror), normalized by the source
 * level size. Computed in double, rounded once.
 */
static void pvr_tdm_blit_axis(int32_t s0,
                              int32_t s1,
                              int32_t d0,
                              int32_t d1,
                              uint32_t src_size,
                              float *a_out,
                              float *c_out)
{
   const double k = ((double)s1 - s0) / ((double)d1 - d0);
   *a_out = (float)(k / src_size);
   *c_out = (float)((s0 + (0.5 - d0) * k) / src_size);
}

/* vkCmdBlitImage2 region of one array layer on the TDM.
 *
 * Stock (libsrv_um TQ_Objects) iterates the source coordinates: a varyings
 * PDS program DMAs plane coefficients, a per-tile USC program rebases them
 * on the tile origin and the TQ pixel shader iterates them (itr). That
 * design serves rotations and multisampled sources, which Vulkan blits do
 * not have (single-sample source and destination, axis-aligned regions).
 * Here the pixel shader computes the coordinates from the pixel position,
 * which the TDM copies already read like stock's copy shader: no varyings
 * or per-tile programs, one FMAD per axis.
 *
 * The same format with nearest filtering is blitted raw (the texel size's
 * UINT format on both sides), so every texel, integer formats included, is
 * copied bit for bit. Other blits sample through the source format
 * (swizzle, sRGB decode, filter) and write 8-bit normalized RGBA
 * destinations; the rest stays on the CPU path.
 */
/* A blit, or with copy set the raw nearest blit of an image copy: formats
 * of the same texel size, copied bit for bit through the UINT format of
 * that size (vkCmdCopyImage2 allows size-compatible formats).
 */
static bool pvr_tdm_record_blit(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                const struct pvr_image *src,
                                const struct pvr_image *dst,
                                const VkImageBlit2 *region,
                                VkFilter filter,
                                bool copy,
                                struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_device *device = cmd_buffer->device;
   const VkImageSubresourceLayers *src_sub = &region->srcSubresource;
   const VkImageSubresourceLayers *dst_sub = &region->dstSubresource;
   VkFormat src_raw, dst_raw;
   uint32_t src_texformat, dst_texformat, src_bytes, dst_bytes;

   if (!device->pdevice->dev_info.quirks.has_laguna_tdm ||
       !device->heaps.texture_state_heap ||
       !pvr_tdm_image_supported(src, src_sub, &src_raw, &src_texformat,
                                &src_bytes) ||
       !pvr_tdm_image_supported(dst, dst_sub, &dst_raw, &dst_texformat,
                                &dst_bytes) ||
       src->vk.image_type == VK_IMAGE_TYPE_1D ||
       dst->vk.image_type == VK_IMAGE_TYPE_1D)
      return false;

   if (copy && (src_bytes != dst_bytes || filter != VK_FILTER_NEAREST))
      return false;
   const bool raw =
      (copy || src->vk.format == dst->vk.format) && filter == VK_FILTER_NEAREST;
   if (!raw && (filter != VK_FILTER_NEAREST && filter != VK_FILTER_LINEAR))
      return false;
   if (!raw && (!pvr_tdm_blit_dst_converts(dst->vk.format) ||
                vk_format_is_int(src->vk.format) ||
                pvr_arch_get_tex_format(src->vk.format) ==
                   VOLCANIC_TEXSTATE_FORMAT_INVALID))
      return false;

   const VkOffset3D *so = region->srcOffsets;
   const VkOffset3D *d = region->dstOffsets;
   const uint32_t src_w = u_minify(src->vk.extent.width, src_sub->mipLevel);
   const uint32_t src_h = u_minify(src->vk.extent.height, src_sub->mipLevel);
   const uint32_t dst_w = u_minify(dst->vk.extent.width, dst_sub->mipLevel);
   const uint32_t dst_h = u_minify(dst->vk.extent.height, dst_sub->mipLevel);
   const int32_t x0 = MIN2(d[0].x, d[1].x), x1 = MAX2(d[0].x, d[1].x);
   const int32_t y0 = MIN2(d[0].y, d[1].y), y1 = MAX2(d[0].y, d[1].y);

   /* One 2D slice, non-empty, inside both levels (as the API requires). */
   if (so[0].z != 0 || so[1].z != 1 || d[0].z != 0 || d[1].z != 1 ||
       so[0].x == so[1].x || so[0].y == so[1].y || x0 == x1 || y0 == y1 ||
       MIN2(so[0].x, so[1].x) < 0 || MIN2(so[0].y, so[1].y) < 0 ||
       (uint32_t)MAX2(so[0].x, so[1].x) > src_w ||
       (uint32_t)MAX2(so[0].y, so[1].y) > src_h || x0 < 0 || y0 < 0 ||
       (uint32_t)x1 > dst_w || (uint32_t)y1 > dst_h ||
       x1 > 0x8000 || y1 > 0x8000)
      return false;

   struct pvr_tdm_pixel_src pixel = {
      .bytes = raw ? dst_bytes : 4U,
      .raw = raw,
      .blit = true,
      .linear = filter == VK_FILTER_LINEAR,
   };
   pvr_tdm_blit_axis(so[0].x, so[1].x, d[0].x, d[1].x, src_w,
                     &pixel.coeffs[0], &pixel.coeffs[1]);
   pvr_tdm_blit_axis(so[0].y, so[1].y, d[0].y, d[1].y, src_h,
                     &pixel.coeffs[2], &pixel.coeffs[3]);

   uint64_t image_words[4];
   if (raw) {
      pvr_volcanic_image_subresource_tex_words(src, src_texformat,
                                               src_sub->mipLevel,
                                               src_sub->baseArrayLayer,
                                               image_words);
   } else {
      pvr_volcanic_image_subresource_view_tex_words(src, src_sub->mipLevel,
                                                    src_sub->baseArrayLayer,
                                                    image_words);
   }
   pixel.image_words = image_words;

   struct pvr_volcanic_pbe_info pbe_info = { 0 };
   pvr_volcanic_pbe_info_for_image(dst,
                                   raw ? dst_raw : dst->vk.format,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   dst_sub->mipLevel,
                                   dst_sub->baseArrayLayer,
                                   (VkExtent3D){ dst_w, dst_h, 1U },
                                   x0,
                                   y0,
                                   x1,
                                   y1,
                                   &pbe_info);

   return pvr_tdm_record_draw(cmd_buffer, &pixel, pixel.bytes, 1U, &pbe_info,
                              x0, y0, x1, y1, kick);
}

bool pvr_volcanic_tdm_record_blit(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                  const struct pvr_image *src,
                                  const struct pvr_image *dst,
                                  const VkImageBlit2 *region,
                                  VkFilter filter,
                                  struct pvr_volcanic_tdm_kick *kick)
{
   return pvr_tdm_record_blit(cmd_buffer, src, dst, region, filter, false,
                              kick);
}

/* vkCmdResolveImage2 region of one array layer on the TDM, as stock's
 * TQ_SetupBlitMSAA does it for a format the PBE can average: the job's tiles
 * have the source's sample count, the pixel shader runs once per sample and
 * writes that sample of the source raw (the tile then holds the source
 * texels as a render of that format would), and the end of tile writes the
 * destination with the PBE's downscale, the average of the samples.
 * Stock resolves the other formats in the pixel shader; that, and source
 * and destination at different offsets, stay unsupported here.
 */
bool pvr_volcanic_tdm_record_resolve(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     const struct pvr_image *src,
                                     const struct pvr_image *dst,
                                     const VkImageResolve2 *region,
                                     struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_device *device = cmd_buffer->device;
   const VkImageSubresourceLayers *src_sub = &region->srcSubresource;
   const VkImageSubresourceLayers *dst_sub = &region->dstSubresource;
   const VkFormat format = src->vk.format;
   VkFormat raw_format;
   uint32_t texformat;
   const uint32_t bytes = vk_format_get_blocksize(format);

   if (!device->pdevice->dev_info.quirks.has_laguna_tdm ||
       !device->heaps.texture_state_heap ||
       src->vk.samples < VK_SAMPLE_COUNT_2_BIT ||
       src->vk.samples > VK_SAMPLE_COUNT_8_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT || dst->vk.format != format ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       src_sub->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       dst_sub->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       src_sub->layerCount != 1U || dst_sub->layerCount != 1U ||
       src_sub->mipLevel != 0U ||
       vk_format_get_plane_count(format) != 1U ||
       vk_format_is_compressed(format) ||
       vk_format_is_depth_or_stencil(format) ||
       !pvr_arch_format_is_pbe_downscalable(&device->pdevice->dev_info,
                                            format) ||
       !pvr_tdm_raw_format(bytes, &raw_format, &texformat) ||
       region->srcOffset.x != region->dstOffset.x ||
       region->srcOffset.y != region->dstOffset.y ||
       !pvr_tdm_rect_in_level(src, 0U, region->srcOffset, region->extent) ||
       !pvr_tdm_rect_in_level(dst, dst_sub->mipLevel, region->dstOffset,
                              region->extent))
      return false;

   const uint32_t x0 = region->dstOffset.x;
   const uint32_t y0 = region->dstOffset.y;
   const uint32_t x1 = x0 + region->extent.width;
   const uint32_t y1 = y0 + region->extent.height;

   uint64_t image_words[4];
   pvr_volcanic_image_subresource_tex_words(src, texformat, 0U,
                                            src_sub->baseArrayLayer,
                                            image_words);
   const struct pvr_tdm_pixel_src pixel = {
      .image_words = image_words,
      .bytes = bytes,
      .raw = true,
      .resolve = true,
   };

   struct pvr_volcanic_pbe_info pbe_info = { 0 };
   pvr_volcanic_pbe_info_for_image(
      dst,
      format,
      VK_IMAGE_ASPECT_COLOR_BIT,
      dst_sub->mipLevel,
      dst_sub->baseArrayLayer,
      (VkExtent3D){ u_minify(dst->vk.extent.width, dst_sub->mipLevel),
                    u_minify(dst->vk.extent.height, dst_sub->mipLevel),
                    1U },
      x0,
      y0,
      x1,
      y1,
      &pbe_info);
   pbe_info.downscale = true;

   return pvr_tdm_record_draw(cmd_buffer, &pixel, bytes, src->vk.samples,
                              &pbe_info, x0, y0, x1, y1, kick);
}

bool pvr_volcanic_tdm_record_clear_color_image(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_image *image,
   const VkClearColorValue *color,
   const VkImageSubresourceRange *range,
   struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_device *device = cmd_buffer->device;

   if (!device->pdevice->dev_info.quirks.has_laguna_tdm)
      return false;

   /* Single-plane, single-sample colour images, one 2D slice. */
   if (range->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       image->vk.aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
       range->levelCount != 1U || range->layerCount != 1U ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.image_type == VK_IMAGE_TYPE_3D ||
       vk_format_get_plane_count(image->vk.format) != 1U)
      return false;

   /* FILL objects carry the colour as the pixel data the end-of-tile program
    * emits (TQ_Fill, TQ_PackClearColour): with the raw format of the texel
    * size on the PBE, that is the texel in the image's memory layout.
    */
   const uint32_t bytes = vk_format_get_blocksize(image->vk.format);
   alignas(16) uint8_t texel[16];
   VkFormat raw_format;
   uint32_t texformat;
   if (!pvr_tdm_raw_format(bytes, &raw_format, &texformat) ||
       !pvr_volcanic_pack_clear_texel(image->vk.format, color, texel))
      return false;

   const uint32_t level = range->baseMipLevel;
   const VkExtent3D level_extent = {
      .width = u_minify(image->vk.extent.width, level),
      .height = u_minify(image->vk.extent.height, level),
      .depth = 1U,
   };
   if (level_extent.width > 0x10000U || level_extent.height > 0x10000U)
      return false;

   struct pvr_volcanic_pbe_info pbe_info = { 0 };
   pvr_volcanic_pbe_info_for_image(image,
                                   raw_format,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   level,
                                   range->baseArrayLayer,
                                   level_extent,
                                   0,
                                   0,
                                   level_extent.width,
                                   level_extent.height,
                                   &pbe_info);

   uint32_t fill_words[PVR_TDM_FILL_PAYLOAD_DWORDS];
   memcpy(fill_words, texel, sizeof(fill_words));

   return pvr_tdm_build_stream(cmd_buffer,
                               &pbe_info,
                               bytes,
                               1U,
                               PVR_TDM_FILL_HEADER,
                               fill_words,
                               ARRAY_SIZE(fill_words),
                               0U,
                               0U,
                               level_extent.width,
                               level_extent.height,
                               kick);
}

bool pvr_volcanic_tdm_record_fill_buffer(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_buffer *buffer,
   VkDeviceSize offset,
   uint32_t width,
   uint32_t rows,
   uint32_t data,
   struct pvr_volcanic_tdm_kick *kick)
{
   const struct pvr_device *device = cmd_buffer->device;

   if (!device->pdevice->dev_info.quirks.has_laguna_tdm)
      return false;

   /* As stock (IMG_vkCmdFillBuffer): the range is a linear R32_UINT
    * surface, filled by one FILL object with the data as the pixel.
    */
   if (!width || !rows || width > 0x10000U || rows > 0x10000U ||
       offset % 4U ||
       offset + (VkDeviceSize)width * rows * 4U > buffer->vk.size)
      return false;

   struct pvr_volcanic_pbe_info pbe_info = { 0 };
   pvr_volcanic_pbe_info_for_buffer(
      PVR_DEV_ADDR_OFFSET(buffer->dev_addr, offset),
      VK_FORMAT_R32_UINT,
      width,
      0,
      0,
      width,
      rows,
      &pbe_info);

   const uint32_t fill_words[PVR_TDM_FILL_PAYLOAD_DWORDS] = { data };

   return pvr_tdm_build_stream(cmd_buffer,
                               &pbe_info,
                               4U,
                               1U,
                               PVR_TDM_FILL_HEADER,
                               fill_words,
                               ARRAY_SIZE(fill_words),
                               0U,
                               0U,
                               width,
                               rows,
                               kick);
}

VkResult pvr_volcanic_tdm_submit(struct pvr_device *device,
                                 struct pvr_queue *queue,
                                 const struct pvr_volcanic_tdm_kick *kick)
{
   struct pvr_volcanic_transfer_ctx *ctx =
      (struct pvr_volcanic_transfer_ctx *)queue->transfer_ctx;
   struct pvr_winsys_transfer_submit_info submit_info = { 0 };
   struct vk_sync *signal_sync = NULL;
   VkResult result;

   if (!ctx || !ctx->tdm_ctx_store_bo)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   const struct pvr_volcanic_kmd_transfer_tdm_stream_info kmd_info = {
      .ctx_store_base = ctx->tdm_ctx_store_bo->vma->dev_addr,
      .ctrl_stream_base = kick->ctrl_stream,
      .eot_pds_info = kick->eot_pds_info,
      .eot_pds_code_offset = kick->eot_pds_code_offset,
      .eot_pds_data_offset = kick->eot_pds_data_offset,
   };

   submit_info.frame_num = device->global_queue_present_count;
   submit_info.job_num =
      p_atomic_fetch_add(&device->global_cmd_buffer_submit_count, 1);
   submit_info.wait = queue->volcanic_wait_sync;
   submit_info.cmd_count = 1U;
   submit_info.cmds[0].fw_stream_len = pvr_volcanic_pack_kmd_transfer_tdm_stream(
      &kmd_info,
      submit_info.cmds[0].fw_stream,
      sizeof(submit_info.cmds[0].fw_stream));
   /* The context store buffer holds one core's state. */
   submit_info.cmds[0].flags.use_single_core = true;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      const uint32_t *fw = (const uint32_t *)submit_info.cmds[0].fw_stream;
      fprintf(stderr, "[pvr-volcanic] TDM submit job=%u fw_stream:",
              submit_info.job_num);
      for (uint32_t i = 0U; i < submit_info.cmds[0].fw_stream_len / 4U; i++)
         fprintf(stderr, " %08x", fw[i]);
      fprintf(stderr, "\n");
   }

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   result = device->ws->ops->transfer_submit(ctx->ws_ctx,
                                             &submit_info,
                                             &device->pdevice->dev_info,
                                             signal_sync);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, signal_sync);
      return result;
   }

   if (queue->volcanic_wait_sync)
      vk_sync_destroy(&device->vk, queue->volcanic_wait_sync);
   queue->volcanic_wait_sync = signal_sync;

   return VK_SUCCESS;
}
