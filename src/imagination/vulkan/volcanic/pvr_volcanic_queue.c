/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "util/rango_submit_trace.h"
#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "util/u_math.h"
#include "util/u_atomic.h"
#include "vk_enum_to_str.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_rt_dataset.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_log.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "vk_util.h"

#include "util/u_atomic.h"

static bool
pvr_volcanic_dump_rgn_enabled(void)
{
   const char *env = getenv("PVR_VOLCANIC_DUMP_RGN");

   /* Unset, empty, or "0..." stays a strict no-op. */
   return env && env[0] != '\0' && env[0] != '0';
}

static inline enum pvr_winsys_ctx_priority
pvr_volcanic_winsys_priority(const VkQueueGlobalPriority priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      return PVR_WINSYS_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
   default:
      return PVR_WINSYS_CTX_PRIORITY_MEDIUM;
   }
}

VkResult pvr_volcanic_compute_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_compute_ctx **ctx_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_winsys_compute_ctx_create_info create_info = {
      .priority = priority,
   };
   struct pvr_volcanic_compute_ctx *ctx;
   VkResult result;

   ctx = vk_zalloc(&device->vk.alloc,
                   sizeof(*ctx),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!ctx)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   ctx->device = device;

   result = pvr_bo_alloc(
      device,
      device->heaps.general_heap,
      volcanic_get_cdm_context_resume_buffer_size(dev_info),
      volcanic_get_cdm_context_resume_buffer_alignment(dev_info),
      0,
      &ctx->context_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_ctx;

   result = device->ws->ops->compute_ctx_create(device->ws,
                                                &create_info,
                                                dev_info,
                                                &ctx->ws_ctx);
   if (result != VK_SUCCESS)
      goto err_free_bo;

   *ctx_out = ctx;
   return VK_SUCCESS;

err_free_bo:
   pvr_bo_free(device, ctx->context_state_bo);
err_free_ctx:
   vk_free(&device->vk.alloc, ctx);
   return result;
}

void pvr_volcanic_compute_ctx_destroy(struct pvr_volcanic_compute_ctx *ctx)
{
   if (!ctx)
      return;

   if (ctx->ws_ctx)
      ctx->device->ws->ops->compute_ctx_destroy(ctx->ws_ctx);

   if (ctx->context_state_bo)
      pvr_bo_free(ctx->device, ctx->context_state_bo);

   vk_free(&ctx->device->vk.alloc, ctx);
}

VkResult pvr_volcanic_render_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_render_ctx **ctx_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   struct pvr_winsys_render_ctx_create_info create_info = {
      .priority = priority,
   };
   struct pvr_volcanic_render_ctx *ctx;
   VkResult result;

   ctx = vk_zalloc(&device->vk.alloc,
                   sizeof(*ctx),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!ctx)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   ctx->device = device;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         device->ws->page_size,
                         cache_line_size,
                         0,
                         &ctx->vdm_callstack_bo);
   if (result != VK_SUCCESS)
      goto err_free_ctx;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         ALIGN_POT(VOLCANIC_LLS_TA_STATE_BUFFER_SIZE,
                                   cache_line_size),
                         MAX2(cache_line_size,
                              (uint32_t)VOLCANIC_LLS_TA_STATE_BUFFER_ALIGNMENT),
                         0,
                         &ctx->vdm_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_callstack;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         ALIGN_POT(VOLCANIC_LLS_TA_STATE_BUFFER_SIZE,
                                   cache_line_size),
                         MAX2(cache_line_size,
                              (uint32_t)VOLCANIC_LLS_TA_STATE_BUFFER_ALIGNMENT),
                         0,
                         &ctx->geom_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_vdm_state;

   /* The kernel takes the IPP context GPU address from vdm_ctx_state_resume_addr
    * and places it in the fragment firmware context for the selected ABI.
    */
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         8192U,
                         MAX2(cache_line_size, 128U),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->context_state_3d_bo);
   if (result != VK_SUCCESS)
      goto err_free_geom_state;

   memset(ctx->context_state_3d_bo->bo->map, 0, 8192U);

   create_info.vdm_callstack_addr = ctx->vdm_callstack_bo->vma->dev_addr;
   create_info.static_state.volcanic.vdm_ctx_state_base_addr =
      ctx->vdm_state_bo->vma->dev_addr.addr;
   create_info.static_state.volcanic.vdm_ctx_state_resume_addr =
      ctx->context_state_3d_bo->vma->dev_addr.addr;
   create_info.static_state.volcanic.geom_ctx_state_base_addr =
      ctx->geom_state_bo->vma->dev_addr.addr;

   result = device->ws->ops->render_ctx_create(device->ws,
                                               &create_info,
                                               dev_info,
                                               &ctx->ws_ctx);
   if (result != VK_SUCCESS)
      goto err_free_3d_state;

   *ctx_out = ctx;
   return VK_SUCCESS;

err_free_3d_state:
   pvr_bo_free(device, ctx->context_state_3d_bo);
err_free_geom_state:
   pvr_bo_free(device, ctx->geom_state_bo);
err_free_vdm_state:
   pvr_bo_free(device, ctx->vdm_state_bo);
err_free_callstack:
   pvr_bo_free(device, ctx->vdm_callstack_bo);
err_free_ctx:
   vk_free(&device->vk.alloc, ctx);
   return result;
}

void pvr_volcanic_render_ctx_destroy(struct pvr_volcanic_render_ctx *ctx)
{
   if (!ctx)
      return;

   if (ctx->ws_ctx)
      ctx->device->ws->ops->render_ctx_destroy(ctx->ws_ctx);

   if (ctx->context_state_3d_bo)
      pvr_bo_free(ctx->device, ctx->context_state_3d_bo);
   if (ctx->geom_state_bo)
      pvr_bo_free(ctx->device, ctx->geom_state_bo);
   if (ctx->vdm_state_bo)
      pvr_bo_free(ctx->device, ctx->vdm_state_bo);
   if (ctx->vdm_callstack_bo)
      pvr_bo_free(ctx->device, ctx->vdm_callstack_bo);

   vk_free(&ctx->device->vk.alloc, ctx);
}

VkResult pvr_volcanic_transfer_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_transfer_ctx **ctx_out)
{
   struct pvr_winsys_transfer_ctx_create_info create_info = {
      .priority = priority,
   };
   struct pvr_volcanic_transfer_ctx *ctx;
   VkResult result;

   ctx = vk_zalloc(&device->vk.alloc,
                   sizeof(*ctx),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!ctx)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   ctx->device = device;

   result = device->ws->ops->transfer_ctx_create(device->ws,
                                                 &create_info,
                                                 &ctx->ws_ctx);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, ctx);
      return result;
   }

   *ctx_out = ctx;
   return VK_SUCCESS;
}

void pvr_volcanic_transfer_ctx_destroy(struct pvr_volcanic_transfer_ctx *ctx)
{
   if (!ctx)
      return;

   if (ctx->ws_ctx)
      ctx->device->ws->ops->transfer_ctx_destroy(ctx->ws_ctx);

   vk_free(&ctx->device->vk.alloc, ctx);
}

static void pvr_volcanic_dump_compute_stream(const struct pvr_csb *csb)
{
   list_for_each_entry (struct pvr_bo, bo, &csb->pvr_bo_list, link) {
      const uint32_t *words = bo->bo->map;
      uint32_t count;
      if (bo == csb->pvr_bo) {
         count = (const uint32_t *)csb->next - words;
      } else {
         /* Direct Volcanic kernels occupy eight dwords. A link ends each
          * preceding BO, before the unused space and the guard region.
          */
         const uint32_t limit = bo->bo->size / sizeof(*words);
         for (count = 0; count + 2 <= limit; count += 8) {
            if (pvr_csb_unpack(&words[count], CDMCTRL_KERNEL0).block_type ==
                VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_LINK)
               break;
         }
         if (count + 2 > limit) {
            fprintf(stderr, "[pvr-volcanic]   cdm_cs: missing stream link\n");
            return;
         }
         count += 2;
      }

      fprintf(stderr, "[pvr-volcanic]   cdm_cs(%udw):", count);
      for (uint32_t i = 0; i < count; ++i)
         fprintf(stderr, " %08x", words[i]);
      fprintf(stderr, "\n");
   }
}

static VkResult pvr_volcanic_submit_compute_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_volcanic_compute_ctx *compute_ctx =
      (struct pvr_volcanic_compute_ctx *)queue->compute_ctx;
   struct pvr_winsys_compute_submit_info submit_info = { 0 };
   struct vk_sync *signal_sync = NULL;
   VkResult result;

   if (pvr_csb_is_empty(&sub_cmd->control_stream))
      return VK_SUCCESS;

   struct pvr_volcanic_kmd_compute_stream_info kmd_info = {
      .border_color_table_addr = device->volcanic_border_table->bo->vma->dev_addr,
      .cdm_ctrl_stream_base =
         pvr_csb_get_start_address(&sub_cmd->control_stream),
      .cdm_context_state_base =
         compute_ctx->context_state_bo->vma->dev_addr,
      /* Volcanic CDM: encode shared-register count in 64-dw blocks at
       * CMDCDM +0x28 (cdm_resume_pds1[..:13]) for context-switch save/restore.
       */
      .cdm_resume_pds1 =
         (sub_cmd->num_shared_regs > 0U)
            ? (DIV_ROUND_UP(sub_cmd->num_shared_regs, 64U) << 13)
            : 0U,
      .compute_cluster_mask = 0U,
      .force_linear_morton = device->volcanic.force_linear_morton,
   };

   submit_info.frame_num = device->global_queue_present_count;
   submit_info.job_num = p_atomic_fetch_add(&device->global_cmd_buffer_submit_count, 1);
   submit_info.wait = queue->volcanic_wait_sync;
   submit_info.fw_stream_len = pvr_volcanic_pack_kmd_compute_stream(
      dev_info,
      &kmd_info,
      submit_info.fw_stream,
      sizeof(submit_info.fw_stream));
   submit_info.flags.prevent_all_overlap = sub_cmd->uses_barrier;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      const enum pvr_volcanic_cdm_bisect_mode bisect =
         device->volcanic.cdm_bisect;
      fprintf(stderr,
              "[pvr-volcanic] CDM submit job=%u bisect=%s cs_base=0x%" PRIx64
              " ctx_state=0x%" PRIx64 " border=0x%" PRIx64
              " fw_stream_len=%u dispatches=%u shared_regs=%u fenced_tail=%u\n",
              submit_info.job_num,
              pvr_volcanic_cdm_bisect_mode_name(bisect),
              kmd_info.cdm_ctrl_stream_base.addr,
              kmd_info.cdm_context_state_base.addr,
              kmd_info.border_color_table_addr.addr,
              submit_info.fw_stream_len,
              sub_cmd->dispatch_count,
              sub_cmd->num_shared_regs,
              sub_cmd->last_was_fence);
      const uint32_t fw_dw = submit_info.fw_stream_len / sizeof(uint32_t);
      const uint32_t *fw_words = (const uint32_t *)submit_info.fw_stream;
      fprintf(stderr, "[pvr-volcanic]   fw_stream:");
      for (uint32_t i = 0U; i < fw_dw; i++)
         fprintf(stderr, " %08x", fw_words[i]);
      fprintf(stderr, "\n");
      pvr_volcanic_dump_compute_stream(&sub_cmd->control_stream);
   }

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM) &&
       device->compute_local_mem_spill_bo &&
       device->compute_local_mem_spill_bo->bo &&
       device->compute_local_mem_spill_bo->bo->map) {
      memset(device->compute_local_mem_spill_bo->bo->map,
             0,
             4U * 1024U * 1024U);
      __atomic_store_n(&device->compute_spill_debug_pending,
                       true,
                       __ATOMIC_RELEASE);
   }

   result = device->ws->ops->compute_submit(compute_ctx->ws_ctx,
                                            &submit_info,
                                            dev_info,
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

static VkResult pvr_volcanic_process_queue_waits(
   struct pvr_queue *queue,
   struct vk_sync_wait *waits,
   uint32_t wait_count)
{
   struct pvr_device *device = queue->device;
   struct vk_sync_signal next_wait_signal;
   struct vk_sync *merged_wait = NULL;
   VkResult result;

   if (wait_count == 0U)
      return VK_SUCCESS;

   STACK_ARRAY(struct vk_sync_wait, combined_waits, wait_count + 1U);
   if (!combined_waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t count = 0U;
   if (queue->volcanic_wait_sync) {
      combined_waits[count++] = (struct vk_sync_wait){
         .sync = queue->volcanic_wait_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   for (uint32_t i = 0U; i < wait_count; i++) {
      combined_waits[count++] = (struct vk_sync_wait){
         .sync = waits[i].sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = waits[i].wait_value,
      };
   }

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &merged_wait);
   if (result != VK_SUCCESS) {
      STACK_ARRAY_FINISH(combined_waits);
      return result;
   }

   next_wait_signal = (struct vk_sync_signal){
      .sync = merged_wait,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   result = device->ws->ops->null_job_submit(device->ws,
                                             combined_waits,
                                             count,
                                             &next_wait_signal);
   STACK_ARRAY_FINISH(combined_waits);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, merged_wait);
      return result;
   }

   if (queue->volcanic_wait_sync)
      vk_sync_destroy(&device->vk, queue->volcanic_wait_sync);
   queue->volcanic_wait_sync = merged_wait;

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_process_event_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   VkResult result;

   if (sub_cmd->event_type == PVR_EVENT_TYPE_SET ||
       sub_cmd->event_type == PVR_EVENT_TYPE_RESET) {
      struct pvr_event *event = sub_cmd->event;
      if (!event)
         return VK_SUCCESS;

      struct vk_sync_wait waits[1];
      unsigned wait_count = 0;
      if (queue->volcanic_wait_sync) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->volcanic_wait_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      struct vk_sync *signal_sync = NULL;
      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &signal_sync);
      if (result != VK_SUCCESS)
         return result;

      struct vk_sync_signal signal = {
         .sync = signal_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      };
      result = device->ws->ops->null_job_submit(device->ws,
                                                waits,
                                                wait_count,
                                                &signal);
      if (result != VK_SUCCESS) {
         vk_sync_destroy(&device->vk, signal_sync);
         return result;
      }

      if (event->sync)
         vk_sync_destroy(&device->vk, event->sync);
      event->sync = signal_sync;
      event->state = (sub_cmd->event_type == PVR_EVENT_TYPE_SET)
                        ? PVR_EVENT_STATE_SET_BY_DEVICE
                        : PVR_EVENT_STATE_RESET_BY_DEVICE;
      return VK_SUCCESS;
   }

   if (sub_cmd->event_type == PVR_EVENT_TYPE_WAIT &&
       sub_cmd->wait_event_count > 0U && sub_cmd->wait_events) {
      STACK_ARRAY(struct vk_sync_wait, waits, sub_cmd->wait_event_count);
      if (!waits)
         return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

      uint32_t wait_count = 0U;
      for (uint32_t i = 0U; i < sub_cmd->wait_event_count; i++) {
         struct pvr_event *event = sub_cmd->wait_events[i];
         if (!event || !event->sync)
            continue;
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = event->sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }
      result = (wait_count > 0U)
                  ? pvr_volcanic_process_queue_waits(queue, waits, wait_count)
                  : VK_SUCCESS;
      STACK_ARRAY_FINISH(waits);
      return result;
   }

   return VK_SUCCESS;
}

/* The depth/stencil formats the Laguna ZLS stream carries, as CP4A
 * SetupZLSState packs them (its IMG_PIXFMT switch and the format table
 * DAT_00145d98: bytes per pixel, depth and stencil bits). Every format is
 * one linear plane, D32S8 too (8 bytes per pixel). The stencil base is
 * the image when the format has stencil, the depth base when it has
 * depth; the other base is zero.
 */
struct pvr_volcanic_zls_format {
   VkFormat vk_format;
   uint8_t zformat;      /* ISP_ZLSCTL.zformat */
   uint8_t bytes_px;     /* WORD2 counts pixels of this size */
   uint8_t depth_bits;   /* 16 or 24: integer clear depth; else binary32 */
   bool has_depth;
   bool has_stencil;
};

static const struct pvr_volcanic_zls_format pvr_volcanic_zls_formats[] = {
   { VK_FORMAT_D16_UNORM, 2, 2, 16, true, false },
   { VK_FORMAT_X8_D24_UNORM_PACK32, 1, 4, 24, true, false },
   { VK_FORMAT_D24_UNORM_S8_UINT, 1, 4, 24, true, true },
   { VK_FORMAT_D32_SFLOAT, 0, 4, 32, true, false },
   { VK_FORMAT_S8_UINT, 0, 1, 0, false, true },
   { VK_FORMAT_D32_SFLOAT_S8_UINT, 3, 8, 32, true, true },
};

static const struct pvr_volcanic_zls_format *
zls_format(VkFormat vk_format, bool all_formats)
{
   for (unsigned i = 0; i < ARRAY_SIZE(pvr_volcanic_zls_formats); i++) {
      const struct pvr_volcanic_zls_format *f = &pvr_volcanic_zls_formats[i];
      if (f->vk_format != vk_format)
         continue;
      /* Without the kernel's ZLS formats extension only the D24S8 word
       * (zformat 1) is accepted. */
      return all_formats || f->zformat == 1 ? f : NULL;
   }
   return NULL;
}

/* SetupZLSState: NaN and negatives map to zero, values above one to one,
 * then the clamped binary32 value is scaled and rounded for the integer
 * formats. The float formats take the clear depth as binary32. The
 * products are exact in binary64.
 */
static uint32_t
zls_clear_depth(const struct pvr_volcanic_zls_format *f, float depth)
{
   if (f->depth_bits > 24)
      return fui(depth);
   if (!(depth > 0.0f))
      return 0;
   const double scale = f->depth_bits == 16 ? 65535.0 : 16777215.0;
   return (uint32_t)((double)MIN2(depth, 1.0f) * scale + 0.5);
}

/* CP4A SetupZLSState reads physical allocation dimensions for WORD0,
 * the render rectangle for WORD1, and the linear row pitch in pixels of
 * the format for WORD2. This stream describes a shared, uncompressed,
 * linear image. With the kernel's multisampling quirk it may have 2, 4
 * or 8 samples: stock's ImageGetSubresourceInfo gives such an image the
 * size and row pitch of one sample, so the ZLS words are the 1x words,
 * and the layer stride (both strides) holds every sample; ISP_AA tells
 * the hardware the sample layout.
 *
 * Without the ZLS formats extension the kernel takes only the D24S8
 * word with both aspects' enables and one base. X8D24 then takes the
 * D24S8 stream as before: its stencil enables move the unused X8 byte
 * along with the depth, loaded whenever the depth is stored and stored
 * back unchanged. With the extension every format is packed as stock
 * packs it, enables and bases only for the aspects the format has, also
 * when nothing is loaded or stored (stock runs SetupZLSState for every
 * depth/stencil attachment).
 */
static bool
pack_ds_zls(const struct pvr_device_info *dev_info,
            const struct pvr_volcanic_sub_cmd *sub,
            struct pvr_volcanic_kmd_frag_stream_info *frag)
{
   const bool all_formats = dev_info->quirks.has_laguna_zls_formats;
   const struct pvr_image_view *view =
      sub->depth_view ? sub->depth_view : sub->stencil_view;
   if (!(sub->spm_color_store || sub->spm_scratch) || !view ||
       (sub->depth_view && sub->stencil_view && sub->depth_view != sub->stencil_view) ||
       sub->ds_multiview_or_resolve ||
       view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D || view->vk.base_mip_level ||
       view->vk.layer_count != 1 || sub->rt_dataset->layers != 1 ||
       (sub->samples != VK_SAMPLE_COUNT_1_BIT && !dev_info->quirks.has_laguna_msaa))
      return false;

   const struct pvr_volcanic_zls_format *f = zls_format(view->vk.format, all_formats);
   if (!f)
      return false;
   /* The D24S8 stream (no extension): X8D24 alone, or D24S8 through one
    * view for both aspects, the two shapes the device has run. */
   if (!all_formats && f->has_stencil && view != sub->stencil_view)
      return false;
   if (!all_formats && !f->has_stencil && sub->stencil_view)
      return false;
   const bool stencil_word = f->has_stencil || !all_formats;

   const struct pvr_image *image = pvr_image_view_get_image(view);
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   /* A twiddled plane only comes from the test switch
    * PVR_VOLCANIC_DS_TWIDDLE (multisampled, one level, one layer): CP4A
    * SetupZLSState then sets word 0 bit 22 with the exact log2 of the
    * padded axes and leaves the pitch word 0.
    */
   const bool twiddled = image->memlayout == PVR_MEMLAYOUT_TWIDDLED &&
                         image->vk.samples > VK_SAMPLE_COUNT_1_BIT;
   if (image->vk.format != view->vk.format ||
       (image->memlayout != PVR_MEMLAYOUT_LINEAR && !twiddled) ||
       image->vk.samples != sub->rt_dataset->samples)
      return false;
   const VkImageSubresource resource = {
      .aspectMask = f->has_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT,
      .arrayLayer = view->vk.base_array_layer,
   };
   VkSubresourceLayout layout;
   pvr_get_image_subresource_layout(image, &resource, &layout);
   uint64_t base;
   /* CP4A passes a raw address. The stream register only encodes bits 4..39. */
   if (__builtin_add_overflow(image->dev_addr.addr, layout.offset, &base) ||
       !base || (base & 15) || base >= (UINT64_C(1) << 40) ||
       layout.arrayPitch > (UINT64_C(1) << 40) - base)
      return false;
   const VkRect2D *area = &sub->render_area;
   uint64_t x_end = (uint64_t)(uint32_t)area->offset.x + area->extent.width;
   uint64_t y_end = (uint64_t)(uint32_t)area->offset.y + area->extent.height;
   if (area->offset.x < 0 || area->offset.y < 0 ||
       !area->extent.width || !area->extent.height ||
       x_end > MIN2(view->vk.extent.width, UINT16_MAX) ||
       y_end > MIN2(view->vk.extent.height, UINT16_MAX) ||
       !layout.rowPitch || layout.rowPitch % f->bytes_px ||
       layout.rowPitch / f->bytes_px > UINT16_MAX ||
       !layout.arrayPitch || layout.arrayPitch > UINT32_MAX)
      return false;

   /* A format with both aspects interleaves them in one texel, so a store
    * writes both. CP4A SetupZLSState (0xa3bc4..0xa3bf4, 0xa3f48ff) never
    * stores one aspect alone: once either is stored it stores both, and it
    * loads each aspect the pass does not clear, so the store writes back
    * what was there. On Rango a depth store without the stencil store
    * faulted on a write outside the image. A format with one aspect stores
    * it alone; a stored aspect the pass does not clear is still loaded, so
    * the pixels of partly covered tiles keep their contents.
    */
   const VkImageAspectFlags aspects =
      (f->has_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
      (stencil_word ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
   VkImageAspectFlags load = sub->ds_load & aspects;
   VkImageAspectFlags store = 0;
   if (sub->ds_store) {
      store = aspects;
      if (!sub->depth_clear)
         load |= aspects & VK_IMAGE_ASPECT_DEPTH_BIT;
      if (!sub->stencil_clear)
         load |= aspects & VK_IMAGE_ASPECT_STENCIL_BIT;
   }
   const struct pvr_volcanic_zls_v2_info info = {
      .zformat = f->zformat,
      .zloaden = load & VK_IMAGE_ASPECT_DEPTH_BIT,
      .sloaden = load & VK_IMAGE_ASPECT_STENCIL_BIT,
      .zstoreen = store & VK_IMAGE_ASPECT_DEPTH_BIT,
      .sstoreen = store & VK_IMAGE_ASPECT_STENCIL_BIT,
      /* SetupZLSState uses floor(log2) of each physical allocation axis. */
      .size_x_log2 = util_logbase2(plane->physical_extent.width),
      .size_y_log2 = util_logbase2(plane->physical_extent.height),
      .min_x = area->offset.x, .max_x = x_end,
      .min_y = area->offset.y, .max_y = y_end,
      .twiddled = twiddled,
      .stride_pixels = twiddled ? 0U : layout.rowPitch / f->bytes_px,
   };
   uint32_t ctl;
   pvr_volcanic_pack_cr_zls_v2(&info, &ctl, frag->zls_words);
   /* This store is independent of ZSTORE. */
   frag->isp_bgobjdepth =
      sub->depth_clear && f->has_depth ? zls_clear_depth(f, sub->depth_clear_value) : 0;
   /* CP4A copies the stencil clear byte independently of ENABLEBGTAG.
    * Only the stencil CLEAR load op supplies this value. */
   frag->isp_bgobjvals |= sub->stencil_clear_value;
   frag->has_zls_words = true;
   frag->isp_zlsctl = ctl;
   /* SetupZLSState writes both layer strides for every format, the
    * view's layer stride, and each base only for an aspect the format
    * has. */
   if (f->has_depth)
      frag->isp_zload_store_base.addr = base;
   if (stencil_word)
      frag->isp_stencil_load_store_base.addr = base;
   frag->zls_stride = layout.arrayPitch;
   frag->sls_stride = layout.arrayPitch;
   return true;
}

/* A depth/stencil attachment whose contents neither enter nor leave the
 * pass (each aspect is cleared or DONT_CARE on load, DONT_CARE on store,
 * nothing resolves it) lives in tile memory only and needs no ZLS. Keep
 * ISP_ZLSCTL at zero, the F32Z in-tile format, and give the background
 * object the clear values: F32Z takes the depth as binary32, as upstream
 * Rogue writes CR_ISP_BGOBJDEPTH for F32Z.
 */
static bool
pack_ds_in_tile(const struct pvr_volcanic_sub_cmd *sub,
                struct pvr_volcanic_kmd_frag_stream_info *frag)
{
   if (sub->ds_load || sub->ds_store || sub->ds_multiview_or_resolve)
      return false;

   if (sub->depth_clear)
      frag->isp_bgobjdepth = fui(sub->depth_clear_value);
   if (sub->stencil_clear)
      frag->isp_bgobjvals |= sub->stencil_clear_value;
   return true;
}

static const char *ds_aspect_str(VkImageAspectFlags aspects)
{
   switch (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
   case VK_IMAGE_ASPECT_DEPTH_BIT: return "z";
   case VK_IMAGE_ASPECT_STENCIL_BIT: return "s";
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT: return "zs";
   default: return "-";
   }
}

/* A release build logs nothing for a lost device unless a debug messenger
 * is installed. Name the first depth/stencil shape the Laguna stream
 * cannot carry, once per device, so such a loss says what it was.
 */
static void
log_ds_refusal(struct pvr_device *device, const struct pvr_volcanic_sub_cmd *sub)
{
   if (p_atomic_xchg(&device->volcanic_ds_refusal_logged, 1U))
      return;

   const struct pvr_image_view *view = sub->depth_view ? sub->depth_view : sub->stencil_view;
   const struct pvr_image *image = view ? pvr_image_view_get_image(view) : NULL;
   mesa_logw("pvr: Laguna cannot pack this depth/stencil attachment, device lost: "
             "format=%s samples=%u colour_attachments=%u colour_format=%s "
             "spm_colour=%u spm_scratch=%u aspects=%s "
             "load=%s store=%s resolve_or_multiview=%u view_type=%d layers=%u "
             "base_mip=%u linear=%u shared_view=%u",
             view ? vk_Format_to_str(view->vk.format) : "none",
             (unsigned)sub->samples, sub->clear_value_count,
             sub->color_format ? vk_Format_to_str(sub->color_format) : "none",
             (unsigned)sub->spm_color_store, (unsigned)sub->spm_scratch,
             ds_aspect_str(sub->ds_aspects),
             ds_aspect_str(sub->ds_load), ds_aspect_str(sub->ds_store),
             (unsigned)sub->ds_multiview_or_resolve,
             view ? (int)view->vk.view_type : -1,
             view ? view->vk.layer_count : 0U,
             view ? view->vk.base_mip_level : 0U,
             image ? (unsigned)(image->memlayout == PVR_MEMLAYOUT_LINEAR) : 0U,
             (unsigned)(sub->depth_view == sub->stencil_view));
}

/* The end of tile writes colour attachment 0 only: Volcanic has no MRT
 * yet (R-061 step C). A render that writes any other attachment is
 * refused here rather than rendered with those attachments left
 * unwritten; name its attachments, for the first few such renders.
 */
static bool
refuse_mrt(struct pvr_device *device, const struct pvr_volcanic_sub_cmd *sub)
{
   if (!(sub->color_attachment_mask & ~1U))
      return false;
   if (p_atomic_inc_return(&device->volcanic_mrt_refusal_logged) <= 4U) {
      char formats[256] = "";
      size_t len = 0;
      u_foreach_bit (i, sub->color_attachment_mask) {
         if (len >= sizeof(formats))
            break;
         len += snprintf(formats + len, sizeof(formats) - len, "%s%u:%s",
                         len ? "," : "", i,
                         vk_Format_to_str(sub->color_attachment_formats[i]));
      }
      mesa_logw("pvr: Volcanic writes only colour attachment 0 (no MRT yet), "
                "render refused: colour_attachments=%u [%s] samples=%u",
                util_bitcount(sub->color_attachment_mask), formats,
                (unsigned)sub->samples);
   }
   return true;
}

/* The fragment job renders layer zero only: Volcanic has no multiview
 * and no layered rendering yet (no job per view, the PBE writes the
 * view's base layer). A render over more than one layer or view would
 * leave the others unwritten, so it is refused here; name it, for the
 * first few such renders.
 */
static bool
refuse_layers(struct pvr_device *device, const struct pvr_volcanic_sub_cmd *sub)
{
   if (!sub->rt_dataset || sub->rt_dataset->layers <= 1U)
      return false;
   if (p_atomic_inc_return(&device->volcanic_layers_refusal_logged) <= 4U) {
      mesa_logw("pvr: Volcanic renders one layer only (no multiview or layered "
                "rendering yet), render refused: layers=%u view_mask=0x%x "
                "colour_format=%s samples=%u",
                sub->rt_dataset->layers, sub->view_mask,
                sub->color_format ? vk_Format_to_str(sub->color_format) : "none",
                (unsigned)sub->samples);
   }
   return true;
}

/* PVR_VOLCANIC_JOBLOG=N: one stderr line per render submit, so that a
 * kernel reset naming the fragment queue's seqno can be matched to the render
 * that caused it. Every render submit queues a partial-render and a full
 * fragment job (seqnos 2n-1 and 2n of the context's fragment queue when the
 * kernel counts both). The first N submits also carry both fragment streams
 * in hex; later ones only multisampled or depth/stencil renders, without hex.
 * Unset: nothing is logged.
 */
static int
pvr_volcanic_joblog_limit(void)
{
   static int limit = -2;
   if (limit == -2) {
      const char *env = getenv("PVR_VOLCANIC_JOBLOG");
      limit = env && *env ? atoi(env) : -1;
   }
   return limit;
}

static void
pvr_volcanic_joblog_hex(FILE *f, const char *name, const uint8_t *stream, uint32_t len)
{
   fprintf(f, " %s=", name);
   for (uint32_t i = 0U; i + 4U <= len; i += 4U) {
      uint32_t w;
      memcpy(&w, stream + i, sizeof(w));
      fprintf(f, "%s%08x", i ? "," : "", w);
   }
}

/* One attachment's image and binding: device address, the subresource's
 * offset and size, the VMA (address, size, offset in its buffer), the
 * buffer's size, whether it is imported, the DRM modifier offset, the
 * external handle types, tiling and samples.
 */
static void
pvr_volcanic_joblog_view(FILE *f, const char *name, const struct pvr_image_view *view)
{
   if (!view) {
      fprintf(f, " %s=none", name);
      return;
   }
   const struct pvr_image *img = pvr_image_view_get_image(view);
   const struct pvr_winsys_vma *vma = img->vma;
   const VkImageSubresource res = {
      .aspectMask = view->vk.aspects,
      .mipLevel = view->vk.base_mip_level,
      .arrayLayer = view->vk.base_array_layer,
   };
   VkSubresourceLayout layout;
   pvr_get_image_subresource_layout(img, &res, &layout);
   fprintf(f,
           " %s=img:%p,addr:%" PRIx64 ",off:%" PRIx64 ",size:%" PRIx64
           ",total:%" PRIx64 ",vma:%" PRIx64 "+%" PRIx64 ",bo_off:%" PRIx64
           ",bo_size:%" PRIx64 ",imported:%u,modoff:%" PRIx64 ",ext:%x"
           ",mod:%" PRIx64 ",mem:%u,samples:%u,%ux%u,pitch:%u",
           name, (const void *)img, img->dev_addr.addr, (uint64_t)layout.offset,
           (uint64_t)layout.size, (uint64_t)img->total_size,
           vma ? vma->dev_addr.addr : 0U, vma ? vma->size : 0U,
           vma ? (uint64_t)vma->bo_offset : 0U,
           vma && vma->bo ? vma->bo->size : 0U,
           vma && vma->bo ? (unsigned)vma->bo->is_imported : 0U,
           (uint64_t)img->modifier_offset, (unsigned)img->vk.external_handle_types,
           (uint64_t)img->vk.drm_format_mod, (unsigned)img->memlayout,
           (unsigned)img->vk.samples, img->vk.extent.width, img->vk.extent.height,
           (unsigned)layout.rowPitch);
}

static void
pvr_volcanic_joblog_words(FILE *f, const char *name, const uint32_t *w, unsigned n)
{
   fprintf(f, " %s=", name);
   for (unsigned i = 0U; i < n; i++)
      fprintf(f, "%s%08x", i ? "," : "", w[i]);
}

static void
pvr_volcanic_joblog(struct pvr_volcanic_render_ctx *render_ctx,
                    const struct pvr_volcanic_sub_cmd *sub,
                    const struct pvr_winsys_render_submit_info *info)
{
   const int limit = pvr_volcanic_joblog_limit();
   if (limit < 0)
      return;

   const uint32_t n = p_atomic_inc_return(&render_ctx->joblog_submits);
   const bool full = n <= (uint32_t)limit;
   if (!full && sub->samples <= 1U && !sub->ds_aspects)
      return;

   const struct pvr_image_view *ds_view = sub->depth_view ? sub->depth_view : sub->stencil_view;
   bool resolve = false;
   for (uint32_t i = 0U; i < ARRAY_SIZE(sub->resolve_pbe_reg_words); i++)
      resolve |= sub->resolve_pbe_reg_words[i] != 0U;

   flockfile(stderr);
   fprintf(stderr,
           "PVR_JOBLOG n=%u fragq=%u,%u job=%u fb=%ux%u samples=%u draws=%u "
           "colour=%s colour_n=%u ds=%s aspects=%s load=%s store=%s "
           "spm_direct=%u spm_scratch=%u resolve=%u clear=0x%x cload=0x%x "
           "frag_len=%u pr_len=%u",
           n, 2U * n - 1U, 2U * n, info->job_num, sub->fb_width, sub->fb_height,
           (unsigned)sub->samples, sub->draw_count,
           sub->color_format ? vk_Format_to_str(sub->color_format) : "none",
           sub->clear_value_count,
           ds_view ? vk_Format_to_str(ds_view->vk.format) : "none",
           ds_aspect_str(sub->ds_aspects), ds_aspect_str(sub->ds_load),
           ds_aspect_str(sub->ds_store), (unsigned)sub->spm_color_store,
           (unsigned)sub->spm_scratch, (unsigned)resolve,
           sub->color_clear_mask, sub->color_load_mask,
           info->fragment.fw_stream_len, info->fragment_pr.fw_stream_len);
   {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      fprintf(stderr, " t=%lld.%06ld cb=%p", (long long)ts.tv_sec,
              ts.tv_nsec / 1000L, (const void *)sub->joblog_cb);
   }
   if (sub->joblog_cb)
      sub->joblog_cb->joblog_logged = true;
   if (full || sub->samples > 1U) {
      pvr_volcanic_joblog_words(stderr, "pbes", sub->pbe_state_words, 3U);
      pvr_volcanic_joblog_words(stderr, "rpbes", sub->resolve_pbe_state_words, 3U);
      pvr_volcanic_joblog_words(stderr, "prpbes", sub->pr_pbe_state_words, 3U);
      fprintf(stderr, " scratch=%" PRIx64 "+%" PRIx64, sub->spm_scratch_addr,
              sub->spm_scratch_size);
      pvr_volcanic_joblog_view(stderr, "att_c", sub->joblog_color0_view);
      pvr_volcanic_joblog_view(stderr, "att_r", sub->color_resolve_view);
      pvr_volcanic_joblog_view(stderr, "att_ds", ds_view);
      pvr_volcanic_joblog_words(stderr, "eot_usc", sub->eot_usc_words,
                                MIN2(sub->eot_usc_dwords, 32U));
      pvr_volcanic_joblog_words(stderr, "bgnd_blob", sub->bgnd_pds_blob, 9U);
   }
   if (full) {
      pvr_volcanic_joblog_hex(stderr, "frag", info->fragment.fw_stream,
                              info->fragment.fw_stream_len);
      pvr_volcanic_joblog_hex(stderr, "pr", info->fragment_pr.fw_stream,
                              info->fragment_pr.fw_stream_len);
   }
   fputc('\n', stderr);
   funlockfile(stderr);
}

static VkResult pvr_volcanic_submit_graphics_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   RANGO_PHASE(trace_entry, GRAPHICS_STREAM, sub_cmd, sub_cmd->draw_count, ((uint64_t)sub_cmd->fb_width << 32) | sub_cmd->fb_height);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_volcanic_render_ctx *render_ctx =
      (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   struct pvr_rt_dataset *rt_dataset = sub_cmd->rt_dataset;
   struct pvr_winsys_render_submit_info submit_info = { 0 };
   struct vk_sync *signal_sync_geom = NULL;
   struct vk_sync *signal_sync_frag = NULL;
   VkResult result;

   if (!rt_dataset || !rt_dataset->ws_rt_dataset ||
       !sub_cmd->dce_resident_desc_map || !sub_cmd->dce_handle_map) {
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   const uint64_t resident_desc_va = sub_cmd->dce_resident_desc_addr.addr;
   /* Top-level Buffer C holds 2 QWORDs (rdesc[0..1]); handle_count lives in
    * Buffer B at rdesc_va + 0x20.
    */
   const uint64_t vdm_ctrl_stream_base =
      (resident_desc_va & ~UINT64_C(7)) | (UINT64_C(2) << 48);

   struct pvr_volcanic_kmd_geom_stream_info geom_info = {
      .vdm_ctrl_stream_base = vdm_ctrl_stream_base,
      .has_shared_alloc = dev_info->quirks.has_laguna_geom_shared_regs,
      .vertex_shared_dwords = sub_cmd->num_shared_regs,
      .border_color_table_addr = device->volcanic_border_table->bo->vma->dev_addr,
      .ppp_ctrl = (1U << 9) | (1U << 1), /* fixed_point_format=1 (16.8), wclampen=1 */
      .te_psg = (1U << 17) |
                (uint32_t)(rt_dataset->rgn_headers_stride / 4096U),
      .vdm_context_resume_task0_size = 0U,
      .vdm_context_resume_task3_size = 0U,
      .view_idx = 0U,
   };

   const bool enable_bg_tag =
      sub_cmd->spm_color_store || sub_cmd->spm_scratch ||
      sub_cmd->color_clear_mask || sub_cmd->color_load_mask;
   const bool has_draws = (sub_cmd->draw_count > 0U);
   /* Opt-in: true_no_scissor_* matches has_draws==false (NO-OP when unset).
    * pvr_laguna copies these ISP bases into CMDTA ppp_scissor_base/ppp_dbias_base.
    */
   const char *g4a2_bisect_sc = getenv("PVR_VOLCANIC_G4A2_BISECT");
   const bool bisect_true_no_scissor =
      g4a2_bisect_sc &&
      (strcmp(g4a2_bisect_sc, "true_no_scissor_dbias") == 0 ||
       strcmp(g4a2_bisect_sc, "true_no_scissor_no_so_cam") == 0);
   const bool bind_scissor_dbias = has_draws && !bisect_true_no_scissor;
   if (bisect_true_no_scissor) {
      geom_info.ppp_scissor_base = PVR_DEV_ADDR_INVALID;
      geom_info.ppp_dbias_base = PVR_DEV_ADDR_INVALID;
   }
   struct pvr_volcanic_kmd_frag_stream_info frag_info = {
      .isp_scissor_base =
         bind_scissor_dbias ? sub_cmd->scissor_base
            : PVR_DEV_ADDR_INVALID,
      .isp_dbias_base =
         bind_scissor_dbias ? sub_cmd->dbias_base
            : PVR_DEV_ADDR_INVALID,
      .isp_oclqry_base = PVR_DEV_ADDR_INVALID,
      .isp_zlsctl = 0ULL,
      .isp_zload_store_base = PVR_DEV_ADDR_INVALID,
      .isp_stencil_load_store_base = PVR_DEV_ADDR_INVALID,
      .border_color_table_addr = device->volcanic_border_table->bo->vma->dev_addr,
      .usc_pixel_output_ctrl = sub_cmd->usc_pixel_output_ctrl,
      .isp_bgobjdepth = 0x3f800000U,        /* 1.0f */
      .isp_bgobjvals = enable_bg_tag ? 0x200U : 0U,
      /* SetupTAKick: log2 of the render's sample count; libsrv_um's
       * Setup3DCommand copies it to both ISP_AA words. A multisampled
       * dataset only exists with the kernel's multisampling quirk. */
      .isp_aa = sub_cmd->rt_dataset && sub_cmd->rt_dataset->samples > 1U
                   ? pvr_volcanic_pack_cr_isp_aa(util_logbase2(sub_cmd->rt_dataset->samples))
                   : 0U,
      .isp_xtp_pipe_enable = sub_cmd->isp_xtp_pipe_enable,
      .isp_ctl = sub_cmd->isp_ctl,
      .event_pixel_pds_info = (1U << 9) | 1U, /* usc_sr_size=1, const_size=1 */
      .view_idx = 0U,
      .event_pixel_pds_data = sub_cmd->eot_pds_data_offset,
      .zls_stride = 0U,
      .sls_stride = 0U,
   };
   memcpy(frag_info.pbe_word[0],
          sub_cmd->pbe_reg_words,
          sizeof(sub_cmd->pbe_reg_words));
   memcpy(frag_info.pbe_word[1],
          sub_cmd->resolve_pbe_reg_words,
          sizeof(sub_cmd->resolve_pbe_reg_words));
   memcpy(frag_info.pds_bgnd, sub_cmd->pds_bgnd, sizeof(sub_cmd->pds_bgnd));
   memcpy(frag_info.pds_pr_bgnd,
          dev_info->quirks.has_laguna_geom_shared_regs ? sub_cmd->spm_bgnd : sub_cmd->pds_bgnd,
          sizeof(frag_info.pds_pr_bgnd));

   /* Opt-in G4-A.2 bisect: skip background object on draws>0 passes
    * (strictly NO-OP when unset). isp_bgobjvals is built here since
    * sub_cmd carries no isp_bgobjvals field. */
   {
      const char *g4a2_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
      if (g4a2_bisect && strcmp(g4a2_bisect, "no_bgnd") == 0 && has_draws) {
         frag_info.isp_bgobjvals = 0U;
         memset(frag_info.pds_bgnd, 0, sizeof(frag_info.pds_bgnd));
         memset(frag_info.pds_pr_bgnd, 0, sizeof(frag_info.pds_pr_bgnd));
      }
   }

   submit_info.geometry.fw_stream_len = pvr_volcanic_pack_kmd_geom_stream(
      dev_info,
      &geom_info,
      submit_info.geometry.fw_stream,
      sizeof(submit_info.geometry.fw_stream));
   if (!submit_info.geometry.fw_stream_len)
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "Cannot encode Volcanic geometry stream (%u shared dwords)",
                       sub_cmd->num_shared_regs);

   if (refuse_mrt(device, sub_cmd))
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Volcanic render with more than colour attachment 0");
   if (refuse_layers(device, sub_cmd))
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Volcanic render over more than one layer");
   if (dev_info->quirks.has_laguna_d24s8 && sub_cmd->ds_aspects &&
       !pack_ds_zls(dev_info, sub_cmd, &frag_info) &&
       !pack_ds_in_tile(sub_cmd, &frag_info)) {
      log_ds_refusal(device, sub_cmd);
      return vk_device_set_lost(&device->vk, "Unsupported Laguna depth/stencil attachment layout");
   }
   submit_info.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
      dev_info,
      &frag_info,
      submit_info.fragment.fw_stream,
      sizeof(submit_info.fragment.fw_stream));
   if (!submit_info.fragment.fw_stream_len)
      return vk_errorf(device, VK_ERROR_UNKNOWN, "Volcanic fragment stream exceeds capacity");

   /* With a scratch buffer the partial-render job stores its tiles there,
    * with its own PBE words and end-of-tile program. Laguna pairs the two
    * jobs and lets only the PBE words, the end of tile and the background
    * triples differ, so everything else comes from the same frag_info.
    */
   uint8_t pr_stream[sizeof(submit_info.fragment.fw_stream)];
   uint32_t pr_stream_len = 0U;
   if (sub_cmd->spm_scratch) {
      struct pvr_volcanic_kmd_frag_stream_info pr_info = frag_info;
      memcpy(pr_info.pbe_word[0],
             sub_cmd->pr_pbe_reg_words,
             sizeof(sub_cmd->pr_pbe_reg_words));
      /* The partial render stores the samples; only the last job resolves. */
      memset(pr_info.pbe_word[1], 0, sizeof(pr_info.pbe_word[1]));
      pr_info.event_pixel_pds_data = sub_cmd->pr_eot_pds_data_offset;
      pr_stream_len = pvr_volcanic_pack_kmd_frag_stream(dev_info,
                                                        &pr_info,
                                                        pr_stream,
                                                        sizeof(pr_stream));
      if (!pr_stream_len)
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "Volcanic partial-render stream exceeds capacity");
   }

   rango_submit_end(&trace_entry);
   RANGO_PHASE(syncs, GRAPHICS_CREATE_SYNCS, sub_cmd, -1, 0);
   submit_info.rt_dataset = rt_dataset->ws_rt_dataset;
   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &signal_sync_geom);
   if (result != VK_SUCCESS)
      return result;

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &signal_sync_frag);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, signal_sync_geom);
      return result;
   }

   /* Two queues can submit recorded jobs using the same cached dataset. */
   rango_submit_end(&syncs);
   RANGO_PHASE(cache, GRAPHICS_CACHE_LOCK, sub_cmd, -1, 0);
   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   rango_submit_end(&cache);
   submit_info.rt_data_idx = rt_dataset->rt_data_idx;
   submit_info.frame_num = device->global_queue_present_count;
   submit_info.job_num = p_atomic_fetch_add(&device->global_cmd_buffer_submit_count, 1);
   submit_info.has_fragment_job = true;

   submit_info.geometry.wait = queue->volcanic_wait_sync;
   submit_info.geometry.flags.is_first_geometry = true;
   submit_info.geometry.flags.is_last_geometry = true;

   submit_info.fragment.wait = queue->volcanic_wait_sync;
   /* Opt-in G4-A.2 bisect: disable pixel-merge (strictly NO-OP when unset). */
   {
      const char *g4a2_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
      if (g4a2_bisect && strcmp(g4a2_bisect, "fs_disable_pixelmerge") == 0)
         submit_info.fragment.flags.disable_pixel_merging = true;
   }
   submit_info.fragment_pr = submit_info.fragment;
   submit_info.fragment_pr.wait = NULL;
   if (pr_stream_len) {
      memcpy(submit_info.fragment_pr.fw_stream, pr_stream, pr_stream_len);
      submit_info.fragment_pr.fw_stream_len = pr_stream_len;
   }

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      const uint64_t *rdesc =
         (const uint64_t *)sub_cmd->dce_resident_desc_map;
      const uint64_t *handles =
         (const uint64_t *)sub_cmd->dce_handle_map;
      fprintf(stderr,
              "[pvr-volcanic] 3D submit job=%u fb=%ux%u draws=%u clear_mask=0x%x "
              "rt_data_idx=%u vdm_base=0x%016" PRIx64 " rdesc_va=0x%" PRIx64
              " handle_va=0x%" PRIx64 " vs_shared_dw=%u isp_scissor_base=0x%" PRIx64
              " isp_dbias_base=0x%" PRIx64 "\n",
              submit_info.job_num,
              sub_cmd->fb_width,
              sub_cmd->fb_height,
              sub_cmd->draw_count,
              sub_cmd->color_clear_mask,
              submit_info.rt_data_idx,
              vdm_ctrl_stream_base,
              resident_desc_va,
              sub_cmd->dce_handle_addr.addr,
              sub_cmd->num_shared_regs,
              frag_info.isp_scissor_base.addr,
              frag_info.isp_dbias_base.addr);
      const uint32_t rt_idx = submit_info.rt_data_idx;
      fprintf(stderr,
              "[pvr-volcanic]   hwrt[%u]: mta_va=0x%" PRIx64
              " mlist_va=0x%" PRIx64 " rgn_va=0x%" PRIx64 " tpc_va=0x%" PRIx64
              "\n",
              rt_idx,
              rt_dataset->rt_datas[rt_idx].mta_dev_addr.addr,
              rt_dataset->rt_datas[rt_idx].mlist_dev_addr.addr,
              rt_dataset->rt_datas[rt_idx].rgn_headers_dev_addr.addr,
              rt_dataset->tpc_bo->vma->dev_addr.addr);
      fprintf(stderr,
              "[pvr-volcanic]   dce_rdesc: %016" PRIx64 " %016" PRIx64
              " rdesc_state: %016" PRIx64 " %016" PRIx64
              " handle[0]: %016" PRIx64 "\n",
              rdesc[0],
              rdesc[1],
              rdesc[4],
              rdesc[5],
              handles[0]);
      if (sub_cmd->control_stream.start &&
          sub_cmd->control_stream.next > sub_cmd->control_stream.start) {
         const uint64_t *qws = (const uint64_t *)sub_cmd->control_stream.start;
         const size_t qw_n = ((const uint8_t *)sub_cmd->control_stream.next -
                              (const uint8_t *)sub_cmd->control_stream.start) / sizeof(*qws);
         fprintf(stderr, "[pvr-volcanic]   dce_cs(%zuqw):", qw_n);
         for (size_t q = 0; q < MIN2(qw_n, 32); q++)
            fprintf(stderr, " %016" PRIx64, qws[q]);
         fprintf(stderr, "\n");
      }
      if (sub_cmd->last_ppp_count > 0U) {
         fprintf(stderr,
                 "[pvr-volcanic]   pstbl(va=0x%" PRIx64 "): %016" PRIx64
                 " %016" PRIx64 "\n[pvr-volcanic]   fs_blob(9dw):",
                 sub_cmd->last_ps_entry_va,
                 sub_cmd->last_ps_entry[0],
                 sub_cmd->last_ps_entry[1]);
         for (uint32_t f = 0U; f < ARRAY_SIZE(sub_cmd->last_fs_pds_blob); f++)
            fprintf(stderr, " %08x", sub_cmd->last_fs_pds_blob[f]);
         fprintf(stderr, "\n[pvr-volcanic]   ppp(%udw):", sub_cmd->last_ppp_count);
         for (uint32_t p = 0U; p < sub_cmd->last_ppp_count; p++)
            fprintf(stderr, " %08x", sub_cmd->last_ppp_words[p]);
         fprintf(stderr, "\n");
      }
      uint32_t merge[6];
      volcanic_isp_merge_fill(sub_cmd->fb_width, sub_cmd->fb_height, merge);
      fprintf(stderr,
              "[pvr-volcanic]   isp_merge=%08x/%08x %08x/%08x %08x/%08x\n",
              merge[0], merge[1], merge[2], merge[3], merge[4], merge[5]);
      fprintf(stderr,
              "[pvr-volcanic]   pbe_sw: %08x %08x %08x  pbe_rw: %016" PRIx64
              " %016" PRIx64 " %016" PRIx64 "\n",
              sub_cmd->pbe_state_words[0],
              sub_cmd->pbe_state_words[1],
              sub_cmd->pbe_state_words[2],
              sub_cmd->pbe_reg_words[0],
              sub_cmd->pbe_reg_words[1],
              sub_cmd->pbe_reg_words[2]);
      fprintf(stderr,
              "[pvr-volcanic]   eot_pds_data_off=0x%x eot_usc(%udw):",
              sub_cmd->eot_pds_data_offset,
              sub_cmd->eot_usc_dwords);
      for (uint32_t e = 0U; e < sub_cmd->eot_usc_dwords; e++)
         fprintf(stderr, " %08x", sub_cmd->eot_usc_words[e]);
      fprintf(stderr, "\n");
      if (sub_cmd->bgnd_usc_dwords > 0U) {
         fprintf(stderr,
                 "[pvr-volcanic]   pds_bgnd: %016" PRIx64 " %016" PRIx64
                 " %016" PRIx64 " bgnd_usc(%udw):",
                 sub_cmd->pds_bgnd[0],
                 sub_cmd->pds_bgnd[1],
                 sub_cmd->pds_bgnd[2],
                 sub_cmd->bgnd_usc_dwords);
         for (uint32_t b = 0U; b < sub_cmd->bgnd_usc_dwords; b++)
            fprintf(stderr, " %08x", sub_cmd->bgnd_usc_words[b]);
         fprintf(stderr, "\n[pvr-volcanic]   bgnd_blob(9dw):");
         for (uint32_t b = 0U; b < ARRAY_SIZE(sub_cmd->bgnd_pds_blob); b++)
            fprintf(stderr, " %08x", sub_cmd->bgnd_pds_blob[b]);
         fprintf(stderr, "\n");
      }
      const uint32_t *gwords = (const uint32_t *)submit_info.geometry.fw_stream;
      const uint32_t gdw = submit_info.geometry.fw_stream_len / sizeof(uint32_t);
      fprintf(stderr, "[pvr-volcanic]   kmd_geom(%uB/%udw):",
              submit_info.geometry.fw_stream_len, gdw);
      for (uint32_t g = 0U; g < gdw; g++)
         fprintf(stderr, " %08x", gwords[g]);
      fprintf(stderr, "\n");
      const uint32_t *fwords = (const uint32_t *)submit_info.fragment.fw_stream;
      const uint32_t fdw = submit_info.fragment.fw_stream_len / sizeof(uint32_t);
      fprintf(stderr, "[pvr-volcanic]   kmd_frag(%uB/%udw):",
              submit_info.fragment.fw_stream_len, fdw);
      for (uint32_t f = 0U; f < MIN2(fdw, 32U); f++)
         fprintf(stderr, " %08x", fwords[f]);
      if (fdw > 32U) {
         fprintf(stderr, " ... tail:");
         for (uint32_t f = fdw - 14U; f < fdw; f++)
            fprintf(stderr, " %08x", fwords[f]);
      }
      fprintf(stderr, "\n");
   }

   pvr_volcanic_joblog(render_ctx, sub_cmd, &submit_info);

   RANGO_PHASE(winsys, GRAPHICS_WINSYS, sub_cmd, -1, 0);
   result = device->ws->ops->render_submit(render_ctx->ws_ctx,
                                           &submit_info,
                                           dev_info,
                                           signal_sync_geom,
                                           signal_sync_frag);
   rango_submit_end(&winsys);
   if (result != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
      vk_sync_destroy(&device->vk, signal_sync_geom);
      vk_sync_destroy(&device->vk, signal_sync_frag);
      return result;
   }

   RANGO_PHASE(retire_syncs, GRAPHICS_RETIRE_SYNCS, sub_cmd, -1, 0);
   rt_dataset->rt_data_idx =
      (rt_dataset->rt_data_idx + 1U) % ARRAY_SIZE(rt_dataset->rt_datas);

   vk_sync_destroy(&device->vk, signal_sync_geom);
   if (queue->volcanic_wait_sync)
      vk_sync_destroy(&device->vk, queue->volcanic_wait_sync);
   queue->volcanic_wait_sync = signal_sync_frag;

   if (pvr_volcanic_dump_rgn_enabled()) {
      p_atomic_inc(&rt_dataset->ref_count);
      pvr_volcanic_render_target_dataset_destroy(device->volcanic_rt_cache.last_dump);
      device->volcanic_rt_cache.last_dump = rt_dataset;
   }

   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_submit_indirect(struct pvr_queue *queue,
                                             struct pvr_volcanic_cmd_buffer *recorded,
                                             struct pvr_volcanic_sub_cmd *source,
                                             uint32_t xfb_offsets[PVR_XFB_MAX_BUFFERS])
{
   struct pvr_device *device = queue->device;
   if (queue->volcanic_wait_sync) {
      RANGO_PHASE(wait, INDIRECT_WAIT, source, -1, 0);
      VkResult result = vk_sync_wait(&device->vk, queue->volcanic_wait_sync, 0,
                                     VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      rango_submit_end(&wait);
      if (result != VK_SUCCESS)
         return result;
   }
   struct pvr_volcanic_cmd_buffer work = { 0 };
   memcpy(work.xfb.offsets, xfb_offsets, sizeof(work.xfb.offsets));
   RANGO_PHASE(expand, INDIRECT_EXPAND, source, -1, 0);
   VkResult result = pvr_volcanic_expand_indirect_draws(&work, recorded, source);
   rango_submit_end(&expand);
   struct pvr_volcanic_sub_cmd *submitted_sub = NULL;
   struct pvr_volcanic_deferred_rt *deferred_rt = NULL;
   bool submitted = false;
   bool waited = false;
   if (result == VK_SUCCESS) {
      struct pvr_volcanic_sub_cmd *sub =
         list_first_entry(&work.sub_cmds, struct pvr_volcanic_sub_cmd, link);
      if (sub->dce_handle_map) {
         if (sub->rt_dataset) {
            deferred_rt = vk_zalloc(&device->vk.alloc,
                                    sizeof(*deferred_rt),
                                    8,
                                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
            if (!deferred_rt)
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         if (result == VK_SUCCESS)
            result = pvr_volcanic_submit_graphics_sub_cmd(device, queue, sub);
         if (result == VK_SUCCESS) {
            submitted = true;
            submitted_sub = sub;
            RANGO_PHASE(retire_wait, INDIRECT_RETIRE_WAIT, source, -1, 0);
            result = vk_sync_wait(&device->vk, queue->volcanic_wait_sync, 0,
                                  VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
            rango_submit_end(&retire_wait);
            if (result == VK_SUCCESS)
               waited = true;
         }
      }
   }
   if (result == VK_SUCCESS)
      result = pvr_volcanic_write_xfb_counters(&work);
   memcpy(xfb_offsets, work.xfb.offsets, sizeof(work.xfb.offsets));
   if (submitted && !waited) {
      /* GPU may still be reading expanded streams/tables, direct-draw state
       * referenced from recorded, or the render-target dataset; retain all
       * backing allocations until device teardown and mark the device lost.
       */
      simple_mtx_lock(&device->rs_mtx);
      list_splicetail(&work.bo_list, &device->volcanic_deferred_bos);
      list_splicetail(&work.suballoc_bo_list,
                      &device->volcanic_deferred_suballoc_bos);
      list_inithead(&work.bo_list);
      list_inithead(&work.suballoc_bo_list);
      list_splicetail(&recorded->bo_list, &device->volcanic_deferred_bos);
      list_splicetail(&recorded->suballoc_bo_list,
                      &device->volcanic_deferred_suballoc_bos);
      list_inithead(&recorded->bo_list);
      list_inithead(&recorded->suballoc_bo_list);
      recorded->shared_regs_upload = (struct pvr_volcanic_upload_chunk){ 0 };
      recorded->shared_pds_upload = (struct pvr_volcanic_upload_chunk){ 0 };
      recorded->general_uncached_upload = (struct pvr_volcanic_upload_chunk){ 0 };
      recorded->tex_state_upload = (struct pvr_volcanic_upload_chunk){ 0 };
      recorded->vdm_dce_upload = (struct pvr_volcanic_upload_chunk){ 0 };
      if (submitted_sub && submitted_sub->rt_dataset && deferred_rt) {
         deferred_rt->rt_dataset = submitted_sub->rt_dataset;
         list_addtail(&deferred_rt->link,
                      &device->volcanic_deferred_rt_datasets);
         submitted_sub->rt_dataset = NULL;
         deferred_rt = NULL;
      }
      simple_mtx_unlock(&device->rs_mtx);
      result = vk_device_set_lost(&device->vk,
                                  "indirect draw fence wait failed (%d)",
                                  result);
   }
   if (deferred_rt)
      vk_free(&device->vk.alloc, deferred_rt);
   pvr_volcanic_cmd_buffer_reset_state(&work);
   return result;
}

static VkResult pvr_volcanic_submit_transfer_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   /* The previous GPU job or merged semaphore wait owns this dependency.
    * vk_sync_wait handles DRM syncobjs that implement only wait_many.
    */
   if (queue->volcanic_wait_sync) {
      RANGO_PHASE(wait, TRANSFER_WAIT, sub_cmd, -1, 0);
      VkResult result = vk_sync_wait(&device->vk, queue->volcanic_wait_sync, 0,
                                     VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      rango_submit_end(&wait);
      if (result != VK_SUCCESS)
         return result;
   }
   return pvr_volcanic_execute_transfer_sub_cmd(device, sub_cmd);
}

static VkResult
pvr_volcanic_driver_queue_submit_jobs(struct vk_queue *vk_queue,
                                      struct vk_queue_submit *submit)
{
   RANGO_PHASE(trace_entry, VOLCANIC_DRIVER, vk_queue, submit->command_buffer_count, ((uint64_t)submit->wait_count << 32) | submit->signal_count);
   struct pvr_queue *queue = container_of(vk_queue, struct pvr_queue, vk);
   struct pvr_device *device = queue->device;
   VkResult result;

   if (submit->wait_count > 0U) {
      RANGO_PHASE(waits_phase, VOLCANIC_WAIT_MERGE, vk_queue, submit->wait_count, 0);
      result = pvr_volcanic_process_queue_waits(queue,
                                                submit->waits,
                                                submit->wait_count);
      if (result != VK_SUCCESS) {
         mesa_loge("pvr_volcanic_driver_queue_submit: process_queue_waits failed "
                   "(res=%d, wait_count=%u)",
                   result,
                   submit->wait_count);
         return result;
      }
   }

   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i],
                      struct pvr_volcanic_cmd_buffer,
                      vk);

      uint32_t xfb_offsets[PVR_XFB_MAX_BUFFERS] = { 0 };
      list_for_each_entry (struct pvr_volcanic_sub_cmd,
                           sub_cmd,
                           &cmd_buffer->sub_cmds,
                           link) {
         RANGO_PHASE(subcommand, VOLCANIC_SUBCOMMAND, sub_cmd, sub_cmd->type, i);
         if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE) {
            result = pvr_volcanic_submit_compute_sub_cmd(device, queue, sub_cmd);
            if (result != VK_SUCCESS) {
               mesa_loge("pvr_volcanic_driver_queue_submit: submit_compute failed "
                         "(res=%d, dispatches=%u, uses_barrier=%d, shared_regs=%u)",
                         result,
                         sub_cmd->dispatch_count,
                         sub_cmd->uses_barrier ? 1 : 0,
                         sub_cmd->num_shared_regs);
               return result;
            }
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_EVENT) {
            result = pvr_volcanic_process_event_sub_cmd(device, queue, sub_cmd);
            if (result != VK_SUCCESS) {
               mesa_loge("pvr_volcanic_driver_queue_submit: process_event failed "
                         "(res=%d)",
                         result);
               return result;
            }
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_TRANSFER) {
            result = pvr_volcanic_submit_transfer_sub_cmd(device, queue, sub_cmd);
            if (result != VK_SUCCESS)
               return result;
         } else if (sub_cmd->indirect_draws.size) {
            result = pvr_volcanic_submit_indirect(queue, cmd_buffer, sub_cmd, xfb_offsets);
            if (result != VK_SUCCESS)
               return result;
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
                    (sub_cmd->draw_count > 0U ||
                     sub_cmd->color_clear_mask != 0U ||
                     sub_cmd->depth_clear || sub_cmd->stencil_clear ||
                     sub_cmd->color_resolve_view)) {
            /* A render without draw and clear still runs when it resolves
             * (a pass that only loads and resolves, or the last part of a
             * suspended render, which resolves for all parts). One that
             * only loads and stores leaves memory as it is and is skipped.
             */
            result =
               pvr_volcanic_submit_graphics_sub_cmd(device, queue, sub_cmd);
            if (result != VK_SUCCESS)
               return result;
         }
      }
   }

   RANGO_PHASE(signals_phase, VOLCANIC_SIGNAL, vk_queue, submit->signal_count, 0);
   for (uint32_t i = 0U; i < submit->signal_count; i++) {
      struct vk_sync_wait signal_waits[1];
      unsigned wait_count = 0;
      if (queue->volcanic_wait_sync) {
         signal_waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->volcanic_wait_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      result = device->ws->ops->null_job_submit(device->ws,
                                                signal_waits,
                                                wait_count,
                                                &submit->signals[i]);
      if (result != VK_SUCCESS) {
         mesa_loge("pvr_volcanic_driver_queue_submit: signal[%u/%u] null_job_submit "
                   "failed (res=%d, wait_count=%u, signal_value=%" PRIu64 ")",
                   i,
                   submit->signal_count,
                   result,
                   wait_count,
                   submit->signals[i].signal_value);
         return result;
      }
   }

   return VK_SUCCESS;
}

/* A submit that fails with a lost device (the kernel refuses every job of a
 * context that a GPU reset found guilty) leaves its signal operations
 * without a fence, and a wait for one of those points with WAIT_FOR_SUBMIT
 * never returns: a thread that began such a wait before the loss was seen
 * stays blocked for good. Signal them on the CPU so nothing waits for work
 * that will not run. A timeline point the queue already reached is left
 * alone, since a timeline must not go backwards.
 */
static void
pvr_volcanic_signal_failed_submit(struct pvr_device *device,
                                  struct vk_queue_submit *submit)
{
   for (uint32_t i = 0U; i < submit->signal_count; i++) {
      struct vk_sync *sync = submit->signals[i].sync;
      const uint64_t value = submit->signals[i].signal_value;
      VkResult result;

      if (!(sync->type->features & VK_SYNC_FEATURE_CPU_SIGNAL))
         continue;

      if (sync->flags & VK_SYNC_IS_TIMELINE) {
         uint64_t current = 0;

         result = vk_sync_get_value(&device->vk, sync, &current);
         if (result == VK_SUCCESS && current >= value)
            continue;
      }

      result = vk_sync_signal(&device->vk, sync, value);
      if (result != VK_SUCCESS) {
         mesa_loge("pvr_volcanic_driver_queue_submit: CPU signal[%u/%u] "
                   "after a failed submit failed (res=%d, value=%" PRIu64 ")",
                   i,
                   submit->signal_count,
                   result,
                   value);
      }
   }
}

static VkResult pvr_volcanic_driver_queue_submit(struct vk_queue *vk_queue,
                                                 struct vk_queue_submit *submit)
{
   struct pvr_queue *queue = container_of(vk_queue, struct pvr_queue, vk);
   VkResult result;

   result = pvr_volcanic_driver_queue_submit_jobs(vk_queue, submit);
   if (result != VK_ERROR_DEVICE_LOST)
      return result;

   pvr_volcanic_signal_failed_submit(queue->device, submit);

   return vk_queue_set_lost(vk_queue, "a job of this submit was refused");
}

static VkResult pvr_volcanic_queue_init(
   struct pvr_device *device,
   struct pvr_queue *queue,
   const VkDeviceQueueCreateInfo *pCreateInfo,
   uint32_t index_in_family)
{
   struct pvr_volcanic_transfer_ctx *transfer_ctx;
   struct pvr_volcanic_compute_ctx *compute_ctx;
   struct pvr_volcanic_render_ctx *gfx_ctx;
   VkResult result;

   const VkDeviceQueueGlobalPriorityCreateInfo *gp =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
   const VkQueueGlobalPriority global_priority =
      gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
   const enum pvr_winsys_ctx_priority ws_priority =
      pvr_volcanic_winsys_priority(global_priority);

   *queue = (struct pvr_queue){ 0 };

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_volcanic_transfer_ctx_create(device, ws_priority, &transfer_ctx);
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   result = pvr_volcanic_compute_ctx_create(device, ws_priority, &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_transfer_ctx_destroy;

   result = pvr_volcanic_render_ctx_create(device, ws_priority, &gfx_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;

   queue->device = device;
   queue->transfer_ctx = (struct pvr_transfer_ctx *)transfer_ctx;
   queue->compute_ctx = (struct pvr_compute_ctx *)compute_ctx;
   queue->gfx_ctx = (struct pvr_render_ctx *)gfx_ctx;
   queue->vk.driver_submit = pvr_volcanic_driver_queue_submit;

   return VK_SUCCESS;

err_compute_ctx_destroy:
   pvr_volcanic_compute_ctx_destroy(compute_ctx);
err_transfer_ctx_destroy:
   pvr_volcanic_transfer_ctx_destroy(transfer_ctx);
err_vk_queue_finish:
   vk_queue_finish(&queue->vk);
   return result;
}

static void pvr_volcanic_queue_finish(struct pvr_queue *queue)
{
   if (queue->volcanic_wait_sync)
      vk_sync_destroy(&queue->device->vk, queue->volcanic_wait_sync);

   pvr_volcanic_render_ctx_destroy((struct pvr_volcanic_render_ctx *)queue->gfx_ctx);
   pvr_volcanic_compute_ctx_destroy(
      (struct pvr_volcanic_compute_ctx *)queue->compute_ctx);
   pvr_volcanic_transfer_ctx_destroy(
      (struct pvr_volcanic_transfer_ctx *)queue->transfer_ctx);

   vk_queue_finish(&queue->vk);
}

VkResult pvr_volcanic_queues_create(struct pvr_device *device,
                                    const VkDeviceCreateInfo *pCreateInfo)
{
   const VkDeviceQueueCreateInfo *queue_create =
      &pCreateInfo->pQueueCreateInfos[0];
   VkResult result;

   assert(pCreateInfo->queueCreateInfoCount == 1);
   assert(queue_create->queueFamilyIndex == 0);
   assert(queue_create->queueCount <= PVR_MAX_QUEUES);

   device->queues = vk_alloc(&device->vk.alloc,
                             queue_create->queueCount * sizeof(*device->queues),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->queue_count = 0U;

   for (uint32_t i = 0U; i < queue_create->queueCount; i++) {
      result = pvr_volcanic_queue_init(device,
                                       &device->queues[i],
                                       queue_create,
                                       i);
      if (result != VK_SUCCESS) {
         pvr_volcanic_queues_destroy(device);
         return result;
      }
      device->queue_count++;
   }

   return VK_SUCCESS;
}

void pvr_volcanic_queues_destroy(struct pvr_device *device)
{
   for (uint32_t i = 0U; i < device->queue_count; i++)
      pvr_volcanic_queue_finish(&device->queues[i]);

   vk_free(&device->vk.alloc, device->queues);
   device->queues = NULL;
   device->queue_count = 0U;
}

static void pvr_volcanic_dump_compute_spill_bo(struct pvr_device *device)
{
   if (!device ||
       !__atomic_exchange_n(&device->compute_spill_debug_pending,
                            false,
                            __ATOMIC_ACQ_REL)) {
      return;
   }

   if (!device->compute_local_mem_spill_bo ||
       !device->compute_local_mem_spill_bo->bo ||
       !device->compute_local_mem_spill_bo->bo->map) {
      return;
   }

   const uint8_t *base =
      (const uint8_t *)device->compute_local_mem_spill_bo->bo->map;
   uint32_t nonzero_slots = 0U;
   uint32_t printed = 0U;

   for (uint32_t slot = 0U; slot < device->volcanic.wgid_spill_slots; slot++) {
      const uint32_t off = slot * device->volcanic.wgid_spill_stride;
      const uint32_t *w = (const uint32_t *)(base + off);
      if (w[0] != 0U || w[1] != 0U || w[2] != 0U) {
         nonzero_slots++;
         if (printed < 16U) {
            fprintf(stderr,
                    "[pvr-volcanic] spill[slot=%u sr9=%u sr56=%u off=0x%x]: "
                    "%08x %08x %08x\n",
                    slot,
                    slot >> 7,
                    slot & 127U,
                    off,
                    w[0],
                    w[1],
                    w[2]);
            printed++;
         }
      }
   }

   fprintf(stderr,
           "[pvr-volcanic] spill scan: nonzero_slots=%u / %u\n",
           nonzero_slots, device->volcanic.wgid_spill_slots);
}

VkResult PVR_PER_ARCH(WaitForFences)(VkDevice _device,
                                     uint32_t fenceCount,
                                     const VkFence *pFences,
                                     VkBool32 waitAll,
                                     uint64_t timeout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result =
      vk_common_WaitForFences(_device, fenceCount, pFences, waitAll, timeout);
   if (result == VK_SUCCESS && PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
      pvr_volcanic_dump_compute_spill_bo(device);
   if (result == VK_SUCCESS && pvr_volcanic_dump_rgn_enabled()) {
      simple_mtx_lock(&device->volcanic_rt_cache.mtx);
      pvr_volcanic_dump_rt_rgn_headers(device->volcanic_rt_cache.last_dump);
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   }
   return result;
}

VkResult PVR_PER_ARCH(QueueWaitIdle)(VkQueue _queue)
{
   VK_FROM_HANDLE(pvr_queue, queue, _queue);
   VkResult result = vk_common_QueueWaitIdle(_queue);
   if (result == VK_SUCCESS && PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
      pvr_volcanic_dump_compute_spill_bo(queue->device);
   if (result == VK_SUCCESS && pvr_volcanic_dump_rgn_enabled()) {
      simple_mtx_lock(&queue->device->volcanic_rt_cache.mtx);
      pvr_volcanic_dump_rt_rgn_headers(queue->device->volcanic_rt_cache.last_dump);
      simple_mtx_unlock(&queue->device->volcanic_rt_cache.mtx);
   }
   return result;
}

VkResult PVR_PER_ARCH(QueueBindSparse)(VkQueue _queue,
                                       uint32_t bindInfoCount,
                                       const VkBindSparseInfo *pBindInfo,
                                       VkFence fence)
{
   (void)_queue;
   (void)bindInfoCount;
   (void)pBindInfo;
   (void)fence;
   return VK_SUCCESS;
}
