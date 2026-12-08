/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "util/rango_submit_trace.h"
#include <assert.h>
#include <inttypes.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_free_list.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "util/u_math.h"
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
#include "util/simple_mtx.h"

/* Fragment-job address log (diagnostic, off by default). Switched on by
 * RANGO_DIAG_FRAG=1 or the file /run/rango-diag/frag, read once per
 * process. It writes to /run/rango-diag/frag-<pid>.log (stderr if that
 * cannot be opened), never to the journal: the first
 * RANGO_DIAG_FRAG_FULL jobs (default 200) in full, after that only jobs
 * with an odd address, and at most RANGO_DIAG_FRAG_MAX_LINES lines
 * (default 20000) per process. Each line is written at once, so the lines
 * before a crash are kept.
 *
 * Each logged job also gets its depth/stencil state: ISP_ZLSCTL decoded,
 * the three ZLS words, both load/store bases and strides, the attached
 * depth and stencil views' images and layouts, the render area, and the
 * whole fragment firmware stream as dwords. Jobs that store depth or
 * stencil are logged past the first RANGO_DIAG_FRAG_FULL jobs too
 * (" ZSTORE").
 *
 * Diagnostic switch, also off by default: RANGO_DIAG_NO_ZLS_STORE or the
 * file /run/rango-diag/no-zls-store (read once per process; its first
 * word, or the variable's value, is z, s or zs, default zs) clears
 * ZSTOREEN and/or SSTOREEN of every fragment job before it is packed. The
 * attachment's contents after the pass are then undefined; it only tells
 * whether a store takes part in a fault. Never for a release.
 */
struct pvr_volcanic_diag_frag_state {
   simple_mtx_t mtx;
   FILE *out;
   uint64_t jobs, suppressed;
   unsigned full, max_lines, lines;
   int on;
   int no_store; /* -1 unread, else a mask of the ZLSCTL bits to clear */
};

/* ISP_ZLSCTL (csbgen/volcanic/cr.xml) */
#define DIAG_ZLSCTL_SLOADEN (UINT64_C(1) << 8)
#define DIAG_ZLSCTL_ZLOADEN (UINT64_C(1) << 9)
#define DIAG_ZLSCTL_SSTOREEN (UINT64_C(1) << 12)
#define DIAG_ZLSCTL_ZSTOREEN (UINT64_C(1) << 13)

static struct pvr_volcanic_diag_frag_state pvr_volcanic_diag_frag_state = {
   .mtx = SIMPLE_MTX_INITIALIZER,
   .on = -1,
   .no_store = -1,
};

/* The ZLSCTL bits the diagnostic switch clears (0 when it is off) */
static uint64_t
pvr_volcanic_diag_no_zls_store(void)
{
   struct pvr_volcanic_diag_frag_state *st = &pvr_volcanic_diag_frag_state;
   if (st->no_store >= 0)
      return (uint64_t)st->no_store;
   simple_mtx_lock(&st->mtx);
   if (st->no_store < 0) {
      char mode[8] = "";
      const char *env = getenv("RANGO_DIAG_NO_ZLS_STORE");
      bool on = false;
      if (env && env[0]) {
         snprintf(mode, sizeof(mode), "%s", env);
         on = true;
      } else {
         FILE *f = fopen("/run/rango-diag/no-zls-store", "r");
         if (f) {
            if (fscanf(f, "%7s", mode) != 1)
               mode[0] = '\0';
            fclose(f);
            on = true;
         }
      }
      int mask = 0;
      if (on) {
         if (!strcmp(mode, "z"))
            mask = (int)DIAG_ZLSCTL_ZSTOREEN;
         else if (!strcmp(mode, "s"))
            mask = (int)DIAG_ZLSCTL_SSTOREEN;
         else
            mask = (int)(DIAG_ZLSCTL_ZSTOREEN | DIAG_ZLSCTL_SSTOREEN);
      }
      st->no_store = mask;
   }
   simple_mtx_unlock(&st->mtx);
   return (uint64_t)st->no_store;
}

/* A value "near" 0xfffffffffff0, the write fault's 48-bit address: bits
 * 32..47 all set (in the top 4 GiB of the 48-bit space, also when the
 * value is sign-extended to 64 bits).
 */
static bool
pvr_volcanic_diag_frag_high(uint64_t v)
{
   return ((v >> 32) & 0xffffULL) == 0xffffULL;
}

static bool
pvr_volcanic_diag_frag_odd(const struct pvr_volcanic_kmd_frag_stream_info *f,
                           uint32_t draw_count)
{
   if (draw_count && (!f->isp_scissor_base.addr || !f->isp_dbias_base.addr))
      return true;
   if (f->isp_zlsctl && !f->isp_zload_store_base.addr)
      return true;
   const uint64_t addrs[] = {
      f->isp_scissor_base.addr, f->isp_dbias_base.addr,
      f->isp_oclqry_base.addr, f->isp_zload_store_base.addr,
      f->isp_stencil_load_store_base.addr,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(addrs); i++)
      if (pvr_volcanic_diag_frag_high(addrs[i]))
         return true;
   for (unsigned i = 0; i < 8U; i++)
      for (unsigned j = 0; j < 3U; j++)
         if (pvr_volcanic_diag_frag_high(f->pbe_word[i][j]))
            return true;
   for (unsigned j = 0; j < 3U; j++)
      if (pvr_volcanic_diag_frag_high(f->pds_bgnd[j]) ||
          pvr_volcanic_diag_frag_high(f->pds_pr_bgnd[j]))
         return true;
   return false;
}

static bool
pvr_volcanic_diag_frag(void)
{
   struct pvr_volcanic_diag_frag_state *st = &pvr_volcanic_diag_frag_state;
   if (st->on >= 0)
      return st->on;
   simple_mtx_lock(&st->mtx);
   if (st->on < 0) {
      bool on = debug_get_bool_option("RANGO_DIAG_FRAG", false) ||
                access("/run/rango-diag/frag", F_OK) == 0;
      if (on) {
         char path[64];
         snprintf(path, sizeof(path), "/run/rango-diag/frag-%d.log", (int)getpid());
         st->out = fopen(path, "a");
         if (!st->out)
            st->out = stderr;
         setvbuf(st->out, NULL, _IOLBF, 0);
         st->full = debug_get_num_option("RANGO_DIAG_FRAG_FULL", 200);
         st->max_lines = debug_get_num_option("RANGO_DIAG_FRAG_MAX_LINES", 20000);
      }
      st->on = on;
   }
   simple_mtx_unlock(&st->mtx);
   return st->on;
}

static void
pvr_volcanic_diag_zls_log(struct pvr_volcanic_diag_frag_state *st, uint64_t job,
                          const struct pvr_volcanic_sub_cmd *sub,
                          const struct pvr_volcanic_kmd_frag_stream_info *f,
                          uint64_t zlsctl_before,
                          const uint8_t *stream, uint32_t stream_len);

static uint64_t
pvr_volcanic_diag_bo_va(const struct pvr_bo *bo)
{
   return bo && bo->vma ? bo->vma->dev_addr.addr : 0U;
}

static uint64_t
pvr_volcanic_diag_bo_size(const struct pvr_bo *bo)
{
   return bo && bo->vma ? bo->vma->size : 0U;
}

/* One line per RT dataset event (create, cache hit or miss, submit,
 * destroy) with the dataset's identity and the device addresses of its
 * buffers, so that a fault address can be placed in or outside them and
 * each fragment job tied to the dataset it ran on. Part of the
 * fragment-job log: written only when that log is on.
 */
void
pvr_volcanic_diag_rt(const char *event, int64_t job,
                     const struct pvr_rt_dataset *rt)
{
   if (!pvr_volcanic_diag_frag() || !rt)
      return;
   struct pvr_volcanic_diag_frag_state *st = &pvr_volcanic_diag_frag_state;
   simple_mtx_lock(&st->mtx);
   if (st->lines + 1U > st->max_lines) {
      simple_mtx_unlock(&st->mtx);
      return;
   }
   const struct pvr_free_list *lfl = rt->local_free_list;
   const struct pvr_free_list *gfl = rt->global_free_list;
   fprintf(st->out, "rango-diag: rt pid=%d %s job=%" PRId64 " rt=%p wh=%ux%u"
           " samples=%u layers=%u ref=%d idx=%u ws=%p"
           " tpc=0x%" PRIx64 "+0x%" PRIx64 " vheap_rtc=0x%" PRIx64 "+0x%" PRIx64
           " rgn=0x%" PRIx64 "+0x%" PRIx64 " rgn_stride=0x%" PRIx64
           " mta=0x%" PRIx64 "+0x%" PRIx64 " mlist=0x%" PRIx64 "+0x%" PRIx64
           " rgn0=0x%" PRIx64 " rgn1=0x%" PRIx64
           " lfl=0x%" PRIx64 "+0x%" PRIx64 " gfl=0x%" PRIx64 "+0x%" PRIx64 "\n",
           (int)getpid(), event, job, (const void *)rt, rt->width, rt->height,
           rt->samples, rt->layers, p_atomic_read(&rt->ref_count),
           (unsigned)rt->rt_data_idx, (const void *)rt->ws_rt_dataset,
           pvr_volcanic_diag_bo_va(rt->tpc_bo), pvr_volcanic_diag_bo_size(rt->tpc_bo),
           pvr_volcanic_diag_bo_va(rt->vheap_rtc_bo), pvr_volcanic_diag_bo_size(rt->vheap_rtc_bo),
           pvr_volcanic_diag_bo_va(rt->rgn_headers_bo), pvr_volcanic_diag_bo_size(rt->rgn_headers_bo),
           rt->rgn_headers_stride,
           pvr_volcanic_diag_bo_va(rt->mta_bo), pvr_volcanic_diag_bo_size(rt->mta_bo),
           pvr_volcanic_diag_bo_va(rt->mlist_bo), pvr_volcanic_diag_bo_size(rt->mlist_bo),
           rt->rt_datas[0].rgn_headers_dev_addr.addr, rt->rt_datas[1].rgn_headers_dev_addr.addr,
           lfl ? pvr_volcanic_diag_bo_va(lfl->bo) : 0U, lfl ? lfl->size : 0U,
           gfl ? pvr_volcanic_diag_bo_va(gfl->bo) : 0U, gfl ? gfl->size : 0U);
   st->lines++;
   simple_mtx_unlock(&st->mtx);
}

/* RANGO_DIAG_RT_NOCACHE=1 or the file /run/rango-diag/rt-nocache: every
 * render pass gets a dataset of its own instead of the device cache's
 * (read once per process).
 */
bool
pvr_volcanic_diag_rt_nocache(void)
{
   static int nocache = -1;
   if (nocache < 0)
      nocache = debug_get_bool_option("RANGO_DIAG_RT_NOCACHE", false) ||
                access("/run/rango-diag/rt-nocache", F_OK) == 0;
   return nocache;
}

static void
pvr_volcanic_diag_frag_log(const struct pvr_volcanic_kmd_frag_stream_info *f,
                           uint32_t draw_count,
                           const struct pvr_volcanic_sub_cmd *sub,
                           uint64_t zlsctl_before,
                           const uint8_t *stream, uint32_t stream_len)
{
   struct pvr_volcanic_diag_frag_state *st = &pvr_volcanic_diag_frag_state;
   simple_mtx_lock(&st->mtx);
   const uint64_t job = st->jobs++;
   const bool odd = pvr_volcanic_diag_frag_odd(f, draw_count);
   const bool zstore =
      (zlsctl_before & (DIAG_ZLSCTL_ZSTOREEN | DIAG_ZLSCTL_SSTOREEN)) != 0;
   if ((job >= st->full && !odd && !zstore) || st->lines + 9U > st->max_lines) {
      st->suppressed++;
      if ((st->suppressed % 10000U) == 0 && st->lines < st->max_lines) {
         fprintf(st->out, "rango-diag: frag pid=%d jobs=%" PRIu64
                 " suppressed=%" PRIu64 "\n", (int)getpid(), st->jobs,
                 st->suppressed);
         st->lines++;
      }
      simple_mtx_unlock(&st->mtx);
      return;
   }
   fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 "%s%s draws=%u"
           " scissor=0x%" PRIx64 " dbias=0x%" PRIx64 " oclqry=0x%" PRIx64
           " zlsctl=0x%" PRIx64 " zls=0x%" PRIx64 " sls=0x%" PRIx64
           " eot_pds=0x%" PRIx32 " pixout=0x%" PRIx32 "\n",
           (int)getpid(), job, odd ? " ODD" : "", zstore ? " ZSTORE" : "", draw_count,
           f->isp_scissor_base.addr, f->isp_dbias_base.addr,
           f->isp_oclqry_base.addr, (uint64_t)f->isp_zlsctl,
           f->isp_zload_store_base.addr, f->isp_stencil_load_store_base.addr,
           f->event_pixel_pds_data, f->usc_pixel_output_ctrl);
   for (unsigned i = 0; i < 2U; i++)
      fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 " pbe%u 0x%016"
              PRIx64 " 0x%016" PRIx64 " 0x%016" PRIx64 "\n", (int)getpid(),
              job, i, f->pbe_word[i][0], f->pbe_word[i][1], f->pbe_word[i][2]);
   fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 " bgnd 0x%016"
           PRIx64 " 0x%016" PRIx64 " 0x%016" PRIx64 " pr 0x%016" PRIx64
           " 0x%016" PRIx64 " 0x%016" PRIx64 "\n", (int)getpid(), job,
           f->pds_bgnd[0], f->pds_bgnd[1], f->pds_bgnd[2], f->pds_pr_bgnd[0],
           f->pds_pr_bgnd[1], f->pds_pr_bgnd[2]);
   st->lines += 4U;
   pvr_volcanic_diag_zls_log(st, job, sub, f, zlsctl_before, stream, stream_len);
   simple_mtx_unlock(&st->mtx);
}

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

static void
pvr_volcanic_diag_view_log(struct pvr_volcanic_diag_frag_state *st,
                           uint64_t job, const char *name,
                           const struct pvr_image_view *view,
                           VkImageAspectFlags aspect)
{
   if (!view) {
      fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 " %s none\n",
              (int)getpid(), job, name);
      return;
   }
   const struct pvr_image *image = pvr_image_view_get_image(view);
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   const VkImageSubresource res = {
      .aspectMask = aspect,
      .mipLevel = view->vk.base_mip_level,
      .arrayLayer = view->vk.base_array_layer,
   };
   VkSubresourceLayout layout = { 0 };
   pvr_get_image_subresource_layout(image, &res, &layout);
   fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 " %s viewfmt=%d"
           " imgfmt=%d type=%d mip=%u layer=%u+%u img=0x%" PRIx64
           " memlayout=%d extent=%ux%u phys=%ux%u samples=%u usage=0x%x"
           " off=0x%" PRIx64 " row=%" PRIu64 " array=%" PRIu64
           " size=0x%" PRIx64 " lsize=0x%" PRIx64 "\n",
           (int)getpid(), job, name, (int)view->vk.format,
           (int)image->vk.format, (int)view->vk.view_type,
           view->vk.base_mip_level, view->vk.base_array_layer,
           view->vk.layer_count, image->dev_addr.addr, (int)image->memlayout,
           image->vk.extent.width, image->vk.extent.height,
           plane->physical_extent.width, plane->physical_extent.height,
           (unsigned)image->vk.samples, (unsigned)image->vk.usage,
           (uint64_t)layout.offset, (uint64_t)layout.rowPitch,
           (uint64_t)layout.arrayPitch, (uint64_t)plane->size,
           (uint64_t)plane->layer_size);
}

/* Called with st->mtx held, for a job that is logged */
static void
pvr_volcanic_diag_zls_log(struct pvr_volcanic_diag_frag_state *st, uint64_t job,
                          const struct pvr_volcanic_sub_cmd *sub,
                          const struct pvr_volcanic_kmd_frag_stream_info *f,
                          uint64_t zlsctl_before,
                          const uint8_t *stream, uint32_t stream_len)
{
   const uint64_t c = f->isp_zlsctl;
   fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 " zls ctl=0x%"
           PRIx64 " before=0x%" PRIx64 " zformat=%u zload=%u zstore=%u"
           " sload=%u sstore=%u zres=%u sres=%u zfbc=%u sfbc=%u words=%u"
           " w0=0x%016" PRIx64 " w1=0x%016" PRIx64 " w2=0x%016" PRIx64
           " zbase=0x%" PRIx64 " sbase=0x%" PRIx64 " zstride=0x%x"
           " sstride=0x%x bgdepth=0x%x bgvals=0x%x\n",
           (int)getpid(), job, c, zlsctl_before, (unsigned)((c >> 17) & 3U),
           (unsigned)((c >> 9) & 1U), (unsigned)((c >> 13) & 1U),
           (unsigned)((c >> 8) & 1U), (unsigned)((c >> 12) & 1U),
           (unsigned)((c >> 19) & 3U), (unsigned)((c >> 24) & 3U),
           (unsigned)((c >> 22) & 1U), (unsigned)((c >> 23) & 1U),
           (unsigned)f->has_zls_words, f->zls_words[0], f->zls_words[1],
           f->zls_words[2], f->isp_zload_store_base.addr,
           f->isp_stencil_load_store_base.addr, f->zls_stride, f->sls_stride,
           (unsigned)f->isp_bgobjdepth, (unsigned)f->isp_bgobjvals);
   fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 " ds aspects=0x%x"
           " load=0x%x store=0x%x same_view=%d mvr=%d spm_color_store=%d"
           " samples=%u area=%d,%d+%ux%u fb=%ux%u rt_layers=%u\n",
           (int)getpid(), job, (unsigned)sub->ds_aspects,
           (unsigned)sub->ds_load, (unsigned)sub->ds_store,
           sub->depth_view == sub->stencil_view, sub->ds_multiview_or_resolve,
           sub->spm_color_store, (unsigned)sub->samples,
           sub->render_area.offset.x, sub->render_area.offset.y,
           sub->render_area.extent.width, sub->render_area.extent.height,
           sub->fb_width, sub->fb_height,
           sub->rt_dataset ? sub->rt_dataset->layers : 0U);
   pvr_volcanic_diag_view_log(st, job, "depth", sub->depth_view,
                              VK_IMAGE_ASPECT_DEPTH_BIT);
   pvr_volcanic_diag_view_log(st, job, "stencil", sub->stencil_view,
                              VK_IMAGE_ASPECT_STENCIL_BIT);
   fprintf(st->out, "rango-diag: frag pid=%d job=%" PRIu64 " stream len=%u:",
           (int)getpid(), job, stream_len);
   for (uint32_t i = 0; i + 4U <= stream_len; i += 4U) {
      uint32_t dw;
      memcpy(&dw, stream + i, sizeof(dw));
      fprintf(st->out, " %08x", dw);
   }
   fprintf(st->out, "\n");
   st->lines += 5U;
}

/* CP4A SetupZLSState reads physical allocation dimensions for WORD0,
 * the render rectangle for WORD1, and linear row pitch in pixels for WORD2.
 * This stream describes a shared, uncompressed, single-sample D24S8 image.
 */
static bool
pack_d24s8(const struct pvr_volcanic_sub_cmd *sub,
           struct pvr_volcanic_kmd_frag_stream_info *frag)
{
   const struct pvr_image_view *view = sub->depth_view;
   if (!sub->spm_color_store || !view ||
       view != sub->stencil_view || sub->ds_multiview_or_resolve ||
       view->vk.format != VK_FORMAT_D24_UNORM_S8_UINT ||
       view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D || view->vk.base_mip_level ||
       view->vk.layer_count != 1 || sub->rt_dataset->layers != 1 ||
       sub->samples != VK_SAMPLE_COUNT_1_BIT)
      return false;

   const struct pvr_image *image = pvr_image_view_get_image(view);
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   if (image->vk.format != view->vk.format || image->memlayout != PVR_MEMLAYOUT_LINEAR)
      return false;
   const VkImageSubresource resource = {
      .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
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
       !layout.rowPitch || layout.rowPitch % 4 || layout.rowPitch / 4 > UINT16_MAX ||
       !layout.arrayPitch || layout.arrayPitch > UINT32_MAX)
      return false;

   /* D24S8 interleaves both aspects in one image. CP4A SetupZLSState
    * (0xa3bc4..0xa3bf4, 0xa3f48ff) never stores one aspect alone: once
    * either is stored it stores both, and loads each aspect the pass does
    * not clear, so the store writes back what was there. On Rango a depth
    * store without the stencil store faulted on a write outside the image.
    */
   VkImageAspectFlags load = sub->ds_load;
   VkImageAspectFlags store = 0;
   if (sub->ds_store) {
      store = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      if (!sub->depth_clear)
         load |= VK_IMAGE_ASPECT_DEPTH_BIT;
      if (!sub->stencil_clear)
         load |= VK_IMAGE_ASPECT_STENCIL_BIT;
   }
   const struct pvr_volcanic_zls_v2_info info = {
      .zformat = 1,
      .zloaden = load & VK_IMAGE_ASPECT_DEPTH_BIT,
      .sloaden = load & VK_IMAGE_ASPECT_STENCIL_BIT,
      .zstoreen = store & VK_IMAGE_ASPECT_DEPTH_BIT,
      .sstoreen = store & VK_IMAGE_ASPECT_STENCIL_BIT,
      /* SetupZLSState uses floor(log2) of each physical allocation axis. */
      .size_x_log2 = util_logbase2(plane->physical_extent.width),
      .size_y_log2 = util_logbase2(plane->physical_extent.height),
      .min_x = area->offset.x, .max_x = x_end,
      .min_y = area->offset.y, .max_y = y_end,
      .stride_pixels = layout.rowPitch / 4,
   };
   uint32_t ctl;
   pvr_volcanic_pack_cr_zls_v2(&info, &ctl, frag->zls_words);
   /* SetupZLSState 0xa3d64..0xa3da4: NaN and negatives map to zero;
    * the clamped binary32 input is promoted before rounding to D24.
    * This store is independent of ZSTORE. Multiplication is exact in
    * binary64 (two 24-bit significands).
    */
   const float depth = sub->depth_clear_value;
   frag->isp_bgobjdepth = sub->depth_clear && depth > 0.0f
                             ? (uint32_t)((double)MIN2(depth, 1.0f) * 16777215.0 + 0.5)
                             : 0;
   /* CP4A copies the stencil clear byte independently of ENABLEBGTAG.
    * Only the stencil CLEAR load op supplies this value. */
   frag->isp_bgobjvals |= sub->stencil_clear_value;
   frag->has_zls_words = true;
   frag->isp_zlsctl = ctl;
   frag->isp_zload_store_base.addr = base;
   frag->isp_stencil_load_store_base = frag->isp_zload_store_base;
   frag->zls_stride = layout.arrayPitch;
   frag->sls_stride = layout.arrayPitch;
   return true;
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
      sub_cmd->spm_color_store || sub_cmd->color_clear_mask || sub_cmd->color_load_mask;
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
      .isp_aa = 0U,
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

   if (dev_info->quirks.has_laguna_d24s8 && sub_cmd->ds_aspects &&
       !pack_d24s8(sub_cmd, &frag_info))
      return vk_device_set_lost(&device->vk, "Unsupported Laguna depth/stencil attachment layout");
   /* Diagnostic only (rango-diag, see the frag log above) */
   const uint64_t diag_zlsctl_before = frag_info.isp_zlsctl;
   const uint64_t diag_no_store = pvr_volcanic_diag_no_zls_store();
   if (diag_no_store)
      frag_info.isp_zlsctl &= ~diag_no_store;
   submit_info.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
      dev_info,
      &frag_info,
      submit_info.fragment.fw_stream,
      sizeof(submit_info.fragment.fw_stream));
   if (!submit_info.fragment.fw_stream_len)
      return vk_errorf(device, VK_ERROR_UNKNOWN, "Volcanic fragment stream exceeds capacity");

   if (pvr_volcanic_diag_frag())
      pvr_volcanic_diag_frag_log(&frag_info, sub_cmd->draw_count, sub_cmd,
                                 diag_zlsctl_before,
                                 submit_info.fragment.fw_stream,
                                 submit_info.fragment.fw_stream_len);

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
   pvr_volcanic_diag_rt("submit",
                        (int64_t)p_atomic_read(&pvr_volcanic_diag_frag_state.jobs) - 1,
                        rt_dataset);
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
                     sub_cmd->depth_clear || sub_cmd->stencil_clear)) {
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
