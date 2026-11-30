/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_PRIVATE_H
#define PVR_VOLCANIC_PRIVATE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pco/pco.h"
#include "pco/pco_data.h"
#include "pvr_bo.h"
#include "pvr_common.h"
#include "pvr_csb.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_macros.h"
#include "pvr_types.h"
#include "pvr_winsys.h"
#include "util/list.h"
#include "vk_command_buffer.h"
#include "vk_object.h"
#include "vk_pipeline_layout.h"

struct pvr_volcanic_compute_ctx {
   struct pvr_device *device;
   struct pvr_winsys_compute_ctx *ws_ctx;
   struct pvr_bo *context_state_bo;
};

struct pvr_volcanic_render_ctx {
   struct pvr_device *device;
   struct pvr_winsys_render_ctx *ws_ctx;
   struct pvr_bo *vdm_callstack_bo;
   struct pvr_bo *vdm_state_bo;
   struct pvr_bo *geom_state_bo;
};

struct pvr_volcanic_transfer_ctx {
   struct pvr_device *device;
   struct pvr_winsys_transfer_ctx *ws_ctx;
};

struct pvr_volcanic_pipeline {
   struct vk_object_base base;
   enum pvr_pipeline_type type;
   struct vk_pipeline_layout *layout;
   VkPipelineCreateFlags2KHR pipeline_flags;

   struct pco_target_info target_info;
   bool binary_encoded;

   union {
      struct {
         uint32_t workgroup_size[PVR_WORKGROUP_DIMENSIONS];
         uint32_t subgroup_size;
         uint32_t max_instances;
         uint32_t shared_size;
         uint32_t nir_instr_count;

         struct pvr_suballoc_bo *shader_bo;
         struct pvr_pds_upload pds_primary;
         uint32_t pds_primary_data_size_dw;
         uint32_t pds_primary_temps;

         uint32_t usc_temps;
         uint32_t usc_vtxins;
         uint32_t usc_coeffs;
         uint32_t usc_shareds;
         uint32_t entry_offset;
         bool has_workgroup_id;
         bool global_shmem;
         bool uses_barriers;
         uint32_t global_shmem_sh_start;

         uint32_t desc_set_used_mask;
         pco_range desc_set_ranges[PVR_MAX_DESCRIPTOR_SETS];
         pco_range push_consts_range;
         pco_range num_workgroups_range;
         uint32_t const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
         uint32_t const_pool_count;
         uint32_t const_pool_sh_start;

         uint8_t *binary_copy;
         uint32_t binary_size;
         char *nir_str;
      } compute;
      struct {
         uint32_t stage_mask;
         uint32_t vs_nir_instr_count;
         uint32_t fs_nir_instr_count;
         uint32_t color_attachment_count;
         VkFormat color_formats[8];

         VkPrimitiveTopology topology;
         VkCullModeFlags cull_mode;
         VkFrontFace front_face;
         bool depth_bias_enable;
         bool depth_write_enable;
         VkCompareOp depth_compare_op;
         bool has_static_viewport;
         VkViewport static_viewport;
         bool has_static_scissor;
         VkRect2D static_scissor;

         struct pvr_suballoc_bo *vs_shader_bo;
         struct pvr_suballoc_bo *fs_shader_bo;
         uint8_t *vs_binary_copy;
         uint32_t vs_binary_size;
         uint8_t *fs_binary_copy;
         uint32_t fs_binary_size;
         char *vs_nir_str;
         char *fs_nir_str;
      } graphics;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_volcanic_pipeline,
                               base,
                               VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

struct pvr_volcanic_render_pass {
   struct vk_object_base base;
   uint32_t attachment_count;
   VkFormat *attachment_formats;
   uint32_t subpass_count;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_volcanic_render_pass,
                               base,
                               VkRenderPass,
                               VK_OBJECT_TYPE_RENDER_PASS)

struct pvr_volcanic_framebuffer {
   struct vk_object_base base;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t attachment_count;
   struct pvr_image_view **attachments;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_volcanic_framebuffer,
                               base,
                               VkFramebuffer,
                               VK_OBJECT_TYPE_FRAMEBUFFER)

enum pvr_volcanic_cdm_bisect_mode {
   PVR_VOLCANIC_CDM_BISECT_FULL = 0,
   PVR_VOLCANIC_CDM_BISECT_TERM_ONLY,
   PVR_VOLCANIC_CDM_BISECT_TERM_FW,
   PVR_VOLCANIC_CDM_BISECT_TERM_8000,
   PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY,
   PVR_VOLCANIC_CDM_BISECT_NOP_PDS,
   PVR_VOLCANIC_CDM_BISECT_NOP_USC,
   PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6,
   PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI0,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI1,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI2,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI3,
   PVR_VOLCANIC_CDM_BISECT_DUMP_CF0,
   PVR_VOLCANIC_CDM_BISECT_DUMP_CF1,
   PVR_VOLCANIC_CDM_BISECT_DUMP_SH0,
   PVR_VOLCANIC_CDM_BISECT_DUMP_CS0,
   PVR_VOLCANIC_CDM_BISECT_FULL_8000,
};

static inline enum pvr_volcanic_cdm_bisect_mode
pvr_volcanic_get_cdm_bisect_mode(void)
{
   const char *env = getenv("PVR_VOLCANIC_CDM_BISECT");
   if (!env || !env[0] || strcmp(env, "full") == 0)
      return PVR_VOLCANIC_CDM_BISECT_FULL;
   if (strcmp(env, "term_only") == 0)
      return PVR_VOLCANIC_CDM_BISECT_TERM_ONLY;
   if (strcmp(env, "term_fw") == 0)
      return PVR_VOLCANIC_CDM_BISECT_TERM_FW;
   if (strcmp(env, "term_8000") == 0)
      return PVR_VOLCANIC_CDM_BISECT_TERM_8000;
   if (strcmp(env, "shload_only") == 0)
      return PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY;
   if (strcmp(env, "nop_pds") == 0)
      return PVR_VOLCANIC_CDM_BISECT_NOP_PDS;
   if (strcmp(env, "nop_usc") == 0)
      return PVR_VOLCANIC_CDM_BISECT_NOP_USC;
   if (strcmp(env, "nop_usc_t6") == 0)
      return PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6;
   if (strcmp(env, "min_dma_st") == 0)
      return PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST;
   if (strcmp(env, "dump_vi0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI0;
   if (strcmp(env, "dump_vi1") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI1;
   if (strcmp(env, "dump_vi2") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI2;
   if (strcmp(env, "dump_vi3") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI3;
   if (strcmp(env, "dump_cf0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_CF0;
   if (strcmp(env, "dump_cf1") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_CF1;
   if (strcmp(env, "dump_sh0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_SH0;
   if (strcmp(env, "dump_cs0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_CS0;
   if (strcmp(env, "full_8000") == 0)
      return PVR_VOLCANIC_CDM_BISECT_FULL_8000;
   return PVR_VOLCANIC_CDM_BISECT_FULL;
}

static inline const char *
pvr_volcanic_cdm_bisect_mode_name(enum pvr_volcanic_cdm_bisect_mode mode)
{
   switch (mode) {
   case PVR_VOLCANIC_CDM_BISECT_TERM_ONLY:
      return "term_only";
   case PVR_VOLCANIC_CDM_BISECT_TERM_FW:
      return "term_fw";
   case PVR_VOLCANIC_CDM_BISECT_TERM_8000:
      return "term_8000";
   case PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY:
      return "shload_only";
   case PVR_VOLCANIC_CDM_BISECT_NOP_PDS:
      return "nop_pds";
   case PVR_VOLCANIC_CDM_BISECT_NOP_USC:
      return "nop_usc";
   case PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6:
      return "nop_usc_t6";
   case PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST:
      return "min_dma_st";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI0:
      return "dump_vi0";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI1:
      return "dump_vi1";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI2:
      return "dump_vi2";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI3:
      return "dump_vi3";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_CF0:
      return "dump_cf0";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_CF1:
      return "dump_cf1";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_SH0:
      return "dump_sh0";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_CS0:
      return "dump_cs0";
   case PVR_VOLCANIC_CDM_BISECT_FULL_8000:
      return "full_8000";
   case PVR_VOLCANIC_CDM_BISECT_FULL:
   default:
      return "full";
   }
}

static inline uint32_t
pvr_volcanic_get_min_vtxins(void)
{
   const char *env = getenv("PVR_VOLCANIC_MIN_VTXINS");
   if (!env || !env[0])
      return 0U;
   char *endp = NULL;
   unsigned long val = strtoul(env, &endp, 0);
   if (endp == env || *endp != '\0')
      return 0U;
   if (val > 128UL)
      val = 128UL;
   return (uint32_t)val;
}

struct pvr_volcanic_sub_cmd {
   struct list_head link;
   enum pvr_sub_cmd_type type;
   struct pvr_csb control_stream;
   uint32_t dispatch_count;
   uint32_t draw_count;
   uint32_t num_shared_regs;
   bool uses_barrier;
   bool last_was_fence;
   bool barrier_pending;
   bool cdm_terminated;

   /* Volcanic event sub-command tracking (CmdSetEvent2/ResetEvent2/WaitEvents2) */
   enum pvr_event_type event_type;
   struct pvr_event *event;
   struct pvr_event **wait_events;
   uint32_t wait_event_count;

   /* Volcanic graphics DCE / PPP / PBE / ISP state tracking */
   struct pvr_bo *dce_handle_bo;
   uint32_t dce_qword_count;
   uint32_t ppp_state_count;
   uint32_t fb_width;
   uint32_t fb_height;
   uint32_t isp_ctl;
   uint32_t isp_xtp_pipe_enable;
   uint32_t pbe_state_words[3];
   uint64_t pbe_reg_words[3];
};

struct pvr_volcanic_upload_chunk {
   struct pvr_suballoc_bo *bo;
   uint32_t next_offset;
};

struct pvr_volcanic_cmd_buffer {
   struct vk_command_buffer vk;
   struct pvr_device *device;

   VkCommandBufferUsageFlags usage_flags;
   VkResult status;

   struct list_head sub_cmds;
   struct list_head bo_list;
   struct list_head suballoc_bo_list;
   struct pvr_volcanic_upload_chunk shared_regs_upload;
   struct pvr_volcanic_upload_chunk shared_pds_upload;
   /* Immutable shared-load PDS code for one or two DOUTD packets. */
   uint32_t shared_load_code_offsets[2];

   struct pvr_volcanic_sub_cmd *current_sub_cmd;
   const struct pvr_volcanic_pipeline *compute_pipeline;
   const struct pvr_volcanic_pipeline *gfx_pipeline;
   const struct pvr_volcanic_render_pass *render_pass;
   const struct pvr_volcanic_framebuffer *framebuffer;
   bool in_render_pass;

   const struct pvr_descriptor_set *compute_desc_sets[PVR_MAX_DESCRIPTOR_SETS];
   const struct pvr_descriptor_set *gfx_desc_sets[PVR_MAX_DESCRIPTOR_SETS];

   VkViewport viewport;
   bool viewport_set;
   VkRect2D scissor;
   bool scissor_set;

   pvr_dev_addr_t index_buffer_va;
   uint32_t index_buffer_size;
   uint32_t index_type;

   uint8_t push_constants[PVR_MAX_PUSH_CONSTANTS_SIZE];
   uint32_t push_constants_size;
};

VK_DEFINE_HANDLE_CASTS(pvr_volcanic_cmd_buffer,
                       vk.base,
                       VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

VkResult pvr_volcanic_queues_create(struct pvr_device *device,
                                    const VkDeviceCreateInfo *pCreateInfo);
void pvr_volcanic_queues_destroy(struct pvr_device *device);

VkResult pvr_volcanic_compute_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_compute_ctx **ctx_out);
void pvr_volcanic_compute_ctx_destroy(struct pvr_volcanic_compute_ctx *ctx);

VkResult pvr_volcanic_render_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_render_ctx **ctx_out);
void pvr_volcanic_render_ctx_destroy(struct pvr_volcanic_render_ctx *ctx);

VkResult pvr_volcanic_transfer_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_transfer_ctx **ctx_out);
void pvr_volcanic_transfer_ctx_destroy(struct pvr_volcanic_transfer_ctx *ctx);

#endif /* PVR_VOLCANIC_PRIVATE_H */
