/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pds/pvr_pds.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_log.h"

static bool pvr_volcanic_csb_buffer_extend(struct pvr_csb *csb)
{
   const uint32_t stream_link_space =
      PVR_DW_TO_BYTES(pvr_cmd_length(CDMCTRL_STREAM_LINK0) +
                      pvr_cmd_length(CDMCTRL_STREAM_LINK1));
   const uint32_t stream_reserved_space =
      stream_link_space + VOLCANIC_CDMCTRL_GUARD_SIZE_DEFAULT;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&csb->device->pdevice->dev_info);
   size_t current_state_update_size = 0;
   struct pvr_bo *pvr_bo;
   VkResult result;

   result = pvr_bo_alloc(csb->device,
                         csb->device->heaps.general_heap,
                         PVR_CMD_BUFFER_CSB_BO_SIZE,
                         cache_line_size,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &pvr_bo);
   if (result != VK_SUCCESS) {
      vk_error(csb->device, result);
      csb->status = result;
      return false;
   }

   if (csb->pvr_bo) {
      void *new_buffer = pvr_bo->bo->map;

      if (csb->relocation_mark && csb->next >= csb->relocation_mark) {
         current_state_update_size =
            (uint8_t *)csb->next - (uint8_t *)csb->relocation_mark;
         memcpy(new_buffer, csb->relocation_mark, current_state_update_size);
         csb->next = csb->relocation_mark;
      }

#if MESA_DEBUG
      if (csb->relocation_mark_status == PVR_CSB_RELOCATION_MARK_SET)
         csb->relocation_mark_status = PVR_CSB_RELOCATION_MARK_SET_AND_CONSUMED;
#endif

      csb->end = (uint8_t *)csb->end + stream_link_space;
      assert((uint8_t *)csb->next + stream_link_space <= (uint8_t *)csb->end);

      if (csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE) {
         uint32_t link_dwords[2];
         pvr_volcanic_pack_cdm_stream_link(pvr_bo->vma->dev_addr, link_dwords);
         memcpy(csb->next, link_dwords, sizeof(link_dwords));
         csb->next = (uint8_t *)csb->next + sizeof(link_dwords);
      } else {
         /* Volcanic DCE component streams are linked via the resident Handle
          * Buffer rather than inline VDMCTRL_STREAM_LINK words.
          */
         uint64_t barrier = pvr_volcanic_pack_dce_barrier();
         memcpy(csb->next, &barrier, sizeof(barrier));
         csb->next = (uint8_t *)csb->next + sizeof(barrier);
      }
   }

   csb->pvr_bo = pvr_bo;
   csb->start = pvr_bo->bo->map;
   csb->end = (uint8_t *)csb->start + pvr_bo->bo->size - stream_reserved_space;
   csb->next = (uint8_t *)csb->start + current_state_update_size;

   list_addtail(&pvr_bo->link, &csb->pvr_bo_list);

   return true;
}

void *PVR_PER_ARCH(csb_alloc_dwords)(struct pvr_csb *csb, uint32_t num_dwords)
{
   const uint32_t required_space = PVR_DW_TO_BYTES(num_dwords);
   void *p;

   if (csb->status != VK_SUCCESS)
      return NULL;

   if (csb->stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED) {
      p = util_dynarray_grow_bytes(&csb->deferred_cs_mem, 1, required_space);
      if (!p)
         csb->status = vk_error(csb->device, VK_ERROR_OUT_OF_HOST_MEMORY);

      return p;
   }

   if ((uint8_t *)csb->next + required_space > (uint8_t *)csb->end) {
      if (!pvr_volcanic_csb_buffer_extend(csb))
         return NULL;
   }

   p = csb->next;
   csb->next = (uint8_t *)csb->next + required_space;
   assert(csb->next <= csb->end);

   return p;
}

VkResult PVR_PER_ARCH(csb_copy)(struct pvr_csb *csb_dst,
                                struct pvr_csb *csb_src)
{
   const uint32_t size = csb_src->deferred_cs_mem.size;
   void *dst;

   if (size == 0U)
      return VK_SUCCESS;

   dst = PVR_PER_ARCH(csb_alloc_dwords)(csb_dst, size / sizeof(uint32_t));
   if (!dst)
      return csb_dst->status;

   memcpy(dst, csb_src->deferred_cs_mem.data, size);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(csb_emit_link)(struct pvr_csb *csb,
                                 pvr_dev_addr_t addr,
                                 bool ret)
{
   assert(csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE && !ret);

   pvr_csb_set_relocation_mark(csb);

   pvr_csb_emit (csb, CDMCTRL_STREAM_LINK0, link) {
      link.link_addrmsb = addr;
   }

   pvr_csb_emit (csb, CDMCTRL_STREAM_LINK1, link) {
      link.link_addrlsb = addr;
   }

   pvr_csb_clear_relocation_mark(csb);
}

VkResult PVR_PER_ARCH(csb_emit_return)(struct pvr_csb *csb)
{
   /* Volcanic DCE links secondary streams via the resident Handle Buffer; no
    * inline return opcode is emitted inside component streams.
    */
   return pvr_csb_get_status(csb);
}

VkResult PVR_PER_ARCH(csb_emit_terminate)(struct pvr_csb *csb)
{
   if (csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE) {
      const struct pvr_pds_upload *fence =
         &csb->device->pds_compute_fence_program;

      /* On Volcanic DXT-48-1536, block_type=2 (0x80000000) is STREAM_RETURN
       * (pops from CDM Stack State CR 0x0598), NOT STREAM_TERMINATE. Primary
       * CDM streams emit a non-terminating PDS fence block (block_type=3,
       * event_object_present=0, usc_common_shared=0) immediately followed by
       * an 8-dword COMPUTE_KERNEL_EXT (block_type=3) + BIT(28)
       * dealloc-fence-and-terminate block.
       */
      assert(fence->pvr_bo != NULL);

      const pvr_dev_addr_t fence_data = PVR_DEV_ADDR(fence->data_offset);
      const pvr_dev_addr_t fence_code = PVR_DEV_ADDR(fence->code_offset);
      const uint32_t fence_data_chunks = DIV_ROUND_UP(fence->data_size, 4U);
      const enum pvr_volcanic_cdm_bisect_mode bisect =
         pvr_volcanic_get_cdm_bisect_mode();
      const bool append_8000 =
         (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_8000 ||
          bisect == PVR_VOLCANIC_CDM_BISECT_FULL_8000);

      pvr_csb_set_relocation_mark(csb);
      uint32_t *dwords = pvr_arch_csb_alloc_dwords(csb, append_8000 ? 17U : 16U);
      if (dwords) {
         pvr_volcanic_pack_cdm_fence_kernel(fence_data,
                                            fence_code,
                                            fence_data_chunks,
                                            dwords);
         pvr_volcanic_pack_cdm_terminate_kernel(fence_data,
                                                fence_code,
                                                fence_data_chunks,
                                                dwords + 8U);
         if (append_8000)
            dwords[16] = pvr_volcanic_pack_cdm_terminate();
      }
      pvr_csb_clear_relocation_mark(csb);
      return pvr_csb_get_status(csb);
   }

   /* Graphics DCE terminate is emitted via DCE_PPP_STATE_UPDATE(word_count=3)
    * referencing a 3-dword PPP terminate packet in end_sub_cmd.
    */
   uint64_t *qw = pvr_arch_csb_alloc_dwords(csb, 2U);
   if (qw)
      *qw = pvr_volcanic_pack_dce_barrier();

   return pvr_csb_get_status(csb);
}

static struct pvr_bo *pvr_volcanic_cmd_alloc_transient_bo(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   size_t size,
   uint64_t alignment,
   const void *init_data)
{
   struct pvr_bo *bo = NULL;
   VkResult result;

   result = pvr_bo_alloc(cmd_buffer->device,
                         cmd_buffer->device->heaps.general_heap,
                         MAX2(size, 64U),
                         MAX2(alignment, 16U),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &bo);
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return NULL;
   }

   if (init_data && size > 0U)
      memcpy(bo->bo->map, init_data, size);
   else
      memset(bo->bo->map, 0, MAX2(size, 64U));

   list_addtail(&bo->link, &cmd_buffer->bo_list);
   return bo;
}

static void pvr_volcanic_cmd_buffer_reset_state(
   struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   list_for_each_entry_safe (struct pvr_volcanic_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      if (sub_cmd->control_stream.stream_type != PVR_CMD_STREAM_TYPE_INVALID)
         pvr_csb_finish(&sub_cmd->control_stream);
      if (sub_cmd->dce_handle_bo)
         pvr_bo_free(cmd_buffer->device, sub_cmd->dce_handle_bo);
      list_del(&sub_cmd->link);
      vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd);
   }

   list_for_each_entry_safe (struct pvr_bo, pvr_bo, &cmd_buffer->bo_list, link) {
      list_del(&pvr_bo->link);
      pvr_bo_free(cmd_buffer->device, pvr_bo);
   }

   list_for_each_entry_safe (struct pvr_suballoc_bo,
                             suballoc_bo,
                             &cmd_buffer->suballoc_bo_list,
                             link) {
      list_del(&suballoc_bo->link);
      pvr_bo_suballoc_free(suballoc_bo);
   }

   cmd_buffer->current_sub_cmd = NULL;
   cmd_buffer->compute_pipeline = NULL;
   cmd_buffer->gfx_pipeline = NULL;
   cmd_buffer->render_pass = NULL;
   cmd_buffer->framebuffer = NULL;
   cmd_buffer->in_render_pass = false;
   memset(cmd_buffer->compute_desc_sets,
          0,
          sizeof(cmd_buffer->compute_desc_sets));
   memset(cmd_buffer->gfx_desc_sets, 0, sizeof(cmd_buffer->gfx_desc_sets));
   cmd_buffer->viewport_set = false;
   cmd_buffer->scissor_set = false;
   cmd_buffer->index_buffer_va = PVR_DEV_ADDR_INVALID;
   cmd_buffer->index_buffer_size = 0U;
   cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
   cmd_buffer->push_constants_size = 0U;
   cmd_buffer->status = VK_SUCCESS;
}

static void pvr_volcanic_cmd_buffer_reset(struct vk_command_buffer *vk_cmd_buf,
                                          VkCommandBufferResetFlags flags)
{
   struct pvr_volcanic_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buf, struct pvr_volcanic_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd_buffer->vk);
   pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);
   (void)flags;
}

static void pvr_volcanic_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd_buf)
{
   struct pvr_volcanic_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buf, struct pvr_volcanic_cmd_buffer, vk);

   pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);
   vk_command_buffer_finish(&cmd_buffer->vk);
   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer);
}

static const struct vk_command_buffer_ops pvr_volcanic_cmd_buffer_ops = {
   .reset = pvr_volcanic_cmd_buffer_reset,
   .destroy = pvr_volcanic_cmd_buffer_destroy,
};

static VkResult pvr_volcanic_cmd_buffer_end_sub_cmd(
   struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;
   VkResult result = VK_SUCCESS;

   if (!sub_cmd)
      return VK_SUCCESS;

   if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
       !pvr_csb_is_empty(&sub_cmd->control_stream) &&
       !sub_cmd->cdm_terminated) {
      result = pvr_arch_csb_emit_terminate(&sub_cmd->control_stream);
      if (result != VK_SUCCESS)
         cmd_buffer->status = result;
      else
         sub_cmd->cdm_terminated = true;
   } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
              !pvr_csb_is_empty(&sub_cmd->control_stream)) {
      uint32_t term_ppp[3] = { 0 };
      pvr_volcanic_pack_ppp_terminate(MAX2(sub_cmd->fb_width, 1U),
                                      MAX2(sub_cmd->fb_height, 1U),
                                      term_ppp);

      struct pvr_bo *term_bo =
         pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                             sizeof(term_ppp),
                                             16U,
                                             term_ppp);
      if (term_bo) {
         uint64_t *qw = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 2U);
         if (qw) {
            *qw = pvr_volcanic_pack_dce_ppp_state_update(term_bo->vma->dev_addr,
                                                         3U);
            sub_cmd->dce_qword_count++;
         }
      }

      /* Populate top-level Volcanic DCE Handle Buffer entry. */
      const pvr_dev_addr_t stream_addr =
         pvr_csb_get_start_address(&sub_cmd->control_stream);
      uint64_t handle_entry =
         pvr_volcanic_pack_dce_handle_entry(stream_addr,
                                            sub_cmd->dce_qword_count);
      result = pvr_bo_alloc(cmd_buffer->device,
                            cmd_buffer->device->heaps.general_heap,
                            64U,
                            16U,
                            PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                            &sub_cmd->dce_handle_bo);
      if (result == VK_SUCCESS) {
         memcpy(sub_cmd->dce_handle_bo->bo->map,
                &handle_entry,
                sizeof(handle_entry));
      } else {
         cmd_buffer->status = result;
      }
   }

   cmd_buffer->current_sub_cmd = NULL;
   return result;
}

static struct pvr_volcanic_sub_cmd *pvr_volcanic_cmd_buffer_start_sub_cmd(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   enum pvr_sub_cmd_type type)
{
   struct pvr_volcanic_sub_cmd *sub_cmd;

   if (cmd_buffer->current_sub_cmd &&
       cmd_buffer->current_sub_cmd->type == type) {
      return cmd_buffer->current_sub_cmd;
   }

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);

   sub_cmd = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                       sizeof(*sub_cmd),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!sub_cmd) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   sub_cmd->type = type;
   if (type == PVR_SUB_CMD_TYPE_COMPUTE) {
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_COMPUTE,
                   &sub_cmd->control_stream);
   } else if (type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_GRAPHICS,
                   &sub_cmd->control_stream);
   }

   list_addtail(&sub_cmd->link, &cmd_buffer->sub_cmds);
   cmd_buffer->current_sub_cmd = sub_cmd;
   return sub_cmd;
}

VkResult PVR_PER_ARCH(AllocateCommandBuffers)(
   VkDevice _device,
   const VkCommandBufferAllocateInfo *pAllocateInfo,
   VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_command_pool, pool, pAllocateInfo->commandPool);
   VkResult result = VK_SUCCESS;
   uint32_t i;

   for (i = 0; i < pAllocateInfo->commandBufferCount; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer;

      cmd_buffer = vk_zalloc(&pool->alloc,
                             sizeof(*cmd_buffer),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!cmd_buffer) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free;
      }

      result = vk_command_buffer_init(pool,
                                      &cmd_buffer->vk,
                                      &pvr_volcanic_cmd_buffer_ops,
                                      pAllocateInfo->level);
      if (result != VK_SUCCESS) {
         vk_free(&pool->alloc, cmd_buffer);
         goto err_free;
      }

      cmd_buffer->device = device;
      cmd_buffer->status = VK_SUCCESS;
      list_inithead(&cmd_buffer->sub_cmds);
      list_inithead(&cmd_buffer->bo_list);
      list_inithead(&cmd_buffer->suballoc_bo_list);

      pCommandBuffers[i] = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   }

   return VK_SUCCESS;

err_free:
   while (i--) {
      VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, pCommandBuffers[i]);
      pvr_volcanic_cmd_buffer_destroy(&cmd_buffer->vk);
      pCommandBuffers[i] = VK_NULL_HANDLE;
   }

   return result;
}

VkResult PVR_PER_ARCH(BeginCommandBuffer)(
   VkCommandBuffer commandBuffer,
   const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);
   cmd_buffer->usage_flags = pBeginInfo->flags;

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);

   return cmd_buffer->status;
}

void PVR_PER_ARCH(CmdBindPipeline)(VkCommandBuffer commandBuffer,
                                   VkPipelineBindPoint pipelineBindPoint,
                                   VkPipeline _pipeline)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, _pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      cmd_buffer->compute_pipeline = pipeline;
   else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      cmd_buffer->gfx_pipeline = pipeline;
}

void PVR_PER_ARCH(CmdBindDescriptorSets2KHR)(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const struct pvr_descriptor_set **dst_sets = NULL;
   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      dst_sets = cmd_buffer->compute_desc_sets;
   else
      dst_sets = cmd_buffer->gfx_desc_sets;

   for (uint32_t i = 0U; i < pBindDescriptorSetsInfo->descriptorSetCount; i++) {
      uint32_t set_idx = pBindDescriptorSetsInfo->firstSet + i;
      if (set_idx >= PVR_MAX_DESCRIPTOR_SETS)
         continue;
      VK_FROM_HANDLE(pvr_descriptor_set,
                     set,
                     pBindDescriptorSetsInfo->pDescriptorSets[i]);
      dst_sets[set_idx] = set;
   }
}

void PVR_PER_ARCH(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (pPushConstantsInfo->offset + pPushConstantsInfo->size <=
       sizeof(cmd_buffer->push_constants)) {
      memcpy(cmd_buffer->push_constants + pPushConstantsInfo->offset,
             pPushConstantsInfo->pValues,
             pPushConstantsInfo->size);
      cmd_buffer->push_constants_size =
         MAX2(cmd_buffer->push_constants_size,
              pPushConstantsInfo->offset + pPushConstantsInfo->size);
   }
}

void PVR_PER_ARCH(CmdSetViewport)(VkCommandBuffer commandBuffer,
                                  uint32_t firstViewport,
                                  uint32_t viewportCount,
                                  const VkViewport *pViewports)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (firstViewport == 0U && viewportCount > 0U && pViewports) {
      cmd_buffer->viewport = pViewports[0];
      cmd_buffer->viewport_set = true;
   }
}

void PVR_PER_ARCH(CmdSetScissor)(VkCommandBuffer commandBuffer,
                                 uint32_t firstScissor,
                                 uint32_t scissorCount,
                                 const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (firstScissor == 0U && scissorCount > 0U && pScissors) {
      cmd_buffer->scissor = pScissors[0];
      cmd_buffer->scissor_set = true;
   }
}

void PVR_PER_ARCH(CmdBindVertexBuffers2)(VkCommandBuffer commandBuffer,
                                         uint32_t firstBinding,
                                         uint32_t bindingCount,
                                         const VkBuffer *pBuffers,
                                         const VkDeviceSize *pOffsets,
                                         const VkDeviceSize *pSizes,
                                         const VkDeviceSize *pStrides)
{
   (void)commandBuffer;
   (void)firstBinding;
   (void)bindingCount;
   (void)pBuffers;
   (void)pOffsets;
   (void)pSizes;
   (void)pStrides;
}

void PVR_PER_ARCH(CmdBindIndexBuffer2)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer,
                                       VkDeviceSize offset,
                                       VkDeviceSize size,
                                       VkIndexType indexType)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);

   if (!buffer) {
      cmd_buffer->index_buffer_va = PVR_DEV_ADDR_INVALID;
      cmd_buffer->index_buffer_size = 0U;
      return;
   }

   cmd_buffer->index_buffer_va = PVR_DEV_ADDR_OFFSET(buffer->dev_addr, offset);
   cmd_buffer->index_buffer_size =
      (uint32_t)vk_buffer_range(&buffer->vk, offset, size);
   switch (indexType) {
   case VK_INDEX_TYPE_UINT32:
      cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32;
      break;
   case VK_INDEX_TYPE_UINT8_KHR:
      cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT8;
      break;
   case VK_INDEX_TYPE_UINT16:
   default:
      cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
      break;
   }
}

void PVR_PER_ARCH(CmdPipelineBarrier2)(
   VkCommandBuffer commandBuffer,
   const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   (void)pDependencyInfo;
   if (cmd_buffer->current_sub_cmd)
      cmd_buffer->current_sub_cmd->uses_barrier = true;
}

static VkResult pvr_volcanic_emit_compute_shared_load(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_pipeline *pipeline)
{
   struct pvr_device *device = cmd_buffer->device;
   uint32_t code_buf[PVR_MAX_DESCRIPTOR_SETS + 2U] = { 0 };
   uint32_t data_buf[(PVR_MAX_DESCRIPTOR_SETS + 1U) * 3U + 4U] = { 0 };
   struct pvr_pds_upload pds_upload = { 0 };
   VkResult result;

   const bool need_spill_sh =
      pipeline->compute.has_workgroup_id &&
      device->compute_local_mem_spill_bo != NULL;

   if (pipeline->compute.desc_set_used_mask == 0U && !need_spill_sh)
      return VK_SUCCESS;

   /* Count active bound descriptor sets first to lay out 64b SRC0s + 32b SRC1s. */
   uint32_t total_sets = 0U;
   uint32_t single_set_idx = 0U;
   for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (!(pipeline->compute.desc_set_used_mask & BITFIELD_BIT(s)))
         continue;
      if (cmd_buffer->compute_desc_sets[s]) {
         single_set_idx = s;
         total_sets++;
      }
   }

   if (total_sets == 0U && !need_spill_sh)
      return VK_SUCCESS;

   /* Compact 8-SH layout (sh0..sh3 = descriptor set 0, sh4:sh5 = 4 MiB spill BO VA,
    * sh6 = 0x800 stride, sh7 = 0): pack into a single contiguous 8-dw transient BO
    * so shared-load PDS emits a single DOUTD (0x90000008) when possible; otherwise
    * append a dedicated DOUTD kick for sh4..sh7.
    */
   const uint64_t spill_va =
      need_spill_sh ? device->compute_local_mem_spill_bo->vma->dev_addr.addr : 0ULL;
   const uint32_t spill_sh[4] = {
      (uint32_t)(spill_va & 0xffffffffULL),
      (uint32_t)(spill_va >> 32),
      0x00000800U, /* 2048 bytes per-WG spill stride */
      0x00000000U,
   };

   uint32_t total_kicks = 0U;
   if (need_spill_sh && total_sets == 1U &&
       pipeline->compute.desc_set_ranges[single_set_idx].start == 0U &&
       pipeline->compute.desc_set_ranges[single_set_idx].count == 4U &&
       cmd_buffer->compute_desc_sets[single_set_idx]->mapping != NULL) {
      uint32_t sh_img[8] = { 0 };
      memcpy(&sh_img[0],
             cmd_buffer->compute_desc_sets[single_set_idx]->mapping,
             16U);
      memcpy(&sh_img[4], spill_sh, sizeof(spill_sh));

      struct pvr_bo *sh_bo = pvr_volcanic_cmd_alloc_transient_bo(
         cmd_buffer, sizeof(sh_img), 16U, sh_img);
      if (!sh_bo)
         return cmd_buffer->status;

      uint64_t doutd_src0 = 0U;
      uint32_t doutd_src1 = 0U;
      pvr_volcanic_pack_pds_doutd_dma(0U,
                                      8U,
                                      sh_bo->vma->dev_addr,
                                      VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                      true,
                                      &doutd_src0,
                                      &doutd_src1);
      data_buf[0] = (uint32_t)(doutd_src0 & 0xffffffffU);
      data_buf[1] = (uint32_t)(doutd_src0 >> 32);
      data_buf[2] = doutd_src1;
      code_buf[0] = pvr_volcanic_pack_pds_inst_doutd(false, true, 0U, 2U);
      total_kicks = 1U;
   } else {
      total_kicks = total_sets + (need_spill_sh ? 1U : 0U);
      uint32_t kick = 0U;
      for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (!(pipeline->compute.desc_set_used_mask & BITFIELD_BIT(s)))
            continue;
         const struct pvr_descriptor_set *set = cmd_buffer->compute_desc_sets[s];
         if (!set)
            continue;

         const pco_range range = pipeline->compute.desc_set_ranges[s];
         const bool is_last = (kick + 1U == total_kicks);
         uint64_t doutd_src0 = 0U;
         uint32_t doutd_src1 = 0U;

         pvr_volcanic_pack_pds_doutd_dma(range.start,
                                         range.count,
                                         set->dev_addr,
                                         VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                         is_last,
                                         &doutd_src0,
                                         &doutd_src1);

         data_buf[kick * 2U + 0U] = (uint32_t)(doutd_src0 & 0xffffffffU);
         data_buf[kick * 2U + 1U] = (uint32_t)(doutd_src0 >> 32);
         data_buf[total_kicks * 2U + kick] = doutd_src1;
         code_buf[kick] = pvr_volcanic_pack_pds_inst_doutd(
            false, is_last, kick, total_kicks * 2U + kick);
         kick++;
      }

      if (need_spill_sh) {
         struct pvr_bo *spill_sh_bo = pvr_volcanic_cmd_alloc_transient_bo(
            cmd_buffer, sizeof(spill_sh), 16U, spill_sh);
         if (!spill_sh_bo)
            return cmd_buffer->status;

         uint64_t doutd_src0 = 0U;
         uint32_t doutd_src1 = 0U;
         pvr_volcanic_pack_pds_doutd_dma(4U,
                                         4U,
                                         spill_sh_bo->vma->dev_addr,
                                         VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                         true,
                                         &doutd_src0,
                                         &doutd_src1);
         data_buf[kick * 2U + 0U] = (uint32_t)(doutd_src0 & 0xffffffffU);
         data_buf[kick * 2U + 1U] = (uint32_t)(doutd_src0 >> 32);
         data_buf[total_kicks * 2U + kick] = doutd_src1;
         code_buf[kick] = pvr_volcanic_pack_pds_inst_doutd(
            false, true, kick, total_kicks * 2U + kick);
         kick++;
      }
   }

   code_buf[total_kicks] = pvr_volcanic_pack_pds_inst_halt(false);

   const uint32_t data_size_dw = ALIGN_POT(total_kicks * 3U, 4U);
   const uint32_t code_size_dw = total_kicks + 1U;

   result = pvr_gpu_upload_pds(device,
                               data_buf,
                               data_size_dw,
                               16U,
                               code_buf,
                               code_size_dw,
                               16U,
                               16U,
                               &pds_upload);
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&pds_upload.pvr_bo->link, &cmd_buffer->suballoc_bo_list);

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] shared-load PDS: sets=%u shareds=%u "
              "pds_data_off=0x%" PRIx32 "(%udw) pds_code_off=0x%" PRIx32
              "(%udw)\n",
              total_sets,
              pipeline->compute.usc_shareds,
              pds_upload.data_offset,
              data_size_dw,
              pds_upload.code_offset,
              code_size_dw);
      fprintf(stderr, "[pvr-volcanic]   sh_code:");
      for (uint32_t i = 0U; i < code_size_dw; i++)
         fprintf(stderr, " %08x", code_buf[i]);
      fprintf(stderr, "\n[pvr-volcanic]   sh_data:");
      for (uint32_t i = 0U; i < data_size_dw; i++)
         fprintf(stderr, " %08x", data_buf[i]);
      fprintf(stderr, "\n");
   }

   const struct pvr_volcanic_cdm_kernel_info sh_info = {
      .use_ext_block_type = false,
      .indirect_present = false,
      .pds_seq_dep = false,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = DIV_ROUND_UP(data_size_dw, 4U),
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = PVR_DEV_ADDR(pds_upload.data_offset),
      .pds_code_addr = PVR_DEV_ADDR(pds_upload.code_offset),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = true,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = 1U,
      .event_type = 0U,
      .usc_common_size = DIV_ROUND_UP(pipeline->compute.usc_shareds, 16U),
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint32_t *dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&sh_info, dwords);
      sub_cmd->num_shared_regs =
         MAX2(sub_cmd->num_shared_regs, pipeline->compute.usc_shareds);
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);

   return cmd_buffer->status;
}

void PVR_PER_ARCH(CmdDispatchBase)(VkCommandBuffer commandBuffer,
                                   uint32_t baseGroupX,
                                   uint32_t baseGroupY,
                                   uint32_t baseGroupZ,
                                   uint32_t groupCountX,
                                   uint32_t groupCountY,
                                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   const struct pvr_device_info *dev_info =
      &cmd_buffer->device->pdevice->dev_info;
   struct pvr_volcanic_sub_cmd *sub_cmd;
   uint32_t *dwords;

   (void)baseGroupX;
   (void)baseGroupY;
   (void)baseGroupZ;

   if (groupCountX == 0U || groupCountY == 0U || groupCountZ == 0U)
      return;

   sub_cmd = pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                   PVR_SUB_CMD_TYPE_COMPUTE);
   if (!sub_cmd)
      return;

   const enum pvr_volcanic_cdm_bisect_mode bisect =
      pvr_volcanic_get_cdm_bisect_mode();

   if (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_ONLY ||
       bisect == PVR_VOLCANIC_CDM_BISECT_TERM_8000) {
      if (!sub_cmd->cdm_terminated) {
         VkResult term_res =
            pvr_arch_csb_emit_terminate(&sub_cmd->control_stream);
         if (term_res != VK_SUCCESS)
            cmd_buffer->status = term_res;
         else
            sub_cmd->cdm_terminated = true;
      }
      return;
   }

   if (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_FW) {
      if (!sub_cmd->cdm_terminated) {
         const struct pvr_pds_upload *fence =
            &cmd_buffer->device->pds_compute_fence_program;
         const struct pvr_volcanic_cdm_kernel_info fw_term = {
            .use_ext_block_type = true,
            .indirect_present = false,
            .event_object_present = true,
            .pds_seq_dep = false,
            .wg_mode = 0U,
            .usc_unified_size = 0U,
            .pds_temp_size = 0U,
            .pds_data_size = DIV_ROUND_UP(fence->data_size, 4U),
            .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
            .pds_data_addr = PVR_DEV_ADDR(fence->data_offset),
            .pds_code_addr = PVR_DEV_ADDR(fence->code_offset),
            .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS,
            .usc_common_shared = true,
            .workgroup_x = 0U,
            .workgroup_y = 0U,
            .workgroup_z = 0U,
            .max_instances = 1U,
            .event_type = 0U,
            .usc_common_size = 0U,
            .workgroup_size_x = 1U,
            .workgroup_size_y = 1U,
            .workgroup_size_z = 1U,
         };
         pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
         dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
         if (dwords) {
            pvr_volcanic_pack_cdm_kernel(&fw_term, dwords);
            sub_cmd->cdm_terminated = true;
         } else {
            cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
         }
         pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
      }
      return;
   }

   const struct pvr_volcanic_pipeline *pipeline = cmd_buffer->compute_pipeline;
   const bool has_real_pds =
      pipeline && pipeline->binary_encoded &&
      pipeline->compute.pds_primary.pvr_bo != NULL;

   if (has_real_pds) {
      if (pvr_volcanic_emit_compute_shared_load(cmd_buffer, sub_cmd, pipeline) !=
          VK_SUCCESS) {
         return;
      }
   }

   if (bisect == PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY)
      return;

   const uint32_t min_vtxins = pvr_volcanic_get_min_vtxins();
   uint32_t unified_dwords =
      (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
         ? 0U
         : (pipeline ? MAX2(pipeline->compute.usc_vtxins, 1U) : 1U);
   if (bisect != PVR_VOLCANIC_CDM_BISECT_NOP_PDS && min_vtxins > unified_dwords)
      unified_dwords = min_vtxins;
   const uint32_t local_mem_bytes =
      pipeline ? pipeline->compute.shared_size : 0U;
   const uint32_t wg_x = pipeline ? pipeline->compute.workgroup_size[0] : 1U;
   const uint32_t wg_y = pipeline ? pipeline->compute.workgroup_size[1] : 1U;
   const uint32_t wg_z = pipeline ? pipeline->compute.workgroup_size[2] : 1U;
   const uint32_t wg_invocations = wg_x * wg_y * wg_z;
   /* Volcanic CDM requires KERNEL0.wg_mode=1 (BIT(20)) for 128-invocation
    * workgroups and multi-slot workgroups that are exact multiples of 128.
    */
   const uint32_t wg_mode =
      (wg_invocations >= 128U && (wg_invocations % 128U) == 0U) ? 1U : 0U;

   struct pvr_volcanic_cdm_kernel_info kinfo = {
      .use_ext_block_type = false,
      .indirect_present = false,
      .pds_seq_dep = false,
      .wg_mode = wg_mode,
      .usc_unified_size = (unified_dwords + 1U) >> 1,
      /* Volcanic CDMCTRL_KERNEL0.pds_temp_size is encoded in 4-dword (16-byte)
       * units (same chunk granularity as pds_data_size).
       */
      .pds_temp_size = has_real_pds
                          ? DIV_ROUND_UP(pipeline->compute.pds_primary_temps, 4U)
                          : 0U,
      .pds_data_size =
         has_real_pds
            ? DIV_ROUND_UP(pipeline->compute.pds_primary_data_size_dw, 4U)
            : 1U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .pds_data_addr =
         has_real_pds ? PVR_DEV_ADDR(pipeline->compute.pds_primary.data_offset)
                      : PVR_DEV_ADDR(0x100U),
      .pds_code_addr =
         has_real_pds ? PVR_DEV_ADDR(pipeline->compute.pds_primary.code_offset)
                      : PVR_DEV_ADDR(0x200U),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = false,
      .workgroup_x = groupCountX - 1U,
      .workgroup_y = groupCountY - 1U,
      .workgroup_z = groupCountZ - 1U,
      .max_instances = pipeline ? pipeline->compute.max_instances
                                : volcanic_get_max_instances_per_task(dev_info),
      .event_type = has_real_pds ? 2U : 0U,
      /* Volcanic CDMCTRL_KERNEL8.usc_common_size allocates compute workgroup
       * Common Store in 512-dword (2048-byte) blocks. Non-zero usc_common_size
       * (>= 1) is ALSO required to trigger the CDM IF1 == 1 Coeff-Update pass
       * that copies WorkGroupID.xyz (vi0..vi2 -> cf0..cf2) before the Main task.
       */
      .usc_common_size = MAX2(
         DIV_ROUND_UP(local_mem_bytes, 2048U),
         (pipeline && pipeline->compute.has_workgroup_id) ? 1U : 0U),
      .workgroup_size_x = wg_x,
      .workgroup_size_y = wg_y,
      .workgroup_size_z = wg_z,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&kinfo, dwords);
      sub_cmd->dispatch_count++;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

void PVR_PER_ARCH(CmdDispatchIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer buffer,
                                       VkDeviceSize offset)
{
   (void)commandBuffer;
   (void)buffer;
   (void)offset;
   pvr_finishme(
      "Volcanic CmdDispatchIndirect pending CDM KERNEL6/7 indirect plumbing");
}

static uint32_t pvr_volcanic_dce_topology(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_POINT_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_FAN;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_PATCH_LIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   default:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST;
   }
}

static uint32_t pvr_volcanic_ta_cullmode(VkCullModeFlags cull_mode,
                                         VkFrontFace front_face)
{
   if (cull_mode == VK_CULL_MODE_NONE)
      return VOLCANIC_TA_CULLMODE_NO_CULLING;

   const bool ccw = (front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE);
   if (cull_mode == VK_CULL_MODE_BACK_BIT)
      return ccw ? VOLCANIC_TA_CULLMODE_CULL_CW : VOLCANIC_TA_CULLMODE_CULL_CCW;
   return ccw ? VOLCANIC_TA_CULLMODE_CULL_CCW : VOLCANIC_TA_CULLMODE_CULL_CW;
}

static void pvr_volcanic_setup_render_pass_pbe_isp(
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_framebuffer *fb,
   uint32_t width,
   uint32_t height)
{
   sub_cmd->fb_width = width;
   sub_cmd->fb_height = height;
   sub_cmd->isp_ctl = pvr_volcanic_pack_cr_isp_ctl(0x0010U, 0x7500U);
   sub_cmd->isp_xtp_pipe_enable =
      pvr_volcanic_pack_cr_isp_xtp_pipe_enable(VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_4DW);

   struct pvr_volcanic_pbe_info pbe_info = {
      .emptytile = true,
   };

   if (fb && fb->attachment_count > 0U && fb->attachments && fb->attachments[0]) {
      const struct pvr_image *img = pvr_image_view_get_image(fb->attachments[0]);
      if (img) {
         pbe_info.emptytile = false;
         pbe_info.surface_addr = img->dev_addr;
         pbe_info.packmode = VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8;
         pbe_info.mrt_index = 0U;
         pbe_info.source_pos = VOLCANIC_PBESTATE_SOURCE_POS_START_BIT0;
         pbe_info.source_format =
            VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL;
         pbe_info.norm = true;
         pbe_info.linestride = MAX2(img->planes[0].physical_extent.width, 1U);
         pbe_info.size_x_log2 = util_logbase2_ceil(MAX2(width, 1U));
         pbe_info.size_y_log2 = util_logbase2_ceil(MAX2(height, 1U));
         pbe_info.size_z_log2 = 0U;
         pbe_info.memlayout = img->memlayout == PVR_MEMLAYOUT_LINEAR
                                 ? VOLCANIC_PBESTATE_MEMLAYOUT_STRIDE
                                 : VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_2D;
         pbe_info.tirt_enable = true;
         pbe_info.minclip_x = 0U;
         pbe_info.maxclip_x = width > 0U ? width - 1U : 0U;
         pbe_info.minclip_y = 0U;
         pbe_info.maxclip_y = height > 0U ? height - 1U : 0U;
      }
   }

   pvr_volcanic_pack_pbe_state_words(&pbe_info, sub_cmd->pbe_state_words);
   pvr_volcanic_pack_pbe_reg_words(&pbe_info, sub_cmd->pbe_reg_words);
}

static void pvr_volcanic_emit_dce_draw_common(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   bool indexed,
   const void *draw_data,
   size_t draw_data_size)
{
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;
   const struct pvr_volcanic_pipeline *pipe = cmd_buffer->gfx_pipeline;
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      return;

   const uint32_t fb_w = MAX2(sub_cmd->fb_width, 1U);
   const uint32_t fb_h = MAX2(sub_cmd->fb_height, 1U);
   const VkViewport vp =
      cmd_buffer->viewport_set
         ? cmd_buffer->viewport
         : (pipe && pipe->graphics.has_static_viewport
               ? pipe->graphics.static_viewport
               : (VkViewport){ 0.0f, 0.0f, (float)fb_w, (float)fb_h, 0.0f, 1.0f });
   const VkRect2D sc =
      cmd_buffer->scissor_set
         ? cmd_buffer->scissor
         : (pipe && pipe->graphics.has_static_scissor
               ? pipe->graphics.static_scissor
               : (VkRect2D){ { 0, 0 }, { fb_w, fb_h } });

   /* 1. Upload 16-byte indirect Pixel Shader Descriptor Table entry. */
   uint64_t ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry(PVR_DEV_ADDR(0U),
                                              PVR_DEV_ADDR(0U),
                                              4U,
                                              0U,
                                              64U,
                                              ps_entry);
   struct pvr_bo *ps_tbl_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          sizeof(ps_entry),
                                          16U,
                                          ps_entry);
   if (!ps_tbl_bo)
      return;

   /* 2. Pack and upload 23-dword Volcanic single-viewport PPP_STATE (0x00ff0d87). */
   const struct pvr_volcanic_ppp_single_vp_info ppp_info = {
      .dce_scissor_active = true,
      .upass = 0xffU,
      .two_sided = false,
      .db_enable = pipe ? pipe->graphics.depth_bias_enable : false,
      .sc_enable = true,
      .objtype = VOLCANIC_TA_OBJTYPE_TRIANGLE,
      .passtype = VOLCANIC_TA_PASSTYPE_OPAQUE,
      .tag_write_disable = false,
      .depth_write_disable = pipe ? !pipe->graphics.depth_write_enable : true,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 16U,
      .stencil_ref = 0U,
      .pds_data_addr = PVR_DEV_ADDR(0U),
      .shader_table_index = 0U,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .region_clip_left = 0U,
      .region_clip_right = ((fb_w + 31U) >> 5) - 1U,
      .region_clip_top = 0U,
      .region_clip_bottom = ((fb_h + 31U) >> 5) - 1U,
      .viewport_a = {
         vp.x + vp.width * 0.5f,
         vp.width * 0.5f,
         vp.y + vp.height * 0.5f,
         vp.height * 0.5f,
         vp.minDepth,
         vp.maxDepth - vp.minDepth,
      },
      .wclamp = 0x29e12e13U,
      .vtxsize = 4U,
      .rhw_pres = true,
      .winding_ccw =
         pipe ? (pipe->graphics.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE)
              : true,
      .pres_prim_id_mode = true,
      .clip_mode = true,
      .cullmode = pipe ? pvr_volcanic_ta_cullmode(pipe->graphics.cull_mode,
                                                  pipe->graphics.front_face)
                       : VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   uint32_t ppp_words[23] = { 0 };
   uint32_t ppp_count =
      pvr_volcanic_pack_ppp_single_viewport_state(&ppp_info,
                                                  ppp_words,
                                                  ARRAY_SIZE(ppp_words));
   struct pvr_bo *ppp_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          PVR_DW_TO_BYTES(ppp_count),
                                          16U,
                                          ppp_words);
   if (!ppp_bo)
      return;

   /* 3. Upload DCE draw-argument descriptor + draw-data struct. */
   uint64_t arg_desc[2] = { 0 };
   uint32_t arg_desc_count = indexed ? 2U : 1U;
   if (indexed)
      pvr_volcanic_dce_indexed_arg_desc(arg_desc);
   else
      arg_desc[0] = pvr_volcanic_dce_non_indexed_arg_desc();

   struct pvr_bo *arg_desc_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          arg_desc_count * sizeof(uint64_t),
                                          16U,
                                          arg_desc);
   struct pvr_bo *draw_data_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          draw_data_size,
                                          16U,
                                          draw_data);
   if (!arg_desc_bo || !draw_data_bo)
      return;

   /* 4. Emit 64-bit QWORD DCE packets: PPP_UPDATE + SCISSOR + SHADER + DRAW. */
   uint64_t vs_qws[3] = { 0 };
   const struct pvr_volcanic_dce_shader_info vs_info = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 128U,
      .vertex_output_stride = 4U,
      .output_size = 4U,
      .input_size = 1U,
      .cam_vertex_count = 32U,
      .cam_size = 0U,
      .usc_unified_size = 1U,
      .pds_data_size = 1U,
      .pds_temp_size = 0U,
      .pds_code_addr = PVR_DEV_ADDR(0U),
      .pds_data_addr = PVR_DEV_ADDR(0U),
   };
   pvr_volcanic_pack_dce_shader_state(&vs_info, vs_qws);

   uint64_t draw_qws[5] = { 0 };
   const struct pvr_volcanic_dce_draw_info dinfo = {
      .primitive_topology =
         pvr_volcanic_dce_topology(pipe ? pipe->graphics.topology
                                        : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
      .degen_cull_enable = true,
      .arg_desc_count = arg_desc_count,
      .arg_desc_addr = arg_desc_bo->vma->dev_addr,
      .split_count = 0xfcU,
      .draw_data_addr = draw_data_bo->vma->dev_addr,
   };
   const uint32_t draw_qw_count = pvr_volcanic_pack_dce_draw(&dinfo, draw_qws);

   const uint32_t total_qws = 1U + 2U + 1U + 3U + draw_qw_count;
   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint64_t *dst =
      pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, total_qws * 2U);
   if (dst) {
      uint32_t q = 0U;
      dst[q++] = pvr_volcanic_pack_dce_ppp_state_update(ppp_bo->vma->dev_addr,
                                                        ppp_count);
      dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(1U,
                                                   VOLCANIC_DCE_SCISSOR_TABLE_USER);
      dst[q++] = pvr_volcanic_pack_dce_scissor_rect(
         (uint16_t)MAX2(sc.offset.x, 0),
         (uint16_t)(MAX2(sc.offset.x, 0) + MAX2(sc.extent.width, 1U) - 1U),
         (uint16_t)MAX2(sc.offset.y, 0),
         (uint16_t)(MAX2(sc.offset.y, 0) + MAX2(sc.extent.height, 1U) - 1U));
      dst[q++] = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, false, true);
      memcpy(&dst[q], vs_qws, sizeof(vs_qws));
      q += 3U;
      memcpy(&dst[q], draw_qws, draw_qw_count * sizeof(uint64_t));
      q += draw_qw_count;
      assert(q == total_qws);

      sub_cmd->dce_qword_count += total_qws;
      sub_cmd->ppp_state_count++;
      sub_cmd->draw_count++;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

void PVR_PER_ARCH(CmdBeginRenderPass2)(
   VkCommandBuffer commandBuffer,
   const VkRenderPassBeginInfo *pRenderPassBegin,
   const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, pRenderPassBegin->renderPass);
   VK_FROM_HANDLE(pvr_volcanic_framebuffer, fb, pRenderPassBegin->framebuffer);

   (void)pSubpassBeginInfo;

   cmd_buffer->render_pass = pass;
   cmd_buffer->framebuffer = fb;
   cmd_buffer->in_render_pass = true;

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                            PVR_SUB_CMD_TYPE_GRAPHICS);
   if (sub_cmd) {
      const uint32_t w = fb ? fb->width : pRenderPassBegin->renderArea.extent.width;
      const uint32_t h = fb ? fb->height : pRenderPassBegin->renderArea.extent.height;
      pvr_volcanic_setup_render_pass_pbe_isp(sub_cmd, fb, w, h);
   }
}

void PVR_PER_ARCH(CmdNextSubpass2)(VkCommandBuffer commandBuffer,
                                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   (void)commandBuffer;
   (void)pSubpassBeginInfo;
   (void)pSubpassEndInfo;
}

void PVR_PER_ARCH(CmdEndRenderPass2)(VkCommandBuffer commandBuffer,
                                     const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   (void)pSubpassEndInfo;
   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
   cmd_buffer->in_render_pass = false;
   cmd_buffer->render_pass = NULL;
   cmd_buffer->framebuffer = NULL;
}

void PVR_PER_ARCH(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   cmd_buffer->in_render_pass = true;
   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                            PVR_SUB_CMD_TYPE_GRAPHICS);
   if (sub_cmd && pRenderingInfo) {
      pvr_volcanic_setup_render_pass_pbe_isp(
         sub_cmd,
         NULL,
         pRenderingInfo->renderArea.extent.width,
         pRenderingInfo->renderArea.extent.height);
   }
}

void PVR_PER_ARCH(CmdEndRendering)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
   cmd_buffer->in_render_pass = false;
}

void PVR_PER_ARCH(CmdDraw)(VkCommandBuffer commandBuffer,
                           uint32_t vertexCount,
                           uint32_t instanceCount,
                           uint32_t firstVertex,
                           uint32_t firstInstance)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const struct pvr_volcanic_dce_non_indexed_draw_data draw_data = {
      .vertex_count = vertexCount,
      .instance_count = instanceCount,
      .first_vertex = firstVertex,
      .first_instance = firstInstance,
   };

   pvr_volcanic_emit_dce_draw_common(cmd_buffer,
                                     false,
                                     &draw_data,
                                     sizeof(draw_data));
}

void PVR_PER_ARCH(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                                  uint32_t indexCount,
                                  uint32_t instanceCount,
                                  uint32_t firstIndex,
                                  int32_t vertexOffset,
                                  uint32_t firstInstance)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const struct pvr_volcanic_dce_indexed_draw_data draw_data = {
      .index_buffer_va = cmd_buffer->index_buffer_va.addr,
      .index_buffer_size = cmd_buffer->index_buffer_size,
      .index_type = cmd_buffer->index_type,
      .index_count = indexCount,
      .instance_count = instanceCount,
      .first_index = firstIndex,
      .vertex_offset = vertexOffset,
      .first_instance = firstInstance,
   };

   pvr_volcanic_emit_dce_draw_common(cmd_buffer,
                                     true,
                                     &draw_data,
                                     sizeof(draw_data));
}
