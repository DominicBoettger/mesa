/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "util/list.h"
#include "util/macros.h"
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
         pvr_finishme(
            "[GAP-CSB-VDM] Volcanic VDM stream link extension pending clean-room VDM spec");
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
   (void)csb;
   pvr_finishme(
      "[GAP-CSB-VDM] Volcanic VDMCTRL_STREAM_RETURN pending clean-room VDM spec");
   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(csb_emit_terminate)(struct pvr_csb *csb)
{
   if (csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE) {
      pvr_csb_set_relocation_mark(csb);
      pvr_csb_emit (csb, CDMCTRL_STREAM_TERMINATE, term) {
         term.block_type = VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_TERMINATE;
      }
      pvr_csb_clear_relocation_mark(csb);
      return pvr_csb_get_status(csb);
   }

   pvr_finishme(
      "[GAP-CSB-VDM] Volcanic VDMCTRL_STREAM_TERMINATE pending clean-room VDM spec");
   return pvr_csb_get_status(csb);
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
      list_del(&sub_cmd->link);
      vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd);
   }

   list_for_each_entry_safe (struct pvr_bo, pvr_bo, &cmd_buffer->bo_list, link) {
      list_del(&pvr_bo->link);
      pvr_bo_free(cmd_buffer->device, pvr_bo);
   }

   cmd_buffer->current_sub_cmd = NULL;
   cmd_buffer->compute_pipeline = NULL;
   cmd_buffer->gfx_pipeline = NULL;
   cmd_buffer->render_pass = NULL;
   cmd_buffer->framebuffer = NULL;
   cmd_buffer->in_render_pass = false;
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
       !pvr_csb_is_empty(&sub_cmd->control_stream)) {
      result = pvr_arch_csb_emit_terminate(&sub_cmd->control_stream);
      if (result != VK_SUCCESS)
         cmd_buffer->status = result;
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
   (void)commandBuffer;
   (void)pBindDescriptorSetsInfo;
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
   (void)commandBuffer;
   (void)firstViewport;
   (void)viewportCount;
   (void)pViewports;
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
                                       VkBuffer buffer,
                                       VkDeviceSize offset,
                                       VkDeviceSize size,
                                       VkIndexType indexType)
{
   (void)commandBuffer;
   (void)buffer;
   (void)offset;
   (void)size;
   (void)indexType;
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

   const struct pvr_volcanic_pipeline *pipeline = cmd_buffer->compute_pipeline;
   struct pvr_volcanic_cdm_kernel_info kinfo = {
      .indirect_present = false,
      .usc_unified_size = 1U,
      .pds_temp_size = 0U,
      .pds_data_size = 1U,
      .pds_data_addr = PVR_DEV_ADDR(0x100U),
      .pds_code_addr = PVR_DEV_ADDR(0x200U),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .workgroup_x = groupCountX - 1U,
      .workgroup_y = groupCountY - 1U,
      .workgroup_z = groupCountZ - 1U,
      .max_instances = pipeline ? pipeline->compute.max_instances
                                : volcanic_get_max_instances_per_task(dev_info),
      .workgroup_size_x = pipeline ? pipeline->compute.workgroup_size[0] : 1U,
      .workgroup_size_y = pipeline ? pipeline->compute.workgroup_size[1] : 1U,
      .workgroup_size_z = pipeline ? pipeline->compute.workgroup_size[2] : 1U,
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
   pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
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

   (void)pRenderingInfo;
   cmd_buffer->in_render_pass = true;
   pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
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

   (void)vertexCount;
   (void)instanceCount;
   (void)firstVertex;
   (void)firstInstance;

   if (cmd_buffer->current_sub_cmd &&
       cmd_buffer->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      cmd_buffer->current_sub_cmd->draw_count++;
   }

   pvr_finishme(
      "[GAP-CSB-VDM/PPP] Volcanic CmdDraw recorded; VDM index-list and PPP "
      "state packet emission pending clean-room Volcanic VDM/PPP specs.");
}

void PVR_PER_ARCH(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                                  uint32_t indexCount,
                                  uint32_t instanceCount,
                                  uint32_t firstIndex,
                                  int32_t vertexOffset,
                                  uint32_t firstInstance)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   (void)indexCount;
   (void)instanceCount;
   (void)firstIndex;
   (void)vertexOffset;
   (void)firstInstance;

   if (cmd_buffer->current_sub_cmd &&
       cmd_buffer->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      cmd_buffer->current_sub_cmd->draw_count++;
   }

   pvr_finishme(
      "[GAP-CSB-VDM/PPP] Volcanic CmdDrawIndexed recorded; VDM index-list and "
      "PPP state packet emission pending clean-room Volcanic VDM/PPP specs.");
}
