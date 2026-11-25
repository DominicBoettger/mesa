/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "compiler/nir/nir.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pco/pco.h"
#include "pco/pco_data.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"
#include "util/bitset.h"
#include "util/ralloc.h"
#include "util/u_math.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"

static void pvr_volcanic_init_descriptors(pco_data *data,
                                          nir_shader *nir,
                                          struct vk_pipeline_layout *layout,
                                          void *mem_ctx)
{
   if (!layout)
      return;

   for (unsigned s = 0; s < layout->set_count; ++s) {
      if (!layout->set_layouts[s])
         continue;
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[s];

      if (!(BITFIELD_BIT(nir->info.stage) & set_layout->stage_flags))
         continue;

      desc_set_data->binding_count = set_layout->binding_count;
      desc_set_data->bindings =
         rzalloc_array_size(mem_ctx,
                            sizeof(*desc_set_data->bindings),
                            set_layout->binding_count);

      for (unsigned b = 0; b < set_layout->binding_count; ++b) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         desc_set_data->bindings[b].is_img_smp =
            lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
         desc_set_data->bindings[b].is_inline_ubo =
            lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
      }
   }
}

static void pvr_volcanic_setup_compute_data(pco_data *data,
                                            nir_shader *nir,
                                            struct vk_pipeline_layout *layout)
{
   static const gl_system_value vtxin_sys_vals[] = {
      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX,
   };
   static const gl_system_value coeff_sys_vals[] = {
      SYSTEM_VALUE_WORKGROUP_ID,
      SYSTEM_VALUE_NUM_WORKGROUPS,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(vtxin_sys_vals); i++) {
      gl_system_value sv = vtxin_sys_vals[i];
      if (BITSET_TEST(nir->info.system_values_read, sv)) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sv);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         data->common.sys_vals[sv].start = data->common.vtxins;
         data->common.sys_vals[sv].count = dwords;
         data->common.vtxins += dwords;
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(coeff_sys_vals); i++) {
      gl_system_value sv = coeff_sys_vals[i];
      if (BITSET_TEST(nir->info.system_values_read, sv)) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sv);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         if (dwords > 1U && (data->common.coeffs & 1U))
            data->common.coeffs++;
         data->common.sys_vals[sv].start = data->common.coeffs;
         data->common.sys_vals[sv].count = dwords;
         data->common.coeffs += dwords;
      }
   }

   if (!layout)
      return;

   data->common.shareds = ALIGN_POT(data->common.shareds, 4);
   for (unsigned s = 0; s < layout->set_count; ++s) {
      if (!layout->set_layouts[s])
         continue;
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[s];

      if (!desc_set_data->used)
         continue;

      const unsigned desc_set_size_dw = set_layout->size / sizeof(uint32_t);
      desc_set_data->range.start = data->common.shareds;
      desc_set_data->range.count = desc_set_size_dw;
      data->common.shareds += desc_set_size_dw;

      for (unsigned b = 0; b < set_layout->binding_count; ++b) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         if (lb->offset == ~0U)
            continue;
         desc_set_data->bindings[b].range = (pco_range){
            .start = desc_set_data->range.start + (lb->offset / sizeof(uint32_t)),
            .count = (lb->stride * lb->descriptor_count) / sizeof(uint32_t),
            .stride = lb->stride / sizeof(uint32_t),
         };
      }
   }
}

static uint32_t pvr_volcanic_count_nir_instrs(const nir_shader *nir)
{
   uint32_t count = 0U;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            (void)instr;
            count++;
         }
      }
   }

   return count;
}

static VkResult pvr_volcanic_compile_stage_nir(
   struct pvr_device *device,
   VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *stage_info,
   struct vk_pipeline_layout *layout,
   void *mem_ctx,
   nir_shader **nir_out,
   uint32_t *instr_count_out,
   enum pco_encode_status *encode_status_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   pco_data data = { 0 };
   nir_shader *nir = NULL;
   VkResult result;

   result = vk_pipeline_shader_stage_to_nir(&device->vk,
                                            flags,
                                            stage_info,
                                            pco_ctx_spirv_options(ctx),
                                            pco_ctx_nir_options(ctx),
                                            mem_ctx,
                                            &nir);
   if (result != VK_SUCCESS)
      return result;

   pco_preprocess_nir(ctx, nir, &data);
   pvr_volcanic_init_descriptors(&data, nir, layout, mem_ctx);

   *instr_count_out = pvr_volcanic_count_nir_instrs(nir);
   *encode_status_out = PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA;

   if (stage_info->stage == VK_SHADER_STAGE_COMPUTE_BIT) {
      pco_shader *shader;

      pco_lower_nir(ctx, nir, &data);
      pco_postprocess_nir(ctx, nir, &data);
      pvr_volcanic_setup_compute_data(&data, nir, layout);
      shader = pco_trans_nir(ctx, nir, &data, mem_ctx);
      if (shader) {
         pco_process_ir(ctx, shader);
         pco_encode_ir(ctx, shader);
         *encode_status_out = pco_shader_encode_status(shader);
         assert(pco_shader_binary_size(shader) == 0U ||
                *encode_status_out == PCO_ENCODE_STATUS_OK);
      }
   }

   *nir_out = nir;
   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(CreateComputePipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkComputePipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   VkResult result = VK_SUCCESS;

   (void)pipelineCache;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkComputePipelineCreateInfo *info = &pCreateInfos[i];
      struct pvr_volcanic_pipeline *pipeline;
      nir_shader *nir = NULL;
      void *mem_ctx;

      pPipelines[i] = VK_NULL_HANDLE;

      pipeline = vk_object_zalloc(&device->vk,
                                  pAllocator,
                                  sizeof(*pipeline),
                                  VK_OBJECT_TYPE_PIPELINE);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }

      pipeline->type = PVR_PIPELINE_TYPE_COMPUTE;
      pipeline->pipeline_flags = vk_compute_pipeline_create_flags(info);
      pipeline->layout = vk_pipeline_layout_from_handle(info->layout);
      if (pipeline->layout)
         vk_pipeline_layout_ref(pipeline->layout);

      pco_get_target_info(dev_info, &pipeline->target_info);
      pipeline->binary_encoded = pco_arch_supports_binary_encoding(dev_info);

      mem_ctx = ralloc_context(NULL);
      if (!mem_ctx) {
         if (pipeline->layout)
            vk_pipeline_layout_unref(&device->vk, pipeline->layout);
         vk_object_free(&device->vk, pAllocator, pipeline);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }

      enum pco_encode_status encode_status = PCO_ENCODE_STATUS_NOT_ENCODED;
      result = pvr_volcanic_compile_stage_nir(device,
                                              pipeline->pipeline_flags,
                                              &info->stage,
                                              pipeline->layout,
                                              mem_ctx,
                                              &nir,
                                              &pipeline->compute.nir_instr_count,
                                              &encode_status);
      if (result != VK_SUCCESS) {
         ralloc_free(mem_ctx);
         if (pipeline->layout)
            vk_pipeline_layout_unref(&device->vk, pipeline->layout);
         vk_object_free(&device->vk, pAllocator, pipeline);
         break;
      }

      assert(pco_ctx_subgroup_size(device->pdevice->pco_ctx) ==
             pipeline->target_info.subgroup_size);
      pipeline->binary_encoded = (encode_status == PCO_ENCODE_STATUS_OK);

      pipeline->compute.workgroup_size[0] =
         MAX2(nir->info.workgroup_size[0], 1U);
      pipeline->compute.workgroup_size[1] =
         MAX2(nir->info.workgroup_size[1], 1U);
      pipeline->compute.workgroup_size[2] =
         MAX2(nir->info.workgroup_size[2], 1U);
      pipeline->compute.subgroup_size = pipeline->target_info.subgroup_size;
      pipeline->compute.max_instances =
         volcanic_get_max_instances_per_task(dev_info);
      pipeline->compute.shared_size = nir->info.shared_size;

      ralloc_free(mem_ctx);

      if (!pipeline->binary_encoded) {
         pvr_finishme(
            "[GAP-ISA-VOLCANIC] Compute pipeline SPIR-V->NIR compiled "
            "(wg=%ux%ux%u, subgroup=%u, instrs=%u); Volcanic USC binary "
            "encoding pending ISA spec.",
            pipeline->compute.workgroup_size[0],
            pipeline->compute.workgroup_size[1],
            pipeline->compute.workgroup_size[2],
            pipeline->compute.subgroup_size,
            pipeline->compute.nir_instr_count);
      }

      pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
   }

   return result;
}

VkResult PVR_PER_ARCH(CreateGraphicsPipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkGraphicsPipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   VkResult result = VK_SUCCESS;

   (void)pipelineCache;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *info = &pCreateInfos[i];
      struct pvr_volcanic_pipeline *pipeline;
      void *mem_ctx;

      pPipelines[i] = VK_NULL_HANDLE;

      pipeline = vk_object_zalloc(&device->vk,
                                  pAllocator,
                                  sizeof(*pipeline),
                                  VK_OBJECT_TYPE_PIPELINE);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }

      pipeline->type = PVR_PIPELINE_TYPE_GRAPHICS;
      pipeline->pipeline_flags = vk_graphics_pipeline_create_flags(info);
      pipeline->layout = vk_pipeline_layout_from_handle(info->layout);
      if (pipeline->layout)
         vk_pipeline_layout_ref(pipeline->layout);

      pco_get_target_info(dev_info, &pipeline->target_info);
      pipeline->binary_encoded = pco_arch_supports_binary_encoding(dev_info);

      if (info->renderPass != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, info->renderPass);
         uint32_t n = MIN2(pass->attachment_count,
                           ARRAY_SIZE(pipeline->graphics.color_formats));
         pipeline->graphics.color_attachment_count = n;
         for (uint32_t a = 0; a < n; a++)
            pipeline->graphics.color_formats[a] = pass->attachment_formats[a];
      }

      mem_ctx = ralloc_context(NULL);
      if (!mem_ctx) {
         if (pipeline->layout)
            vk_pipeline_layout_unref(&device->vk, pipeline->layout);
         vk_object_free(&device->vk, pAllocator, pipeline);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }

      for (uint32_t s = 0; s < info->stageCount; s++) {
         nir_shader *nir = NULL;
         uint32_t instrs = 0U;
         enum pco_encode_status encode_status = PCO_ENCODE_STATUS_NOT_ENCODED;

         result = pvr_volcanic_compile_stage_nir(device,
                                                 pipeline->pipeline_flags,
                                                 &info->pStages[s],
                                                 pipeline->layout,
                                                 mem_ctx,
                                                 &nir,
                                                 &instrs,
                                                 &encode_status);
         if (result != VK_SUCCESS)
            break;

         (void)encode_status;
         pipeline->graphics.stage_mask |= info->pStages[s].stage;
         if (info->pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
            pipeline->graphics.vs_nir_instr_count = instrs;
         else if (info->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            pipeline->graphics.fs_nir_instr_count = instrs;
      }

      ralloc_free(mem_ctx);

      if (result != VK_SUCCESS) {
         if (pipeline->layout)
            vk_pipeline_layout_unref(&device->vk, pipeline->layout);
         vk_object_free(&device->vk, pAllocator, pipeline);
         break;
      }

      if (!pipeline->binary_encoded) {
         pvr_finishme(
            "[GAP-ISA-VOLCANIC] Graphics pipeline SPIR-V->NIR compiled "
            "(vs_instrs=%u, fs_instrs=%u); Volcanic USC binary encoding and "
            "VDM/PPP draw CSB pending clean-room specs.",
            pipeline->graphics.vs_nir_instr_count,
            pipeline->graphics.fs_nir_instr_count);
      }

      pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
   }

   return result;
}

void PVR_PER_ARCH(DestroyPipeline)(VkDevice _device,
                                   VkPipeline _pipeline,
                                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, _pipeline);

   if (!pipeline)
      return;

   if (pipeline->layout)
      vk_pipeline_layout_unref(&device->vk, pipeline->layout);

   vk_object_free(&device->vk, pAllocator, pipeline);
}
