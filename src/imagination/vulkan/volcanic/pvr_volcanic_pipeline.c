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

#include "compiler/nir/nir.h"
#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pco/pco.h"
#include "pco/pco_data.h"
#include "pco/pco_volcanic_isa.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "util/bitset.h"
#include "util/ralloc.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"
#include "vk_util.h"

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

   if (nir->info.shared_size > 0U) {
      data->cs.zero_shmem = nir->info.zero_initialize_shared_memory;
      data->cs.shmem.start = data->common.coeffs;
      data->cs.shmem.count = DIV_ROUND_UP(nir->info.shared_size, 4U);
      data->common.coeffs += data->cs.shmem.count;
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
   pco_shader **shader_out,
   uint32_t *instr_count_out,
   enum pco_encode_status *encode_status_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   pco_data data = { 0 };
   nir_shader *nir = NULL;
   pco_shader *shader = NULL;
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
   if (shader_out)
      *shader_out = shader;
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_upload_compute_pds(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const pco_data *cs_data,
   const VkAllocationCallbacks *allocator)
{
   struct pvr_volcanic_compute_pds_info pds_info = { 0 };
   struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
   VkResult result;

   (void)allocator;

   const enum pvr_volcanic_cdm_bisect_mode bisect =
      pvr_volcanic_get_cdm_bisect_mode();
   const bool strip_doutw = (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS);

   if (!strip_doutw &&
       cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count >
          0U) {
      pds_info.has_local_id = true;
      pds_info.local_id_reg =
         cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start;
   }

   if (!strip_doutw &&
       cs_data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U) {
      pds_info.has_workgroup_id = true;
      pds_info.workgroup_id_reg =
         cs_data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start;
   }

   const pvr_dev_addr_t usc_exec_offset = PVR_DEV_ADDR(
      (pipeline->compute.shader_bo->dev_addr.addr -
       device->heaps.usc_heap->base_addr.addr) +
      pipeline->compute.entry_offset);

   pds_info.doutu_src0 = pvr_volcanic_pack_pds_doutu_src0(
      usc_exec_offset, pipeline->compute.usc_temps, true, false, false);

   pvr_volcanic_emit_compute_pds(&pds_info, &pds_prog);

   result = pvr_gpu_upload_pds(device,
                               pds_prog.data,
                               pds_prog.data_size_dw,
                               16U,
                               pds_prog.code,
                               pds_prog.code_size_dw,
                               16U,
                               16U,
                               &pipeline->compute.pds_primary);
   if (result != VK_SUCCESS)
      return result;

   pipeline->compute.pds_primary_data_size_dw = pds_prog.data_size_dw;
   pipeline->compute.pds_primary_temps = pds_prog.temps_used;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] compute PDS: usc_va=0x%" PRIx64
              " usc_exec_off=0x%" PRIx64 " temps=%u vtxins=%u coeffs=%u "
              "shareds=%u pds_data_off=0x%" PRIx32 "(%udw) pds_code_off=0x%"
              PRIx32 "(%udw)\n",
              pipeline->compute.shader_bo->dev_addr.addr,
              usc_exec_offset.addr,
              pipeline->compute.usc_temps,
              pipeline->compute.usc_vtxins,
              pipeline->compute.usc_coeffs,
              pipeline->compute.usc_shareds,
              pipeline->compute.pds_primary.data_offset,
              pds_prog.data_size_dw,
              pipeline->compute.pds_primary.code_offset,
              pds_prog.code_size_dw);
      fprintf(stderr, "[pvr-volcanic]   pds_code:");
      for (uint32_t i = 0U; i < pds_prog.code_size_dw; i++)
         fprintf(stderr, " %08x", pds_prog.code[i]);
      fprintf(stderr, "\n[pvr-volcanic]   pds_data:");
      for (uint32_t i = 0U; i < pds_prog.data_size_dw; i++)
         fprintf(stderr, " %08x", pds_prog.data[i]);
      fprintf(stderr, "\n");
   }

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
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   VkResult result = VK_SUCCESS;

   (void)pipelineCache;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkComputePipelineCreateInfo *info = &pCreateInfos[i];
      struct pvr_volcanic_pipeline *pipeline;
      nir_shader *nir = NULL;
      pco_shader *shader = NULL;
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
      pipeline->binary_encoded = false;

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
                                              &shader,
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

      if (info->flags &
             VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR ||
          pipeline->pipeline_flags &
             VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
         pipeline->compute.nir_str = nir_shader_as_str(nir, NULL);
      }

      if (shader) {
         const enum pvr_volcanic_cdm_bisect_mode bisect =
            pvr_volcanic_get_cdm_bisect_mode();
         const bool use_nop_usc =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_USC ||
             bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS ||
             bisect == PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6);
         const bool use_min_dma_st =
            (bisect == PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST);
         const bool use_reg_dump =
            (bisect == PVR_VOLCANIC_CDM_BISECT_REG_DUMP ||
             bisect == PVR_VOLCANIC_CDM_BISECT_REG_DUMP_CS);
         const bool reg_dump_cs =
            (bisect == PVR_VOLCANIC_CDM_BISECT_REG_DUMP_CS);
         static const uint32_t volcanic_ctrl_end_usc[1] = { 0x8000031cU };
         uint32_t min_dma_st_usc[16];
         unsigned min_dma_st_bytes = 0U;
         uint32_t reg_dump_usc[128];
         unsigned reg_dump_bytes = 0U;
         if (use_min_dma_st) {
            /* Minimal 4-instruction (11-dword = 44 B) clean-room SSBO store shader v3
             * (zero COND/BR/BIT_LUT32/LIMM/cs0; writes 1..128 to ssbo[0..127]):
             *   1. INT.MUL  r1 = sr14 * sc61(4)   (alu_op=1, src2=sc61, dst_fmt=U32, dest_mask=1)
             *   2. INT.ADD  r2 = sr14 + sc33(1)   (alu_op=0, src1=sc33, dst_fmt=U32, dest_mask=1)
             *   3. DMA.ST   *(uint32_t *)(sh0:sh1 + r1) = r2 (4B, SF=4, fset=0, bypass+coh)
             *   4. CTRL.END fence_wait=1 (0x8000071c)
             */
            unsigned off = 0U;
            struct pco_volcanic_int imul = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .sf = PCO_VOLCANIC_SF_NONE,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .pred_out_en = false,
               .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61), /* 4 */
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            off += pco_volcanic_encode_int(&imul, min_dma_st_usc + off);

            struct pco_volcanic_int iadd = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .sf = PCO_VOLCANIC_SF_NONE,
               .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .pred_out_en = false,
               .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 33), /* 1 */
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            off += pco_volcanic_encode_int(&iadd, min_dma_st_usc + off);

            struct pco_volcanic_dma st = {
               .op = PCO_VOLCANIC_DMA_ST,
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .sf = 4U, /* SF_SET(0): Wait-Fence 0 */
               .fence_set = 0U,
               .fence_wait = 0U,
               .cache_bypass = true,
               .cache_coherent = true,
               .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
               .index = pco_vreg_none(),
               .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
               .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
               .dst = pco_vreg_none(),
               .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
               .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
               .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
               .aux_state = pco_vreg_none(),
            };
            off += pco_volcanic_encode_dma(&st, min_dma_st_usc + off);

            struct pco_volcanic_ctrl end = {
               .op = PCO_VOLCANIC_CTRL_END,
               .fence_wait = 1U, /* wait on Wait-Fence 0 */
            };
            off += pco_volcanic_encode_ctrl(&end, min_dma_st_usc + off);
            min_dma_st_bytes = off * sizeof(uint32_t);
         } else if (use_reg_dump) {
            /* 1-shot diagnostic silicon register dump built strictly on
             * 14/14-passing min_dma_st primitives (zero branches/CND, zero
             * FOP.FMOV on non-zero integers, zero DMA fw=1; 128 lanes * 8 dw
             * = 4096 B exact SSBO fit; temps = 18):
             *   reg_dump:    [sh0, sh1, vi0, vi1, cf0, cf1, cf2, sr14]
             *   reg_dump_cs: [sh0, sh1, vi0, vi1, cs0, cs1, cs2, sr0]
             */
            unsigned off = 0U;
            const struct pco_volcanic_ctrl nop_w1 = {
               .op = PCO_VOLCANIC_CTRL_NOP,
               .fence_wait = 1U,
            };

            /* Offsets: r10 = sr14 * 4 * 8 (32), r11..r17 = r10 + 4..28 */
            struct pco_volcanic_int mul4 = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .sf = PCO_VOLCANIC_SF_NONE,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 10),
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61), /* 4 */
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            off += pco_volcanic_encode_int(&mul4, reg_dump_usc + off);

            struct pco_volcanic_int mul8 = mul4;
            mul8.src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 10);
            mul8.src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 46); /* 8 */
            off += pco_volcanic_encode_int(&mul8, reg_dump_usc + off);

            for (unsigned k = 1U; k < 8U; k++) {
               struct pco_volcanic_int add4 = {
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = PCO_VOLCANIC_CC_ALWAYS,
                  .sf = PCO_VOLCANIC_SF_NONE,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .dest_mask = true,
                  .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(10U + k)),
                  .dst1 = pco_vreg_none(),
                  .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(9U + k)),
                  .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61), /* 4 */
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
               };
               off += pco_volcanic_encode_int(&add4, reg_dump_usc + off);
            }

            /* r0 = 0 (1-dw 0x84028e0f; 0.0f == 0x00000000, exact) */
            struct pco_volcanic_fop fz = {
               .op = PCO_VOLCANIC_FOP_FMOV,
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf = PCO_VOLCANIC_SF_NONE,
               .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
               .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
               .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
               .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            };
            off += pco_volcanic_encode_fop(&fz, reg_dump_usc + off);

            /* r1 = sh0, r2 = sh1 (bitwise IADD r0 + shN, zero FTZ),
             * r3 = vi0, r4 = vi1 (bitwise IADD viN + sc0, zero FTZ)
             */
            const struct {
               uint16_t dst_r;
               struct pco_volcanic_reg s0;
               struct pco_volcanic_reg s1;
            } int_loads[5] = {
               { 1U, pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0), pco_vreg(PCO_VOLCANIC_BANK_SH, 0) },
               { 2U, pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0), pco_vreg(PCO_VOLCANIC_BANK_SH, 1) },
               { 3U, pco_vreg(PCO_VOLCANIC_BANK_VI, 0),   pco_vreg(PCO_VOLCANIC_BANK_SC, 0) },
               { 4U, pco_vreg(PCO_VOLCANIC_BANK_VI, 1),   pco_vreg(PCO_VOLCANIC_BANK_SC, 0) },
               { 8U, pco_vreg(PCO_VOLCANIC_BANK_SR,
                              reg_dump_cs ? PCO_VOLCANIC_SR_WG_ID_X
                                          : PCO_VOLCANIC_SR_INST_NUM),
                     pco_vreg(PCO_VOLCANIC_BANK_SC, 0) },
            };
            for (unsigned k = 0U; k < 5U; k++) {
               struct pco_volcanic_int ld_i = {
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = PCO_VOLCANIC_CC_ALWAYS,
                  .sf = PCO_VOLCANIC_SF_NONE,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .dest_mask = true,
                  .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, int_loads[k].dst_r),
                  .dst1 = pco_vreg_none(),
                  .src0 = int_loads[k].s0,
                  .src1 = int_loads[k].s1,
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
               };
               off += pco_volcanic_encode_int(&ld_i, reg_dump_usc + off);
            }

            /* r5..r7 = MOV cf0..cf2 (reg_dump) or cs0..cs2 (reg_dump_cs),
             * each Wait-Fence W0 (sf=4, fs=0) + CTRL.NOP fw=1 (0x8000069c).
             */
            const enum pco_volcanic_bank wgid_bank =
               reg_dump_cs ? PCO_VOLCANIC_BANK_CS : PCO_VOLCANIC_BANK_CF;
            for (unsigned k = 0U; k < 3U; k++) {
               struct pco_volcanic_mov mv = {
                  .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
                  .cc = PCO_VOLCANIC_CC_EXEC_MASK,
                  .sf = 4U,
                  .fence_set = 0U,
                  .fence_wait = 0U,
                  .elem_size = 0U,
                  .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(5U + k)),
                  .src = pco_vreg(wgid_bank, (uint16_t)k),
                  .bst_len = pco_vreg_none(),
                  .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
                  .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
                  .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
               };
               off += pco_volcanic_encode_mov(&mv, reg_dump_usc + off);
               off += pco_volcanic_encode_ctrl(&nop_w1, reg_dump_usc + off);
            }

            /* 8x DMA.ST (sf=4 W0, fs=0, fw=0, bypass+coh, burst=4) + NOP/END fw=1 */
            for (unsigned k = 0U; k < 8U; k++) {
               struct pco_volcanic_dma st = {
                  .op = PCO_VOLCANIC_DMA_ST,
                  .cc = PCO_VOLCANIC_CC_ALWAYS,
                  .sf = 4U,
                  .fence_set = 0U,
                  .fence_wait = 0U,
                  .cache_bypass = true,
                  .cache_coherent = true,
                  .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(1U + k)),
                  .index = pco_vreg_none(),
                  .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
                  .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(10U + k)),
                  .dst = pco_vreg_none(),
                  .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
                  .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
                  .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
                  .aux_state = pco_vreg_none(),
               };
               off += pco_volcanic_encode_dma(&st, reg_dump_usc + off);
               if (k < 7U)
                  off += pco_volcanic_encode_ctrl(&nop_w1, reg_dump_usc + off);
            }

            const struct pco_volcanic_ctrl end = {
               .op = PCO_VOLCANIC_CTRL_END,
               .fence_wait = 1U,
            };
            off += pco_volcanic_encode_ctrl(&end, reg_dump_usc + off);
            assert(off <= ARRAY_SIZE(reg_dump_usc));
            reg_dump_bytes = off * sizeof(uint32_t);
         }
         const pco_data *cs_data = pco_shader_data(shader);
         const unsigned bin_size = use_nop_usc     ? sizeof(volcanic_ctrl_end_usc) :
                                   use_min_dma_st  ? min_dma_st_bytes :
                                   use_reg_dump    ? reg_dump_bytes :
                                                     pco_shader_binary_size(shader);
         const void *bin_data = use_nop_usc     ? (const void *)volcanic_ctrl_end_usc :
                                use_min_dma_st  ? (const void *)min_dma_st_usc :
                                use_reg_dump    ? (const void *)reg_dump_usc :
                                                  pco_shader_binary_data(shader);

         pipeline->compute.usc_temps =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_USC ||
             bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
               ? 0U
               : use_min_dma_st ? 3U
               : use_reg_dump   ? 18U
                                : cs_data->common.temps;
         const uint32_t min_vtxins = pvr_volcanic_get_min_vtxins();
         pipeline->compute.usc_vtxins =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
               ? 0U
               : MAX2(cs_data->common.vtxins, min_vtxins);
         pipeline->compute.usc_coeffs =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
               ? 0U
               : cs_data->common.coeffs;
         pipeline->compute.usc_shareds = cs_data->common.shareds;
         pipeline->compute.entry_offset =
            (use_nop_usc || use_min_dma_st || use_reg_dump)
               ? 0U
               : cs_data->common.entry_offset;

         for (unsigned s = 0; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
            if (cs_data->common.desc_sets[s].used &&
                cs_data->common.desc_sets[s].range.count > 0U) {
               pipeline->compute.desc_set_used_mask |= BITFIELD_BIT(s);
               pipeline->compute.desc_set_ranges[s] =
                  cs_data->common.desc_sets[s].range;
            }
         }

         if (encode_status == PCO_ENCODE_STATUS_OK && bin_size > 0U && bin_data) {
            result = pvr_gpu_upload_usc(device,
                                        bin_data,
                                        bin_size,
                                        cache_line_size,
                                        &pipeline->compute.shader_bo);
            if (result == VK_SUCCESS) {
               result = pvr_volcanic_upload_compute_pds(device,
                                                        pipeline,
                                                        cs_data,
                                                        pAllocator);
            }
            if (result != VK_SUCCESS) {
               pvr_bo_suballoc_free(pipeline->compute.shader_bo);
               pipeline->compute.shader_bo = NULL;
               ralloc_free(pipeline->compute.nir_str);
               ralloc_free(mem_ctx);
               if (pipeline->layout)
                  vk_pipeline_layout_unref(&device->vk, pipeline->layout);
               vk_object_free(&device->vk, pAllocator, pipeline);
               break;
            }

            pipeline->compute.binary_copy =
               vk_alloc2(&device->vk.alloc,
                         pAllocator,
                         bin_size,
                         8,
                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
            if (pipeline->compute.binary_copy) {
               memcpy(pipeline->compute.binary_copy, bin_data, bin_size);
               pipeline->compute.binary_size = bin_size;
            }
            pipeline->binary_encoded = true;
         }
      }

      ralloc_free(mem_ctx);

      if (!pipeline->binary_encoded) {
         pvr_finishme(
            "Volcanic compute pipeline SPIR-V->NIR compiled "
            "(wg=%ux%ux%u, subgroup=%u, instrs=%u); shader used unimplemented "
            "Volcanic USC op (fail-closed).",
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
      pipeline->binary_encoded = false;

      pipeline->graphics.topology = info->pInputAssemblyState
                                       ? info->pInputAssemblyState->topology
                                       : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      if (info->pRasterizationState) {
         pipeline->graphics.cull_mode = info->pRasterizationState->cullMode;
         pipeline->graphics.front_face = info->pRasterizationState->frontFace;
         pipeline->graphics.depth_bias_enable =
            info->pRasterizationState->depthBiasEnable;
      } else {
         pipeline->graphics.cull_mode = VK_CULL_MODE_NONE;
         pipeline->graphics.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
      }
      if (info->pDepthStencilState) {
         pipeline->graphics.depth_write_enable =
            info->pDepthStencilState->depthWriteEnable;
         pipeline->graphics.depth_compare_op =
            info->pDepthStencilState->depthCompareOp;
      } else {
         pipeline->graphics.depth_write_enable = false;
         pipeline->graphics.depth_compare_op = VK_COMPARE_OP_ALWAYS;
      }
      if (info->pViewportState) {
         if (info->pViewportState->viewportCount > 0U &&
             info->pViewportState->pViewports) {
            pipeline->graphics.has_static_viewport = true;
            pipeline->graphics.static_viewport =
               info->pViewportState->pViewports[0];
         }
         if (info->pViewportState->scissorCount > 0U &&
             info->pViewportState->pScissors) {
            pipeline->graphics.has_static_scissor = true;
            pipeline->graphics.static_scissor =
               info->pViewportState->pScissors[0];
         }
      }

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
                                                 NULL,
                                                 &instrs,
                                                 &encode_status);
         if (result != VK_SUCCESS)
            break;

         (void)encode_status;
         pipeline->graphics.stage_mask |= info->pStages[s].stage;
         if (info->pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT) {
            pipeline->graphics.vs_nir_instr_count = instrs;
            if (info->flags &
                VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
               pipeline->graphics.vs_nir_str = nir_shader_as_str(nir, NULL);
            }
         } else if (info->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            pipeline->graphics.fs_nir_instr_count = instrs;
            if (info->flags &
                VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
               pipeline->graphics.fs_nir_str = nir_shader_as_str(nir, NULL);
            }
         }
      }

      ralloc_free(mem_ctx);

      if (result != VK_SUCCESS) {
         ralloc_free(pipeline->graphics.vs_nir_str);
         ralloc_free(pipeline->graphics.fs_nir_str);
         if (pipeline->layout)
            vk_pipeline_layout_unref(&device->vk, pipeline->layout);
         vk_object_free(&device->vk, pAllocator, pipeline);
         break;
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

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE) {
      pvr_bo_suballoc_free(pipeline->compute.pds_primary.pvr_bo);
      pvr_bo_suballoc_free(pipeline->compute.shader_bo);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->compute.binary_copy);
      ralloc_free(pipeline->compute.nir_str);
   } else if (pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS) {
      pvr_bo_suballoc_free(pipeline->graphics.vs_shader_bo);
      pvr_bo_suballoc_free(pipeline->graphics.fs_shader_bo);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.vs_binary_copy);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.fs_binary_copy);
      ralloc_free(pipeline->graphics.vs_nir_str);
      ralloc_free(pipeline->graphics.fs_nir_str);
   }

   if (pipeline->layout)
      vk_pipeline_layout_unref(&device->vk, pipeline->layout);

   vk_object_free(&device->vk, pAllocator, pipeline);
}

VkResult PVR_PER_ARCH(GetPipelineExecutablePropertiesKHR)(
   VkDevice _device,
   const VkPipelineInfoKHR *pPipelineInfo,
   uint32_t *pExecutableCount,
   VkPipelineExecutablePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, pPipelineInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR,
                          out,
                          pProperties,
                          pExecutableCount);

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE) {
      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR, &out, props) {
         props->stages = VK_SHADER_STAGE_COMPUTE_BIT;
         VK_COPY_STR(props->name, "compute");
         VK_COPY_STR(props->description, "Volcanic Vulkan Compute Shader");
         props->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }
   } else if (pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS) {
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_VERTEX_BIT;
            VK_COPY_STR(props->name, "vertex");
            VK_COPY_STR(props->description, "Volcanic Vulkan Vertex Shader");
            props->subgroupSize = device->pdevice->vk.properties.subgroupSize;
         }
      }
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_FRAGMENT_BIT;
            VK_COPY_STR(props->name, "fragment");
            VK_COPY_STR(props->description, "Volcanic Vulkan Fragment Shader");
            props->subgroupSize = device->pdevice->vk.properties.subgroupSize;
         }
      }
   }

   return vk_outarray_status(&out);
}

VkResult PVR_PER_ARCH(GetPipelineExecutableStatisticsKHR)(
   VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pStatisticCount,
   VkPipelineExecutableStatisticKHR *pStatistics)
{
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR,
                          out,
                          pStatistics,
                          pStatisticCount);
   (void)_device;

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE &&
       pExecutableInfo->executableIndex == 0U) {
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "Volcanic USC Binary Size");
         VK_COPY_STR(stat->description,
                     "Encoded Volcanic USC machine code size in bytes");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.binary_size;
      }
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "USC Temps");
         VK_COPY_STR(stat->description, "Allocated USC temporary registers");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.usc_temps;
      }
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "USC Shareds");
         VK_COPY_STR(stat->description, "Allocated USC shared registers");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.usc_shareds;
      }
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "NIR Instructions");
         VK_COPY_STR(stat->description, "NIR instruction count prior to PCO");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.nir_instr_count;
      }
   }

   return vk_outarray_status(&out);
}

static bool pvr_volcanic_write_ir_bytes(
   VkPipelineExecutableInternalRepresentationKHR *ir,
   const void *data,
   size_t data_len,
   bool is_text)
{
   ir->isText = is_text ? VK_TRUE : VK_FALSE;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   if (ir->dataSize < data_len) {
      memcpy(ir->pData, data, ir->dataSize);
      return false;
   }

   memcpy(ir->pData, data, data_len);
   ir->dataSize = data_len;
   return true;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableInternalRepresentationsKHR)(
   VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pInternalRepresentationCount,
   VkPipelineExecutableInternalRepresentationKHR *pInternalRepresentations)
{
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR,
                          out,
                          pInternalRepresentations,
                          pInternalRepresentationCount);
   bool incomplete = false;
   (void)_device;

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE &&
       pExecutableInfo->executableIndex == 0U) {
      if (pipeline->compute.binary_copy && pipeline->compute.binary_size > 0U) {
         vk_outarray_append_typed (
            VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
            VK_COPY_STR(ir->name, "Volcanic USC Binary");
            VK_COPY_STR(ir->description,
                        "Raw encoded PowerVR Volcanic USC machine code bytes");
            if (!pvr_volcanic_write_ir_bytes(ir,
                                             pipeline->compute.binary_copy,
                                             pipeline->compute.binary_size,
                                             false)) {
               incomplete = true;
            }
         }
      }

      if (pipeline->compute.nir_str) {
         vk_outarray_append_typed (
            VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
            VK_COPY_STR(ir->name, "Final NIR shader IR");
            VK_COPY_STR(ir->description,
                        "Final NIR shader IR lowered for Volcanic PCO");
            if (!pvr_volcanic_write_ir_bytes(
                   ir,
                   pipeline->compute.nir_str,
                   strlen(pipeline->compute.nir_str) + 1U,
                   true)) {
               incomplete = true;
            }
         }
      }
   }

   return incomplete ? VK_INCOMPLETE : vk_outarray_status(&out);
}
