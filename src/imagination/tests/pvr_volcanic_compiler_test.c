/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_device_info.h"
#include "util/ralloc.h"
#include "util/shader_stats.h"

static bool shader_has_intrinsic(const nir_shader *nir, nir_intrinsic_op op)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            if (nir_instr_as_intrinsic(instr)->intrinsic == op)
               return true;
         }
      }
   }

   return false;
}

static bool shader_has_atomic_ior(const nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_deref_atomic ||
                 intr->intrinsic == nir_intrinsic_shared_atomic) &&
                nir_intrinsic_atomic_op(intr) == nir_atomic_op_ior) {
               return true;
            }
         }
      }
   }

   return false;
}

static unsigned shader_find_usclib_barrier_slots(const nir_shader *nir)
{
   if (!shader_has_intrinsic(nir, nir_intrinsic_mutex_pco))
      return 0U;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_ieq && alu->op != nir_op_ine)
               continue;

            for (unsigned s = 0; s < 2; ++s) {
               if (!nir_src_is_const(alu->src[s].src))
                  continue;

               nir_instr *other = nir_def_instr(alu->src[1 - s].src.ssa);
               if (other->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(other)->intrinsic ==
                      nir_intrinsic_load_shared) {
                  uint32_t val = nir_src_as_uint(alu->src[s].src);
                  if (val > 1U)
                     return val;
               }
            }
         }
      }
   }

   return 0U;
}

static void init_compute_pco_data(pco_data *data, const nir_shader *nir)
{
   memset(data, 0, sizeof(*data));

   if (BITSET_TEST(nir->info.system_values_read,
                   SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
      data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] = (pco_range){
         .start = 0,
         .count = 1,
      };
      data->common.vtxins = 1;
   }

   if (nir->info.shared_size > 0) {
      unsigned shared_dwords = DIV_ROUND_UP(nir->info.shared_size, 4U);
      data->cs.shmem = (pco_range){
         .start = 0,
         .count = shared_dwords,
      };
      data->common.coeffs = shared_dwords;
   }
}

static pco_shader *compile_compute_end_to_end(pco_ctx *ctx,
                                              nir_shader *nir,
                                              pco_data *data,
                                              void *mem_ctx)
{
   pco_preprocess_nir(ctx, nir, data);
   nir_validate_shader(nir, "after pco_preprocess_nir");

   pco_lower_nir(ctx, nir, data);
   nir_validate_shader(nir, "after pco_lower_nir");

   pco_postprocess_nir(ctx, nir, data);
   nir_validate_shader(nir, "after pco_postprocess_nir");

   init_compute_pco_data(data, nir);
   data->cs.workgroup_size[0] = nir->info.workgroup_size[0];
   data->cs.workgroup_size[1] = nir->info.workgroup_size[1];
   data->cs.workgroup_size[2] = nir->info.workgroup_size[2];

   pco_shader *shader = pco_trans_nir(ctx, nir, data, mem_ctx);
   assert(shader != NULL);

   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   return shader;
}

static void test_target_metadata(const struct pvr_device_info *rogue_info,
                                 const struct pvr_device_info *volcanic_info,
                                 const struct pvr_device_runtime_info *rt_info)
{
   struct pco_target_info rogue_target = { 0 };
   struct pco_target_info volcanic_target = { 0 };

   pco_get_target_info(rogue_info, &rogue_target);
   pco_get_target_info(volcanic_info, &volcanic_target);

   /* Rogue BXS-4-64 baseline. */
   assert(rogue_target.arch == PVR_DEVICE_ARCH_ROGUE);
   assert(rogue_target.subgroup_size == 32U);
   assert(rogue_target.ballot_bit_size == 32U);
   assert(rogue_target.ballot_components == 1U);
   assert(rogue_target.max_instances_per_task == 32U);
   assert(rogue_target.max_compute_workgroup_invocations == 512U);
   assert(rogue_target.max_compute_workgroup_subgroups == 16U);
   assert(rogue_target.tile_size_x == 16U && rogue_target.tile_size_y == 16U);
   assert(rogue_target.mmu_version == 3U);
   assert(!rogue_target.uses_volcanic_usc_isa);
   assert(rogue_target.binary_encoding_supported);
   assert(pco_arch_supports_binary_encoding(rogue_info));

   /* Volcanic DXT-48-1536 delta. */
   assert(volcanic_target.arch == PVR_DEVICE_ARCH_VOLCANIC);
   assert(volcanic_target.subgroup_size == 128U);
   assert(volcanic_target.ballot_bit_size == 128U);
   assert(volcanic_target.ballot_components == 4U);
   assert(volcanic_target.max_instances_per_task == 128U);
   assert(volcanic_target.max_compute_workgroup_invocations == 512U);
   assert(volcanic_target.max_compute_workgroup_subgroups == 4U);
   assert(volcanic_target.usc_slots == 64U);
   assert(volcanic_target.unified_store_depth == 256U);
   assert(volcanic_target.num_spus == 2U);
   assert(volcanic_target.num_clusters == 6U);
   assert(volcanic_target.tile_size_x == 32U && volcanic_target.tile_size_y == 32U);
   assert(volcanic_target.mmu_version == 4U);
   assert(volcanic_target.fbcdc_algorithm == 5U);
   assert(volcanic_target.fbcdc_architecture == 6U);
   assert(volcanic_target.uses_volcanic_usc_isa);
   assert(!volcanic_target.binary_encoding_supported);
   assert(!pco_arch_supports_binary_encoding(volcanic_info));
   assert(!volcanic_target.supports_bda_40bit_global);
   assert(volcanic_target.has_brn65104);
   assert(volcanic_target.has_brn69700);
   assert(volcanic_target.has_brn74812);
   assert(volcanic_target.has_brn77899);

   /* Multi-BVNC Volcanic check (synthetic CXTP-48-1536 profile with no DXT BRNs). */
   struct pvr_device_info cxtp_info = *volcanic_info;
   cxtp_info.ident.public_name = "CXTP-48-1536";
   cxtp_info.ident.b = 72U;
   cxtp_info.ident.v = 0U;
   cxtp_info.quirks = (struct pvr_device_quirks){ 0 };

   struct pco_target_info cxtp_target = { 0 };
   pco_get_target_info(&cxtp_info, &cxtp_target);
   assert(cxtp_target.arch == PVR_DEVICE_ARCH_VOLCANIC);
   assert(cxtp_target.subgroup_size == 128U);
   assert(cxtp_target.ballot_bit_size == 128U);
   assert(cxtp_target.ballot_components == 4U);
   assert(cxtp_target.max_compute_workgroup_invocations == 512U);
   assert(cxtp_target.max_compute_workgroup_subgroups == 4U);
   assert(cxtp_target.uses_volcanic_usc_isa);
   assert(!cxtp_target.binary_encoding_supported);
   assert(!cxtp_target.has_brn65104 && !cxtp_target.has_brn69700 &&
          !cxtp_target.has_brn74812 && !cxtp_target.has_brn77899);

   /* Context accessors. */
   pco_ctx *rogue_ctx = pco_ctx_create(rogue_info, rt_info, NULL);
   pco_ctx *volcanic_ctx = pco_ctx_create(volcanic_info, rt_info, NULL);
   pco_ctx *cxtp_ctx = pco_ctx_create(&cxtp_info, rt_info, NULL);
   assert(rogue_ctx && volcanic_ctx && cxtp_ctx);
   assert(pco_ctx_subgroup_size(rogue_ctx) == 32U);
   assert(pco_ctx_subgroup_size(volcanic_ctx) == 128U);
   assert(pco_ctx_subgroup_size(cxtp_ctx) == 128U);
   assert(pco_ctx_nir_options(volcanic_ctx)->max_samples == 4U);
   assert(pco_ctx_spirv_options(volcanic_ctx)->phys_ssbo_addr_format ==
          nir_address_format_2x32bit_global);
   ralloc_free(cxtp_ctx);
   ralloc_free(volcanic_ctx);
   ralloc_free(rogue_ctx);
}

static void test_volcanic_128wide_ballot(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_128wide_ballot");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 512;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 128;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *sg_size = nir_load_subgroup_size(&b);
   nir_def *num_sg = nir_load_num_subgroups(&b);
   nir_def *sg_id = nir_load_subgroup_id(&b);
   nir_def *elected = nir_elect(&b, 1);

   nir_def *pred = nir_ieq_imm(&b, nir_iand_imm(&b, lane, 1), 0);
   nir_def *ballot = nir_ballot(&b, 4, 32, pred);

   nir_def *cnt_red = nir_ballot_bit_count_reduce(&b, ballot);
   nir_def *cnt_inc = nir_ballot_bit_count_inclusive(&b, ballot);
   nir_def *cnt_exc = nir_ballot_bit_count_exclusive(&b, ballot);
   nir_def *lsb = nir_ballot_find_lsb(&b, ballot);
   nir_def *msb = nir_ballot_find_msb(&b, ballot);
   nir_def *bit_extract = nir_ballot_bitfield_extract(&b, ballot, lane);
   nir_def *inv_ballot = nir_inverse_ballot(&b, ballot);

   nir_def *eq_mask = nir_load_subgroup_eq_mask(&b, 4, 32);
   nir_def *ge_mask = nir_load_subgroup_ge_mask(&b, 4, 32);
   nir_def *gt_mask = nir_load_subgroup_gt_mask(&b, 4, 32);
   nir_def *le_mask = nir_load_subgroup_le_mask(&b, 4, 32);
   nir_def *lt_mask = nir_load_subgroup_lt_mask(&b, 4, 32);

   nir_def *masks_xor =
      nir_ixor(&b,
               nir_ixor(&b, nir_ixor(&b, eq_mask, ge_mask), gt_mask),
               nir_ixor(&b, le_mask, lt_mask));
   nir_def *mask_fold =
      nir_ixor(&b,
               nir_ixor(&b, nir_channel(&b, masks_xor, 0), nir_channel(&b, masks_xor, 1)),
               nir_ixor(&b, nir_channel(&b, masks_xor, 2), nir_channel(&b, masks_xor, 3)));

   nir_def *acc = nir_iadd(&b, sg_size, num_sg);
   acc = nir_iadd(&b, acc, sg_id);
   acc = nir_iadd(&b, acc, nir_b2i32(&b, elected));
   acc = nir_iadd(&b, acc, cnt_red);
   acc = nir_iadd(&b, acc, cnt_inc);
   acc = nir_iadd(&b, acc, cnt_exc);
   acc = nir_iadd(&b, acc, lsb);
   acc = nir_iadd(&b, acc, msb);
   acc = nir_iadd(&b, acc, nir_b2i32(&b, bit_extract));
   acc = nir_iadd(&b, acc, nir_b2i32(&b, inv_ballot));
   acc = nir_ixor(&b, acc, mask_fold);

   nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x1000), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, acc, addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "volcanic_128wide_ballot preprocess");

   /* Every high-level ballot/mask/subgroup-query intrinsic must be lowered. */
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_relaxed));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bit_count_reduce));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bit_count_inclusive));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bit_count_exclusive));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_find_lsb));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_find_msb));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bitfield_extract));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_inverse_ballot));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_size));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_num_subgroups));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_id));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_invocation));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_eq_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_ge_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_gt_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_le_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_lt_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_elect));
   assert(shader_has_atomic_ior(b.shader));

   /* Lower through full PCO IR + RA + fail-closed Volcanic encode. */
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "volcanic_128wide_ballot lower");

   /* 512 invocations / 128-wide = 4 subgroups * 4 uvec4 words * 4 bytes = 64B. */
   assert(b.shader->info.shared_size == 64U);

   pco_postprocess_nir(volcanic_ctx, b.shader, &data);
   init_compute_pco_data(&data, b.shader);
   data.cs.workgroup_size[0] = 512;
   data.cs.workgroup_size[1] = 1;
   data.cs.workgroup_size[2] = 1;

   pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
   assert(shader != NULL);
   pco_process_ir(volcanic_ctx, shader);
   pco_encode_ir(volcanic_ctx, shader);

   assert(pco_shader_encode_status(shader) ==
          PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
   assert(pco_shader_binary_size(shader) == 0U);
   struct pvr_stats stats = pco_get_pvr_stats(shader);
   assert(stats.rogue.code_size == 0U);
   assert(stats.rogue.inst_group_count > 0U);

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_128wide_shuffle_rotate(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_128wide_shuffle");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 128;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *val32 = nir_iadd_imm(&b, lane, 7);
   nir_def *val1 = nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0);

   /* 32-bit shuffle, relative shuffle, rotate, clustered rotate, read_invocation. */
   nir_def *shuf = nir_shuffle(&b, val32, nir_iand_imm(&b, nir_isub_imm(&b, 127, lane), 127));
   nir_def *shuf_xor = nir_shuffle_xor(&b, shuf, nir_imm_int(&b, 64));
   nir_def *shuf_up = nir_shuffle_up(&b, shuf_xor, nir_imm_int(&b, 1));
   nir_def *shuf_dn = nir_shuffle_down(&b, shuf_up, nir_imm_int(&b, 1));
   nir_def *rot = nir_rotate(&b, shuf_dn, nir_imm_int(&b, 3), .cluster_size = 0);
   nir_def *rot_cl = nir_rotate(&b, rot, nir_imm_int(&b, 5), .cluster_size = 64);
   nir_def *read_inv = nir_read_invocation(&b, rot_cl, nir_imm_int(&b, 99));
   nir_def *read_first = nir_read_first_invocation(&b, read_inv);

   /* 1-bit boolean shuffle/rotate/read_invocation (must not trip nir_lower_subgroups
    * assert(ballot_components == 1) on 128-wide Volcanic!).
    */
   nir_def *b_shuf = nir_shuffle(&b, val1, nir_imm_int(&b, 65));
   nir_def *b_xor = nir_shuffle_xor(&b, b_shuf, nir_imm_int(&b, 32));
   nir_def *b_rot = nir_rotate(&b, b_xor, nir_imm_int(&b, 7), .cluster_size = 32);
   nir_def *b_read = nir_read_invocation(&b, b_rot, nir_imm_int(&b, 127));
   nir_def *b_first = nir_read_first_invocation(&b, b_read);

   nir_def *out = nir_iadd(&b, read_first, nir_b2i32(&b, b_first));
   nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x2000), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, out, addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);

   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle_xor));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle_up));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle_down));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_rotate));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_read_invocation));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_read_first_invocation));
   assert(pco_shader_encode_status(shader) ==
          PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
   assert(pco_shader_binary_size(shader) == 0U);
   assert(pco_get_pvr_stats(shader).rogue.inst_group_count > 0U);

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_128wide_vote_and_reductions(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_128wide_reduce");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 512;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 128;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *fval = nir_u2f32(&b, lane);
   nir_def *bval = nir_ult_imm(&b, lane, 96);

   /* Vote operations (including vote_ieq, vote_feq, quad_vote). */
   nir_def *v_any = nir_vote_any(&b, 1, bval);
   nir_def *v_all = nir_vote_all(&b, 1, bval);
   nir_def *v_ieq = nir_vote_ieq(&b, 1, lane);
   nir_def *v_feq = nir_vote_feq(&b, 1, fval);
   nir_def *q_any = nir_quad_vote_any(&b, 1, bval);
   nir_def *q_all = nir_quad_vote_all(&b, 1, bval);

   /* 32-bit reductions: full 128, clustered 64, clustered 16, inclusive/exclusive scan. */
   nir_def *r_sum128 =
      nir_reduce(&b, lane, .reduction_op = nir_op_iadd, .cluster_size = 128);
   nir_def *r_fadd64 =
      nir_reduce(&b, fval, .reduction_op = nir_op_fadd, .cluster_size = 64);
   nir_def *r_umax16 =
      nir_reduce(&b, lane, .reduction_op = nir_op_umax, .cluster_size = 16);
   nir_def *s_inc = nir_inclusive_scan(&b, lane, .reduction_op = nir_op_iadd);
   nir_def *s_exc = nir_exclusive_scan(&b, lane, .reduction_op = nir_op_imul);

   /* 1-bit boolean reductions/scans (handled directly in pco_nir_lower_subgroups on 128-wide). */
   nir_def *br_and128 =
      nir_reduce(&b, bval, .reduction_op = nir_op_iand, .cluster_size = 128);
   nir_def *br_or64 =
      nir_reduce(&b, bval, .reduction_op = nir_op_ior, .cluster_size = 64);
   nir_def *br_xor32 =
      nir_reduce(&b, bval, .reduction_op = nir_op_ixor, .cluster_size = 32);
   nir_def *bs_inc = nir_inclusive_scan(&b, bval, .reduction_op = nir_op_ior);
   nir_def *bs_exc = nir_exclusive_scan(&b, bval, .reduction_op = nir_op_iand);

   nir_def *votes =
      nir_ior(&b,
              nir_ior(&b, nir_iand(&b, v_any, v_all), nir_iand(&b, v_ieq, v_feq)),
              nir_ior(&b, q_any, q_all));
   nir_def *bool_reds =
      nir_ixor(&b,
               nir_ior(&b, br_and128, br_or64),
               nir_ixor(&b, br_xor32, nir_iand(&b, bs_inc, bs_exc)));

   nir_def *out = nir_iadd(&b, r_sum128, nir_f2u32(&b, r_fadd64));
   out = nir_iadd(&b, out, r_umax16);
   out = nir_iadd(&b, out, s_inc);
   out = nir_iadd(&b, out, s_exc);
   out = nir_iadd(&b, out, nir_b2i32(&b, votes));
   out = nir_iadd(&b, out, nir_b2i32(&b, bool_reds));

   nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x3000), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, out, addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);

   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_reduce));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_inclusive_scan));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_exclusive_scan));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_vote_ieq));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_vote_feq));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_quad_vote_any));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_quad_vote_all));
   assert(pco_shader_encode_status(shader) ==
          PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
   assert(pco_shader_binary_size(shader) == 0U);
   assert(pco_get_pvr_stats(shader).rogue.inst_group_count > 0U);

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_barriers(pco_ctx *volcanic_ctx, pco_ctx *rogue_ctx)
{
   /* Case 1: Volcanic 128-wide, wg_size=128 -> single slot, barrier elided. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "barrier_volcanic_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(volcanic_ctx));
      assert(progress);
      assert(!data.common.uses.usclib);
      assert(b.shader->info.shared_size == 0U);
      assert(shader_find_usclib_barrier_slots(b.shader) == 0U);
      assert(!shader_has_intrinsic(b.shader, nir_intrinsic_barrier));
      ralloc_free(b.shader);
   }

   /* Case 2: Volcanic 128-wide, wg_size=512 -> 4 hardware slots (NOT 16!). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "barrier_volcanic_512");
      b.shader->info.workgroup_size[0] = 512;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(volcanic_ctx));
      assert(progress);
      assert(data.common.uses.usclib);
      assert(b.shader->info.shared_size == 8U);
      assert(shader_find_usclib_barrier_slots(b.shader) == 4U);
      ralloc_free(b.shader);
   }

   /* Case 3: Volcanic 128-wide, wg_size=256 -> 2 hardware slots (vs 8 on Rogue). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "barrier_volcanic_256");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(volcanic_ctx));
      assert(progress);
      assert(data.common.uses.usclib);
      assert(shader_find_usclib_barrier_slots(b.shader) == 2U);
      ralloc_free(b.shader);
   }

   /* Case 4: Rogue 32-wide, wg_size=128 -> 4 hardware slots. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(rogue_ctx),
                                                     "barrier_rogue_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(rogue_ctx));
      assert(progress);
      assert(data.common.uses.usclib);
      assert(shader_find_usclib_barrier_slots(b.shader) == 4U);
      ralloc_free(b.shader);
   }
}

static void test_volcanic_shared_io_to_global(pco_ctx *volcanic_ctx,
                                              pco_ctx *rogue_ctx)
{
   /* Volcanic wg_size=128 fits in a single slot -> uses load_slot_num_pco. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "shmem_volcanic_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 64;
      nir_store_shared(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                       .write_mask = 1, .align_mul = 4);

      assert(pco_nir_lower_shared_io_to_global(b.shader, 64U,
                                               pco_ctx_subgroup_size(volcanic_ctx)));
      assert(shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco));
      ralloc_free(b.shader);
   }

   /* Rogue wg_size=128 spans 4 slots -> per-cluster only (no load_slot_num_pco). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(rogue_ctx),
                                                     "shmem_rogue_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 64;
      nir_store_shared(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                       .write_mask = 1, .align_mul = 4);

      assert(pco_nir_lower_shared_io_to_global(b.shader, 14U,
                                               pco_ctx_subgroup_size(rogue_ctx)));
      assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco));
      ralloc_free(b.shader);
   }

   /* Volcanic wg_size=256 spans 2 slots -> per-cluster only (no load_slot_num_pco). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "shmem_volcanic_256");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 64;
      nir_store_shared(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                       .write_mask = 1, .align_mul = 4);

      assert(pco_nir_lower_shared_io_to_global(b.shader, 64U,
                                               pco_ctx_subgroup_size(volcanic_ctx)));
      assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco));
      ralloc_free(b.shader);
   }
}

static void compile_and_check_minimal_shaders(pco_ctx *ctx, bool expect_encoded)
{
   void *mem_ctx = ralloc_context(NULL);

   /* 1. Minimal compute shader. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "minimal_cs");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = pco_ctx_subgroup_size(ctx);
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_iadd_imm(&b, idx, 1);
      nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x4000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, val, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, mem_ctx);
      struct pvr_stats stats = pco_get_pvr_stats(shader);

      if (expect_encoded) {
         assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
         assert(pco_shader_binary_size(shader) > 0U);
         assert(pco_shader_binary_data(shader) != NULL);
         assert(stats.rogue.code_size == pco_shader_binary_size(shader));
      } else {
         assert(pco_shader_encode_status(shader) ==
                PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
         assert(pco_shader_binary_size(shader) == 0U);
         assert(stats.rogue.code_size == 0U);
         assert(stats.rogue.inst_group_count > 0U);
      }

      ralloc_free(b.shader);
   }

   /* 2. Minimal triangle vertex shader (gl_Position = vec4(0, 0, 0, 1)). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                     pco_ctx_nir_options(ctx),
                                                     "minimal_triangle_vs");
      b.shader->info.internal = false;
      nir_variable *pos_out = nir_variable_create(b.shader,
                                                  nir_var_shader_out,
                                                  glsl_vec4_type(),
                                                  "gl_Position");
      pos_out->data.location = VARYING_SLOT_POS;
      nir_store_var(&b,
                    pos_out,
                    nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    0xf);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);

      data.vs.varyings[VARYING_SLOT_POS] = (pco_range){
         .start = 0,
         .count = 4,
      };
      data.vs.varyings[VARYING_SLOT_PSIZ] = (pco_range){
         .start = 4,
         .count = 1,
      };
      data.vs.vtxouts = 5;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      assert(shader != NULL);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      if (expect_encoded) {
         assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
         assert(pco_shader_binary_size(shader) > 0U);
      } else {
         assert(pco_shader_encode_status(shader) ==
                PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
         assert(pco_shader_binary_size(shader) == 0U);
         assert(pco_get_pvr_stats(shader).rogue.inst_group_count > 0U);
      }

      ralloc_free(b.shader);
   }

   /* 3. Minimal triangle fragment shader (outColor = vec4(1, 0, 0, 1)). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "minimal_triangle_fs");
      b.shader->info.internal = false;
      nir_variable *color_out = nir_variable_create(b.shader,
                                                    nir_var_shader_out,
                                                    glsl_vec4_type(),
                                                    "outColor");
      color_out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b,
                    color_out,
                    nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){
         .start = 0,
         .count = 1,
      };
      data.fs.meta = (pco_range){
         .start = 0,
         .count = 1,
      };
      data.common.shareds = 1;
      data.fs.rasterization_samples = 1;
      const nir_lower_blend_channel replace = {
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_ONE,
         .dst_factor = PIPE_BLENDFACTOR_ZERO,
      };
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xf;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      assert(shader != NULL);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      if (expect_encoded) {
         assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
         assert(pco_shader_binary_size(shader) > 0U);
      } else {
         assert(pco_shader_encode_status(shader) ==
                PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
         assert(pco_shader_binary_size(shader) == 0U);
         assert(pco_get_pvr_stats(shader).rogue.inst_group_count > 0U);
      }

      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

int main(void)
{
   struct pvr_device_info rogue_info = { 0 };
   struct pvr_device_info volcanic_info = { 0 };
   struct pvr_device_runtime_info runtime_info = {
      .cdm_max_local_mem_size_regs = 4096U,
   };

   assert(pvr_device_info_init(&rogue_info, PVR_BVNC_PACK(36, 53, 104, 796)) == 0);
   assert(pvr_device_info_init(&volcanic_info, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0);

   test_target_metadata(&rogue_info, &volcanic_info, &runtime_info);

   pco_ctx *rogue_ctx = pco_ctx_create(&rogue_info, &runtime_info, NULL);
   pco_ctx *volcanic_ctx = pco_ctx_create(&volcanic_info, &runtime_info, NULL);
   assert(rogue_ctx && volcanic_ctx);

   test_volcanic_128wide_ballot(volcanic_ctx);
   test_volcanic_128wide_shuffle_rotate(volcanic_ctx);
   test_volcanic_128wide_vote_and_reductions(volcanic_ctx);
   test_volcanic_barriers(volcanic_ctx, rogue_ctx);
   test_volcanic_shared_io_to_global(volcanic_ctx, rogue_ctx);
   compile_and_check_minimal_shaders(rogue_ctx, true);
   compile_and_check_minimal_shaders(volcanic_ctx, false);

   ralloc_free(volcanic_ctx);
   ralloc_free(rogue_ctx);

   printf("PASS: pvr_volcanic_compiler (multi-BVNC target, 128-wide uvec4 subgroups, barriers, shmem, compute+triangle arch dispatch)\n");
   return 0;
}
