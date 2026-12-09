/*
 * SPDX-License-Identifier: MIT
 */

/* The Laguna kernel's render-job checks, so that the drm-shim refuses
 * what the phone's kernel refuses.
 *
 * On Rango, the kernel driver repacks every render job into its own
 * firmware command and accepts only the subset it can express. The no-op
 * shim used to accept everything, so a submit that the phone answers with
 * -EOPNOTSUPP or -EINVAL looked fine offline. This file mirrors the
 * render-job checks of linux rango-wip/gpu-cleanup-log-1 (6359c12f8),
 * drivers/gpu/drm/imagination/:
 *   - pvr_hwrt.c, laguna_hwrt_init_registers(): the dataset's size,
 *     layers (1..256) and samples (a power of two up to 8);
 *   - pvr_job.c, pvr_geom_job_fw_cmd_init(): geometry flags FIRST|LAST;
 *   - pvr_job.c, pvr_frag_job_fw_cmd_init(): only
 *     DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER among the fragment flags;
 *   - pvr_laguna_render_job_init(): one layer and 1x only (max_rts,
 *     common.teaa) for geometry and fragment jobs, and the stream length
 *     (geometry 56 bytes; fragment 380, or 380 + the D24S8 extension when
 *     the device has that quirk);
 *   - pvr_laguna_pack_frag(): the stream header, exactly one colour
 *     attachment, no occlusion query or view index, the depth/stencil
 *     state with and without the extension, the background PDS words, and
 *     the pipe width and tile count;
 *   - pvr_laguna_validate_d24s8(): the extension's ZLS words, bases and
 *     strides.
 * Not mirrored: the geometry stream contents, the partial-render consistency
 * check, and the checks on buffer addresses against the kernel's heaps
 * (the shim has no VM).
 *
 * The fragment stream layout follows the kernel's
 * rogue_fwif_cmd_frag_stream (pvr_stream_defs.c) for Laguna's features:
 * an 8-byte header (length, padding), then each field aligned to its size;
 * of the feature-dependent fields only isp_xtp_pipe_enable is present,
 * which gives the kernel's 380 bytes.
 *
 * Enabled when the shim poses as Laguna: PVR_SHIM_QUIRKS lists
 * PVR_LAGUNA_GEOM_SHARED_REGS. Each refusal fails the ioctl with that
 * errno, as the kernel does, and prints one line to stderr:
 *   pvr-drm-shim: laguna: <HWRT dataset|geometry job|fragment job>
 *   refused (-<errno>): <reason>
 */

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "drm-uapi/pvr_drm.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "pvr_laguna_checks.h"

#define LAGUNA_GEOM_STREAM_BYTES (44U + 3U * 4U)
#define LAGUNA_FRAG_STREAM_BYTES 380U
#define LAGUNA_D24S8_STREAM_BYTES (LAGUNA_FRAG_STREAM_BYTES + 4U + 3U * 8U)
#define LAGUNA_FRAG1_ZLS_WORDS (BITFIELD_BIT(29) | BITFIELD_BIT(0))
#define LAGUNA_BGOBJVALS_TAG BITFIELD_BIT(9)

/* Byte offsets in the fragment stream (see the file comment). */
enum {
   OFF_LEN = 0,
   OFF_PAD = 4,
   OFF_SCISSOR = 8,
   OFF_DBIAS = 16,
   OFF_OCLQRY = 24,
   OFF_ZLSCTL = 32,
   OFF_ZLS_BASE = 40,
   OFF_SLS_BASE = 48,
   OFF_PBE_WORD = 56, /* [8][3] u64 */
   OFF_BORDER = 248,
   OFF_PDS_BGND = 256, /* [3] u64 */
   OFF_PDS_PR_BGND = 280, /* [3] u64 */
   OFF_USC_CLEAR = 304, /* [8] u32 */
   OFF_PIXEL_OUTPUT_CTRL = 336,
   OFF_BGOBJDEPTH = 340,
   OFF_BGOBJVALS = 344,
   OFF_ISP_AA = 348,
   OFF_XTP_PIPE_ENABLE = 352,
   OFF_ISP_CTL = 356,
   OFF_EVENT_PDS_INFO = 360,
   OFF_VIEW_IDX = 364,
   OFF_EVENT_PDS_DATA = 368,
   OFF_ZLS_STRIDE = 372,
   OFF_SLS_STRIDE = 376,
};
static_assert(OFF_SLS_STRIDE + 4 == LAGUNA_FRAG_STREAM_BYTES, "Laguna fragment stream layout");

struct hwrt_entry {
   uint32_t handle;
   uint32_t width, height, samples, layers;
};

static struct hwrt_entry hwrts[4096];
static uint32_t next_hwrt_handle = 1;

static uint32_t rd32(const uint8_t *s, unsigned off)
{
   uint32_t v;
   memcpy(&v, s + off, sizeof(v));
   return v;
}

static uint64_t rd64(const uint8_t *s, unsigned off)
{
   uint64_t v;
   memcpy(&v, s + off, sizeof(v));
   return v;
}

static int refuse_what(const char *what, int err, const char *why)
{
   fprintf(stderr, "pvr-drm-shim: laguna: %s refused (-%s): %s\n", what,
           err == EINVAL ? "EINVAL" : "EOPNOTSUPP", why);
   return -err;
}

static int refuse(int err, const char *why)
{
   return refuse_what("fragment job", err, why);
}

static unsigned ilog2_u32(uint32_t v)
{
   return v ? 31U - (unsigned)__builtin_clz(v) : 0U;
}

int pvr_laguna_hwrt_create(const struct drm_pvr_ioctl_create_hwrt_dataset_args *args, uint32_t *handle_out)
{
   if (!args->width || args->width - 1 > UINT16_MAX || !args->height || args->height - 1 > UINT16_MAX ||
       !args->layers || args->layers > 256 || !util_is_power_of_two_nonzero(args->samples) || args->samples > 8)
      return refuse_what("HWRT dataset", EINVAL, "size, layers (1..256) or samples (a power of two up to 8)");

   const uint32_t handle = next_hwrt_handle++;
   struct hwrt_entry *e = &hwrts[handle % ARRAY_SIZE(hwrts)];

   *e = (struct hwrt_entry){
      .handle = handle,
      .width = args->width,
      .height = args->height,
      .samples = args->samples,
      .layers = args->layers,
   };
   *handle_out = handle;
   return 0;
}

static const struct hwrt_entry *hwrt_lookup(uint32_t handle)
{
   const struct hwrt_entry *e = &hwrts[handle % ARRAY_SIZE(hwrts)];

   return handle && e->handle == handle ? e : NULL;
}

/* pvr_laguna_validate_d24s8() */
static int validate_d24s8(const uint8_t *s, const uint64_t words[3], uint32_t screen_max)
{
   const uint64_t base = rd64(s, OFF_ZLS_BASE);
   const uint32_t stride = rd32(s, OFF_ZLS_STRIDE);
   const uint32_t xmin = words[1] >> 48, xmax = (words[1] >> 32) & UINT16_MAX;
   const uint32_t ymin = (words[1] >> 16) & UINT16_MAX, ymax = words[1] & UINT16_MAX;
   const uint32_t pixels = ((words[2] >> 32) & UINT16_MAX) + 1;
   const uint32_t row_bytes = pixels * 4;
   const uint32_t height_log = (words[0] >> 29) & 31;
   const uint64_t enables = BITFIELD64_RANGE(12, 2) | BITFIELD64_RANGE(8, 2);

   if ((rd64(s, OFF_ZLSCTL) & ~enables) != BITFIELD64_BIT(17))
      return refuse(EINVAL, "D24S8: ZLSCTL other than zformat D24S8 and the four load/store enables");
   if (rd32(s, OFF_BGOBJDEPTH) > BITFIELD_MASK(24))
      return refuse(EINVAL, "D24S8: background depth wider than 24 bits");
   if ((rd32(s, OFF_BGOBJVALS) & ~BITFIELD_MASK(8)) != LAGUNA_BGOBJVALS_TAG)
      return refuse(EINVAL, "D24S8: background values other than the tag enable and a stencil byte");
   if ((base & 15) || base != rd64(s, OFF_SLS_BASE) || !stride || stride != rd32(s, OFF_SLS_STRIDE))
      return refuse(EINVAL, "D24S8: base not 16-aligned, depth and stencil bases or strides differ, or no stride");
   if ((words[0] & ~BITFIELD64_RANGE(24, 10)) || (words[2] & ~BITFIELD64_RANGE(32, 16)))
      return refuse(EINVAL, "D24S8: ZLS word bits outside size_x/y_log2 and the stride");
   if (((words[0] >> 24) & 31) != ilog2_u32(pixels))
      return refuse(EINVAL, "D24S8: size_x_log2 is not log2 of the row pitch in pixels");
   if (xmin > xmax || ymin > ymax || xmax > (screen_max & UINT16_MAX) || ymax > (screen_max >> 16) ||
       xmax >= pixels || ilog2_u32(ymax + 1) > height_log)
      return refuse(EINVAL, "D24S8: render rectangle outside the screen or the image");
   if ((uint64_t)row_bytes * MAX2((uint64_t)1 << height_log, (uint64_t)ymax + 1) > stride)
      return refuse(EINVAL, "D24S8: the image is larger than the layer stride");
   return 0;
}

static int check_geom_job(const struct drm_pvr_job *job)
{
   const struct hwrt_entry *rt = hwrt_lookup(job->hwrt.set_handle);

   if (job->flags != (DRM_PVR_SUBMIT_JOB_GEOM_CMD_FIRST | DRM_PVR_SUBMIT_JOB_GEOM_CMD_LAST))
      return refuse_what("geometry job", EOPNOTSUPP, "flags other than FIRST|LAST (split geometry)");
   if (!rt)
      return refuse_what("geometry job", EINVAL, "no HWRT dataset");
   if (rt->layers != 1 || rt->samples > 1)
      return refuse_what("geometry job", EOPNOTSUPP, "HWRT dataset with more than one layer or more than one sample (CP4A reload is 1 layer at 1x)");
   if (job->cmd_stream_len != LAGUNA_GEOM_STREAM_BYTES)
      return refuse_what("geometry job", EINVAL, "stream length is not 56 bytes");
   return 0;
}

static int check_frag_job(const struct drm_pvr_job *job, bool has_d24s8_quirk)
{
   const struct hwrt_entry *rt = hwrt_lookup(job->hwrt.set_handle);
   const uint8_t *s = (const uint8_t *)(uintptr_t)job->cmd_stream;
   const uint32_t len = job->cmd_stream_len;
   uint64_t words[3] = { 0 };

   /* pvr_frag_job_init() */
   if (job->flags & ~DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER)
      return refuse(EOPNOTSUPP, "fragment flags other than PARTIAL_RENDER");
   if (!rt)
      return refuse(EINVAL, "no HWRT dataset");

   /* pvr_laguna_render_job_init() */
   if (rt->layers != 1 || rt->samples > 1)
      return refuse(EOPNOTSUPP, "HWRT dataset with more than one layer or more than one sample (CP4A reload is 1 layer at 1x)");
   const bool d24s8 = has_d24s8_quirk && len == LAGUNA_D24S8_STREAM_BYTES;
   if (len != (d24s8 ? LAGUNA_D24S8_STREAM_BYTES : LAGUNA_FRAG_STREAM_BYTES))
      return refuse(EINVAL, "stream length is neither 380 bytes nor 380 plus the D24S8 extension");

   /* pvr_laguna_pack_frag() */
   if (!s || rd32(s, OFF_LEN) != LAGUNA_FRAG_STREAM_BYTES || rd32(s, OFF_PAD))
      return refuse(EINVAL, "stream header");
   if (d24s8) {
      if (rd32(s, LAGUNA_FRAG_STREAM_BYTES) != LAGUNA_FRAG1_ZLS_WORDS)
         return refuse(EINVAL, "D24S8 extension header");
      for (unsigned i = 0; i < 3; i++)
         words[i] = rd64(s, LAGUNA_FRAG_STREAM_BYTES + 4 + 8 * i);
   }

   bool pbe0 = false, pbe_rest = false;
   for (unsigned i = 0; i < 8; i++) {
      for (unsigned j = 0; j < 3; j++) {
         if (!rd64(s, OFF_PBE_WORD + (i * 3 + j) * 8))
            continue;
         if (i)
            pbe_rest = true;
         else
            pbe0 = true;
      }
   }
   if (!pbe0 || pbe_rest)
      return refuse(EOPNOTSUPP, "not exactly one colour attachment (PBE words of attachment 0 only)");

   if (rd64(s, OFF_OCLQRY) || rd32(s, OFF_VIEW_IDX))
      return refuse(EOPNOTSUPP, "occlusion query or view index");

   if (d24s8) {
      const uint32_t screen_max = ((rt->height - 1) << 16) | (rt->width - 1);
      int err = validate_d24s8(s, words, screen_max);
      if (err)
         return err;
   } else if (rd64(s, OFF_ZLSCTL) || rd64(s, OFF_ZLS_BASE) || rd64(s, OFF_SLS_BASE) ||
              rd32(s, OFF_ZLS_STRIDE) || rd32(s, OFF_SLS_STRIDE)) {
      return refuse(EOPNOTSUPP, "depth/stencil load or store without the D24S8 extension");
   } else if (rd32(s, OFF_BGOBJVALS) != LAGUNA_BGOBJVALS_TAG) {
      return refuse(EOPNOTSUPP, "background values other than the tag enable without the D24S8 extension (a stencil clear value)");
   }

   const uint64_t bg0 = rd64(s, OFF_PDS_BGND), pr0 = rd64(s, OFF_PDS_PR_BGND);
   const uint64_t pr1 = rd64(s, OFF_PDS_PR_BGND + 8), pr2 = rd64(s, OFF_PDS_PR_BGND + 16);
   if (!(uint32_t)bg0 || !(uint32_t)pr0 || !(pr0 >> 32) || !pr1 || !(pr2 & UINT16_MAX) || !(pr2 >> 27)) {
      fprintf(stderr, "pvr-drm-shim: laguna: pds_bgnd[0]=0x%016" PRIx64 " pds_pr_bgnd=0x%016" PRIx64 ",0x%016" PRIx64 ",0x%016" PRIx64 "\n",
              bg0, pr0, pr1, pr2);
      return refuse(EOPNOTSUPP, "background or partial-render background PDS words (CP4A writes both; the SPM one needs code, data and shared registers)");
   }

   const uint32_t width = rd32(s, OFF_XTP_PIPE_ENABLE);
   const uint32_t isp_ctl = rd32(s, OFF_ISP_CTL);
   const uint32_t tiles = isp_ctl >> 16, mode = isp_ctl & 0xffff;
   if (width > 2 || width != rd32(s, OFF_PIXEL_OUTPUT_CTRL) || (mode != 0x7540 && mode != 0x7500))
      return refuse(EINVAL, "pipe width, pixel output control or ISP mode");
   const uint32_t units = (2U << width) * (rt->samples > 1 ? 2 : 1);
   if (!tiles || tiles > MIN2(4U, 32U / units - 1))
      return refuse(EINVAL, "tiles in flight");

   return 0;
}

int pvr_laguna_check_job(const struct drm_pvr_job *job, bool has_d24s8_quirk)
{
   switch (job->type) {
   case DRM_PVR_JOB_TYPE_GEOMETRY:
      return check_geom_job(job);
   case DRM_PVR_JOB_TYPE_FRAGMENT:
      return check_frag_job(job, has_d24s8_quirk);
   default:
      return 0;
   }
}
