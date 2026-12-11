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
 * render-job checks of linux rango-wip/gpu-cleanup-log-1 (6359c12f8), with
 * the depth/stencil checks of rango-wip/pvr-laguna-zls-1 (1c0d378ac),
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
 *   - pvr_laguna_validate_zls(): the extension's format (ZFORMAT and the
 *     bases that are set), enables, background depth, ZLS words, bases and
 *     strides; formats other than the shared D24S8 only with the ZLS
 *     formats quirk (LGA3).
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
#include "util/u_math.h"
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

#define ZLSCTL_ZONLY BITFIELD64_BIT(0)
#define ZLSCTL_SLOAD BITFIELD64_BIT(8)
#define ZLSCTL_ZLOAD BITFIELD64_BIT(9)
#define ZLSCTL_SSTORE BITFIELD64_BIT(12)
#define ZLSCTL_ZSTORE BITFIELD64_BIT(13)
#define ZLSCTL_ZFORMAT_SHIFT 17
#define ZLSCTL_ZFORMAT BITFIELD64_RANGE(17, 2)

enum { ZLS_F32Z, ZLS_D24S8, ZLS_U16, ZLS_EXT };

/* pvr_laguna_validate_zls(): one linear plane per format, ZFORMAT and the
 * bases that are set name the format. Without the ZLS formats quirk only
 * the shared D24S8 of the D24S8 quirk.
 */
static int validate_zls(const uint8_t *s, const uint64_t words[3], uint32_t screen_max,
                        uint32_t samples, const struct pvr_laguna_quirks *q, bool has_colour)
{
   const uint64_t ctl = rd64(s, OFF_ZLSCTL);
   const uint64_t zbase = rd64(s, OFF_ZLS_BASE), sbase = rd64(s, OFF_SLS_BASE);
   const uint64_t base = zbase ? zbase : sbase;
   const bool depth = zbase, stencil = sbase;
   const unsigned zformat = (ctl & ZLSCTL_ZFORMAT) >> ZLSCTL_ZFORMAT_SHIFT;
   const uint32_t stride = rd32(s, OFF_ZLS_STRIDE);
   const uint32_t xmin = words[1] >> 48, xmax = (words[1] >> 32) & UINT16_MAX;
   const uint32_t ymin = (words[1] >> 16) & UINT16_MAX, ymax = words[1] & UINT16_MAX;
   const uint32_t pixels = ((words[2] >> 32) & UINT16_MAX) + 1;
   const uint32_t height_log = (words[0] >> 29) & 31;
   uint32_t bytes_px, depth_max;

   if (ctl & ~(ZLSCTL_ZFORMAT | ZLSCTL_ZSTORE | ZLSCTL_SSTORE | ZLSCTL_ZLOAD | ZLSCTL_SLOAD |
               ZLSCTL_ZONLY))
      return refuse(EINVAL, "ZLS: ZLSCTL other than zformat, the four load/store enables and depth-only");
   /* CP4A SetupTAKick sets the depth-only render bit for a pass with no
    * colour attachment, which needs LGA4.
    */
   if ((ctl & ZLSCTL_ZONLY) && (!q->color_attachments || has_colour))
      return refuse(EINVAL, "ZLS: depth-only render bit without LGA4 or with PBE state");
   if (depth && stencil && zbase != sbase)
      return refuse(EINVAL, "ZLS: depth and stencil bases differ");
   if ((zformat != ZLS_D24S8 || !depth || !stencil) && !q->zls_formats)
      return refuse(EINVAL, "ZLS: a format other than the shared D24S8 without the ZLS formats quirk");

   switch (zformat) {
   case ZLS_F32Z:
      if (depth == stencil)
         return refuse(EINVAL, "ZLS: F32Z with both or no bases (D32F has depth, S8 stencil)");
      bytes_px = depth ? 4 : 1;
      depth_max = UINT32_MAX;
      break;
   case ZLS_D24S8:
      if (!depth)
         return refuse(EINVAL, "ZLS: D24S8 without a depth base");
      bytes_px = 4;
      depth_max = BITFIELD_MASK(24);
      break;
   case ZLS_U16:
      if (!depth || stencil)
         return refuse(EINVAL, "ZLS: U16 needs a depth base and no stencil base");
      bytes_px = 2;
      depth_max = UINT16_MAX;
      break;
   default:
      if (!depth || !stencil)
         return refuse(EINVAL, "ZLS: EXT (D32S8) needs both bases");
      bytes_px = 8;
      depth_max = UINT32_MAX;
      break;
   }

   if ((!depth && (ctl & (ZLSCTL_ZLOAD | ZLSCTL_ZSTORE))) ||
       (!stencil && (ctl & (ZLSCTL_SLOAD | ZLSCTL_SSTORE))))
      return refuse(EINVAL, "ZLS: load/store enable for an aspect the format does not have");
   if (rd32(s, OFF_BGOBJDEPTH) > depth_max)
      return refuse(EINVAL, "ZLS: background depth wider than the format");
   if ((rd32(s, OFF_BGOBJVALS) & ~BITFIELD_MASK(8)) != LAGUNA_BGOBJVALS_TAG)
      return refuse(EINVAL, "ZLS: background values other than the tag enable and a stencil byte");
   if ((base & 15) || !stride || stride != rd32(s, OFF_SLS_STRIDE))
      return refuse(EINVAL, "ZLS: base not 16-aligned, depth and stencil strides differ, or no stride");
   if ((words[0] & ~BITFIELD64_RANGE(24, 10)) || (words[2] & ~BITFIELD64_RANGE(32, 16)))
      return refuse(EINVAL, "ZLS: ZLS word bits outside size_x/y_log2 and the stride");
   if (((words[0] >> 24) & 31) != ilog2_u32(pixels))
      return refuse(EINVAL, "ZLS: size_x_log2 is not log2 of the row pitch in pixels");
   /* The ZLS rounds a linear row pitch up to 8 pixels (stock aligns every
    * depth/stencil attachment's pitch to 8; gpu-prep 0.1.0-6.4 takes only
    * such a pitch). A smaller multiple would be stored past its rows. */
   if (pixels % 8)
      return refuse(EINVAL, "ZLS: row pitch not a multiple of 8 pixels");
   if (xmin > xmax || ymin > ymax || xmax > (screen_max & UINT16_MAX) || ymax > (screen_max >> 16) ||
       xmax >= pixels || ilog2_u32(ymax + 1) > height_log)
      return refuse(EINVAL, "ZLS: render rectangle outside the screen or the image");
   /* The samples are part of the layer stride only (1x ZLS words). */
   if ((uint64_t)pixels * bytes_px * MAX2((uint64_t)1 << height_log, (uint64_t)ymax + 1) * samples > stride)
      return refuse(EINVAL, "ZLS: the plane is larger than the layer stride");
   return 0;
}

static int check_geom_job(const struct drm_pvr_job *job, const struct pvr_laguna_quirks *q)
{
   const struct hwrt_entry *rt = hwrt_lookup(job->hwrt.set_handle);

   if (job->flags != (DRM_PVR_SUBMIT_JOB_GEOM_CMD_FIRST | DRM_PVR_SUBMIT_JOB_GEOM_CMD_LAST))
      return refuse_what("geometry job", EOPNOTSUPP, "flags other than FIRST|LAST (split geometry)");
   if (!rt)
      return refuse_what("geometry job", EINVAL, "no HWRT dataset");
   if (rt->layers != 1 || (rt->samples > 1 && !q->multisample))
      return refuse_what("geometry job", EOPNOTSUPP, "HWRT dataset with more than one layer, or more than one sample without LGA5");
   if (job->cmd_stream_len != LAGUNA_GEOM_STREAM_BYTES)
      return refuse_what("geometry job", EINVAL, "stream length is not 56 bytes");
   return 0;
}

static int check_frag_job(const struct drm_pvr_job *job, const struct pvr_laguna_quirks *q)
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
   if (rt->layers != 1 || (rt->samples > 1 && !q->multisample))
      return refuse(EOPNOTSUPP, "HWRT dataset with more than one layer, or more than one sample without LGA5");
   const bool d24s8 = q->d24s8 && len == LAGUNA_D24S8_STREAM_BYTES;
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
   /* Without LGA4 the ICD's partial-render reload covers colour
    * attachment zero only, so exactly that one is taken.
    */
   if (!q->color_attachments && (!pbe0 || pbe_rest))
      return refuse(EOPNOTSUPP, "not exactly one colour attachment without LGA4 (PBE words of attachment 0 only)");

   if (rd64(s, OFF_OCLQRY) || rd32(s, OFF_VIEW_IDX))
      return refuse(EOPNOTSUPP, "occlusion query or view index");

   if (d24s8) {
      const uint32_t screen_max = ((rt->height - 1) << 16) | (rt->width - 1);
      int err = validate_zls(s, words, screen_max, rt->samples, q, pbe0 || pbe_rest);
      if (err)
         return err;
   } else if (rd64(s, OFF_ZLSCTL) || rd64(s, OFF_ZLS_BASE) || rd64(s, OFF_SLS_BASE) ||
              rd32(s, OFF_ZLS_STRIDE) || rd32(s, OFF_SLS_STRIDE)) {
      return refuse(EOPNOTSUPP, "depth/stencil load or store without the D24S8 extension");
   } else if ((rd32(s, OFF_BGOBJVALS) & ~BITFIELD_MASK(8)) != LAGUNA_BGOBJVALS_TAG) {
      return refuse(EOPNOTSUPP, "background values other than the tag enable and a stencil byte without the extension");
   }

   const uint64_t bg0 = rd64(s, OFF_PDS_BGND), pr0 = rd64(s, OFF_PDS_PR_BGND);
   const uint64_t pr1 = rd64(s, OFF_PDS_PR_BGND + 8), pr2 = rd64(s, OFF_PDS_PR_BGND + 16);
   if (!(uint32_t)bg0 || !(uint32_t)pr0 || !(pr0 >> 32) || !pr1 || !(pr2 & UINT16_MAX) || !(pr2 >> 27)) {
      fprintf(stderr, "pvr-drm-shim: laguna: pds_bgnd[0]=0x%016" PRIx64 " pds_pr_bgnd=0x%016" PRIx64 ",0x%016" PRIx64 ",0x%016" PRIx64 "\n",
              bg0, pr0, pr1, pr2);
      return refuse(EOPNOTSUPP, "background or partial-render background PDS words (CP4A writes both; the SPM one needs code, data and shared registers)");
   }

   /* With LGA5 the stream's ISP AA mode is the dataset's log2 samples. */
   if (q->multisample && rd32(s, OFF_ISP_AA) != util_logbase2(rt->samples))
      return refuse(EINVAL, "ISP AA mode is not log2 of the HWRT dataset's samples (LGA5)");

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

/* pvr_laguna_tdm_job_fw_cmd_init(): the LGA6 TDM stream, 8-byte header and
 * ctx_store_base, ctrl_stream_base, eot_pds_info/code/data, reserved. The
 * kernel's mapping checks are not mirrored here.
 */
#define LAGUNA_TDM_STREAM_BYTES 40U
#define LAGUNA_TDM_EOT_INFO_VALID (BITFIELD_RANGE(0, 7) | BITFIELD_RANGE(17, 5) | BITFIELD_RANGE(27, 5))

/* Not a kernel check: what the TDM reads. A DRAW object's pixel program
 * (the ICD's pvr_tdm_build_pixel) samples a texture whose state the
 * shared-register DMA loads: payload dword 3 is the DMA program's data
 * offset in the PDS heap, the program's DOUTD source address points at the
 * shared registers, shared 0 is the texture state's index in the texture
 * state heap (16-byte units), and the block holds the sampler at +0 and
 * the image words at +0x20. For a stride texture every texel (x, y) with
 * x < width and y < height can be fetched, so [texaddr, texaddr +
 * ((height - 1) * stride + width) * bytes) must be mapped in the job's VM;
 * if not, the GPU can fault where the shim cannot (an MMU read fault and a
 * context reset on the phone). A miss prints one line (data, the job is
 * not refused) and counts in pvr_shim_tdm_src_unmapped:
 *   pvr-drm-shim: laguna: TDM source not mapped: ...
 * A texture that starts in another mapping than the copied region's first
 * texel (so its addressable texels before the region lie in some other
 * allocation, mapped or not) prints
 *   pvr-drm-shim: laguna: TDM source starts outside the region's mapping: ...
 */
#define SHIM_PDS_HEAP_BASE UINT64_C(0xda00000000)
#define SHIM_TEX_STATE_HEAP_BASE UINT64_C(0xf000000000)
#define TDM_DRAW_HEADER 0x44000000U
#define TDM_OBJECT_TYPE_MASK 0xec000000U
#define TEXTYPE_STRIDE 4U

/* Texel size of the raw formats the TDM copies read (pvr_tdm_raw_format):
 * U8, U16, U32, U32U32, U32U32U32U32; 0 for any other format.
 */
static unsigned tdm_texel_bytes(unsigned texformat)
{
   switch (texformat) {
   case 0: return 1U;
   case 9: return 2U;
   case 24: return 4U;
   case 35: return 8U;
   case 48: return 16U;
   default: return 0U;
   }
}

unsigned pvr_shim_tdm_src_unmapped;

static void check_tdm_source(uint32_t vm, uint64_t ctrl_stream)
{
   uint32_t st[18];
   if (!pvr_shim_vm_read(vm, ctrl_stream, st, sizeof(st)) || (st[10] & TDM_OBJECT_TYPE_MASK) != TDM_DRAW_HEADER)
      return;

   const uint32_t x0 = st[11] >> 16, x1 = (st[11] & 0xffffU) + 1U;
   const uint32_t y0 = st[12] >> 16, y1 = (st[12] & 0xffffU) + 1U;
   uint32_t dma[2], shared0;
   uint64_t tex[8];
   if (!pvr_shim_vm_read(vm, SHIM_PDS_HEAP_BASE + (st[16] & ~0xfU), dma, sizeof(dma)))
      return;
   const uint64_t sbase = ((uint64_t)dma[1] << 32 | dma[0]) & ((UINT64_C(1) << 48) - 1U);
   if (!pvr_shim_vm_read(vm, sbase, &shared0, sizeof(shared0)) ||
       !pvr_shim_vm_read(vm, SHIM_TEX_STATE_HEAP_BASE + (uint64_t)shared0 * 16U, tex, sizeof(tex)))
      return;

   const uint64_t w0 = tex[4], w1 = tex[5];
   const unsigned bytes = tdm_texel_bytes((w0 >> 15) & 0xffU);
   if ((w0 & 7U) != TEXTYPE_STRIDE || !bytes)
      return;
   const uint64_t width = ((w0 >> 27) & 0x7fffU) + 1U, height = ((w0 >> 42) & 0x7fffU) + 1U;
   const uint64_t stride = ((w1 >> 46) & 0x7fffU) + 1U;
   const uint64_t texaddr = (w1 & ((UINT64_C(1) << 45) - 1U)) | (((w1 >> 45) & 1U) << 47);
   const uint64_t size = ((height - 1U) * stride + width) * bytes;
   const uint64_t region = texaddr + ((uint64_t)y0 * stride + x0) * bytes;
   if (!pvr_shim_vm_same_mapping(vm, texaddr, region))
      fprintf(stderr,
              "pvr-drm-shim: laguna: TDM source starts outside the region's mapping: texaddr=0x%" PRIx64
              " region_start=0x%" PRIx64 " before=0x%" PRIx64 " stride=%" PRIu64 " bytes=%u rect=%u,%u..%u,%u\n",
              texaddr, region, region - texaddr, stride, bytes, x0, y0, x1, y1);
   const uint64_t hole = pvr_shim_vm_first_unmapped(vm, texaddr, size);
   if (!hole)
      return;

   pvr_shim_tdm_src_unmapped++;
   fprintf(stderr,
           "pvr-drm-shim: laguna: TDM source not mapped: texaddr=0x%" PRIx64 " size=0x%" PRIx64
           " stride=%" PRIu64 " %" PRIu64 "x%" PRIu64 " bytes=%u rect=%u,%u..%u,%u"
           " first_unmapped=0x%" PRIx64 " region_start=0x%" PRIx64 "\n",
           texaddr, size, stride, width, height, bytes, x0, y0, x1, y1, hole, region);
}

static int check_transfer_job(const struct drm_pvr_job *job, const struct pvr_laguna_quirks *q)
{
   const uint8_t *s = (const uint8_t *)(uintptr_t)job->cmd_stream;

   if (job->flags & ~DRM_PVR_SUBMIT_JOB_TRANSFER_CMD_FLAGS_MASK)
      return refuse_what("transfer job", EINVAL, "flags");
   if (!q->tdm)
      return refuse_what("transfer job", EOPNOTSUPP, "transfer job without the TDM quirk (LGA6)");
   if (job->cmd_stream_len != LAGUNA_TDM_STREAM_BYTES || rd32(s, 0) != LAGUNA_TDM_STREAM_BYTES || rd32(s, 4))
      return refuse_what("transfer job", EINVAL, "stream length is not 40 bytes, or stream header");

   const uint64_t ctx_store = rd64(s, 8), ctrl_stream = rd64(s, 16);
   const uint32_t info = rd32(s, 24), code = rd32(s, 28), data = rd32(s, 32);
   if (rd32(s, 36) || (info & ~LAGUNA_TDM_EOT_INFO_VALID))
      return refuse_what("transfer job", EINVAL, "reserved word or reserved PDS info bits");
   if (!ctx_store || (ctx_store & 127) || !ctrl_stream || (ctrl_stream & 3) || (code & 15) || (data & 15))
      return refuse_what("transfer job", EINVAL, "context store, control stream or PDS offset alignment");
   check_tdm_source(pvr_shim_context_vm(job->context_handle), ctrl_stream);
   return 0;
}

/* pvr_laguna_prepare_render_groups() and pvr_laguna_finish_ta(): on Laguna
 * every geometry job starts a group of three, the geometry job, its
 * partial-render (PR) fragment job and the full fragment job, for the same
 * context and HWRT dataset. PBE words, the event (EOT) PDS words and the
 * background triples may differ between PR and full; the depth/stencil
 * state, the ISP control derived from it, the scissor and depth-bias
 * tables must not. The kernel compares the packed fields; their stream
 * sources are compared here (ISP control and flags 7/8 follow from ZLSCTL
 * and the D24S8 extension). The kernel's check that the fragment jobs
 * depend on the geometry job (drm_sched) is not mirrored.
 */
static const struct {
   unsigned off, bytes;
   const char *name;
} laguna_pr_same[] = {
   { OFF_SCISSOR, 8, "scissor table" },
   { OFF_DBIAS, 8, "depth-bias table" },
   { OFF_ZLSCTL, 8, "ZLSCTL" },
   { OFF_ZLS_BASE, 8, "depth load/store base" },
   { OFF_SLS_BASE, 8, "stencil load/store base" },
   { OFF_BGOBJDEPTH, 4, "background depth" },
   { OFF_BGOBJVALS, 4, "background values" },
   { OFF_ZLS_STRIDE, 4, "depth layer stride" },
   { OFF_SLS_STRIDE, 4, "stencil layer stride" },
};

static int check_render_group(const struct drm_pvr_job *geom, const struct drm_pvr_job *pr,
                              const struct drm_pvr_job *full)
{
   if (pr->type != DRM_PVR_JOB_TYPE_FRAGMENT || full->type != DRM_PVR_JOB_TYPE_FRAGMENT ||
       !(pr->flags & DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER) ||
       (full->flags & DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER))
      return refuse_what("render group", EINVAL, "geometry job not followed by a PR fragment job and a full fragment job");
   if (pr->context_handle != geom->context_handle || full->context_handle != geom->context_handle ||
       pr->hwrt.set_handle != geom->hwrt.set_handle || full->hwrt.set_handle != geom->hwrt.set_handle)
      return refuse_what("render group", EINVAL, "PR or full fragment job on another context or HWRT dataset");

   const uint8_t *a = (const uint8_t *)(uintptr_t)pr->cmd_stream;
   const uint8_t *b = (const uint8_t *)(uintptr_t)full->cmd_stream;
   if (pr->cmd_stream_len != full->cmd_stream_len)
      return refuse_what("render group", EINVAL, "PR and full fragment streams differ in the D24S8 extension");
   for (unsigned i = 0; i < ARRAY_SIZE(laguna_pr_same); i++) {
      if (memcmp(a + laguna_pr_same[i].off, b + laguna_pr_same[i].off, laguna_pr_same[i].bytes)) {
         fprintf(stderr, "pvr-drm-shim: laguna: PR and full differ in the %s\n", laguna_pr_same[i].name);
         return refuse_what("render group", EINVAL, "PR and full fragment jobs differ in depth/stencil, scissor or depth-bias state");
      }
   }
   if (full->cmd_stream_len == LAGUNA_D24S8_STREAM_BYTES &&
       memcmp(a + LAGUNA_FRAG_STREAM_BYTES, b + LAGUNA_FRAG_STREAM_BYTES,
              LAGUNA_D24S8_STREAM_BYTES - LAGUNA_FRAG_STREAM_BYTES))
      return refuse_what("render group", EINVAL, "PR and full fragment jobs differ in the ZLS words");
   return 0;
}

int pvr_laguna_check_groups(const struct drm_pvr_job *jobs, uint32_t count)
{
   for (uint32_t i = 0; i < count; i++) {
      if (jobs[i].type != DRM_PVR_JOB_TYPE_GEOMETRY && jobs[i].type != DRM_PVR_JOB_TYPE_FRAGMENT)
         continue;
      if (jobs[i].type != DRM_PVR_JOB_TYPE_GEOMETRY || count - i < 3)
         return refuse_what("render group", EINVAL, "fragment job outside a geometry, PR, full group");
      int err = check_render_group(&jobs[i], &jobs[i + 1], &jobs[i + 2]);
      if (err)
         return err;
      i += 2;
   }
   return 0;
}

int pvr_laguna_check_job(const struct drm_pvr_job *job, const struct pvr_laguna_quirks *q)
{
   switch (job->type) {
   case DRM_PVR_JOB_TYPE_GEOMETRY:
      return check_geom_job(job, q);
   case DRM_PVR_JOB_TYPE_FRAGMENT:
      return check_frag_job(job, q);
   case DRM_PVR_JOB_TYPE_TRANSFER_FRAG:
      return check_transfer_job(job, q);
   default:
      return 0;
   }
}
