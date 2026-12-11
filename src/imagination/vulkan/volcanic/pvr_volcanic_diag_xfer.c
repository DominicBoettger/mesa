/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/* rango-diag: a bounded log of the transfer ops, the image descriptors and
 * the renders of one process. Diagnostic only.
 *
 * RANGO_DIAG_XFER=N (1 to 200000) switches it on: the process writes at
 * most N lines and at most 16 MiB to /run/rango-diag/xfer-<pid>.log (stderr
 * if that cannot be opened; the file is opened when the switch is first
 * read, at device creation, before a client such as Chromium's GPU process
 * enters its sandbox). RANGO_DIAG_XFER_CPU=1 also puts every transfer op on
 * the CPU path, which the TDM path keeps for ops it cannot run.
 *
 * Lines (one event each, seq counts the events of the process):
 *   xfer seq= idx= path=tdm|cpu-<reason> tdm_job= kind= src=[...] dst=[...] reg=[...]
 *   desc seq= set= bind= elem= kind= img=[...] view=[...] words=[...]
 *   render seq= job= fb=WxH draws= bgnd= pbe=[...]
 * Images: address, format, layout (lin, tw, tw3d), extent, physical extent,
 * levels, layers, samples, and for the region's level its offset and pitch.
 * Buffers: address. Only addresses, formats and sizes: no contents.
 * A descriptor line is written once per distinct view state (image address,
 * view format, levels, layers and texture words), not per write.
 */

#include "pvr_volcanic_diag_xfer.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_buffer.h"
#include "pvr_common.h"
#include "pvr_image.h"
#include "pvr_volcanic_private.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "vk_enum_to_str.h"

#define DIAG_XFER_MAX_BYTES (16U << 20)
#define DIAG_XFER_SEEN 4096U

static struct {
   simple_mtx_t mtx;
   FILE *out;
   int on;
   bool cpu;
   unsigned max_lines, lines;
   size_t bytes;
   uint64_t seq, tdm_jobs, dropped;
   uint64_t seen[DIAG_XFER_SEEN];
} diag = {
   .mtx = SIMPLE_MTX_INITIALIZER,
   .on = -1,
};

bool pvr_volcanic_diag_xfer_on(void)
{
   if (diag.on >= 0)
      return diag.on;
   simple_mtx_lock(&diag.mtx);
   if (diag.on < 0) {
      const unsigned n = debug_get_num_option("RANGO_DIAG_XFER", 0);
      if (n >= 1U && n <= 200000U) {
         char path[64];
         snprintf(path, sizeof(path), "/run/rango-diag/xfer-%d.log",
                  (int)getpid());
         diag.out = fopen(path, "a");
         if (!diag.out)
            diag.out = stderr;
         setvbuf(diag.out, NULL, _IOLBF, 0);
         diag.max_lines = n;
         diag.cpu = debug_get_bool_option("RANGO_DIAG_XFER_CPU", false);
         fprintf(diag.out, "rango-diag: xfer pid=%d start max_lines=%u cpu=%d\n",
                 (int)getpid(), n, diag.cpu);
      }
      diag.on = diag.out != NULL;
   }
   simple_mtx_unlock(&diag.mtx);
   return diag.on;
}

bool pvr_volcanic_diag_xfer_force_cpu(void)
{
   return pvr_volcanic_diag_xfer_on() && diag.cpu;
}

/* Called with the lock held. Writes one line or counts it as dropped. */
static void diag_line(const char *line)
{
   const size_t len = strlen(line);
   if (diag.lines >= diag.max_lines || diag.bytes + len > DIAG_XFER_MAX_BYTES) {
      diag.dropped++;
      return;
   }
   fputs(line, diag.out);
   diag.lines++;
   diag.bytes += len;
   if (diag.lines == diag.max_lines) {
      fprintf(diag.out, "rango-diag: xfer pid=%d full lines=%u\n",
              (int)getpid(), diag.lines);
   }
}

static const char *diag_fmt(VkFormat f)
{
   const char *s = vk_Format_to_str(f);
   return strncmp(s, "VK_FORMAT_", 10) == 0 ? s + 10 : s;
}

static const char *diag_layout(enum pvr_memlayout l)
{
   switch (l) {
   case PVR_MEMLAYOUT_LINEAR:
      return "lin";
   case PVR_MEMLAYOUT_TWIDDLED:
      return "tw";
   case PVR_MEMLAYOUT_3DTWIDDLED:
      return "tw3d";
   default:
      return "undef";
   }
}

/* The largest power of two (at most 4096) that divides addr. */
static unsigned diag_align(uint64_t addr)
{
   return addr ? MIN2(1U << (ffsll((long long)addr) - 1), 4096U) : 4096U;
}

static int diag_image(char *s, size_t n, VkImage handle, uint32_t level)
{
   VK_FROM_HANDLE(pvr_image, image, handle);
   if (!image)
      return snprintf(s, n, "none");
   const struct pvr_image_plane *p = &image->planes[0];
   const struct pvr_mip_level *m =
      &p->mip_levels[MIN2(level, ARRAY_SIZE(p->mip_levels) - 1)];
   return snprintf(s, n,
                   "img addr=0x%" PRIx64 " fmt=%s lay=%s tiling=%d ext=%ux%ux%u"
                   " phys=%ux%ux%u levels=%u layers=%u samples=%u planes=%u"
                   " layer_size=%" PRIu64 " usage=0x%x lvl%u_off=%u lvl%u_pitch=%u"
                   " lvl%u_hpitch=%u",
                   image->dev_addr.addr, diag_fmt(image->vk.format),
                   diag_layout(image->memlayout), (int)image->vk.tiling,
                   image->vk.extent.width, image->vk.extent.height,
                   image->vk.extent.depth, p->physical_extent.width,
                   p->physical_extent.height, p->physical_extent.depth,
                   image->vk.mip_levels, image->vk.array_layers,
                   (unsigned)image->vk.samples, image->plane_count,
                   (uint64_t)p->layer_size, (unsigned)image->vk.usage, level,
                   m->offset, level, m->pitch, level, m->height_pitch);
}

static int diag_buffer(char *s, size_t n, VkBuffer handle, VkDeviceSize offset)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, handle);
   if (!buffer)
      return snprintf(s, n, "none");
   const uint64_t a = buffer->dev_addr.addr + offset;
   return snprintf(s, n,
                   "buf addr=0x%" PRIx64 " size=%" PRIu64 " at=0x%" PRIx64
                   " align=%u cached=%d",
                   buffer->dev_addr.addr, (uint64_t)buffer->vk.size, a,
                   diag_align(a), buffer->cached_upload != NULL);
}

static int diag_sub(char *s, size_t n, const VkImageSubresourceLayers *sr)
{
   return snprintf(s, n, "aspect=0x%x level=%u layer=%u+%u", sr->aspectMask,
                   sr->mipLevel, sr->baseArrayLayer, sr->layerCount);
}

static const char *diag_kind(enum pvr_volcanic_transfer_op_kind k)
{
   switch (k) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER:
      return "b2b";
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE:
      return "i2i";
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
      return "b2i";
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER:
      return "i2b";
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE:
      return "clear";
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
      return "fill";
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
      return "update";
   case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE:
      return "blit";
   }
   return "?";
}

void pvr_volcanic_diag_xfer_op(const struct pvr_volcanic_transfer_op *op,
                               const char *path,
                               uint32_t index)
{
   if (!pvr_volcanic_diag_xfer_on())
      return;
   char src[512] = "none", dst[512] = "none", reg[256] = "";
   char a[96], b[96];
   const bool tdm = strcmp(path, "tdm") == 0;

   switch (op->kind) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER:
      diag_buffer(src, sizeof(src), op->src_buffer, op->buffer_region.srcOffset);
      diag_buffer(dst, sizeof(dst), op->dst_buffer, op->buffer_region.dstOffset);
      snprintf(reg, sizeof(reg), "size=%" PRIu64,
               (uint64_t)op->buffer_region.size);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE: {
      const VkImageCopy2 *r = &op->image_region;
      diag_image(src, sizeof(src), op->src_image, r->srcSubresource.mipLevel);
      diag_image(dst, sizeof(dst), op->dst_image, r->dstSubresource.mipLevel);
      diag_sub(a, sizeof(a), &r->srcSubresource);
      diag_sub(b, sizeof(b), &r->dstSubresource);
      snprintf(reg, sizeof(reg),
               "src_sub=[%s] src_off=%d,%d,%d dst_sub=[%s] dst_off=%d,%d,%d"
               " ext=%ux%ux%u",
               a, r->srcOffset.x, r->srcOffset.y, r->srcOffset.z, b,
               r->dstOffset.x, r->dstOffset.y, r->dstOffset.z,
               r->extent.width, r->extent.height, r->extent.depth);
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER: {
      const VkBufferImageCopy2 *r = &op->buffer_image_region;
      const bool up = op->kind == PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE;
      if (up) {
         diag_buffer(src, sizeof(src), op->src_buffer, r->bufferOffset);
         diag_image(dst, sizeof(dst), op->dst_image, r->imageSubresource.mipLevel);
      } else {
         diag_image(src, sizeof(src), op->src_image, r->imageSubresource.mipLevel);
         diag_buffer(dst, sizeof(dst), op->dst_buffer, r->bufferOffset);
      }
      diag_sub(a, sizeof(a), &r->imageSubresource);
      snprintf(reg, sizeof(reg),
               "buf_off=%" PRIu64 " row_len=%u img_h=%u sub=[%s]"
               " img_off=%d,%d,%d ext=%ux%ux%u",
               (uint64_t)r->bufferOffset, r->bufferRowLength,
               r->bufferImageHeight, a, r->imageOffset.x, r->imageOffset.y,
               r->imageOffset.z, r->imageExtent.width, r->imageExtent.height,
               r->imageExtent.depth);
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE: {
      const VkImageSubresourceRange *r = &op->clear_range;
      diag_image(dst, sizeof(dst), op->dst_image, r->baseMipLevel);
      snprintf(reg, sizeof(reg), "aspect=0x%x levels=%u+%u layers=%u+%u",
               r->aspectMask, r->baseMipLevel, r->levelCount,
               r->baseArrayLayer, r->layerCount);
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
      diag_buffer(dst, sizeof(dst), op->dst_buffer, op->fill_offset);
      snprintf(reg, sizeof(reg), "size=%" PRIu64, (uint64_t)op->fill_size);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
      diag_buffer(dst, sizeof(dst), op->dst_buffer, op->update_offset);
      snprintf(reg, sizeof(reg), "size=%u", op->update_size);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE: {
      const VkImageBlit2 *r = &op->blit_region;
      diag_image(src, sizeof(src), op->src_image, r->srcSubresource.mipLevel);
      diag_image(dst, sizeof(dst), op->dst_image, r->dstSubresource.mipLevel);
      diag_sub(a, sizeof(a), &r->srcSubresource);
      diag_sub(b, sizeof(b), &r->dstSubresource);
      snprintf(reg, sizeof(reg),
               "src_sub=[%s] src=%d,%d..%d,%d dst_sub=[%s] dst=%d,%d..%d,%d"
               " filter=%d",
               a, r->srcOffsets[0].x, r->srcOffsets[0].y, r->srcOffsets[1].x,
               r->srcOffsets[1].y, b, r->dstOffsets[0].x, r->dstOffsets[0].y,
               r->dstOffsets[1].x, r->dstOffsets[1].y, (int)op->blit_filter);
      break;
   }
   }

   char line[1536];
   simple_mtx_lock(&diag.mtx);
   const uint64_t job = tdm ? ++diag.tdm_jobs : 0U;
   snprintf(line, sizeof(line),
            "rango-diag: xfer seq=%" PRIu64 " idx=%u path=%s tdm_job=%" PRIu64
            " kind=%s src=[%s] dst=[%s] reg=[%s]\n",
            diag.seq++, index, path, job, diag_kind(op->kind), src, dst, reg);
   diag_line(line);
   simple_mtx_unlock(&diag.mtx);
}

void pvr_volcanic_diag_xfer_desc(const void *set,
                                 uint32_t binding,
                                 uint32_t elem,
                                 const char *kind,
                                 const struct pvr_image_view *iview)
{
   if (!iview || !pvr_volcanic_diag_xfer_on())
      return;
   const struct pvr_image *image = vk_to_pvr_image(iview->vk.image);
   const struct pvr_image_descriptor *d =
      &iview->image_state[PVR_TEXTURE_STATE_SAMPLE];

   /* One line per distinct view state. */
   uint64_t h = image->dev_addr.addr * 0x9e3779b97f4a7c15ULL;
   h ^= ((uint64_t)iview->vk.view_format << 32) ^
        ((uint64_t)iview->vk.base_mip_level << 16) ^
        iview->vk.base_array_layer;
   for (unsigned i = 0; i < ARRAY_SIZE(d->words); i++)
      h = (h ^ d->words[i]) * 0x100000001b3ULL;
   h |= 1U;

   char img[512], words[160] = "";
   diag_image(img, sizeof(img), vk_image_to_handle(iview->vk.image),
              iview->vk.base_mip_level);
   int w = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(d->words) && w < (int)sizeof(words); i++)
      w += snprintf(words + w, sizeof(words) - w, "%s0x%016" PRIx64,
                    i ? " " : "", d->words[i]);

   char line[1024];
   simple_mtx_lock(&diag.mtx);
   unsigned slot = (unsigned)(h % DIAG_XFER_SEEN);
   bool seen = false;
   for (unsigned k = 0; k < 8U; k++) {
      const unsigned s = (slot + k) % DIAG_XFER_SEEN;
      if (diag.seen[s] == h) {
         seen = true;
         break;
      }
      if (!diag.seen[s]) {
         diag.seen[s] = h;
         break;
      }
      if (k == 7U)
         diag.seen[slot] = h; /* full probe run: overwrite */
   }
   if (!seen) {
      snprintf(line, sizeof(line),
               "rango-diag: desc seq=%" PRIu64 " set=%p bind=%u elem=%u kind=%s"
               " img=[%s] view=[fmt=%s type=%d levels=%u+%u layers=%u+%u]"
               " words=[%s]\n",
               diag.seq++, set, binding, elem, kind, img,
               diag_fmt(iview->vk.view_format), (int)iview->vk.view_type,
               iview->vk.base_mip_level, iview->vk.level_count,
               iview->vk.base_array_layer, iview->vk.layer_count, words);
      diag_line(line);
   }
   simple_mtx_unlock(&diag.mtx);
}

void pvr_volcanic_diag_xfer_render(uint32_t job_num,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t draws,
                                   const uint64_t pbe[3],
                                   bool bgnd_load)
{
   if (!pvr_volcanic_diag_xfer_on())
      return;
   char line[256];
   simple_mtx_lock(&diag.mtx);
   snprintf(line, sizeof(line),
            "rango-diag: render seq=%" PRIu64 " job=%u fb=%ux%u draws=%u"
            " bgnd=%d pbe=[0x%016" PRIx64 " 0x%016" PRIx64 " 0x%016" PRIx64
            "]\n",
            diag.seq++, job_num, width, height, draws, bgnd_load, pbe[0],
            pbe[1], pbe[2]);
   diag_line(line);
   simple_mtx_unlock(&diag.mtx);
}
