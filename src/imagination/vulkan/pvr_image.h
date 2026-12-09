/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_IMAGE_H
#define PVR_IMAGE_H

#include <stdint.h>

#include "util/simple_mtx.h"
#include "vk_image.h"

#include "pvr_common.h"
#include "pvr_types.h"

#define PVR_MAX_PLANE_COUNT 3

struct pvr_device;

struct pvr_mip_level {
   /* Offset of the mip level in bytes */
   uint32_t offset;

   /* Aligned mip level size in bytes */
   uint32_t size;

   /* Aligned row length in bytes */
   uint32_t pitch;

   /* Aligned height in bytes */
   uint32_t height_pitch;
};

struct pvr_image_plane {
   /* Derived and other state */
   VkExtent3D physical_extent;

   VkDeviceSize layer_size;
   VkDeviceSize size;
   VkDeviceSize offset;

   struct pvr_mip_level mip_levels[14];
};

/* A run of backed pages of a sparse NPOT image (see pvr_image::sparse). */
struct pvr_image_sparse_run {
   /* Offset in the image's address range. */
   uint64_t vma_offset;
   /* Offset in the image's memory, after the bind offset. */
   uint64_t mem_offset;
   uint64_t size;
};

struct pvr_image {
   struct vk_image vk;

   /* vma this image is bound to */
   struct pvr_winsys_vma *vma;

   /* Device address the image is mapped to in device virtual address space */
   pvr_dev_addr_t dev_addr;

   enum pvr_memlayout memlayout;

   VkDeviceSize alignment;
   /* Bytes preceding the image in an explicit single-plane DRM layout.
    * The GPU VMA starts at this offset within the bound memory.
    */
   VkDeviceSize modifier_offset;
   VkDeviceSize total_size;

   uint8_t plane_count;
   struct pvr_image_plane planes[PVR_MAX_PLANE_COUNT];

   /* A twiddled image is laid out at power-of-two extents. When that
    * leaves pages without a block, the image backs only the pages that
    * hold blocks, as the stock driver does for NPOT images: its memory
    * holds those pages back to back (size bytes) and binding maps each run
    * at its place in a reservation of total_size. vma is then that
    * reservation and mapped[] its run mappings.
    */
   struct {
      uint32_t run_count;
      struct pvr_image_sparse_run *runs;
      struct pvr_winsys_vma_run *mapped;
      VkDeviceSize size;
      /* Bound memory offset; mapped[] is valid while vma is set. */
      VkDeviceSize mem_offset;
      /* CPU layout of the runs (pvr_image_sparse_cpu_map), made at the
       * first CPU copy and kept until the image is unbound.
       */
      simple_mtx_t cpu_mtx;
      void *cpu_map;
   } sparse;
};

static inline bool pvr_image_is_sparse(const struct pvr_image *image)
{
   return image->sparse.run_count != 0;
}

/* Returns the CPU view of a bound sparse image: its runs at their places
 * in a PROT_NONE reservation of total_size bytes. It stays valid until
 * the image is unbound.
 */
VkResult pvr_image_sparse_cpu_map(struct pvr_image *image, uint8_t **map_out);

/* PVR_DEBUG=sparse: check that the blocks a texture state (levels
 * base_level up to num_levels, layers from texaddr) or a PBE state (clip
 * rectangle of the surface) reaches lie in backed pages of a sparse image.
 * The address model is derived from the state alone. Violations are
 * logged with "pvr-sparse-check".
 */
void pvr_image_sparse_check_texture(const struct pvr_image *image,
                                    pvr_dev_addr_t texaddr,
                                    VkFormat format,
                                    bool is_3d,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t depth,
                                    uint32_t layers,
                                    uint32_t base_level,
                                    uint32_t num_levels,
                                    bool mipmaps_present);
void pvr_image_sparse_check_pbe(const struct pvr_image *image,
                                pvr_dev_addr_t surface_addr,
                                VkFormat format,
                                uint32_t size_x_log2,
                                uint32_t size_y_log2,
                                uint32_t minclip_x,
                                uint32_t maxclip_x,
                                uint32_t minclip_y,
                                uint32_t maxclip_y);

/* Gets the first plane and asserts we only have one plane. For use in areas
 * where we never want to deal with multiplanar images.
 */
static inline struct pvr_image_plane *pvr_single_plane(struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline const struct pvr_image_plane *
pvr_single_plane_const(const struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline struct pvr_image_plane *
pvr_plane_from_aspect(struct pvr_image *image, VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

static inline const struct pvr_image_plane *
pvr_plane_from_aspect_const(const struct pvr_image *image,
                            VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane_const(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

struct pvr_image_view {
   struct vk_image_view vk;

   /* Prepacked Texture Image dword 0 and 1. It will be copied to the
    * descriptor info during pvr_UpdateDescriptorSets().
    *
    * We create separate texture states for sampling, storage and input
    * attachment cases.
    */
   struct pvr_image_descriptor image_state[PVR_TEXTURE_STATE_MAX_ENUM];

   /* Prepacked Sampler Words with YCbCr plane addresses */
   uint64_t sampler_words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image_view,
                               vk.base,
                               VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

static inline const struct pvr_image *
vk_to_pvr_image(const struct vk_image *image)
{
   return container_of(image, const struct pvr_image, vk);
}

static inline const struct pvr_image *
pvr_image_view_get_image(const struct pvr_image_view *const iview)
{
   return vk_to_pvr_image(iview->vk.image);
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout);

VkResult pvr_image_init(struct pvr_device *device,
                        const VkImageCreateInfo *pCreateInfo,
                        struct pvr_image *image);
void pvr_image_fini(struct pvr_device *device, struct pvr_image *image);

#endif /* PVR_IMAGE_H */
