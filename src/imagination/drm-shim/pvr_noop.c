/*
 * Copyright © 2026 Imagination Technologies Ltd.
 * Copyright 2018 Broadcom
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/pvr_device_info.h"
#include "drm-shim/drm_shim.h"
#include "drm-uapi/pvr_drm.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_laguna_checks.h"
#include "util/macros.h"
#include "util/u_debug.h"

#define DEFAULT_DEVICE_BVNC PVR_BVNC_PACK(36, 53, 104, 796)
static struct pvr_device_info device_info;

static bool musthave_quirks = false;
static unsigned num_quirks = 0;
static uint32_t *quirks = NULL;

/* The shim poses as Laguna: refuse what that kernel refuses. */
#define PVR_LAGUNA_QUIRK_GEOM_SHARED_REGS 0x4c474131U
#define PVR_LAGUNA_QUIRK_D24S8 0x4c474132U
#define PVR_LAGUNA_QUIRK_ZLS_FORMATS 0x4c474133U
#define PVR_LAGUNA_QUIRK_COLOR_ATTACHMENTS 0x4c474134U
#define PVR_LAGUNA_QUIRK_MULTISAMPLE 0x4c474135U
#define PVR_LAGUNA_QUIRK_TDM 0x4c474136U
static bool laguna = false;
static struct pvr_laguna_quirks laguna_quirks;

/* The GPU mappings of each VM context, so that a check can read what a job
 * points at (the shim's BOs live in drm-shim's memfd) and tell mapped from
 * unmapped device addresses. VM contexts and contexts get handles of their
 * own; a context records its VM.
 */
struct shim_map {
   uint32_t vm;
   uint64_t addr, size, mem;
};

static pthread_mutex_t vm_lock = PTHREAD_MUTEX_INITIALIZER;
static struct shim_map *maps;
static uint32_t map_count, map_cap;
static uint32_t next_vm_handle = 1, next_ctx_handle = 1;
static uint32_t *ctx_vm;
static uint32_t ctx_vm_cap;

static void map_remove_range(uint32_t vm, uint64_t addr, uint64_t size)
{
   const uint64_t end = addr + size;

   for (uint32_t i = 0; i < map_count;) {
      struct shim_map *m = &maps[i];
      const uint64_t m_end = m->addr + m->size;

      if (m->vm != vm || m_end <= addr || m->addr >= end) {
         i++;
         continue;
      }
      if (m->addr < addr && m_end > end) {
         /* Split: keep the part before, add the part after. */
         struct shim_map after = { vm, end, m_end - end, m->mem + (end - m->addr) };
         m->size = addr - m->addr;
         if (map_count == map_cap) {
            map_cap = MAX2(64U, map_cap * 2U);
            maps = realloc(maps, map_cap * sizeof(*maps));
            m = &maps[i];
         }
         maps[map_count++] = after;
         i++;
      } else if (m->addr < addr) {
         m->size = addr - m->addr;
         i++;
      } else if (m_end > end) {
         m->mem += end - m->addr;
         m->size = m_end - end;
         m->addr = end;
         i++;
      } else {
         maps[i] = maps[--map_count];
      }
   }
}

static const struct shim_map *map_find(uint32_t vm, uint64_t addr)
{
   for (uint32_t i = 0; i < map_count; i++) {
      if (maps[i].vm == vm && addr >= maps[i].addr && addr - maps[i].addr < maps[i].size)
         return &maps[i];
   }
   return NULL;
}

uint32_t pvr_shim_context_vm(uint32_t ctx)
{
   pthread_mutex_lock(&vm_lock);
   const uint32_t vm = ctx < ctx_vm_cap ? ctx_vm[ctx] : 0U;
   pthread_mutex_unlock(&vm_lock);
   return vm;
}

bool pvr_shim_vm_read(uint32_t vm, uint64_t addr, void *dst, size_t size)
{
   bool ok = false;

   pthread_mutex_lock(&vm_lock);
   const struct shim_map *m = map_find(vm, addr);
   if (m && size <= m->size - (addr - m->addr))
      ok = pread(shim_device.mem_fd, dst, size, (off_t)(m->mem + (addr - m->addr))) == (ssize_t)size;
   pthread_mutex_unlock(&vm_lock);
   return ok;
}

bool pvr_shim_vm_same_mapping(uint32_t vm, uint64_t a, uint64_t b)
{
   pthread_mutex_lock(&vm_lock);
   const struct shim_map *ma = map_find(vm, a), *mb = map_find(vm, b);
   pthread_mutex_unlock(&vm_lock);
   return ma && ma == mb;
}

uint64_t pvr_shim_vm_first_unmapped(uint32_t vm, uint64_t addr, uint64_t size)
{
   uint64_t a = addr;
   const uint64_t end = addr + size;

   pthread_mutex_lock(&vm_lock);
   while (a < end) {
      const struct shim_map *m = map_find(vm, a);
      if (!m)
         break;
      a = m->addr + m->size;
   }
   pthread_mutex_unlock(&vm_lock);
   return a < end ? a : 0U;
}

static int pvr_ioctl_create_vm_context(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_pvr_ioctl_create_vm_context_args *args = arg;

   pthread_mutex_lock(&vm_lock);
   args->handle = next_vm_handle++;
   pthread_mutex_unlock(&vm_lock);
   return 0;
}

static int pvr_ioctl_destroy_vm_context(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   const struct drm_pvr_ioctl_destroy_vm_context_args *args = arg;

   pthread_mutex_lock(&vm_lock);
   map_remove_range(args->handle, 0U, UINT64_MAX);
   pthread_mutex_unlock(&vm_lock);
   return 0;
}

static int pvr_ioctl_create_context(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_pvr_ioctl_create_context_args *args = arg;

   pthread_mutex_lock(&vm_lock);
   const uint32_t ctx = next_ctx_handle++;
   if (ctx >= ctx_vm_cap) {
      const uint32_t cap = MAX2(64U, ctx * 2U);
      ctx_vm = realloc(ctx_vm, cap * sizeof(*ctx_vm));
      memset(ctx_vm + ctx_vm_cap, 0, (cap - ctx_vm_cap) * sizeof(*ctx_vm));
      ctx_vm_cap = cap;
   }
   ctx_vm[ctx] = args->vm_context_handle;
   pthread_mutex_unlock(&vm_lock);
   args->handle = ctx;
   return 0;
}

static int pvr_ioctl_vm_map(int fd, UNUSED unsigned long request, void *arg)
{
   const struct drm_pvr_ioctl_vm_map_args *args = arg;
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   struct shim_bo *bo = drm_shim_bo_lookup(shim_fd, args->handle);

   if (!bo)
      return 0;
   pthread_mutex_lock(&vm_lock);
   if (map_count == map_cap) {
      map_cap = MAX2(64U, map_cap * 2U);
      maps = realloc(maps, map_cap * sizeof(*maps));
   }
   maps[map_count++] = (struct shim_map){
      args->vm_context_handle, args->device_addr, args->size, bo->mem_addr + args->offset,
   };
   if (getenv("PVR_SHIM_VM_LOG"))
      fprintf(stderr, "pvr-drm-shim: vm %u map 0x%llx+0x%llx bo_size=0x%x off=0x%llx\n", args->vm_context_handle,
              (unsigned long long)args->device_addr, (unsigned long long)args->size, (unsigned)bo->size,
              (unsigned long long)args->offset);
   pthread_mutex_unlock(&vm_lock);
   drm_shim_bo_put(bo);
   return 0;
}

static int pvr_ioctl_vm_unmap(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   const struct drm_pvr_ioctl_vm_unmap_args *args = arg;

   pthread_mutex_lock(&vm_lock);
   map_remove_range(args->vm_context_handle, args->device_addr, args->size);
   pthread_mutex_unlock(&vm_lock);
   if (getenv("PVR_SHIM_VM_LOG"))
      fprintf(stderr, "pvr-drm-shim: vm %u unmap 0x%llx+0x%llx\n", args->vm_context_handle,
              (unsigned long long)args->device_addr, (unsigned long long)args->size);
   return 0;
}

static unsigned num_enhancements = 0;
static uint32_t *enhancements = NULL;

static int
pvr_ioctl_noop(UNUSED int fd, UNUSED unsigned long request, UNUSED void *arg)
{
   return 0;
}

static inline uint32_t
rogue_num_phantoms(const struct pvr_device_info *dev_info)
{
   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      return PVR_GET_FEATURE_VALUE(dev_info, num_spus, 1U);

   return DIV_ROUND_UP(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 1U),
                       4U);
}

static inline uint32_t
rogue_common_store_partition_space_size(const struct pvr_device_info *dev_info)
{
   const uint32_t max_partitions =
      PVR_GET_FEATURE_VALUE(dev_info, max_partitions, 0U);
   const uint32_t tile_size_x =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, 0U);
   const uint32_t tile_size_y =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, 0U);

   if (tile_size_x == 16U && tile_size_y == 16U) {
      uint32_t usc_min_output_registers_per_pix =
         PVR_GET_FEATURE_VALUE(dev_info, usc_min_output_registers_per_pix, 0U);

      return tile_size_x * tile_size_y * max_partitions *
             usc_min_output_registers_per_pix;
   }

   return max_partitions * 1024U;
}

static inline uint32_t
rogue_common_store_alloc_region_size(const struct pvr_device_info *dev_info)
{
   uint32_t alloc_region_size;

   const uint32_t common_store_size_in_dwords =
      PVR_GET_FEATURE_VALUE(dev_info,
                            common_store_size_in_dwords,
                            512U * 4U * 4U);

   alloc_region_size = common_store_size_in_dwords - (256U * 4U) -
                       rogue_common_store_partition_space_size(dev_info);

   if (PVR_HAS_QUIRK(dev_info, 44079)) {
      uint32_t common_store_split_point = (768U * 4U * 4U);

      return MIN2(common_store_split_point - (256U * 4U), alloc_region_size);
   }

   return alloc_region_size;
}

static inline uint32_t rogue_max_coeffs(const struct pvr_device_info *dev_info)
{
   uint32_t max_coeff_additional_portion = ROGUE_MAX_VERTEX_SHARED_REGISTERS;
   uint32_t pending_allocation_shared_regs = 2U * 1024U;
   uint32_t pending_allocation_coeff_regs = 0U;
   uint32_t num_phantoms = rogue_num_phantoms(dev_info);
   uint32_t tiles_in_flight =
      PVR_GET_FEATURE_VALUE(dev_info, isp_max_tiles_in_flight, 0U);
   uint32_t max_coeff_pixel_portion =
      DIV_ROUND_UP(tiles_in_flight, num_phantoms);
   max_coeff_pixel_portion *= ROGUE_MAX_PIXEL_SHARED_REGISTERS;

   /*
    * Compute tasks on cores with BRN48492 and without compute overlap may lock
    * up without two additional lines of coeffs.
    */
   if (PVR_HAS_QUIRK(dev_info, 48492) &&
       !PVR_HAS_FEATURE(dev_info, compute_overlap))
      pending_allocation_coeff_regs = 2U * 1024U;

   if (PVR_HAS_ENHANCEMENT(dev_info, 38748))
      pending_allocation_shared_regs = 0;

   if (PVR_HAS_ENHANCEMENT(dev_info, 38020))
      max_coeff_additional_portion += ROGUE_MAX_COMPUTE_SHARED_REGISTERS;

   return rogue_common_store_alloc_region_size(dev_info) +
          pending_allocation_coeff_regs -
          (max_coeff_pixel_portion + max_coeff_additional_portion +
           pending_allocation_shared_regs);
}

static inline uint32_t
rogue_cdm_max_local_mem_size_regs(const struct pvr_device_info *dev_info)
{
   uint32_t available_coeffs_in_dwords = rogue_max_coeffs(dev_info);

   if (PVR_HAS_QUIRK(dev_info, 48492) && PVR_HAS_FEATURE(dev_info, roguexe) &&
       !PVR_HAS_FEATURE(dev_info, compute_overlap)) {
      /* Driver must not use the 2 reserved lines. */
      available_coeffs_in_dwords -= ROGUE_CSRM_LINE_SIZE_IN_DWORDS * 2U;
   }

   /*
    * The maximum amount of local memory available to a kernel is the minimum
    * of the total number of coefficient registers available and the max common
    * store allocation size which can be made by the CDM.
    *
    * If any coeff lines are reserved for tessellation or pixel then we need to
    * subtract those too.
    */
   return MIN2(available_coeffs_in_dwords,
               ROGUE_MAX_PER_KERNEL_LOCAL_MEM_SIZE_REGS);
}

static int pvr_dev_query_gpu_info_get(struct drm_pvr_ioctl_dev_query_args *args)
{
   struct drm_pvr_dev_query_gpu_info *gpu_info =
      (struct drm_pvr_dev_query_gpu_info *)args->pointer;

   if (!gpu_info)
      goto dev_query_gpu_info_set_size;

   gpu_info->gpu_id = pvr_get_packed_bvnc(&device_info);
   gpu_info->num_phantoms = rogue_num_phantoms(&device_info);

dev_query_gpu_info_set_size:
   args->size = sizeof(*gpu_info);
   return 0;
}

static int
pvr_dev_query_runtime_info_get(struct drm_pvr_ioctl_dev_query_args *args)
{
   struct drm_pvr_dev_query_runtime_info *runtime_info =
      (struct drm_pvr_dev_query_runtime_info *)args->pointer;

   if (!runtime_info)
      goto dev_query_runtime_info_set_size;

   if (PVR_HAS_FEATURE(&device_info, roguexe)) {
      if (PVR_HAS_QUIRK(&device_info, 66011))
         runtime_info->free_list_min_pages = 40;
      else
         runtime_info->free_list_min_pages = 25;
   } else {
      runtime_info->free_list_min_pages = 50;
   }

   runtime_info->free_list_max_pages = 0x80000;

   runtime_info->common_store_alloc_region_size =
      rogue_common_store_alloc_region_size(&device_info);

   runtime_info->common_store_partition_space_size =
      rogue_common_store_partition_space_size(&device_info);

   if (device_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      runtime_info->max_coeffs = 8192U;
      runtime_info->cdm_max_local_mem_size_regs = 4096U;
   } else {
      runtime_info->max_coeffs = rogue_max_coeffs(&device_info);
      runtime_info->cdm_max_local_mem_size_regs =
         rogue_cdm_max_local_mem_size_regs(&device_info);
   }

dev_query_runtime_info_set_size:
   args->size = sizeof(*runtime_info);
   return 0;
}

static int pvr_dev_query_quirks_get(struct drm_pvr_ioctl_dev_query_args *args)
{
   struct drm_pvr_dev_query_quirks *query_quirks =
      (struct drm_pvr_dev_query_quirks *)args->pointer;

   if (!query_quirks)
      goto dev_query_quirks_set_size;

   if (!query_quirks->quirks) {
      query_quirks->count = num_quirks;
      query_quirks->musthave_count = musthave_quirks ? num_quirks : 0;
      goto dev_query_quirks_set_size;
   }

   if (query_quirks->count > num_quirks)
      query_quirks->count = num_quirks;

   memcpy((void *)query_quirks->quirks,
          quirks,
          sizeof(*quirks) * query_quirks->count);

dev_query_quirks_set_size:
   args->size = sizeof(*query_quirks);
   return 0;
}

static int
pvr_dev_query_enhancements_get(struct drm_pvr_ioctl_dev_query_args *args)
{
   struct drm_pvr_dev_query_enhancements *query_enhancements =
      (struct drm_pvr_dev_query_enhancements *)args->pointer;

   if (!query_enhancements)
      goto dev_query_enhancements_set_size;

   if (!query_enhancements->enhancements) {
      query_enhancements->count = num_enhancements;
      goto dev_query_enhancements_set_size;
   }

   if (query_enhancements->count > num_enhancements)
      query_enhancements->count = num_enhancements;

   memcpy((void *)query_enhancements->enhancements,
          enhancements,
          sizeof(*enhancements) * query_enhancements->count);

dev_query_enhancements_set_size:
   args->size = sizeof(*query_enhancements);
   return 0;
}

static const struct drm_pvr_heap pvr_heaps[DRM_PVR_HEAP_COUNT] = {
   [DRM_PVR_HEAP_GENERAL] = {
      .base = UINT64_C(0x8000000000),
      .size = UINT64_C(0x2000000000),
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_PDS_CODE_DATA] = {
      .base = UINT64_C(0xda00000000),
      .size = UINT64_C(0x100000000),
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_USC_CODE] = {
      .base = UINT64_C(0xe000000000),
      .size = UINT64_C(0x100000000),
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_RGNHDR] = {
      .base = UINT64_C(0xdbf0000000),
      .size = 0x10000000,
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_VIS_TEST] = {
      .base = UINT64_C(0xf200000000),
      .size = 0x00200000,
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_TRANSFER_FRAG] = {
      .base = UINT64_C(0xe400000000),
      .size = UINT64_C(0x400000000),
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_PDS_INDIRECT] = {
      .base = UINT64_C(0xed00000000),
      .size = UINT64_C(0x100000000),
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_VDM_DCE] = {
      .base = UINT64_C(0xeb00000000),
      .size = UINT64_C(0x100000000),
      .flags = 0,
      .page_size_log2 = 12,
   },
   [DRM_PVR_HEAP_TEXTURE_STATE] = {
      .base = UINT64_C(0xf000000000),
      .size = UINT64_C(0x200000000),
      .flags = 0,
      .page_size_log2 = 12,
   },
};

static int
pvr_dev_query_heap_info_get(struct drm_pvr_ioctl_dev_query_args *args)
{
   struct drm_pvr_dev_query_heap_info *heap_info =
      (struct drm_pvr_dev_query_heap_info *)args->pointer;
   struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT];

   if (!heap_info)
      goto dev_query_heap_info_set_size;

   if (!heap_info->heaps.array) {
      heap_info->heaps.count = ARRAY_SIZE(pvr_heaps);
      heap_info->heaps.stride = sizeof(struct drm_pvr_heap);
      goto dev_query_heap_info_set_size;
   }

   memcpy(heaps, pvr_heaps, sizeof(heaps));
   if (device_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      /* Stage G1 Volcanic kernel contract reports RGNHDR heap size = 0. */
      heaps[DRM_PVR_HEAP_RGNHDR].size = 0;
   } else {
      /* Volcanic-only heaps report size = 0 on Rogue devices. */
      heaps[DRM_PVR_HEAP_PDS_INDIRECT].size = 0;
      heaps[DRM_PVR_HEAP_VDM_DCE].size = 0;
      heaps[DRM_PVR_HEAP_TEXTURE_STATE].size = 0;
   }

   if (heap_info->heaps.count > ARRAY_SIZE(heaps))
      heap_info->heaps.count = ARRAY_SIZE(heaps);

   memcpy((void *)heap_info->heaps.array,
          heaps,
          heap_info->heaps.stride * heap_info->heaps.count);

dev_query_heap_info_set_size:
   args->size = sizeof(*heap_info);
   return 0;
}

static const struct drm_pvr_static_data_area pvr_static_data_areas[] = {
   {
      .area_usage = DRM_PVR_STATIC_DATA_AREA_FENCE,
      .location_heap_id = DRM_PVR_HEAP_GENERAL,
      .offset = 0,
      .size = 128,
   },
   {
      .area_usage = DRM_PVR_STATIC_DATA_AREA_YUV_CSC,
      .location_heap_id = DRM_PVR_HEAP_GENERAL,
      .offset = 128,
      .size = 1024,
   },
   {
      .area_usage = DRM_PVR_STATIC_DATA_AREA_VDM_SYNC,
      .location_heap_id = DRM_PVR_HEAP_PDS_CODE_DATA,
      .offset = 0,
      .size = 128,
   },
   {
      .area_usage = DRM_PVR_STATIC_DATA_AREA_EOT,
      .location_heap_id = DRM_PVR_HEAP_PDS_CODE_DATA,
      .offset = 128,
      .size = 128,
   },
   {
      .area_usage = DRM_PVR_STATIC_DATA_AREA_VDM_SYNC,
      .location_heap_id = DRM_PVR_HEAP_USC_CODE,
      .offset = 0,
      .size = 128,
   },
};

static int
pvr_dev_query_static_data_areas_get(struct drm_pvr_ioctl_dev_query_args *args)
{
   struct drm_pvr_dev_query_static_data_areas *static_data_areas =
      (struct drm_pvr_dev_query_static_data_areas *)args->pointer;

   if (!static_data_areas)
      goto dev_query_static_data_areas_set_size;

   if (!static_data_areas->static_data_areas.array) {
      static_data_areas->static_data_areas.count =
         ARRAY_SIZE(pvr_static_data_areas);
      static_data_areas->static_data_areas.stride =
         sizeof(struct drm_pvr_static_data_area);
      goto dev_query_static_data_areas_set_size;
   }

   if (static_data_areas->static_data_areas.count >
       ARRAY_SIZE(pvr_static_data_areas)) {
      static_data_areas->static_data_areas.count =
         ARRAY_SIZE(pvr_static_data_areas);
   }

   memcpy((void *)static_data_areas->static_data_areas.array,
          pvr_static_data_areas,
          static_data_areas->static_data_areas.stride *
             static_data_areas->static_data_areas.count);

dev_query_static_data_areas_set_size:
   args->size = sizeof(*static_data_areas);
   return 0;
}

static int
pvr_dev_query_fw_info_get(struct drm_pvr_ioctl_dev_query_args *args)
{
   struct drm_pvr_dev_query_fw_info *fw_info =
      (struct drm_pvr_dev_query_fw_info *)args->pointer;

   if (!fw_info)
      goto dev_query_fw_info_set_size;

   fw_info->major_version = 1;
   fw_info->minor_version = 1;
   fw_info->_padding_4 = 0;

dev_query_fw_info_set_size:
   args->size = sizeof(*fw_info);
   return 0;
}

static int
pvr_ioctl_dev_query(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_pvr_ioctl_dev_query_args *args = arg;

   switch ((enum drm_pvr_dev_query)args->type) {
   case DRM_PVR_DEV_QUERY_GPU_INFO_GET:
      return pvr_dev_query_gpu_info_get(args);

   case DRM_PVR_DEV_QUERY_RUNTIME_INFO_GET:
      return pvr_dev_query_runtime_info_get(args);

   case DRM_PVR_DEV_QUERY_QUIRKS_GET:
      return pvr_dev_query_quirks_get(args);

   case DRM_PVR_DEV_QUERY_ENHANCEMENTS_GET:
      return pvr_dev_query_enhancements_get(args);

   case DRM_PVR_DEV_QUERY_HEAP_INFO_GET:
      return pvr_dev_query_heap_info_get(args);

   case DRM_PVR_DEV_QUERY_STATIC_DATA_AREAS_GET:
      return pvr_dev_query_static_data_areas_get(args);

   case DRM_PVR_DEV_QUERY_FW_INFO_GET:
      return pvr_dev_query_fw_info_get(args);

   default:
      break;
   }

   return -EINVAL;
}

static int pvr_ioctl_create_bo(int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_pvr_ioctl_create_bo_args *args = arg;

   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   struct shim_bo *bo = calloc(1, sizeof(*bo));

   drm_shim_bo_init(bo, args->size);

   args->handle = drm_shim_bo_get_handle(shim_fd, bo);

   drm_shim_bo_put(bo);

   return 0;
}

static int
pvr_ioctl_get_bo_mmap_offset(int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_pvr_ioctl_get_bo_mmap_offset_args *args = arg;

   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   struct shim_bo *bo = drm_shim_bo_lookup(shim_fd, args->handle);

   args->offset = drm_shim_bo_get_mmap_offset(shim_fd, bo);

   drm_shim_bo_put(bo);

   return 0;
}

/* Like the kernel: -1 and errno. */
static int ioctl_error(int err)
{
   errno = -err;
   return -1;
}

static int
pvr_ioctl_create_hwrt_dataset(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_pvr_ioctl_create_hwrt_dataset_args *args = arg;
   uint32_t handle = 0;
   int err;

   if (!laguna)
      return 0;

   err = pvr_laguna_hwrt_create(args, &handle);
   if (err)
      return ioctl_error(err);
   args->handle = handle;
   return 0;
}

static int
pvr_ioctl_submit_jobs(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   const struct drm_pvr_ioctl_submit_jobs_args *args = arg;
   const uint8_t *jobs = (const uint8_t *)(uintptr_t)args->jobs.array;

   if (!laguna)
      return 0;

   struct drm_pvr_job *all = calloc(MAX2(args->jobs.count, 1), sizeof(*all));
   int err = 0;

   if (!all)
      return ioctl_error(ENOMEM);

   /* One refused job fails the whole submit, as in pvr_submit_jobs(). */
   for (uint32_t i = 0; i < args->jobs.count && !err; i++) {
      memcpy(&all[i], jobs + (size_t)i * args->jobs.stride, MIN2(args->jobs.stride, sizeof(all[i])));
      err = pvr_laguna_check_job(&all[i], &laguna_quirks);
   }
   if (!err)
      err = pvr_laguna_check_groups(all, args->jobs.count);
   free(all);
   return err ? ioctl_error(err) : 0;
}

#define PVR_IOC_NR(_name) (_IOC_NR(DRM_IOCTL_PVR_##_name) - DRM_COMMAND_BASE)

static ioctl_fn_t driver_ioctls[] = {
   [PVR_IOC_NR(DEV_QUERY)] = pvr_ioctl_dev_query,
   [PVR_IOC_NR(CREATE_BO)] = pvr_ioctl_create_bo,
   [PVR_IOC_NR(GET_BO_MMAP_OFFSET)] = pvr_ioctl_get_bo_mmap_offset,
   [PVR_IOC_NR(CREATE_VM_CONTEXT)] = pvr_ioctl_create_vm_context,
   [PVR_IOC_NR(DESTROY_VM_CONTEXT)] = pvr_ioctl_destroy_vm_context,
   [PVR_IOC_NR(VM_MAP)] = pvr_ioctl_vm_map,
   [PVR_IOC_NR(VM_UNMAP)] = pvr_ioctl_vm_unmap,
   [PVR_IOC_NR(CREATE_CONTEXT)] = pvr_ioctl_create_context,
   [PVR_IOC_NR(DESTROY_CONTEXT)] = pvr_ioctl_noop,
   [PVR_IOC_NR(CREATE_FREE_LIST)] = pvr_ioctl_noop,
   [PVR_IOC_NR(DESTROY_FREE_LIST)] = pvr_ioctl_noop,
   [PVR_IOC_NR(CREATE_HWRT_DATASET)] = pvr_ioctl_create_hwrt_dataset,
   [PVR_IOC_NR(DESTROY_HWRT_DATASET)] = pvr_ioctl_noop,
   [PVR_IOC_NR(SUBMIT_JOBS)] = pvr_ioctl_submit_jobs,
};

static unsigned count_elems(const char *str, const char *delims)
{
   if (!str || !strlen(str))
      return 0;

   unsigned count = 1;
   for (unsigned u = 0; u < strlen(str); ++u) {
      for (unsigned d = 0; d < strlen(delims); ++d) {
         if (str[u] == delims[d]) {
            ++count;
            break;
         }
      }
   }

   return count;
}

static void u32_str_list_to_array(const char *str_list,
                                  const char *delims,
                                  unsigned num_elems,
                                  uint32_t *array)
{
   for (unsigned u = 0; u < num_elems; ++u) {
      array[u] = strtol(str_list, NULL, 10);
      str_list += strcspn(str_list, delims) + 1;
   }
}

static void init_overrides(void)
{
   const char *device_bvnc = debug_get_option("PVR_SHIM_DEVICE_BVNC", NULL);
   static const char *delims = ",;";
   unsigned b, v, n, c;
   uint64_t bvnc = DEFAULT_DEVICE_BVNC;
   int ret;

   if (device_bvnc) {
      ret = sscanf(device_bvnc, "%u.%u.%u.%u", &b, &v, &n, &c);
      if (ret != 4) {
         fprintf(stderr,
                 "pvr-drm-shim: Warning: Invalid device BVNC format \"%s\"; "
                 "reverting to default device BVNC.\n",
                 device_bvnc);

         bvnc = DEFAULT_DEVICE_BVNC;
      } else {
         bvnc = PVR_BVNC_PACK(b, v, n, c);
      }
   }

   ret = pvr_device_info_init(&device_info, bvnc);
   if (ret) {
      fprintf(stderr,
              "pvr-drm-shim: Warning: Device BVNC provided \"%s\" not found; "
              "reverting to default device BVNC.\n",
              device_bvnc);

      ret = pvr_device_info_init(&device_info, DEFAULT_DEVICE_BVNC);
      assert(!ret);
   }

   musthave_quirks = debug_get_bool_option("PVR_SHIM_MUSTHAVE_QUIRKS", false);
   const char *quirk_list = debug_get_option("PVR_SHIM_QUIRKS", NULL);
   if (quirk_list) {
      num_quirks = count_elems(quirk_list, delims);
      quirks = malloc(num_quirks * sizeof(*quirks));
      u32_str_list_to_array(quirk_list, delims, num_quirks, quirks);
   } else if (device_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      static const uint32_t volcanic_default_quirks[] = {
         65104U, 69700U, 74812U, 77899U,
      };
      num_quirks = ARRAY_SIZE(volcanic_default_quirks);
      quirks = malloc(sizeof(volcanic_default_quirks));
      if (quirks)
         memcpy(quirks, volcanic_default_quirks, sizeof(volcanic_default_quirks));
      else
         num_quirks = 0;
   }

   for (unsigned u = 0; u < num_quirks; u++) {
      laguna |= quirks[u] == PVR_LAGUNA_QUIRK_GEOM_SHARED_REGS;
      laguna_quirks.d24s8 |= quirks[u] == PVR_LAGUNA_QUIRK_D24S8;
      laguna_quirks.zls_formats |= quirks[u] == PVR_LAGUNA_QUIRK_ZLS_FORMATS;
      laguna_quirks.color_attachments |= quirks[u] == PVR_LAGUNA_QUIRK_COLOR_ATTACHMENTS;
      laguna_quirks.multisample |= quirks[u] == PVR_LAGUNA_QUIRK_MULTISAMPLE;
      laguna_quirks.tdm |= quirks[u] == PVR_LAGUNA_QUIRK_TDM;
   }

   const char *enhancement_list =
      debug_get_option("PVR_SHIM_ENHANCEMENTS", NULL);
   if (enhancement_list) {
      num_enhancements = count_elems(enhancement_list, delims);
      enhancements = malloc(num_enhancements * sizeof(*enhancements));
      u32_str_list_to_array(enhancement_list,
                            delims,
                            num_enhancements,
                            enhancements);
   }
}

static void drm_shim_driver_fini(void)
{
   free(enhancements);
   free(quirks);
}

void drm_shim_driver_init(void)
{
   init_overrides();

   shim_device.driver_ioctls = driver_ioctls;
   shim_device.driver_ioctl_count = ARRAY_SIZE(driver_ioctls);

   shim_device.version_major = 1;
   shim_device.version_minor =
      device_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 1 : 0;
   shim_device.version_patchlevel = 0;

   const char *compat =
      device_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? "google,lga-gpu"
                                                         : "img,img-rogue";
   drm_shim_platform_device_setup("powervr", "/soc/pvr", compat);

   atexit(drm_shim_driver_fini);
}
