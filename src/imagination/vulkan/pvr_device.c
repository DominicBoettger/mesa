/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_queue.h"
#include "pvr_device.h"

#include <assert.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_bo.h"
#include "vk_sync.h"
#include "vk_debug_utils.h"
#include "pvr_buffer.h"
#include "pvr_entrypoints.h"
#include "pvr_framebuffer.h"
#include "pvr_free_list.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_rt_dataset.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "pvr_util.h"
#include "pvr_winsys.h"
#include "pvr_wsi.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_device_memory.h"
#include "vk_extensions.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_physical_device_features.h"
#include "vk_physical_device_properties.h"
#include "vk_sampler.h"
#include "vk_util.h"

/** Gets the amount of memory to allocate per-core for a tile buffer. */
static uint32_t
pvr_get_tile_buffer_size_per_core(const struct pvr_device *device)
{
   uint32_t clusters =
      PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info, num_clusters, 1U);

   /* Round the number of clusters up to the next power of two. */
   if (!PVR_HAS_FEATURE(&device->pdevice->dev_info, tile_per_usc))
      clusters = util_next_power_of_two(clusters);

   /* Tile buffer is (total number of partitions across all clusters) * 16 * 16
    * (quadrant size in pixels).
    */
   return device->pdevice->dev_runtime_info.total_reserved_partition_size *
          clusters * sizeof(uint32_t);
}

/**
 * Gets the amount of memory to allocate for a tile buffer on the current BVNC.
 */
static uint32_t pvr_get_tile_buffer_size(const struct pvr_device *device)
{
   /* On a multicore system duplicate the buffer for each core. */
   /* TODO: Optimise tile buffer size to use core_count, not max_num_cores. */
   return pvr_get_tile_buffer_size_per_core(device) *
          rogue_get_max_num_cores(&device->pdevice->dev_info);
}

/**
 * \brief Ensures that a certain amount of tile buffers are allocated.
 *
 * Make sure that \p capacity amount of tile buffers are allocated. If less were
 * present, append new tile buffers of \p size_in_bytes each to reach the quota.
 */
VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity)
{
   uint32_t size_in_bytes = pvr_get_tile_buffer_size(device);
   struct pvr_device_tile_buffer_state *tile_buffer_state =
      &device->tile_buffer_state;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   simple_mtx_lock(&tile_buffer_state->mtx);

   /* Clamping in release and asserting in debug. */
   assert(capacity <= ARRAY_SIZE(tile_buffer_state->buffers));
   capacity = CLAMP(capacity,
                    tile_buffer_state->buffer_count,
                    ARRAY_SIZE(tile_buffer_state->buffers));

   /* TODO: Implement bo multialloc? To reduce the amount of syscalls and
    * allocations.
    */
   for (uint32_t i = tile_buffer_state->buffer_count; i < capacity; i++) {
      result = pvr_bo_alloc(device,
                            device->heaps.general_heap,
                            size_in_bytes,
                            cache_line_size,
                            0,
                            &tile_buffer_state->buffers[i]);
      if (result != VK_SUCCESS) {
         for (uint32_t j = tile_buffer_state->buffer_count; j < i; j++)
            pvr_bo_free(device, tile_buffer_state->buffers[j]);

         goto err_release_lock;
      }
   }

   tile_buffer_state->buffer_count = capacity;

   simple_mtx_unlock(&tile_buffer_state->mtx);

   return VK_SUCCESS;

err_release_lock:
   simple_mtx_unlock(&tile_buffer_state->mtx);

   return result;
}

void pvr_rstate_entry_add(struct pvr_device *device,
                          struct pvr_render_state *rstate)
{
   simple_mtx_lock(&device->rs_mtx);
   list_addtail(&rstate->link, &device->render_states);
   simple_mtx_unlock(&device->rs_mtx);
}

void pvr_rstate_entry_remove(struct pvr_device *device,
                             const struct pvr_render_state *rstate)
{
   simple_mtx_lock(&device->rs_mtx);
   assert(rstate);

   list_for_each_entry_safe (struct pvr_render_state,
                             entry,
                             &device->render_states,
                             link) {
      if (entry != rstate)
         continue;

      pvr_render_state_cleanup(device, &device->vk.alloc, rstate);
      list_del(&entry->link);

      vk_free(&device->vk.alloc, entry);
   }

   simple_mtx_unlock(&device->rs_mtx);
}

VkResult pvr_AllocateMemory(VkDevice _device,
                            const VkMemoryAllocateInfo *pAllocateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkDeviceMemory *pMem)
{
   const VkImportMemoryFdInfoKHR *fd_info = NULL;
   VK_FROM_HANDLE(pvr_device, device, _device);
   enum pvr_winsys_bo_type type = PVR_WINSYS_BO_TYPE_GPU;
   struct pvr_device_memory *mem;
   VkResult result;

   assert(pAllocateInfo->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
   assert(pAllocateInfo->allocationSize > 0);

   const VkMemoryType *mem_type =
      &device->pdevice->memory.memoryTypes[pAllocateInfo->memoryTypeIndex];
   const VkMemoryHeap *mem_heap =
      &device->pdevice->memory.memoryHeaps[mem_type->heapIndex];

   VkDeviceSize aligned_alloc_size =
      ALIGN_POT(pAllocateInfo->allocationSize, device->ws->page_size);

   if (aligned_alloc_size > mem_heap->size)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   mem = vk_device_memory_create(&device->vk,
                                 pAllocateInfo,
                                 pAllocator,
                                 sizeof(*mem));
   if (!mem)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   simple_mtx_init(&mem->vma_mtx, mtx_plain);

   vk_foreach_struct_const (sType, ext, pAllocateInfo->pNext) {
      switch ((unsigned)sType) {
      case VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA:
         if (device->ws->display_fd >= 0)
            type = PVR_WINSYS_BO_TYPE_DISPLAY;
         break;
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
         fd_info = ext;
         break;
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
         break;
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO:
         /* We don't have particular optimizations associated with memory
          * allocations that won't be suballocated to multiple resources.
          */
         break;
      case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO:
         /* We're not yet using any of the flags provided. */
         break;
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }

   if (fd_info && fd_info->handleType) {
      assert(
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

      result = device->ws->ops->buffer_create_from_fd(device->ws,
                                                      fd_info->fd,
                                                      &mem->bo);
      if (result != VK_SUCCESS)
         goto err_vk_device_memory_destroy;

      /* For security purposes, we reject importing the bo if it's smaller
       * than the requested allocation size. This prevents a malicious client
       * from passing a buffer to a trusted client, lying about the size, and
       * telling the trusted client to try and texture from an image that goes
       * out-of-bounds. This sort of thing could lead to GPU hangs or worse
       * in the trusted client. The trusted client can protect itself against
       * this sort of attack but only if it can trust the buffer size.
       */
      if (aligned_alloc_size > mem->bo->size) {
         result = vk_errorf(device,
                            VK_ERROR_INVALID_EXTERNAL_HANDLE,
                            "Aligned requested size too large for the given fd "
                            "%" PRIu64 "B > %" PRIu64 "B",
                            pAllocateInfo->allocationSize,
                            mem->bo->size);
         device->ws->ops->buffer_destroy(mem->bo);
         goto err_vk_device_memory_destroy;
      }

      /* From the Vulkan spec:
       *
       *    "Importing memory from a file descriptor transfers ownership of
       *    the file descriptor from the application to the Vulkan
       *    implementation. The application must not perform any operations on
       *    the file descriptor after a successful import."
       *
       * If the import fails, we leave the file descriptor open.
       */
      close(fd_info->fd);
   } else {
      /* Align physical allocations to the page size of the heap that will be
       * used when binding device memory (see pvr_bind_memory()) to ensure the
       * entire allocation can be mapped.
       */
      const uint64_t alignment = device->heaps.general_heap->page_size;

      /* FIXME: Need to determine the flags based on
       * device->pdevice->memory.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags.
       *
       * The alternative would be to store the flags alongside the memory
       * types as an array that's indexed by pAllocateInfo->memoryTypeIndex so
       * that they can be looked up.
       */
      result = device->ws->ops->buffer_create(device->ws,
                                              pAllocateInfo->allocationSize,
                                              alignment,
                                              type,
                                              PVR_WINSYS_BO_FLAG_CPU_ACCESS,
                                              &mem->bo);
      if (result != VK_SUCCESS)
         goto err_vk_device_memory_destroy;
   }

   mem->device_alloc = pAllocator == NULL;
   mem->diag_serial = p_atomic_inc_return(&device->diag_mem_serial_next);
   simple_mtx_lock(&device->memory_mtx);
   list_addtail(&mem->link, &device->memory_objects);
   simple_mtx_unlock(&device->memory_mtx);

   *pMem = pvr_device_memory_to_handle(mem);

   vk_device_memory_report_emit(&device->vk, VK_SUCCESS, /* is_alloc */ true,
                                mem->vk.import_handle_type != 0,
                                mem->bo ? (uintptr_t)mem->bo : 0,
                                mem->vk.size ? mem->vk.size : 0,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   return VK_SUCCESS;

err_vk_device_memory_destroy:
   vk_device_memory_report_emit(&device->vk, result, /* is_alloc */ true,
                                mem->vk.import_handle_type != 0,
                                mem->bo ? (uintptr_t)mem->bo : 0,
                                mem->vk.size ? mem->vk.size : 0,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   simple_mtx_destroy(&mem->vma_mtx);
   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);

   return result;
}

VkResult pvr_GetMemoryFdKHR(VkDevice _device,
                            const VkMemoryGetFdInfoKHR *pGetFdInfo,
                            int *pFd)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pGetFdInfo->memory);

   assert(pGetFdInfo->sType == VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR);

   assert(
      pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
      pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

   return device->ws->ops->buffer_get_fd(mem->bo, pFd);
}

VkResult
pvr_GetMemoryFdPropertiesKHR(VkDevice _device,
                             VkExternalMemoryHandleTypeFlagBits handleType,
                             int fd,
                             VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      /* FIXME: This should only allow memory types having
       * VK_MEMORY_PROPERTY_HOST_CACHED_BIT flag set, as
       * dma-buf should be imported using cacheable memory types,
       * given exporter's mmap will always map it as cacheable.
       * Ref:
       * https://www.kernel.org/doc/html/latest/driver-api/dma-buf.html#c.dma_buf_ops
       */
      pMemoryFdProperties->memoryTypeBits =
         (1 << device->pdevice->memory.memoryTypeCount) - 1;
      return VK_SUCCESS;
   default:
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
}

static uint32_t pvr_diag_device_count;

void pvr_device_memory_init(struct pvr_device *device)
{
   simple_mtx_init(&device->memory_mtx, mtx_plain);
   list_inithead(&device->memory_objects);
   list_inithead(&device->diag_views);
   device->diag_lines = 0;
   device->diag_ring_pos = 0;
   device->diag_dumped = false;
   device->diag_ring_closed = false;
   device->diag_destroy_pending[0] = '\0';
   device->diag_low_lines = 0;
   /* Before the first internal BO, so its low-heap lines carry the serial. */
   device->diag_serial = p_atomic_inc_return(&pvr_diag_device_count);
}

/* Diagnostics (R-048 soak-2): a view with its link in
 * pvr_device::diag_views. The behaviour does not depend on it.
 */
struct pvr_diag_view {
   struct pvr_winsys_vma vma;
   struct list_head link;
};

#define PVR_DIAG_MAX_LINES 256U

/* Live views inside the whole-object mapping of mem. Called with
 * memory_mtx held.
 */
static uint32_t pvr_diag_count_views(struct pvr_device *device,
                                     const struct pvr_device_memory *mem)
{
   const uint64_t start = mem->vma->dev_addr.addr;
   const uint64_t end = start + mem->vma->size;
   uint32_t count = 0;

   list_for_each_entry (struct pvr_diag_view, view, &device->diag_views, link) {
      if (view->vma.bo == mem->bo && view->vma.dev_addr.addr >= start &&
          view->vma.dev_addr.addr < end)
         count++;
   }

   return count;
}

/* "q<i>=busy|idle|none" for every queue: whether its last submitted job has
 * signalled (polled, no wait).
 */
void pvr_diag_queue_state(struct pvr_device *device, char *out, size_t size)
{
   size_t used = 0;

   out[0] = '\0';
   for (uint32_t i = 0; i < device->queue_count && used < size; i++) {
      struct vk_sync *sync = device->queues[i].volcanic_wait_sync;
      const char *state = "none";

      if (sync) {
         state = vk_sync_wait(&device->vk, sync, 0, VK_SYNC_WAIT_COMPLETE, 0) ==
                       VK_SUCCESS
                    ? "idle"
                    : "busy";
      }

      used += snprintf(out + used, size - used, "%sq%u=%s", i ? "," : "", i,
                       state);
   }
}

/* Record an unmap in the ring. Called with memory_mtx held. what: 'f'
 * vkFreeMemory, 'r' reap at vkDestroyDevice, 'u' unbind of a range
 * mapping, 'b' an internal BO. queues: 'b' a queue is busy, 'i' all
 * idle, '-' not polled.
 */
static void pvr_diag_ring_add(struct pvr_device *device,
                              uint64_t va,
                              uint64_t size,
                              uint32_t views,
                              char what,
                              char queues)
{
   const uint32_t n = ARRAY_SIZE(device->diag_ring);
   const uint32_t i = device->diag_ring_pos++ % n;

   device->diag_ring[i].time_ns = os_time_get_nano();
   device->diag_ring[i].va = va;
   device->diag_ring[i].size = size;
   device->diag_ring[i].views = views;
   device->diag_ring[i].what = what;
   device->diag_ring[i].queues = queues;
}

/* Record the unmap of an internal BO ('b'), unless the device is being
 * destroyed (memory_mtx is gone then).
 */
void pvr_diag_ring_add_bo(struct pvr_device *device, uint64_t va, uint64_t size)
{
   if (device->diag_ring_closed)
      return;

   simple_mtx_lock(&device->memory_mtx);
   pvr_diag_ring_add(device, va, size, 0, 'b', '-');
   simple_mtx_unlock(&device->memory_mtx);
}

/* Name a device in the diagnostics: a serial per process, with the
 * thread that created it, its DRM fd and its kernel VM context, so the
 * unmaps of one device can be told from another's (a compositor may run
 * several Zink devices).
 */
void pvr_diag_device_created(struct pvr_device *device)
{
   char thread[16] = "";

   pthread_getname_np(pthread_self(), thread, sizeof(thread));
   mesa_logw("pvr-diag: device %u created: pid %d thread %s fd %d vm %u "
             "queues %u",
             device->diag_serial,
             (int)getpid(),
             thread,
             device->ws->render_fd,
             device->ws->ops->diag_vm_context
                ? device->ws->ops->diag_vm_context(device->ws)
                : 0,
             device->queue_count);
}

/* Diagnostics (R-048, soak-bisect-1 arm B): every GPU map and unmap in the
 * lowest 128 MiB of the general heap, where soak-2 and arm B faulted, for
 * every device. op is '+' (mapped) or '-' (unmapped); kind is 'm' a memory
 * object's whole mapping, 'r' a range mapping of a bind and 'b' an
 * internal BO. Views are not logged: they map nothing. Queues are not polled: BOs and memory are also
 * released at vkDestroyDevice, after the queues. The behaviour does not
 * depend on it.
 */
#define PVR_DIAG_LOW_SIZE (128ULL << 20)
#define PVR_DIAG_LOW_MAX_LINES 2048U

void pvr_diag_low(struct pvr_device *device,
                  char op,
                  char kind,
                  uint64_t va,
                  uint64_t size)
{
   const uint64_t base = device->heaps.general_heap->base_addr.addr;
   uint32_t n;

   if (va < base || va - base >= PVR_DIAG_LOW_SIZE)
      return;

   n = p_atomic_inc_return(&device->diag_low_lines);
   if (n > PVR_DIAG_LOW_MAX_LINES) {
      if (n == PVR_DIAG_LOW_MAX_LINES + 1)
         mesa_logw("pvr-diag: device %u low: %u lines, no more",
                   device->diag_serial,
                   PVR_DIAG_LOW_MAX_LINES);
      return;
   }

   mesa_logw("pvr-diag: device %u low %c%c 0x%" PRIx64 " %" PRIu64,
             device->diag_serial,
             op,
             kind,
             va,
             size);
}

void pvr_diag_dump_unmaps(struct pvr_device *device, const char *why)
{
   const uint32_t n = ARRAY_SIZE(device->diag_ring);
   const int64_t now = os_time_get_nano();

   if (device->diag_ring_closed)
      return;

   simple_mtx_lock(&device->memory_mtx);
   if (device->diag_dumped) {
      simple_mtx_unlock(&device->memory_mtx);
      return;
   }
   device->diag_dumped = true;
   const uint32_t count = MIN2(device->diag_ring_pos, n);
   mesa_logw("pvr-diag: device %u: %s: the last %u of %u GPU unmaps (age ms, "
             "what, va, bytes, live views, queues)",
             device->diag_serial,
             why,
             count,
             device->diag_ring_pos);
   for (uint32_t k = 0; k < count; k++) {
      const uint32_t i = (device->diag_ring_pos - count + k) % n;
      mesa_logw("pvr-diag: unmap -%" PRId64 " %c 0x%" PRIx64 " %" PRIu64
                " %u %c",
                (now - device->diag_ring[i].time_ns) / 1000000,
                device->diag_ring[i].what,
                device->diag_ring[i].va,
                device->diag_ring[i].size,
                device->diag_ring[i].views,
                device->diag_ring[i].queues);
   }
   simple_mtx_unlock(&device->memory_mtx);
}

static void pvr_diag_log_unmap(struct pvr_device *device,
                               struct pvr_device_memory *mem,
                               const char *what)
{
   uint32_t views;
   char queues[64];

   if (!mem->vma)
      return;

   /* At the reap the queues are gone: use their state from the start of
    * vkDestroyDevice.
    */
   if (strcmp(what, "reap") == 0)
      snprintf(queues, sizeof(queues), "%s", device->diag_destroy_pending);
   else
      pvr_diag_queue_state(device, queues, sizeof(queues));

   simple_mtx_lock(&device->memory_mtx);
   views = pvr_diag_count_views(device, mem);
   pvr_diag_ring_add(device,
                     mem->vma->dev_addr.addr,
                     mem->vma->size,
                     views,
                     strcmp(what, "reap") == 0 ? 'r' : 'f',
                     strstr(queues, "busy") ? 'b' : 'i');
   simple_mtx_unlock(&device->memory_mtx);

   /* A free with no view left is the normal case. */
   if (!views && strcmp(what, "reap") != 0)
      return;

   if (device->diag_lines >= PVR_DIAG_MAX_LINES)
      return;
   device->diag_lines++;

   mesa_logw("pvr-diag: device %u %s unmaps va 0x%" PRIx64 "-0x%" PRIx64
             " (%" PRIu64 " bytes) views=%u queues=%s",
             device->diag_serial,
             what,
             mem->vma->dev_addr.addr,
             mem->vma->dev_addr.addr + mem->vma->size,
             mem->vma->size,
             views,
             queues);
}

/* Diagnostics (R-048, 6.44): remember a freed memory object, so that a
 * later submit that still refers to an image bound to it can be logged.
 * Nothing waits and nothing is refused: the job is submitted as before.
 */
static void pvr_diag_note_free(struct pvr_device *device,
                               struct pvr_device_memory *mem)
{
   simple_mtx_lock(&device->memory_mtx);
   uint32_t i = device->diag_freed_pos++ % ARRAY_SIZE(device->diag_freed);
   device->diag_freed[i].serial = mem->diag_serial;
   device->diag_freed[i].va = mem->vma ? mem->vma->dev_addr.addr : 0;
   device->diag_freed[i].size = mem->bo->size;
   device->diag_freed[i].time_ns = os_time_get_nano();
   if (device->diag_freed_count < ARRAY_SIZE(device->diag_freed))
      device->diag_freed_count++;
   simple_mtx_unlock(&device->memory_mtx);
}

void pvr_diag_note_image(struct util_dynarray *refs,
                         const struct pvr_image *image,
                         char kind,
                         char bind)
{
   if (!image || !image->diag_mem_serial)
      return;

   /* Most renders and descriptors repeat the last few images. */
   uint32_t n = util_dynarray_num_elements(refs, struct pvr_diag_ref);
   struct pvr_diag_ref *r = util_dynarray_begin(refs);
   for (uint32_t i = n > 8 ? n - 8 : 0; i < n; i++) {
      if (r[i].serial == image->diag_mem_serial &&
          r[i].va == image->dev_addr.addr && r[i].kind == kind &&
          r[i].bind == bind)
         return;
   }
   if (n >= 4096)
      return;

   struct pvr_diag_ref ref = {
      .serial = image->diag_mem_serial,
      .va = image->dev_addr.addr,
      .kind = kind,
      .bind = bind,
   };
   util_dynarray_append(refs, ref);
}

/* A descriptor set keeps one entry per image descriptor (by offset). */
void pvr_diag_note_desc(struct util_dynarray *refs,
                        uint32_t offset,
                        const struct pvr_image *image)
{
   util_dynarray_foreach (refs, struct pvr_diag_ref, r) {
      if (r->offset != offset)
         continue;
      r->serial = image ? image->diag_mem_serial : 0;
      r->va = image ? image->dev_addr.addr : 0;
      return;
   }
   if (!image || !image->diag_mem_serial ||
       util_dynarray_num_elements(refs, struct pvr_diag_ref) >= 4096)
      return;

   struct pvr_diag_ref ref = {
      .serial = image->diag_mem_serial,
      .va = image->dev_addr.addr,
      .offset = offset,
      .kind = 't',
   };
   util_dynarray_append(refs, ref);
}

void pvr_diag_note_set(struct util_dynarray *refs,
                       const struct util_dynarray *set_refs,
                       char bind)
{
   util_dynarray_foreach (set_refs, struct pvr_diag_ref, r) {
      if (!r->serial ||
          util_dynarray_num_elements(refs, struct pvr_diag_ref) >= 4096)
         continue;
      struct pvr_diag_ref ref = *r;
      ref.bind = bind;
      util_dynarray_append(refs, ref);
   }
}

static const char *pvr_diag_kind_name(char kind)
{
   switch (kind) {
   case 'w': return "render-target";
   case 'l': return "render-target-loaded";
   case 'z': return "depth-stencil";
   case 'r': return "resolve";
   case 't': return "descriptor";
   case 's': return "transfer-src";
   case 'd': return "transfer-dst";
   default: return "image";
   }
}

/* Called at submit for each command buffer. A reference whose memory
 * object was freed is logged once (its serial is then cleared in the
 * command buffer's list); the job is submitted unchanged.
 */
void pvr_diag_check_refs(struct pvr_device *device,
                         struct util_dynarray *refs,
                         int64_t record_ns)
{
   if (!device->diag_freed_count || !refs->size)
      return;

   const int64_t now = os_time_get_nano();

   simple_mtx_lock(&device->memory_mtx);
   util_dynarray_foreach (refs, struct pvr_diag_ref, r) {
      if (!r->serial)
         continue;
      for (uint32_t i = 0; i < device->diag_freed_count; i++) {
         if (device->diag_freed[i].serial != r->serial)
            continue;
         if (device->diag_stale_lines < 256) {
            device->diag_stale_lines++;
            mesa_logw("pvr-diag: device %u stale %s%s%s va 0x%" PRIx64
                      " memory %" PRIu64 " (0x%" PRIx64 ", %" PRIu64
                      " bytes) freed %" PRId64 " ms ago, recorded %" PRId64
                      " ms ago",
                      device->diag_serial,
                      pvr_diag_kind_name(r->kind),
                      r->bind ? " bind=" : "",
                      r->bind == 'c' ? "compute" : r->bind ? "graphics" : "",
                      r->va,
                      r->serial,
                      device->diag_freed[i].va,
                      device->diag_freed[i].size,
                      (now - device->diag_freed[i].time_ns) / 1000000,
                      record_ns ? (now - record_ns) / 1000000 : -1);
         }
         r->serial = 0;
         break;
      }
   }
   simple_mtx_unlock(&device->memory_mtx);
}

/* Remove the whole-object GPU mapping made at the first bind. */
static void pvr_device_memory_unmap_all(struct pvr_device *device,
                                        struct pvr_device_memory *mem)
{
   if (!mem->vma)
      return;

   pvr_diag_low(device, '-', 'm', mem->vma->dev_addr.addr, mem->vma->size);
   device->ws->ops->vma_unmap(mem->vma);
   device->ws->ops->heap_free(mem->vma);
   mem->vma = NULL;
}

static void pvr_device_memory_release(struct pvr_device *device,
                                      struct pvr_device_memory *mem,
                                      const VkAllocationCallbacks *pAllocator,
                                      const char *diag_what)
{
   const VkMemoryType *mem_type =
      &device->pdevice->memory.memoryTypes[mem->vk.memory_type_index];

   vk_device_memory_report_emit(&device->vk, VK_SUCCESS, /* is_alloc */ false,
                                mem->vk.import_handle_type != 0,
                                (uintptr_t)mem->bo, mem->bo->size,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   /* From the Vulkan spec (§11.2.13. Freeing Device Memory):
    *   If a memory object is mapped at the time it is freed, it is implicitly
    *   unmapped.
    */
   if (mem->host_mapped)
      device->ws->ops->buffer_unmap(mem->bo, false);

   pvr_diag_log_unmap(device, mem, diag_what);
   pvr_diag_note_free(device, mem);
   pvr_device_memory_unmap_all(device, mem);

   /* Drops only this memory object's reference: an imported dma-buf stays
    * valid for its other holders.
    */
   device->ws->ops->buffer_destroy(mem->bo);

   simple_mtx_destroy(&mem->vma_mtx);
   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
}

/* Release the memory objects the application did not free before
 * vkDestroyDevice. That is an application error, but a memory object that
 * is still mapped keeps its mapping of the DRM file after the device is gone,
 * and with it the file, its GPU VM context and every BO of the device, until
 * the process exits.
 */
void pvr_device_memory_finish(struct pvr_device *device)
{
   uint64_t bytes = 0;
   unsigned count = 0;

   list_for_each_entry_safe (struct pvr_device_memory,
                             mem,
                             &device->memory_objects,
                             link) {
      list_del(&mem->link);
      bytes += mem->bo->size;
      count++;

      /* The host allocation can only be returned to the device allocator;
       * one made with the application's callbacks is left to it, but the
       * BO and its mapping are released either way.
       */
      if (mem->device_alloc) {
         pvr_device_memory_release(device, mem, NULL, "reap");
      } else {
         if (mem->host_mapped)
            device->ws->ops->buffer_unmap(mem->bo, false);
         pvr_diag_log_unmap(device, mem, "reap");
         pvr_device_memory_unmap_all(device, mem);
         device->ws->ops->buffer_destroy(mem->bo);
      }
   }

   if (count) {
      mesa_logw("pvr: vkDestroyDevice released %u device memory object(s) "
                "(%" PRIu64 " bytes) that the application did not free",
                count,
                bytes);
   }

   device->diag_ring_closed = true;
   simple_mtx_destroy(&device->memory_mtx);
}

void pvr_FreeMemory(VkDevice _device,
                    VkDeviceMemory _mem,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, _mem);

   if (!mem)
      return;

   simple_mtx_lock(&device->memory_mtx);
   list_del(&mem->link);
   simple_mtx_unlock(&device->memory_mtx);

   pvr_device_memory_release(device, mem, pAllocator, "free");
}

VkResult pvr_MapMemory2(VkDevice _device,
                        const VkMemoryMapInfo *pMemoryMapInfo,
                        void **ppData)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pMemoryMapInfo->memory);
   VkDeviceSize offset;
   VkDeviceSize size;
   VkResult result;

   if (!mem) {
      *ppData = NULL;
      return VK_SUCCESS;
   }

   offset = pMemoryMapInfo->offset;
   size = vk_device_memory_range(&mem->vk, offset, pMemoryMapInfo->size);

   void *addr = NULL;
   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed_info =
         vk_find_struct_const(pMemoryMapInfo->pNext,
                              MEMORY_MAP_PLACED_INFO_EXT);
      addr = placed_info->pPlacedAddress;
   }

   /* From the Vulkan spec version 1.0.32 docs for MapMemory:
    *
    *  * If size is not equal to VK_WHOLE_SIZE, size must be greater than 0
    *    assert(size != 0);
    *  * If size is not equal to VK_WHOLE_SIZE, size must be less than or
    *    equal to the size of the memory minus offset
    */

   assert(size > 0);
   assert(offset + size <= mem->bo->size);

   /* From the Vulkan 1.2.194 spec:
    *
    *    "memory must not be currently host mapped"
    */
   if (mem->host_mapped) {
      return vk_errorf(device,
                       VK_ERROR_MEMORY_MAP_FAILED,
                       "Memory object already mapped.");
   }

   vk_foreach_struct_const (sType, ext, pMemoryMapInfo->pNext) {
      vk_debug_ignored_stype(sType);
   }

   /* Map it all at once */
   result = device->ws->ops->buffer_map(mem->bo, addr);
   if (result != VK_SUCCESS)
      return result;

   mem->host_mapped = true;
   *ppData = (uint8_t *)mem->bo->map + offset;

   return VK_SUCCESS;
}

VkResult pvr_UnmapMemory2(VkDevice _device,
                          const VkMemoryUnmapInfo *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pMemoryUnmapInfo->memory);

   if (mem && mem->host_mapped) {
      bool reserve =
         !!(pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT);
      VkResult result = device->ws->ops->buffer_unmap(mem->bo, reserve);
      if (!reserve || result == VK_SUCCESS)
         mem->host_mapped = false;
      return result;
   }

   return VK_SUCCESS;
}

VkResult pvr_FlushMappedMemoryRanges(VkDevice _device,
                                     uint32_t memoryRangeCount,
                                     const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VkResult
pvr_InvalidateMappedMemoryRanges(VkDevice _device,
                                 uint32_t memoryRangeCount,
                                 const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

void pvr_GetImageSparseMemoryRequirements2(
   VkDevice device,
   const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

void pvr_GetDeviceMemoryCommitment(VkDevice device,
                                   VkDeviceMemory memory,
                                   VkDeviceSize *pCommittedMemoryInBytes)
{
   *pCommittedMemoryInBytes = 0;
}

/* Map the whole memory object into the general heap once, at its first
 * bind. Returns false if it cannot be mapped in one piece; the caller then
 * maps only the bound range, as before.
 */
static bool pvr_device_memory_map_all(struct pvr_device *device,
                                      struct pvr_device_memory *mem)
{
   struct pvr_winsys_heap *const heap = device->heaps.general_heap;
   bool mapped;

   simple_mtx_lock(&mem->vma_mtx);

   if (!mem->vma && !mem->vma_unavailable) {
      struct pvr_winsys_vma *vma;
      VkResult result;

      result = device->ws->ops->heap_alloc(heap,
                                           mem->bo->size,
                                           heap->page_size,
                                           &vma);
      if (result == VK_SUCCESS) {
         result =
            device->ws->ops->vma_map(vma, mem->bo, 0, mem->bo->size, NULL);
         if (result == VK_SUCCESS) {
            mem->vma = vma;
            pvr_diag_low(device, '+', 'm', vma->dev_addr.addr, vma->size);
         } else
            device->ws->ops->heap_free(vma);
      }

      mem->vma_unavailable = !mem->vma;
   }

   mapped = mem->vma != NULL;

   simple_mtx_unlock(&mem->vma_mtx);

   return mapped;
}

/* A view is a pvr_winsys_vma that the winsys did not allocate and that maps
 * nothing itself: it describes a bound range of its memory object's
 * whole-object mapping. It has no heap.
 */
static bool pvr_vma_is_view(const struct pvr_winsys_vma *vma)
{
   return !vma->heap;
}

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out)
{
   const uint64_t page_size = device->heaps.general_heap->page_size;
   VkDeviceSize virt_size = size + (offset & (page_size - 1));
   struct pvr_winsys_vma *vma;
   pvr_dev_addr_t dev_addr;
   VkResult result;

   /* Valid usage:
    *
    *   "memoryOffset must be an integer multiple of the alignment member of
    *    the VkMemoryRequirements structure returned from a call to
    *    vkGetBufferMemoryRequirements with buffer"
    *
    *   "memoryOffset must be an integer multiple of the alignment member of
    *    the VkMemoryRequirements structure returned from a call to
    *    vkGetImageMemoryRequirements with image"
    */
   assert(offset % alignment == 0);
   assert(offset < mem->bo->size);

   /* Binding used to map the bound range at a new address and unbinding
    * unmapped it again. Zink binds a fresh staging buffer for every texture
    * upload, so each upload cost a VM_MAP and a VM_UNMAP of its size, page
    * by page in the kernel, on the compositor's render thread (R-048).
    * The memory object is now mapped once and binds are views of it.
    */
   if (alignment <= page_size && pvr_device_memory_map_all(device, mem)) {
      struct pvr_diag_view *view = vk_zalloc(&device->vk.alloc,
                                             sizeof(*view),
                                             8,
                                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!view)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      vma = &view->vma;

      /* The same fields a mapping of the range would have: the page that
       * holds the start, the bound offset in the BO and the mapped size.
       */
      vma->bo = mem->bo;
      vma->bo_offset = offset;
      vma->dev_addr =
         PVR_DEV_ADDR_OFFSET(mem->vma->dev_addr, offset & ~(page_size - 1));
      vma->size = ALIGN_POT(virt_size, page_size);
      vma->mapped_size = vma->size;

      *dev_addr_out = PVR_DEV_ADDR_OFFSET(mem->vma->dev_addr, offset);
      *vma_out = vma;

      simple_mtx_lock(&device->memory_mtx);
      list_addtail(&view->link, &device->diag_views);
      simple_mtx_unlock(&device->memory_mtx);

      return VK_SUCCESS;
   }

   result = device->ws->ops->heap_alloc(device->heaps.general_heap,
                                        virt_size,
                                        alignment,
                                        &vma);
   if (result != VK_SUCCESS)
      goto err_out;

   result = device->ws->ops->vma_map(vma, mem->bo, offset, size, &dev_addr);
   if (result != VK_SUCCESS)
      goto err_free_vma;

   pvr_diag_low(device, '+', 'r', vma->dev_addr.addr, vma->size);

   *dev_addr_out = dev_addr;
   *vma_out = vma;

   return VK_SUCCESS;

err_free_vma:
   device->ws->ops->heap_free(vma);

err_out:
   return result;
}

void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma)
{
   if (pvr_vma_is_view(vma)) {
      struct pvr_diag_view *view =
         container_of(vma, struct pvr_diag_view, vma);

      simple_mtx_lock(&device->memory_mtx);
      list_del(&view->link);
      simple_mtx_unlock(&device->memory_mtx);
      vk_free(&device->vk.alloc, view);
      return;
   }

   simple_mtx_lock(&device->memory_mtx);
   pvr_diag_ring_add(device, vma->dev_addr.addr, vma->size, 0, 'u', '-');
   simple_mtx_unlock(&device->memory_mtx);
   pvr_diag_low(device, '-', 'r', vma->dev_addr.addr, vma->size);

   device->ws->ops->vma_unmap(vma);
   device->ws->ops->heap_free(vma);
}

VkResult pvr_BindBufferMemory2(VkDevice _device,
                               uint32_t bindInfoCount,
                               const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint32_t i;

   for (i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_buffer, buffer, pBindInfos[i].buffer);

      VkResult result = pvr_bind_memory(device,
                                        mem,
                                        pBindInfos[i].memoryOffset,
                                        buffer->vk.size,
                                        buffer->alignment,
                                        &buffer->vma,
                                        &buffer->dev_addr);
      if (result != VK_SUCCESS) {
         while (i--) {
            VK_FROM_HANDLE(pvr_buffer, buffer, pBindInfos[i].buffer);
            pvr_unbind_memory(device, buffer->vma);
            buffer->vk.device_address = 0;
         }

         return result;
      }
      buffer->vk.device_address = buffer->dev_addr.addr;
   }

   return VK_SUCCESS;
}

/* Event functions. */

VkResult pvr_CreateEvent(VkDevice _device,
                         const VkEventCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkEvent *pEvent)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   struct pvr_event *event = vk_object_alloc(&device->vk,
                                             pAllocator,
                                             sizeof(*event),
                                             VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   event->sync = NULL;
   event->state = PVR_EVENT_STATE_RESET_BY_HOST;

   *pEvent = pvr_event_to_handle(event);

   return VK_SUCCESS;
}

void pvr_DestroyEvent(VkDevice _device,
                      VkEvent _event,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);

   if (!event)
      return;

   if (event->sync)
      vk_sync_destroy(&device->vk, event->sync);

   vk_object_free(&device->vk, pAllocator, event);
}

VkResult pvr_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);
   VkResult result;

   switch (event->state) {
   case PVR_EVENT_STATE_SET_BY_DEVICE:
      if (!event->sync)
         return VK_EVENT_RESET;

      result =
         vk_sync_wait(&device->vk, event->sync, 0U, VK_SYNC_WAIT_COMPLETE, 0);
      result = (result == VK_SUCCESS) ? VK_EVENT_SET : VK_EVENT_RESET;
      break;

   case PVR_EVENT_STATE_RESET_BY_DEVICE:
      if (!event->sync)
         return VK_EVENT_RESET;

      result =
         vk_sync_wait(&device->vk, event->sync, 0U, VK_SYNC_WAIT_COMPLETE, 0);
      result = (result == VK_SUCCESS) ? VK_EVENT_RESET : VK_EVENT_SET;
      break;

   case PVR_EVENT_STATE_SET_BY_HOST:
      result = VK_EVENT_SET;
      break;

   case PVR_EVENT_STATE_RESET_BY_HOST:
      result = VK_EVENT_RESET;
      break;

   default:
      UNREACHABLE("Event object in unknown state");
   }

   return result;
}

VkResult pvr_SetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_event, event, _event);

   if (event->sync) {
      VK_FROM_HANDLE(pvr_device, device, _device);

      const VkResult result = vk_sync_signal(&device->vk, event->sync, 0);
      if (result != VK_SUCCESS)
         return result;
   }

   event->state = PVR_EVENT_STATE_SET_BY_HOST;

   return VK_SUCCESS;
}

VkResult pvr_ResetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_event, event, _event);

   if (event->sync) {
      VK_FROM_HANDLE(pvr_device, device, _device);

      const VkResult result = vk_sync_reset(&device->vk, event->sync);
      if (result != VK_SUCCESS)
         return result;
   }

   event->state = PVR_EVENT_STATE_RESET_BY_HOST;

   return VK_SUCCESS;
}

/* Buffer functions. */

VkResult pvr_CreateBuffer(VkDevice _device,
                          const VkBufferCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const uint32_t alignment = device->pdevice->ws->page_size;
   struct pvr_buffer *buffer;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);

   /* We check against (ULONG_MAX - alignment) to prevent overflow issues */
   if (pCreateInfo->size >= ULONG_MAX - alignment)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   buffer =
      vk_buffer_create(&device->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   assert(buffer->vk.usage != 0);
   buffer->alignment = alignment;

   *pBuffer = pvr_buffer_to_handle(buffer);

   return VK_SUCCESS;
}

VkDeviceAddress
pvr_GetBufferDeviceAddress(UNUSED VkDevice device,
                           const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);

   return buffer->dev_addr.addr;
}

uint64_t
pvr_GetBufferOpaqueCaptureAddress(UNUSED VkDevice device,
                                  UNUSED const VkBufferDeviceAddressInfo *pInfo)
{
   pvr_finishme("Missing support for bufferDeviceAddressCaptureReplay");
   return 0;
}

uint64_t pvr_GetDeviceMemoryOpaqueCaptureAddress(
   UNUSED VkDevice device,
   UNUSED const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   pvr_finishme("Missing support for bufferDeviceAddressCaptureReplay");
   return 0;
}

void pvr_DestroyBuffer(VkDevice _device,
                       VkBuffer _buffer,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);

   if (!buffer)
      return;

   if (buffer->vma)
      pvr_unbind_memory(device, buffer->vma);

   free(buffer->cached_upload);
   vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
}

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_suballoc_bo *suballoc_bo = NULL;
   struct pvr_suballocator *allocator;
   VkResult result;
   void *map;

   assert(size > 0);

   if (heap == device->heaps.general_heap)
      allocator = &device->suballoc_general;
   else if (heap == device->heaps.pds_heap)
      allocator = &device->suballoc_pds;
   else if (heap == device->heaps.transfer_frag_heap)
      allocator = &device->suballoc_transfer;
   else if (heap == device->heaps.usc_heap)
      allocator = &device->suballoc_usc;
   else
      UNREACHABLE("Unknown heap type");

   result = pvr_bo_suballoc(allocator, size, alignment, false, &suballoc_bo);
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(suballoc_bo);
   if (data)
      memcpy(map, data, size);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_suballoc_bo *suballoc_bo = NULL;
   VkResult result;
   void *map;

   assert(code_size > 0);

   /* The USC will prefetch the next instruction, so over allocate by 1
    * instruction to prevent reading off the end of a page into a potentially
    * unallocated page.
    */
   result = pvr_bo_suballoc(&device->suballoc_usc,
                            code_size + ROGUE_MAX_INSTR_BYTES,
                            code_alignment,
                            false,
                            &suballoc_bo);
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(suballoc_bo);
   memcpy(map, code, code_size);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

/**
 * \brief Upload PDS program data and code segments from host memory to device
 * memory.
 *
 * \param[in] device            Logical device pointer.
 * \param[in] data              Pointer to PDS data segment to upload.
 * \param[in] data_size_dwords  Size of PDS data segment in dwords.
 * \param[in] data_alignment    Required alignment of the PDS data segment in
 *                              bytes. Must be a power of two.
 * \param[in] code              Pointer to PDS code segment to upload.
 * \param[in] code_size_dwords  Size of PDS code segment in dwords.
 * \param[in] code_alignment    Required alignment of the PDS code segment in
 *                              bytes. Must be a power of two.
 * \param[in] min_alignment     Minimum alignment of the bo holding the PDS
 *                              program in bytes.
 * \param[out] pds_upload_out   On success will be initialized based on the
 *                              uploaded PDS program.
 * \return VK_SUCCESS on success, or error code otherwise.
 */
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out)
{
   /* All alignment and sizes below are in bytes. */
   const size_t data_size = PVR_DW_TO_BYTES(data_size_dwords);
   const size_t code_size = PVR_DW_TO_BYTES(code_size_dwords);
   const uint64_t data_aligned_size = ALIGN_POT(data_size, data_alignment);
   const uint64_t code_aligned_size = ALIGN_POT(code_size, code_alignment);
   const uint32_t code_offset = ALIGN_POT(data_aligned_size, code_alignment);
   const uint64_t bo_alignment = MAX2(min_alignment, data_alignment);
   const uint64_t bo_size = (!!code) ? (code_offset + code_aligned_size)
                                     : data_aligned_size;
   VkResult result;
   void *map;

   assert(code || data);
   assert(!code || (code_size_dwords != 0 && code_alignment != 0));
   assert(!data || (data_size_dwords != 0 && data_alignment != 0));

   result = pvr_bo_suballoc(&device->suballoc_pds,
                            bo_size,
                            bo_alignment,
                            true,
                            &pds_upload_out->pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(pds_upload_out->pvr_bo);

   if (data) {
      memcpy(map, data, data_size);

      pds_upload_out->data_offset = pds_upload_out->pvr_bo->dev_addr.addr -
                                    device->heaps.pds_heap->base_addr.addr;

      /* Store data size in dwords. */
      assert(data_aligned_size % 4 == 0);
      pds_upload_out->data_size = data_aligned_size / 4;
   } else {
      pds_upload_out->data_offset = 0;
      pds_upload_out->data_size = 0;
   }

   if (code) {
      memcpy((uint8_t *)map + code_offset, code, code_size);

      pds_upload_out->code_offset =
         (pds_upload_out->pvr_bo->dev_addr.addr + code_offset) -
         device->heaps.pds_heap->base_addr.addr;

      /* Store code size in dwords. */
      assert(code_aligned_size % 4 == 0);
      pds_upload_out->code_size = code_aligned_size / 4;
   } else {
      pds_upload_out->code_offset = 0;
      pds_upload_out->code_size = 0;
   }

   return VK_SUCCESS;
}

void pvr_render_targets_fini(struct pvr_render_target *render_targets,
                             uint32_t render_targets_count)
{
   for (uint32_t i = 0; i < render_targets_count; i++) {
      pvr_render_targets_datasets_destroy(&render_targets[i]);
      pthread_mutex_destroy(&render_targets[i].mutex);
   }
}

void pvr_render_state_cleanup(struct pvr_device *device,
                              const VkAllocationCallbacks *pAllocator,
                              const struct pvr_render_state *rstate)
{
   if (!rstate)
      return;

   for (uint32_t i = 0; i < rstate->render_count; i++) {
      pvr_spm_finish_bgobj_state(device,
                                 &rstate->spm_bgobj_state_per_render[i]);

      pvr_spm_finish_eot_state(device, &rstate->spm_eot_state_per_render[i]);
   }

   pvr_spm_scratch_buffer_release(device, rstate->scratch_buffer);
   pvr_render_targets_fini(rstate->render_targets,
                           rstate->render_targets_count);
   pvr_bo_suballoc_free(rstate->ppp_state_bo);
   vk_free2(&device->vk.alloc, pAllocator, rstate->render_targets);
}

void pvr_GetBufferMemoryRequirements2(
   VkDevice _device,
   const VkBufferMemoryRequirementsInfo2 *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint64_t size;

   /* The Vulkan 1.0.166 spec says:
    *
    *    memoryTypeBits is a bitmask and contains one bit set for every
    *    supported memory type for the resource. Bit 'i' is set if and only
    *    if the memory type 'i' in the VkPhysicalDeviceMemoryProperties
    *    structure for the physical device is supported for the resource.
    *
    * All types are currently supported for buffers.
    */
   pMemoryRequirements->memoryRequirements.memoryTypeBits =
      (1ul << device->pdevice->memory.memoryTypeCount) - 1;

   pMemoryRequirements->memoryRequirements.alignment = buffer->alignment;

   size = buffer->vk.size;

   if (size % device->ws->page_size == 0 ||
       size % device->ws->page_size >
          device->ws->page_size - PVR_BUFFER_MEMORY_PADDING_SIZE) {
      /* TODO: We can save memory by having one extra virtual page mapped
       * in and having the first and last virtual page mapped to the first
       * physical address.
       */
      size += PVR_BUFFER_MEMORY_PADDING_SIZE;
   }

   /* Use align64 to prevent overflow for large buffers (> 4GB). */
   pMemoryRequirements->memoryRequirements.size =
      align64(size, buffer->alignment);

   vk_foreach_struct (sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *req =
            (VkMemoryDedicatedRequirements *)ext;

         req->requiresDedicatedAllocation = false;
         req->prefersDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

void pvr_GetDeviceBufferMemoryRequirements(
   VkDevice _device,
   const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_buffer buffer = { 0 };

   /* Initialize a minimal buffer structure */
   vk_buffer_init(&device->vk, &buffer.vk, pInfo->pCreateInfo);
   buffer.alignment = device->pdevice->ws->page_size;

   VkBufferMemoryRequirementsInfo2 buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
      .buffer = pvr_buffer_to_handle(&buffer),
   };

   pvr_GetBufferMemoryRequirements2(_device, &buffer_info, pMemoryRequirements);

   /* Clean up the temporary buffer */
   vk_buffer_finish(&buffer.vk);
}

void pvr_GetDeviceImageMemoryRequirements(
   VkDevice _device,
   const VkDeviceImageMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   if (pvr_image_init(device, pInfo->pCreateInfo, &image) != VK_SUCCESS) {
      pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){ 0 };
      vk_image_finish(&image.vk);
      return;
   }

   VkImageMemoryRequirementsInfo2 image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
      .image = pvr_image_to_handle(&image),
   };

   pvr_GetImageMemoryRequirements2(_device, &image_info, pMemoryRequirements);

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

void pvr_GetDeviceImageSparseMemoryRequirements(
   VkDevice device,
   const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   /* Sparse images are not yet supported */
   *pSparseMemoryRequirementCount = 0;
}

void pvr_GetImageMemoryRequirements2(VkDevice _device,
                                     const VkImageMemoryRequirementsInfo2 *pInfo,
                                     VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, pInfo->image);

   /* The Vulkan 1.0.166 spec says:
    *
    *    memoryTypeBits is a bitmask and contains one bit set for every
    *    supported memory type for the resource. Bit 'i' is set if and only
    *    if the memory type 'i' in the VkPhysicalDeviceMemoryProperties
    *    structure for the physical device is supported for the resource.
    *
    * All types are currently supported for images.
    */
   const uint32_t memory_types =
      (1ul << device->pdevice->memory.memoryTypeCount) - 1;

   /* TODO: The returned size is aligned here in case of arrays/CEM (as is done
    * in GetImageMemoryRequirements()), but this should be known at image
    * creation time (pCreateInfo->arrayLayers > 1). This is confirmed in
    * ImageCreate()/ImageGetMipMapOffsetInBytes() where it aligns the size to
    * 4096 if pCreateInfo->arrayLayers > 1. So is the alignment here actually
    * necessary? If not, what should it be when pCreateInfo->arrayLayers == 1?
    *
    * Note: Presumably the 4096 alignment requirement comes from the Vulkan
    * driver setting RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN when setting up
    * render and compute jobs.
    */
   pMemoryRequirements->memoryRequirements.alignment = image->alignment;
   pMemoryRequirements->memoryRequirements.size =
      image->modifier_offset + align64(image->total_size, image->alignment);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = memory_types;

   vk_foreach_struct (sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         bool has_ext_handle_types = image->vk.external_handle_types != 0;
         VkMemoryDedicatedRequirements *req =
            (VkMemoryDedicatedRequirements *)ext;

         req->prefersDedicatedAllocation = has_ext_handle_types;
         req->requiresDedicatedAllocation = has_ext_handle_types;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}
