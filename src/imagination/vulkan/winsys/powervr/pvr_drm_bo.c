/*
 * Copyright © 2022 Imagination Technologies Ltd.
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

#include <assert.h>
#include <fcntl.h>
#include <stdbool.h>
#include <errno.h>
#include <linux/dma-buf.h>
#include <stddef.h>
#include <sys/ioctl.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <vulkan/vulkan.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_bo.h"
#include "pvr_macros.h"
#include "pvr_winsys_helper.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_log.h"

static VkResult pvr_drm_create_gem_bo(struct pvr_drm_winsys *drm_ws,
                                      uint32_t drm_flags,
                                      uint64_t size,
                                      uint32_t *const handle_out)
{
   struct drm_pvr_ioctl_create_bo_args args = {
      .size = size,
      .flags = drm_flags,
   };
   VkResult result;

   result = pvr_ioctlf(drm_ws->base.render_fd,
                       DRM_IOCTL_PVR_CREATE_BO,
                       &args,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to create gem bo");
   if (result != VK_SUCCESS)
      return result;

   *handle_out = args.handle;

   return VK_SUCCESS;
}

static VkResult pvr_drm_destroy_gem_bo(struct pvr_drm_winsys *drm_ws,
                                       uint32_t handle)
{
   struct drm_gem_close args = {
      .handle = handle,
   };

   /* The kernel driver doesn't have a corresponding DRM_IOCTL_PVR_DESTROY_BO
    * IOCTL as DRM provides a common IOCTL for doing this.
    */
   return pvr_ioctlf(drm_ws->base.render_fd,
                     DRM_IOCTL_GEM_CLOSE,
                     &args,
                     VK_ERROR_UNKNOWN,
                     "Failed to destroy gem bo");
}

static VkResult pvr_drm_get_bo_mmap_offset(struct pvr_drm_winsys *drm_ws,
                                           uint32_t handle,
                                           uint64_t *const offset_out)
{
   struct drm_pvr_ioctl_get_bo_mmap_offset_args args = {
      .handle = handle,
   };
   VkResult result;

   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET,
                      &args,
                      VK_ERROR_MEMORY_MAP_FAILED);
   if (result != VK_SUCCESS)
      return result;

   *offset_out = args.offset;

   return VK_SUCCESS;
}

static void pvr_drm_buffer_acquire(struct pvr_drm_winsys_bo *drm_bo)
{
   p_atomic_inc(&drm_bo->ref_count);
}

static void pvr_drm_buffer_release(struct pvr_drm_winsys_bo *drm_bo)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(drm_bo->base.ws);

   u_rwlock_rdlock(&drm_ws->dmabuf_bo_lock);

   if (p_atomic_dec_return(&drm_bo->ref_count) == 0) {
      uint32_t handle = drm_bo->handle;

      /* Our BO structs are stored in a sparse array in the winsys structure,
       * so we don't want to free the BO pointer, instead we want to reset it
       * to 0, to signal that array entry as being free.
       *
       * We must do the reset before we actually free the BO in the kernel,
       * since otherwise there is a chance the application creates another BO in
       * a different thread and gets the same array entry, causing a race.
       */
      simple_mtx_destroy(&drm_bo->base.map_mtx);
      if (drm_bo->dmabuf_fd >= 0)
         close(drm_bo->dmabuf_fd);
      memset(drm_bo, 0, sizeof(*drm_bo));

      pvr_drm_destroy_gem_bo(drm_ws, handle);
   }

   u_rwlock_rdunlock(&drm_ws->dmabuf_bo_lock);
}

static VkResult
pvr_drm_display_buffer_create(struct pvr_drm_winsys *drm_ws,
                              uint64_t size,
                              struct pvr_winsys_bo **const bo_out)
{
   uint32_t handle;
   VkResult result;
   int ret;
   int fd;

   result =
      pvr_winsys_helper_display_buffer_create(&drm_ws->base, size, &handle);
   if (result != VK_SUCCESS)
      return result;

   ret = drmPrimeHandleToFD(drm_ws->base.display_fd, handle, DRM_CLOEXEC | DRM_RDWR, &fd);
   pvr_winsys_helper_display_buffer_destroy(&drm_ws->base, handle);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = pvr_drm_winsys_buffer_create_from_fd(&drm_ws->base, fd, bo_out);
   close(fd);
   if (result != VK_SUCCESS)
      return result;

   assert((*bo_out)->size >= size);

   return VK_SUCCESS;
}

static uint64_t pvr_drm_get_alloc_flags(uint32_t ws_flags)
{
   uint64_t drm_flags = 0U;

   if (ws_flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED)
      drm_flags |= DRM_PVR_BO_BYPASS_DEVICE_CACHE;

   if (ws_flags & PVR_WINSYS_BO_FLAG_PM_FW_PROTECT)
      drm_flags |= DRM_PVR_BO_PM_FW_PROTECT;

   if (ws_flags & PVR_WINSYS_BO_FLAG_CPU_ACCESS)
      drm_flags |= DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;

   return drm_flags;
}

static inline struct pvr_drm_winsys_bo *
pvr_drm_winsys_lookup_bo(struct pvr_drm_winsys *drm_ws, uint32_t handle)
{
   return (struct pvr_drm_winsys_bo *)util_sparse_array_get(&drm_ws->bo_map,
                                                            handle);
}

VkResult pvr_drm_winsys_buffer_create(struct pvr_winsys *ws,
                                      uint64_t size,
                                      uint64_t alignment,
                                      enum pvr_winsys_bo_type type,
                                      uint32_t ws_flags,
                                      struct pvr_winsys_bo **const bo_out)
{
   const uint64_t drm_flags = pvr_drm_get_alloc_flags(ws_flags);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   struct pvr_drm_winsys_bo *drm_bo;
   uint32_t handle = 0;
   VkResult result;

   assert(util_is_power_of_two_nonzero64(alignment));
   size = ALIGN_POT(size, alignment);
   size = ALIGN_POT(size, ws->page_size);

   if (type == PVR_WINSYS_BO_TYPE_DISPLAY)
      return pvr_drm_display_buffer_create(drm_ws, size, bo_out);

   result = pvr_drm_create_gem_bo(drm_ws, drm_flags, size, &handle);
   if (result != VK_SUCCESS)
      return result;

   drm_bo = pvr_drm_winsys_lookup_bo(drm_ws, handle);
   assert(drm_bo && drm_bo->handle == 0);

   drm_bo->base.size = size;
   drm_bo->base.ws = ws;
   drm_bo->handle = handle;
   drm_bo->flags = drm_flags;
   drm_bo->dmabuf_fd = -1;
   simple_mtx_init(&drm_bo->base.map_mtx, mtx_plain);

   p_atomic_set(&drm_bo->ref_count, 1);

   *bo_out = &drm_bo->base;

   return VK_SUCCESS;
}

static VkResult dmabuf_cpu_sync(int fd, bool start, bool read, bool write)
{
   if (fd < 0)
      return VK_SUCCESS;

   struct dma_buf_sync sync = {
      .flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) |
               (read ? DMA_BUF_SYNC_READ : 0) |
               (write ? DMA_BUF_SYNC_WRITE : 0),
   };
   int ret;
   do {
      ret = ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
   } while (ret < 0 && (errno == EINTR || errno == EAGAIN));

   return ret < 0 ? vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED) : VK_SUCCESS;
}

/* Called under map_mtx and the cache write lock. */
static VkResult retain_dmabuf_fd(struct pvr_drm_winsys_bo *bo, int fd)
{
   if (bo->dmabuf_fd >= 0)
      return VK_SUCCESS;
   int retained = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   if (retained < 0)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* A local GEM mapping may already be open when its own export comes
    * back. Pair its eventual unmap with a START on the retained fd.
    */
   if (bo->base.map_count) {
      VkResult result = dmabuf_cpu_sync(retained, true, true, true);
      if (result != VK_SUCCESS) {
         close(retained);
         return result;
      }
   }
   bo->dmabuf_fd = retained;
   return VK_SUCCESS;
}

VkResult
pvr_drm_winsys_buffer_create_from_fd(struct pvr_winsys *ws,
                                     int fd,
                                     struct pvr_winsys_bo **const bo_out)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   struct pvr_drm_winsys_bo *drm_bo;
   uint32_t handle;
   off_t size;
   int ret;

   size = lseek(fd, 0, SEEK_END);
   if (size == (off_t)-1)
      return vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   /* Importing the same dma-buf several times will yield the same GEM
    * handle. Thus, there is a potential race when destroying a BO and importing
    * the same dma-buf from different threads. We must not permit the creation
    * of a dma-buf BO and its release to happen in parallel.
    */
   u_rwlock_wrlock(&drm_ws->dmabuf_bo_lock);

   ret = drmPrimeFDToHandle(ws->render_fd, fd, &handle);
   if (ret) {
      u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);

      return vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   drm_bo = pvr_drm_winsys_lookup_bo(drm_ws, handle);

   const bool existing = p_atomic_read(&drm_bo->ref_count) != 0;
   if (!existing) {
      drm_bo->dmabuf_fd = -1;
      simple_mtx_init(&drm_bo->base.map_mtx, mtx_plain);
      drm_bo->base.ws = ws;
      drm_bo->base.size = (uint64_t)size;
      drm_bo->handle = handle;
   }

   simple_mtx_lock(&drm_bo->base.map_mtx);
   VkResult result = retain_dmabuf_fd(drm_bo, fd);
   if (result == VK_SUCCESS)
      drm_bo->base.is_imported = true;
   simple_mtx_unlock(&drm_bo->base.map_mtx);

   if (result != VK_SUCCESS) {
      if (!existing) {
         simple_mtx_destroy(&drm_bo->base.map_mtx);
         memset(drm_bo, 0, sizeof(*drm_bo));
         pvr_drm_destroy_gem_bo(drm_ws, handle);
      }
      u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);
      return result;
   }
   pvr_drm_buffer_acquire(drm_bo);

   u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);

   *bo_out = &drm_bo->base;

   return VK_SUCCESS;
}

void pvr_drm_winsys_buffer_destroy(struct pvr_winsys_bo *bo)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);

   pvr_drm_buffer_release(drm_bo);
}

VkResult pvr_drm_winsys_buffer_get_fd(struct pvr_winsys_bo *bo,
                                      int *const fd_out)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(bo->ws);
   int ret;

   ret = drmPrimeHandleToFD(drm_ws->base.render_fd,
                            drm_bo->handle,
                            DRM_CLOEXEC | DRM_RDWR,
                            fd_out);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   return VK_SUCCESS;
}

VkResult pvr_drm_winsys_buffer_cpu_sync(struct pvr_winsys_bo *bo,
                                        bool start,
                                        bool read,
                                        bool write)
{
   simple_mtx_lock(&bo->map_mtx);
   VkResult result = dmabuf_cpu_sync(to_pvr_drm_winsys_bo(bo)->dmabuf_fd,
                                     start, read, write);
   simple_mtx_unlock(&bo->map_mtx);
   return result;
}

VkResult pvr_drm_winsys_buffer_map(struct pvr_winsys_bo *bo, void *addr)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(bo->ws);
   int fd;
   uint64_t offset = 0;
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&bo->map_mtx);
   if (bo->map_count) {
      if ((addr && addr != bo->map) || bo->map_count == UINT32_MAX)
         result = VK_ERROR_MEMORY_MAP_FAILED;
      else
         bo->map_count++;
      goto out;
   }

   fd = drm_bo->dmabuf_fd;
   if (!bo->is_imported) {
      fd = drm_ws->base.render_fd;
      result = pvr_drm_get_bo_mmap_offset(drm_ws, drm_bo->handle, &offset);
      if (result != VK_SUCCESS)
         goto out;
   }

   result = dmabuf_cpu_sync(drm_bo->dmabuf_fd, true, true, true);
   if (result != VK_SUCCESS)
      goto out;

   result = pvr_mmap(addr,
                     bo->size,
                     PROT_READ | PROT_WRITE,
                     MAP_SHARED,
                     fd,
                     offset,
                     &bo->map);
   if (result != VK_SUCCESS) {
      dmabuf_cpu_sync(drm_bo->dmabuf_fd, false, true, true);
      goto out;
   }

   VG(VALGRIND_MALLOCLIKE_BLOCK(bo->map, bo->size, 0, true));
   pvr_drm_buffer_acquire(drm_bo);
   bo->map_count = 1;

out:
   simple_mtx_unlock(&bo->map_mtx);
   return result;
}

VkResult pvr_drm_winsys_buffer_unmap(struct pvr_winsys_bo *bo, bool reserve)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);

   simple_mtx_lock(&bo->map_mtx);
   assert(bo->map_count);
   /* A successful reservation must already be in place on return. */
   if (reserve && bo->map_count > 1) {
      simple_mtx_unlock(&bo->map_mtx);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   if (--bo->map_count) {
      simple_mtx_unlock(&bo->map_mtx);
      return VK_SUCCESS;
   }

   VkResult sync = dmabuf_cpu_sync(drm_bo->dmabuf_fd, false, true, true);
   if (reserve && sync != VK_SUCCESS) {
      bo->map_count = 1;
      simple_mtx_unlock(&bo->map_mtx);
      return sync;
   }

   VkResult result = pvr_munmap(bo->map, bo->size, reserve);
   if (reserve && result != VK_SUCCESS) {
      dmabuf_cpu_sync(drm_bo->dmabuf_fd, true, true, true);
      bo->map_count = 1;
      simple_mtx_unlock(&bo->map_mtx);
      return result;
   }
   VG(VALGRIND_FREELIKE_BLOCK(bo->map, 0));
   bo->map = NULL;
   simple_mtx_unlock(&bo->map_mtx);
   pvr_drm_buffer_release(drm_bo);
   return result == VK_SUCCESS ? sync : result;
}

/* This function must be used to allocate from a heap carveout and must only be
 * used within the winsys code. This also means whoever is using it, must know
 * what they are doing.
 */
VkResult pvr_drm_heap_alloc_carveout(struct pvr_winsys_heap *const heap,
                                     const pvr_dev_addr_t carveout_dev_addr,
                                     uint64_t size,
                                     uint64_t alignment,
                                     struct pvr_winsys_vma **const vma_out)
{
   const struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(heap->ws);
   struct pvr_drm_winsys_vma *drm_vma;
   VkResult result;

   assert(util_is_power_of_two_nonzero64(alignment));

   drm_vma = vk_zalloc(drm_ws->base.alloc,
                       sizeof(*drm_vma),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!drm_vma) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   /* The powervr kernel mode driver returns a page aligned size when
    * allocating buffers.
    */
   alignment = MAX2(alignment, heap->page_size);
   size = ALIGN_POT(size, alignment);

   /* TODO: Should we keep track of the allocations in the carveout? */

   drm_vma->base.dev_addr = carveout_dev_addr;
   drm_vma->base.heap = heap;
   drm_vma->base.size = size;

   p_atomic_inc(&heap->ref_count);

   *vma_out = &drm_vma->base;

   return VK_SUCCESS;

err_out:
   return result;
}

static void pvr_drm_free_vma(struct pvr_winsys_vma *vma)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(vma->heap->ws);
   struct pvr_drm_winsys_vma *drm_vma = to_pvr_drm_winsys_vma(vma);
   const uint64_t carveout_addr = vma->heap->static_data_carveout_addr.addr;

   /* A vma with an existing device mapping should not be freed. */
   assert(!drm_vma->base.bo);

   /* Check if we are dealing with carveout address range. */
   if (vma->dev_addr.addr >= carveout_addr &&
       vma->dev_addr.addr <
          (carveout_addr + vma->heap->static_data_carveout_size)) {
      /* For the carveout addresses just decrement the reference count. */
      p_atomic_dec(&vma->heap->ref_count);
   } else {
      /* Free allocated virtual space. */
      pvr_winsys_helper_heap_free(vma);
   }

   vk_free(drm_ws->base.alloc, drm_vma);
}

static int pvr_drm_unmap_vma(struct pvr_winsys_vma *vma)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(vma->heap->ws);
   struct drm_pvr_ioctl_vm_unmap_args args = {
      .vm_context_handle = drm_ws->vm_context,
      .device_addr = vma->dev_addr.addr,
      .size = vma->mapped_size,
   };

   return drmIoctl(drm_ws->base.render_fd, DRM_IOCTL_PVR_VM_UNMAP, &args)
             ? -errno : 0;
}

static void pvr_drm_retire_vma(struct pvr_drm_winsys *drm_ws,
                               struct pvr_drm_winsys_vma *vma)
{
   /* Retry transient errors on a subsequent heap allocation. Other errors
    * keep the reservation until VM destruction, without issuing more ioctls.
    */
   struct pvr_drm_winsys_vma **list =
      vma->unmap_error == -EBUSY || vma->unmap_error == -ENOMEM
         ? &drm_ws->retired_vmas : &drm_ws->failed_vmas;
   struct pvr_drm_winsys_vma *head;

   do {
      head = p_atomic_read(list);
      vma->next_retired = head;
   } while (p_atomic_cmpxchg_ptr(list, head, vma) != head);
}

static void pvr_drm_reclaim_vmas(struct pvr_drm_winsys *drm_ws,
                                 struct pvr_drm_winsys_vma **list,
                                 bool finishing)
{
   if (!p_atomic_read(list))
      return;

   /* Own this batch while unmapping. Concurrent allocations can use other
    * addresses and new retirements will be picked up on the next pass.
    */
   struct pvr_drm_winsys_vma *vma = p_atomic_xchg(list, NULL);
   while (vma) {
      struct pvr_drm_winsys_vma *next = vma->next_retired;
      vma->unmap_error = finishing ? 0 : pvr_drm_unmap_vma(&vma->base);
      if (vma->unmap_error) {
         pvr_drm_retire_vma(drm_ws, vma);
      } else {
         pvr_drm_buffer_release(to_pvr_drm_winsys_bo(vma->base.bo));
         vma->base.bo = NULL;
         pvr_drm_free_vma(&vma->base);
      }
      vma = next;
   }
}

void pvr_drm_finish_retired_vmas(struct pvr_drm_winsys *drm_ws)
{
   /* VM destruction takes care of any kernel mappings still in use.
    * This winsys no longer allocates or reuses addresses.
    */
   pvr_drm_reclaim_vmas(drm_ws, &drm_ws->retired_vmas, true);
   pvr_drm_reclaim_vmas(drm_ws, &drm_ws->failed_vmas, true);
}

void pvr_drm_winsys_heap_free(struct pvr_winsys_vma *vma)
{
   if (vma->bo) {
      pvr_drm_retire_vma(to_pvr_drm_winsys(vma->heap->ws),
                         to_pvr_drm_winsys_vma(vma));
   } else {
      pvr_drm_free_vma(vma);
   }
}

VkResult pvr_drm_winsys_heap_alloc(struct pvr_winsys_heap *heap,
                                   uint64_t size,
                                   uint64_t alignment,
                                   struct pvr_winsys_vma **const vma_out)
{
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(heap->ws);
   struct pvr_drm_winsys_vma *drm_vma;
   VkResult result;

   pvr_drm_reclaim_vmas(drm_ws, &drm_ws->retired_vmas, false);

   drm_vma = vk_alloc(drm_ws->base.alloc,
                      sizeof(*drm_vma),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!drm_vma) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   result = pvr_winsys_helper_heap_alloc(heap, size, alignment, &drm_vma->base);
   if (result != VK_SUCCESS)
      goto err_free_vma;

   *vma_out = &drm_vma->base;

   return VK_SUCCESS;

err_free_vma:
   vk_free(drm_ws->base.alloc, drm_vma);

err_out:
   return result;
}

VkResult pvr_drm_winsys_vma_map(struct pvr_winsys_vma *vma,
                                struct pvr_winsys_bo *bo,
                                uint64_t offset,
                                uint64_t size,
                                pvr_dev_addr_t *const dev_addr_out)
{
   struct pvr_drm_winsys_bo *const drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(bo->ws);
   const uint64_t page_mask = (uint64_t)vma->heap->page_size - 1;
   const uint64_t virt_offset = offset & page_mask;
   const uint64_t phys_page_offset = offset - virt_offset;
   VkResult result;

   assert(!vma->bo);
   if (!size || offset >= bo->size)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   /* Only whole pages that fit in both the VMA and the BO can be mapped. */
   const uint64_t available = MIN2(vma->size, bo->size - phys_page_offset) & ~page_mask;
   if (virt_offset >= available || size > available - virt_offset)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   const uint64_t aligned_virt_size =
      ALIGN_POT(virt_offset + size, vma->heap->page_size);
   struct drm_pvr_ioctl_vm_map_args args = { .device_addr = vma->dev_addr.addr,
                                             .flags = 0U,
                                             .handle = drm_bo->handle,
                                             .offset = phys_page_offset,
                                             .size = aligned_virt_size,
                                             .vm_context_handle =
                                                drm_ws->vm_context };

   /* Older kernels use VA + BO offset to size their page tables and include
    * the exclusive end. Preserve their existing 1 GiB window restriction.
    */
   const uint64_t pc_window = 1ULL << 30;
   const uint64_t window_offset =
      (args.device_addr + args.offset) & (pc_window - 1);
   if (args.size >= pc_window - window_offset)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_VM_MAP,
                      &args,
                      VK_ERROR_MEMORY_MAP_FAILED);
   if (result != VK_SUCCESS)
      return result;

   pvr_drm_buffer_acquire(drm_bo);

   vma->bo = &drm_bo->base;
   vma->bo_offset = offset;
   vma->mapped_size = aligned_virt_size;

   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, virt_offset);

   return VK_SUCCESS;
}

void pvr_drm_winsys_vma_unmap(struct pvr_winsys_vma *vma)
{
   struct pvr_drm_winsys_bo *const drm_bo = to_pvr_drm_winsys_bo(vma->bo);
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(vma->bo->ws);

   assert(vma->bo);
   int err = pvr_drm_unmap_vma(vma);
   if (err) {
      bool protected_pm = drm_ws->base.is_volcanic &&
                          (drm_bo->flags & DRM_PVR_BO_PM_FW_PROTECT);
      if (!protected_pm || err != -EBUSY)
         vk_errorf(NULL, VK_ERROR_UNKNOWN, "Unmap failed (%s)", strerror(-err));

      /* A submitted job may hold the PM storage past HWRT/freelist destroy.
       * Keep its VA reserved until unmap succeeds, even on a later error.
       */
      if (protected_pm) {
         to_pvr_drm_winsys_vma(vma)->unmap_error = err;
         return;
      }
   }

   pvr_drm_buffer_release(drm_bo);
   vma->bo = NULL;
}

VkResult pvr_drm_winsys_vma_map_run(struct pvr_winsys_vma *reservation,
                                    uint64_t vma_offset,
                                    struct pvr_winsys_bo *bo,
                                    uint64_t bo_offset,
                                    uint64_t size,
                                    struct pvr_winsys_vma_run *const run_out)
{
   struct pvr_drm_winsys_bo *const drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(bo->ws);
   const uint64_t page_mask = (uint64_t)reservation->heap->page_size - 1;
   VkResult result;

   assert(!reservation->bo);
   if (!size || ((vma_offset | bo_offset | size) & page_mask) ||
       vma_offset > reservation->size ||
       size > reservation->size - vma_offset || bo_offset > bo->size ||
       size > bo->size - bo_offset)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   struct drm_pvr_ioctl_vm_map_args args = {
      .device_addr = reservation->dev_addr.addr + vma_offset,
      .flags = 0U,
      .handle = drm_bo->handle,
      .offset = bo_offset,
      .size = size,
      .vm_context_handle = drm_ws->vm_context,
   };

   /* The same 1 GiB window restriction for older kernels as vma_map. */
   const uint64_t pc_window = 1ULL << 30;
   const uint64_t window_offset =
      (args.device_addr + args.offset) & (pc_window - 1);
   if (args.size >= pc_window - window_offset)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_VM_MAP,
                      &args,
                      VK_ERROR_MEMORY_MAP_FAILED);
   if (result != VK_SUCCESS)
      return result;

   pvr_drm_buffer_acquire(drm_bo);

   run_out->bo = bo;
   run_out->dev_addr = PVR_DEV_ADDR(args.device_addr);
   run_out->size = size;

   return VK_SUCCESS;
}

VkResult pvr_drm_winsys_vma_unmap_run(struct pvr_winsys_vma *reservation,
                                      struct pvr_winsys_vma_run *run)
{
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(reservation->heap->ws);
   struct drm_pvr_ioctl_vm_unmap_args args = {
      .vm_context_handle = drm_ws->vm_context,
      .device_addr = run->dev_addr.addr,
      .size = run->size,
   };

   assert(run->bo);
   const int err = drmIoctl(drm_ws->base.render_fd, DRM_IOCTL_PVR_VM_UNMAP, &args)
                      ? -errno
                      : 0;
   VkResult result = VK_SUCCESS;
   if (err)
      result = vk_errorf(NULL, VK_ERROR_UNKNOWN, "Unmap failed (%s)",
                         strerror(-err));

   /* The kernel keeps its own reference while a mapping remains. */
   pvr_drm_buffer_release(to_pvr_drm_winsys_bo(run->bo));
   run->bo = NULL;

   return result;
}

VkResult pvr_drm_winsys_buffer_map_fixed(struct pvr_winsys_bo *bo,
                                         uint64_t bo_offset,
                                         uint64_t size,
                                         void *addr)
{
   struct pvr_drm_winsys_bo *const drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(bo->ws);
   uint64_t offset = 0;
   int fd = drm_bo->dmabuf_fd;
   void *map;
   VkResult result;

   assert(addr);
   if (!size || bo_offset > bo->size || size > bo->size - bo_offset)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   if (!bo->is_imported) {
      fd = drm_ws->base.render_fd;
      result = pvr_drm_get_bo_mmap_offset(drm_ws, drm_bo->handle, &offset);
      if (result != VK_SUCCESS)
         return result;
   }

   return pvr_mmap(addr,
                   size,
                   PROT_READ | PROT_WRITE,
                   MAP_SHARED,
                   fd,
                   offset + bo_offset,
                   &map);
}
