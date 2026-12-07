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

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <poll.h>
#include <vulkan/vulkan.h>

#include "pvr_device.h"
#include "pvr_macros.h"
#include "pvr_srv.h"
#include "pvr_srv_sync.h"
#include "util/libsync.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/timespec.h"
#include "vk_alloc.h"
#include "vk_device.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "vk_util.h"

static VkResult pvr_srv_sync_init(struct vk_device *device,
                                  struct vk_sync *sync,
                                  uint64_t initial_value)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   simple_mtx_init(&srv_sync->mtx, mtx_plain);
   srv_sync->signaled = initial_value ? true : false;
   srv_sync->fd = -1;

   return VK_SUCCESS;
}

void pvr_srv_sync_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   if (srv_sync->fd != -1)
      close(srv_sync->fd);
   simple_mtx_destroy(&srv_sync->mtx);
}

/* Note: function closes the fd. */
static void pvr_set_sync_state(struct pvr_srv_sync *srv_sync, bool signaled)
{
   simple_mtx_lock(&srv_sync->mtx);
   if (srv_sync->fd != -1) {
      close(srv_sync->fd);
      srv_sync->fd = -1;
   }

   srv_sync->signaled = signaled;
   simple_mtx_unlock(&srv_sync->mtx);
}

void pvr_srv_set_sync_payload(struct pvr_srv_sync *srv_sync, int payload)
{
   simple_mtx_lock(&srv_sync->mtx);
   if (srv_sync->fd != -1)
      close(srv_sync->fd);

   srv_sync->fd = payload;
   srv_sync->signaled = (payload == -1);
   simple_mtx_unlock(&srv_sync->mtx);
}

VkResult pvr_srv_sync_dup_fd(struct pvr_srv_sync *srv_sync, int *fd_out)
{
   int dup_fd = -1;

   simple_mtx_lock(&srv_sync->mtx);
   if (srv_sync->fd >= 0) {
      dup_fd = os_dupfd_cloexec(srv_sync->fd);
      if (dup_fd < 0) {
         simple_mtx_unlock(&srv_sync->mtx);
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_HOST_MEMORY,
                          "dup called on wait sync failed, Errno: %s",
                          strerror(errno));
      }
   }
   simple_mtx_unlock(&srv_sync->mtx);

   *fd_out = dup_fd;
   return VK_SUCCESS;
}

static VkResult pvr_srv_sync_signal(struct vk_device *device,
                                    struct vk_sync *sync,
                                    UNUSED uint64_t value)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   pvr_set_sync_state(srv_sync, true);

   return VK_SUCCESS;
}

static VkResult pvr_srv_sync_reset(struct vk_device *device,
                                   struct vk_sync *sync)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   pvr_set_sync_state(srv_sync, false);

   return VK_SUCCESS;
}

static inline int pvr_get_relative_time_ms(uint64_t abs_timeout_ns)
{
   uint64_t cur_time_ms;
   uint64_t abs_timeout_ms;

   if (abs_timeout_ns >= INT64_MAX) {
      /* This is treated as an infinite wait */
      return -1;
   }

   cur_time_ms = os_time_get_nano() / 1000000;
   abs_timeout_ms = abs_timeout_ns / 1000000;

   if (abs_timeout_ms <= cur_time_ms)
      return 0;

   return MIN2(abs_timeout_ms - cur_time_ms, INT_MAX);
}

static int pvr_sync_fd_wait_until(int fd, uint64_t abs_timeout_ns)
{
   struct pollfd pfd = {
      .fd = fd,
      .events = POLLIN,
   };

   for (;;) {
      const int timeout_ms = pvr_get_relative_time_ms(abs_timeout_ns);
      const int ret = poll(&pfd, 1, timeout_ms);
      if (ret > 0) {
         if (pfd.revents & (POLLERR | POLLNVAL)) {
            errno = EINVAL;
            return -1;
         }
         if (pvr_sync_fd_check_status(fd) < 0)
            return -1;
         return 0;
      }
      if (ret == 0) {
         errno = ETIME;
         return -1;
      }
      if (errno != EINTR && errno != EAGAIN)
         return -1;
      if (abs_timeout_ns < (uint64_t)INT64_MAX &&
          (uint64_t)os_time_get_nano() >= abs_timeout_ns) {
         errno = ETIME;
         return -1;
      }
   }
}

/* pvr_srv_sync can have pending state, which means they would need spin waits
 */
static VkResult pvr_srv_sync_get_status(struct vk_device *device,
                                        struct vk_sync *wait,
                                        uint64_t abs_timeout_ns)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(wait);
   bool signaled;
   int fd = -1;

   /* Snapshot and dup under srv_sync->mtx so concurrent deferred submission
    * publishing or replacing the sync payload never races or closes an in-use
    * descriptor during poll/ioctl.
    */
   simple_mtx_lock(&srv_sync->mtx);
   signaled = srv_sync->signaled;
   if (!signaled && srv_sync->fd >= 0) {
      fd = os_dupfd_cloexec(srv_sync->fd);
      if (fd < 0) {
         simple_mtx_unlock(&srv_sync->mtx);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   simple_mtx_unlock(&srv_sync->mtx);

   if (signaled) {
      assert(fd == -1);
      return VK_SUCCESS;
   }

   if (fd == -1)
      return VK_TIMEOUT;

   VkResult result = VK_SUCCESS;
   const int timeout_ms = pvr_get_relative_time_ms(abs_timeout_ns);
   if (timeout_ms == 0) {
      const int poll_ret = pvr_sync_fd_poll_ready(fd);
      if (poll_ret == 0) {
         result = VK_TIMEOUT;
      } else if (poll_ret < 0) {
         if (device) {
            struct pvr_device *pvr_dev = container_of(device, struct pvr_device, vk);
            if (pvr_dev->ws->is_volcanic)
               p_atomic_set(&pvr_dev->volcanic_unquiesced_loss, 1);
            p_atomic_set(&pvr_dev->ws->device_lost, 1);
         }
         result = vk_device_set_lost(device,
                                     "PVR Services sync poll failed (%d)",
                                     errno);
      }
   } else if (pvr_sync_fd_wait_until(fd, abs_timeout_ns)) {
      if (errno == ETIME) {
         result = VK_TIMEOUT;
      } else if (errno == ENOMEM) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         if (device) {
            struct pvr_device *pvr_dev = container_of(device, struct pvr_device, vk);
            if (pvr_dev->ws->is_volcanic)
               p_atomic_set(&pvr_dev->volcanic_unquiesced_loss, 1);
            p_atomic_set(&pvr_dev->ws->device_lost, 1);
         }
         result = vk_device_set_lost(device,
                                     "PVR Services sync wait failed (%d)",
                                     errno);
      }
   }

   close(fd);
   return result;
}

/* abs_timeout_ns == 0 -> Get status without waiting.
 * abs_timeout_ns == ~0 -> Wait infinitely.
 * else wait for the given abs_timeout_ns in nanoseconds. */
static VkResult pvr_srv_sync_wait_many(struct vk_device *device,
                                       uint32_t wait_count,
                                       const struct vk_sync_wait *waits,
                                       enum vk_sync_wait_flags wait_flags,
                                       uint64_t abs_timeout_ns)
{
   bool wait_any = !!(wait_flags & VK_SYNC_WAIT_ANY);

   while (true) {
      bool have_unsignaled = false;

      for (uint32_t i = 0; i < wait_count; i++) {
         VkResult result =
            pvr_srv_sync_get_status(device,
                                    waits[i].sync,
                                    wait_any ? 0 : abs_timeout_ns);

         if (result != VK_TIMEOUT && (wait_any || result != VK_SUCCESS))
            return result;
         else if (result == VK_TIMEOUT)
            have_unsignaled = true;
      }

      if (!have_unsignaled)
         break;

      if (os_time_get_nano() >= abs_timeout_ns)
         return VK_TIMEOUT;

      /* TODO: Use pvrsrvkm global events to stop busy waiting and for a bonus
       * catch device loss.
       */
      sched_yield();
   }

   return VK_SUCCESS;
}

static VkResult pvr_srv_sync_move(struct vk_device *device,
                                  struct vk_sync *dst,
                                  struct vk_sync *src)
{
   struct pvr_srv_sync *srv_dst_sync = to_srv_sync(dst);
   struct pvr_srv_sync *srv_src_sync = to_srv_sync(src);

   if (!(dst->flags & VK_SYNC_IS_SHARED) && !(src->flags & VK_SYNC_IS_SHARED)) {
      if (srv_dst_sync == srv_src_sync)
         return VK_SUCCESS;

      simple_mtx_lock(&srv_src_sync->mtx);
      int moved_fd = srv_src_sync->fd;
      bool moved_signaled = srv_src_sync->signaled;
      srv_src_sync->fd = -1;
      srv_src_sync->signaled = false;
      simple_mtx_unlock(&srv_src_sync->mtx);

      simple_mtx_lock(&srv_dst_sync->mtx);
      if (srv_dst_sync->fd != -1)
         close(srv_dst_sync->fd);
      srv_dst_sync->fd = moved_fd;
      srv_dst_sync->signaled = moved_signaled;
      simple_mtx_unlock(&srv_dst_sync->mtx);
      return VK_SUCCESS;
   }

   UNREACHABLE("srv_sync doesn't support move for shared sync objects.");
   return VK_ERROR_UNKNOWN;
}

static VkResult pvr_srv_sync_import_sync_file(struct vk_device *device,
                                              struct vk_sync *sync,
                                              int sync_file)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);
   int fd = -1;

   if (sync_file >= 0) {
      fd = os_dupfd_cloexec(sync_file);
      if (fd < 0)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pvr_srv_set_sync_payload(srv_sync, fd);

   return VK_SUCCESS;
}

static VkResult pvr_srv_sync_export_sync_file(struct vk_device *device,
                                              struct vk_sync *sync,
                                              int *sync_file)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);
   VkResult result;
   int fd = -1;

   result = pvr_srv_sync_dup_fd(srv_sync, &fd);
   if (result != VK_SUCCESS)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (fd < 0) {
      struct pvr_device *driver_device =
         container_of(device, struct pvr_device, vk);

      result = pvr_srv_sync_get_presignaled_sync(driver_device, &srv_sync);
      if (result != VK_SUCCESS)
         return result;

      result = pvr_srv_sync_dup_fd(srv_sync, &fd);
      if (result != VK_SUCCESS)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   assert(fd >= 0);

   *sync_file = fd;

   return VK_SUCCESS;
}

const struct vk_sync_type pvr_srv_sync_type = {
   .size = sizeof(struct pvr_srv_sync),
   /* clang-format off */
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_SLICED_WAIT,
   /* clang-format on */
   .init = pvr_srv_sync_init,
   .finish = pvr_srv_sync_finish,
   .signal = pvr_srv_sync_signal,
   .reset = pvr_srv_sync_reset,
   .wait_many = pvr_srv_sync_wait_many,
   .move = pvr_srv_sync_move,
   .import_sync_file = pvr_srv_sync_import_sync_file,
   .export_sync_file = pvr_srv_sync_export_sync_file,
};
