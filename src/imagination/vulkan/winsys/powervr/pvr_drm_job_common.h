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

#ifndef PVR_DRM_JOB_COMMON_H
#define PVR_DRM_JOB_COMMON_H

#include <errno.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "vk_log.h"

static enum drm_pvr_ctx_priority
pvr_drm_from_winsys_priority(enum pvr_winsys_ctx_priority priority)
{
   switch (priority) {
   case PVR_WINSYS_CTX_PRIORITY_HIGH:
      return DRM_PVR_CTX_PRIORITY_HIGH;
   case PVR_WINSYS_CTX_PRIORITY_MEDIUM:
      return DRM_PVR_CTX_PRIORITY_NORMAL;
   case PVR_WINSYS_CTX_PRIORITY_LOW:
      return DRM_PVR_CTX_PRIORITY_LOW;
   default:
      UNREACHABLE("Invalid winsys context priority.");
   }
}

/* DRM_IOCTL_PVR_SUBMIT_JOBS. The kernel refuses with EIO the jobs of a
 * context that a GPU reset found guilty (and of a device that is going
 * away); that context never runs again, so EIO is a lost device. Any other
 * error stays VK_ERROR_OUT_OF_DEVICE_MEMORY, to match pvrsrv.
 */
static inline VkResult
pvr_drm_submit_jobs(int fd,
                    struct drm_pvr_ioctl_submit_jobs_args *args,
                    const char *what)
{
   if (!drmIoctl(fd, DRM_IOCTL_PVR_SUBMIT_JOBS, args))
      return VK_SUCCESS;

   const int err = errno;
   return vk_errorf(NULL,
                    err == EIO ? VK_ERROR_DEVICE_LOST
                               : VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "Failed to submit %s job (errno %d: %s)",
                    what,
                    err,
                    strerror(err));
}

#endif /* PVR_DRM_JOB_COMMON_H */
