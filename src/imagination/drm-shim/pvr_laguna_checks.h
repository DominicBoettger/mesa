/*
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_LAGUNA_CHECKS_H
#define PVR_LAGUNA_CHECKS_H

#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/pvr_drm.h"

/* Checks and records the dataset's size, samples and layers; 0 and its
 * handle, or the negative errno the Laguna kernel returns.
 */
int pvr_laguna_hwrt_create(const struct drm_pvr_ioctl_create_hwrt_dataset_args *args, uint32_t *handle_out);

/* The optional Laguna UAPI quirks the shim reports (LGA2..LGA6). */
struct pvr_laguna_quirks {
   bool d24s8;             /* LGA2 0x4c474132 */
   bool zls_formats;       /* LGA3 0x4c474133 */
   bool color_attachments; /* LGA4 0x4c474134 */
   bool multisample;       /* LGA5 0x4c474135 */
   bool tdm;               /* LGA6 0x4c474136 */
};

/* 0, or the negative errno the Laguna kernel returns for this job. */
int pvr_laguna_check_job(const struct drm_pvr_job *job, const struct pvr_laguna_quirks *q);
int pvr_laguna_check_groups(const struct drm_pvr_job *jobs, uint32_t count);

#endif
