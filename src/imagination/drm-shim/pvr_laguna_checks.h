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

/* 0, or the negative errno the Laguna kernel returns for this render job. */
int pvr_laguna_check_job(const struct drm_pvr_job *job, bool has_d24s8_quirk,
                         bool has_zls_formats_quirk, bool has_color_attachments_quirk);

#endif
