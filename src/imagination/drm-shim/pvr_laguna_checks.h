/*
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_LAGUNA_CHECKS_H
#define PVR_LAGUNA_CHECKS_H

#include <stdbool.h>
#include <stddef.h>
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

/* The shim's record of the GPU mappings (pvr_noop.c): the VM of a context;
 * a copy of mapped GPU memory (false if any of it is not mapped); the first
 * unmapped address in [addr, addr + size), or 0 if all of it is mapped.
 */
uint32_t pvr_shim_context_vm(uint32_t ctx);
bool pvr_shim_vm_read(uint32_t vm, uint64_t addr, void *dst, size_t size);
uint64_t pvr_shim_vm_first_unmapped(uint32_t vm, uint64_t addr, uint64_t size);
/* Whether a and b lie in the same mapping (one VM_MAP). */
bool pvr_shim_vm_same_mapping(uint32_t vm, uint64_t a, uint64_t b);

/* 0, or the negative errno the Laguna kernel returns for this job. */
int pvr_laguna_check_job(const struct drm_pvr_job *job, const struct pvr_laguna_quirks *q);
int pvr_laguna_check_groups(const struct drm_pvr_job *jobs, uint32_t count);

#endif
