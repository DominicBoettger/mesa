/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/* rango-diag: a bounded log of the transfer ops, the image descriptors and
 * the renders of one process, to tie an upload to the render that samples
 * it. Diagnostic only, off unless RANGO_DIAG_XFER is set.
 */

#ifndef PVR_VOLCANIC_DIAG_XFER_H
#define PVR_VOLCANIC_DIAG_XFER_H

#include <stdbool.h>
#include <stdint.h>

struct pvr_image_view;
struct pvr_volcanic_transfer_op;

bool pvr_volcanic_diag_xfer_on(void);
bool pvr_volcanic_diag_xfer_force_cpu(void);
void pvr_volcanic_diag_xfer_op(const struct pvr_volcanic_transfer_op *op,
                               const char *path,
                               uint32_t index);
void pvr_volcanic_diag_xfer_desc(const void *set,
                                 uint32_t binding,
                                 uint32_t elem,
                                 const char *kind,
                                 const struct pvr_image_view *iview);
void pvr_volcanic_diag_xfer_render(uint32_t job_num,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t draws,
                                   const uint64_t pbe[3],
                                   bool bgnd_load);

#endif /* PVR_VOLCANIC_DIAG_XFER_H */
