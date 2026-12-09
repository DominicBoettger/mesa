/* Private timing markers. Weak references make the collector optional. */
#ifndef RANGO_SUBMIT_TRACE_H
#define RANGO_SUBMIT_TRACE_H

#include <stdint.h>

enum rango_submit_phase {
   RANGO_LEGACY_SUBMIT = 32,
   RANGO_LEGACY_TRANSLATE = 33,
   RANGO_SUBMIT2 = 34,
   RANGO_CREATE_SUBMIT = 35,
   RANGO_ALLOC_ARENA = 36,
   RANGO_MERGE_SUBMIT = 37,
   RANGO_EXECUTE_SUBMIT = 38,
   RANGO_DEFERRED_FLUSH = 39,
   RANGO_FINAL_SUBMIT = 40,
   RANGO_SYNC_UNWRAP = 41,
   RANGO_RUNTIME_QUEUE_LOCK = 42,
   RANGO_RUNTIME_DRIVER = 43,
   RANGO_SUBMIT_CLEANUP = 44,
   RANGO_SYNC_WAIT_MANY = 45,
   RANGO_VOLCANIC_DRIVER = 46,
   RANGO_VOLCANIC_WAIT_MERGE = 47,
   RANGO_VOLCANIC_SUBCOMMAND = 48,
   RANGO_GRAPHICS_STREAM = 49,
   RANGO_GRAPHICS_CREATE_SYNCS = 50,
   RANGO_GRAPHICS_CACHE_LOCK = 51,
   RANGO_GRAPHICS_WINSYS = 52,
   RANGO_GRAPHICS_RETIRE_SYNCS = 53,
   RANGO_VOLCANIC_SIGNAL = 54,
   RANGO_TRANSFER_WAIT = 55,
   RANGO_TRANSFER_OPERATION = 56,
   RANGO_TRANSFER_MAP_SOURCE = 57,
   RANGO_TRANSFER_MAP_DEST = 58,
   RANGO_TRANSFER_EXECUTE = 59,
   RANGO_TRANSFER_UNMAP = 60,
   RANGO_WINSYS_RENDER = 61,
   RANGO_WINSYS_SUBMIT_IOCTL = 62,
   RANGO_INDIRECT_WAIT = 63,
   RANGO_INDIRECT_EXPAND = 64,
   RANGO_INDIRECT_RETIRE_WAIT = 65,
   RANGO_BUFFER_IMAGE_COPY = 66,
   RANGO_COPY_IMAGE_FORMAT = 67,
   RANGO_COPY_IMAGE_EXTENT = 68,
   RANGO_COPY_BUFFER_USAGE = 69,
   RANGO_UPLOAD_RECORD = 70,
   RANGO_UPLOAD_CALLER = 71,
   RANGO_UPLOAD_RECORD_LINK = 72,
   RANGO_UPLOAD_CALLER_FRAME = 73,
   RANGO_TRANSFER_TDM_SUBMIT = 74,
};

extern uint32_t rango_pvr_span_begin(uint32_t phase, const void *key, int32_t aux,
                                     uint64_t detail)
   __attribute__((weak, visibility("default")));
extern void rango_mesa_span_end(uint32_t span)
   __attribute__((weak, visibility("default")));

extern uint32_t rango_pvr_upload_caller(const void *key, const void *pc,
                                        int32_t regions)
   __attribute__((weak, visibility("default")));

#define RANGO_UPLOAD_CALLER(var, key, regions) \
   uint32_t var __attribute__((cleanup(rango_submit_end))) = \
      (rango_pvr_upload_caller && rango_mesa_span_end) ? \
      rango_pvr_upload_caller(key, \
         __builtin_extract_return_addr(__builtin_return_address(0)), regions) : 0

static inline uint32_t
rango_submit_begin(uint32_t phase, const void *key, int32_t aux, uint64_t detail)
{
   if (rango_pvr_span_begin && rango_mesa_span_end)
      return rango_pvr_span_begin(phase, key, aux, detail);
   return 0;
}

static inline void
rango_submit_end(uint32_t *span)
{
   if (*span) {
      rango_mesa_span_end(*span);
      *span = 0;
   }
}

#define RANGO_PHASE(var, kind, key, aux, detail) \
   uint32_t var __attribute__((cleanup(rango_submit_end))) = \
      rango_submit_begin(RANGO_##kind, key, aux, detail)

#endif
