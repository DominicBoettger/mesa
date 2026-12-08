/* Optional Rango diagnostic callbacks. No provider is needed for normal Mesa. */
#ifndef RANGO_WAIT_TRACE_H
#define RANGO_WAIT_TRACE_H

#include <stdint.h>
#include "util/u_queue.h"

enum rango_wait_kind {
   RANGO_GLTHREAD_DRAIN = 16,
   RANGO_GLTHREAD_UNMARSHAL,
   RANGO_ZINK_BATCH_DRAIN,
   RANGO_ZINK_UNSYNC_DRAIN,
   RANGO_ZINK_BACKPRESSURE,
   RANGO_ZINK_ENQUEUE,
   RANGO_ZINK_WORKER,
   RANGO_ZINK_QUEUE_LOCK,
   RANGO_ZINK_VK_SUBMIT,
   RANGO_ZINK_NATIVE_FD_READY,
   RANGO_ZINK_VK_GET_FD,
   RANGO_DRI_GLTHREAD_FINISH,
   RANGO_DRI_NATIVE_FENCE_FLUSH,
};

extern uint32_t rango_mesa_span_begin(uint32_t kind, const void *key, int pending)
   __attribute__((weak, visibility("default")));
extern void rango_mesa_span_end(uint32_t span)
   __attribute__((weak, visibility("default")));

static inline uint32_t
rango_wait_begin(unsigned kind, const void *key, int pending)
{
   if (rango_mesa_span_begin && rango_mesa_span_end)
      return rango_mesa_span_begin(kind, key, pending);
   return 0;
}

static inline void
rango_wait_end(uint32_t span)
{
   if (span)
      rango_mesa_span_end(span);
}

static inline void
rango_wait_queue_fence(unsigned kind, struct util_queue_fence *fence)
{
   uint32_t span = 0;
   if (rango_mesa_span_begin && rango_mesa_span_end)
      span = rango_mesa_span_begin(kind, fence, !util_queue_fence_is_signalled(fence));
   util_queue_fence_wait(fence);
   rango_wait_end(span);
}
#endif
