/* limits_plan.c -- see limits_plan.h. Plain C: no mruby and no GPU. */
#include "limits_plan.h"

image_limits_status image_limits_plan_make(size_t n, image_limits_plan *plan) {
  image_limits_plan p = { 0 };
  uint32_t count;

  if (n == 0) return IMAGE_LIMITS_EMPTY;
  if (n > UINT32_MAX) return IMAGE_LIMITS_TOO_MANY;

  count = (uint32_t)n;
  for (;;) {
    uint32_t groups = count / IMAGE_LIMITS_PER_GROUP + (count % IMAGE_LIMITS_PER_GROUP ? 1u : 0u);
    p.level[p.levels].count = count;
    p.level[p.levels].groups = groups;
    p.levels++;
    if (groups == 1) break;
    count = groups;
  }
  *plan = p;
  return IMAGE_LIMITS_OK;
}

const char *image_limits_status_message(image_limits_status status) {
  switch (status) {
  case IMAGE_LIMITS_OK:       return "no error";
  case IMAGE_LIMITS_EMPTY:    return "an array with no element has no limits";
  case IMAGE_LIMITS_TOO_MANY: return "the array has more elements than 32 bits count";
  }
  return "unknown error";
}
