/* limits_plan.h -- how shader/limits.comp reduces an array to its limits.
 *
 * Plain C: no mruby and no GPU here. src/colormap.c records the dispatches
 * this plans.
 *
 * One dispatch of limits.comp reduces every IMAGE_LIMITS_PER_GROUP elements
 * to one pair (the smallest and the largest), and the next dispatch reduces
 * those pairs, until one pair is left. A level is one dispatch.
 */
#ifndef GPU_IMAGE_LIMITS_PLAN_H
#define GPU_IMAGE_LIMITS_PLAN_H

#include <stddef.h>
#include <stdint.h>

/* What one workgroup of limits.comp reduces: 64 invocations of 16 elements. */
#define IMAGE_LIMITS_PER_GROUP 1024u

/* Enough for any 32-bit count: 1024^4 is more. */
#define IMAGE_LIMITS_MAX_LEVELS 4

typedef struct image_limits_level {
  uint32_t count;    /* the elements it reads: values at level 0, then pairs */
  uint32_t groups;   /* its workgroups, which is the pairs it writes */
} image_limits_level;

typedef struct image_limits_plan {
  uint32_t levels;   /* 1 .. IMAGE_LIMITS_MAX_LEVELS; the last one has one group */
  image_limits_level level[IMAGE_LIMITS_MAX_LEVELS];
} image_limits_plan;

typedef enum image_limits_status {
  IMAGE_LIMITS_OK = 0,
  IMAGE_LIMITS_EMPTY,      /* no element: there is nothing to reduce */
  IMAGE_LIMITS_TOO_MANY    /* more elements than a shader counts in 32 bits */
} image_limits_status;

/* Fill `*plan` for an array of `n` elements. On an error `*plan` is not
 * written. */
image_limits_status image_limits_plan_make(size_t n, image_limits_plan *plan);

/* What a status means, for an error message. The string is static. */
const char *image_limits_status_message(image_limits_status status);

#endif
