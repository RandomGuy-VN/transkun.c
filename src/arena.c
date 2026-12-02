/* arena.c - single bump allocator, 64B aligned, no free on hot path.
 * Allocation failure returns NULL (callers must check); it never aborts. */
#include "tkc.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int align_up(size_t x, size_t *out) {
    if (x > SIZE_MAX - (TKC_ALIGN - 1)) return 0;
    *out = (x + TKC_ALIGN - 1) & ~(size_t)(TKC_ALIGN - 1);
    return 1;
}

void *tkc_arena_alloc(tkc_t *tk, size_t sz) {
    if (!tk || !tk->arena) return NULL;
    size_t asz;
    if (!align_up(sz, &asz)) return NULL;
    if (asz > tk->arena_size - tk->arena_used) return NULL;
    void *p = tk->arena + tk->arena_used;
    tk->arena_used += asz;
    if (tk->arena_used > tk->arena_peak) tk->arena_peak = tk->arena_used;
    return p;
}
void  tkc_arena_reset(tkc_t *tk) { if (tk) tk->arena_used = 0; }
void  tkc_arena_mark(tkc_t *tk, size_t *mark) { if (tk && mark) *mark = tk->arena_used; }
void  tkc_arena_restore(tkc_t *tk, size_t mark) {
    if (tk && mark <= tk->arena_size) tk->arena_used = mark;
}
