/* midi.c - Standard MIDI file writer (format 1, TPQ 960, tempo 120bpm =
 * 500000us/qn, matching pretty_midi defaults used by Data.writeMidi).
 * pitch>0: note on/off; pitch<0 (-64/-67): CC 64/67 using the note velocity
 * (verified against Data.writeMidi: cc_on value = note.velocity, cc_off = 0). */
#include "tkc.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIDI_MAX_TICK 0x0FFFFFFFu   /* largest representable VLQ delta */

typedef struct {
    int32_t tick;
    uint8_t status, d1, d2;
} mev;

static int mev_cmp(const void *a, const void *b) {
    const mev *x = (const mev*)a, *y = (const mev*)b;
    if (x->tick != y->tick) return x->tick < y->tick ? -1 : 1;
    /* Offs (note-off, CC value 0) before ons at the same tick. */
    int xo = ((x->status & 0xF0) == 0x80) || (x->status == 0xB0 && x->d2 == 0);
    int yo = ((y->status & 0xF0) == 0x80) || (y->status == 0xB0 && y->d2 == 0);
    if (xo != yo) return xo ? -1 : 1;
    if (x->status != y->status) return x->status < y->status ? -1 : 1;
    if (x->d1 != y->d1) return x->d1 < y->d1 ? -1 : 1;
    if (x->d2 != y->d2) return x->d2 < y->d2 ? -1 : 1;
    return 0;
}

typedef struct {
    uint8_t *p;
    size_t n, cap;
    int err;
} bytebuf;

static int bb_reserve(bytebuf *b, size_t extra) {
    if (b->err) return 0;
    if (extra > SIZE_MAX - b->n) { b->err = 1; return 0; }
    size_t need = b->n + extra;
    if (need <= b->cap) return 1;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) { cap = need; break; }
        cap *= 2;
    }
    uint8_t *p = (uint8_t*)realloc(b->p, cap);
    if (!p) { b->err = 1; return 0; }
    b->p = p;
    b->cap = cap;
    return 1;
}

static void bb_put(bytebuf *b, uint8_t v) {
    if (bb_reserve(b, 1)) b->p[b->n++] = v;
}

static void bb_write(bytebuf *b, const void *src, size_t n) {
    if (n == 0) return;
    if (bb_reserve(b, n)) {
        memcpy(b->p + b->n, src, n);
        b->n += n;
    }
}

static void bb_be32(bytebuf *b, uint32_t v) {
    uint8_t x[4] = { (uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v };
    bb_write(b, x, 4);
}

static void bb_be16(bytebuf *b, uint16_t v) {
    uint8_t x[2] = { (uint8_t)(v >> 8), (uint8_t)v };
    bb_write(b, x, 2);
}

static void bb_vlq(bytebuf *b, uint32_t v) {
    uint8_t tmp[5];
    int n = 0;
    if (v > MIDI_MAX_TICK) v = MIDI_MAX_TICK;
    tmp[n++] = (uint8_t)(v & 0x7F);
    v >>= 7;
    while (v) {
        tmp[n++] = (uint8_t)((v & 0x7F) | 0x80);
        v >>= 7;
    }
    for (int i = n - 1; i >= 0; i--) bb_put(b, tmp[i]);
}

static int32_t time_to_tick(double t, double tps) {
    if (!(t > 0.0)) return 0;                 /* also catches NaN */
    double v = llround(t * tps);
    if (v <= 0.0) return 0;
    if (v >= (double)MIDI_MAX_TICK) return (int32_t)MIDI_MAX_TICK;
    return (int32_t)v;
}

int tkc_write_midi(const tkc_note *notes, int n, const char *path, int resolution) {
    if (!path || n < 0 || (n > 0 && !notes) || resolution <= 0 || resolution > 32767)
        return TKC_ERR_ARG;
    if (n > INT_MAX / 2) return TKC_ERR_ARG;

    const size_t nev = (size_t)(n ? 2 * n : 1);
    if (nev > SIZE_MAX / sizeof(mev)) return TKC_ERR_ARG;
    mev *ev = (mev*)malloc(nev * sizeof(mev));
    if (!ev) return TKC_ERR_MEM;

    const double tps = (double)resolution * 2.0;   /* 120 bpm */
    int m = 0;
    for (int i = 0; i < n; i++) {
        int32_t t0 = time_to_tick(notes[i].start, tps);
        int32_t t1 = time_to_tick(notes[i].end, tps);
        if (t1 <= t0) t1 = (t0 < (int32_t)MIDI_MAX_TICK) ? t0 + 1 : t0;
        int vel = notes[i].velocity;
        if (vel < 0) vel = 0;
        if (vel > 127) vel = 127;
        if (notes[i].pitch > 0) {
            if (notes[i].pitch > 127) { free(ev); return TKC_ERR_ARG; }
            ev[m].tick = t0; ev[m].status = 0x90;
            ev[m].d1 = (uint8_t)notes[i].pitch; ev[m].d2 = (uint8_t)vel; m++;
            ev[m].tick = t1; ev[m].status = 0x80;
            ev[m].d1 = (uint8_t)notes[i].pitch; ev[m].d2 = 0; m++;
        } else {
            int cc = -notes[i].pitch;
            if (cc < 0 || cc > 127) { free(ev); return TKC_ERR_ARG; }
            ev[m].tick = t0; ev[m].status = 0xB0;
            ev[m].d1 = (uint8_t)cc; ev[m].d2 = (uint8_t)vel; m++;
            ev[m].tick = t1; ev[m].status = 0xB0;
            ev[m].d1 = (uint8_t)cc; ev[m].d2 = 0; m++;
        }
    }
    qsort(ev, (size_t)m, sizeof(mev), mev_cmp);

    bytebuf trk = {0}, out = {0};
    uint32_t last = 0;
    for (int i = 0; i < m; i++) {
        uint32_t tick = (uint32_t)ev[i].tick;
        if (tick < last) tick = last;              /* defensive: never go backwards */
        bb_vlq(&trk, tick - last);
        last = tick;
        bb_put(&trk, ev[i].status);
        bb_put(&trk, ev[i].d1);
        bb_put(&trk, ev[i].d2);
    }
    bb_put(&trk, 0x00); bb_put(&trk, 0xFF); bb_put(&trk, 0x2F); bb_put(&trk, 0x00);
    free(ev);

    bb_write(&out, "MThd", 4);
    bb_be32(&out, 6);
    bb_be16(&out, 1);          /* format 1 */
    bb_be16(&out, 2);          /* two tracks */
    bb_be16(&out, (uint16_t)resolution);
    if (!trk.err && trk.n <= UINT32_MAX) {
        bb_write(&out, "MTrk", 4);
        bb_be32(&out, 11);
        static const uint8_t tempo[11] = {
            0x00, 0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20,
            0x00, 0xFF, 0x2F, 0x00
        };
        bb_write(&out, tempo, sizeof tempo);
        bb_write(&out, "MTrk", 4);
        bb_be32(&out, (uint32_t)trk.n);
        bb_write(&out, trk.p, trk.n);
    } else {
        out.err = 1;
    }
    free(trk.p);

    int rc = TKC_OK;
    if (out.err) {
        rc = TKC_ERR_MEM;
    } else {
        FILE *f = fopen(path, "wb");
        if (!f) {
            rc = TKC_ERR_FILE;
        } else {
            size_t wrote = fwrite(out.p, 1, out.n, f);
            if (wrote != out.n || ferror(f)) rc = TKC_ERR_FILE;
            if (fclose(f) != 0 && rc == TKC_OK) rc = TKC_ERR_FILE;
        }
    }
    free(out.p);
    return rc;
}
