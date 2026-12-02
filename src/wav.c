/* wav.c - hardened RIFF/WAVE reader: PCM u8/s16/s24/s32 and IEEE float32/64.
 * The preserving reader returns interleaved channels; the compatibility reader
 * averages them to mono. Chunk sizes/offsets are checked against the file size.
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include "tkc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static float sample_to_float(const uint8_t *q, int bytes, int is_float) {
    float v = 0.f;
    if (is_float) {
        if (bytes == 4) {
            uint32_t u = rd_u32(q);
            memcpy(&v, &u, 4);
        } else {
            uint64_t u = (uint64_t)rd_u32(q) | ((uint64_t)rd_u32(q + 4) << 32);
            double d;
            memcpy(&d, &u, 8);
            v = (float)d;
        }
    } else if (bytes == 1) {
        v = ((int)q[0] - 128) / 128.0f;
    } else if (bytes == 2) {
        int16_t sv = (int16_t)rd_u16(q);
        v = sv / 32768.0f;
    } else if (bytes == 3) {
        int32_t iv = (int32_t)((uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16));
        if (iv & 0x800000) iv -= 0x1000000;
        v = iv / 8388608.0f;
    } else if (bytes == 4) {
        int32_t iv = (int32_t)rd_u32(q);
        v = (float)((double)iv / 2147483648.0);
    }
    return isfinite(v) ? v : 0.f;
}

int tkc_wav_read_interleaved(const char *path, float **pcm, int64_t *n, int *sr, int *ch) {
    if (!path || !pcm || !n || !sr || !ch) return TKC_ERR_ARG;
    *pcm = NULL; *n = 0; *sr = 0; *ch = 1;

    FILE *f = fopen(path, "rb");
    if (!f) return TKC_ERR_FILE;
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return TKC_ERR_FILE; }
    off_t fo = ftello(f);
    if (fo < 0) { fclose(f); return TKC_ERR_FILE; }
    if (fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return TKC_ERR_FILE; }
    uint64_t fsize = (uint64_t)fo;
    if (fsize < 12) { fclose(f); return TKC_ERR_FORMAT; }

    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 ||
        memcmp(hdr + 8, "WAVE", 4) != 0) {
        fclose(f); return TKC_ERR_FORMAT;
    }
    uint32_t riff_size = rd_u32(hdr + 4);
    if (riff_size == 0xFFFFFFFFu) { fclose(f); return TKC_ERR_FORMAT; } /* RF64 unsupported */
    uint64_t limit = fsize;
    if (riff_size >= 4 && (uint64_t)riff_size + 8 <= fsize)
        limit = (uint64_t)riff_size + 8;
    else if (riff_size >= 4 && (uint64_t)riff_size + 8 > fsize)
        { fclose(f); return TKC_ERR_FORMAT; }

    int fmt = -1, channels = 0, rate = 0, bits = 0;
    uint64_t data_pos = 0, data_len = 0;
    int have_data = 0;

    uint64_t pos = 12;
    while (pos + 8 <= limit) {
        uint8_t ch8[8];
        if (fseeko(f, (off_t)pos, SEEK_SET) != 0) { fclose(f); return TKC_ERR_FILE; }
        if (fread(ch8, 1, 8, f) != 8) break;
        uint64_t sz = rd_u32(ch8 + 4);
        uint64_t body = pos + 8;
        if (body + sz > limit) { fclose(f); return TKC_ERR_FORMAT; }

        if (memcmp(ch8, "fmt ", 4) == 0) {
            if (sz < 16 || sz > 65536) { fclose(f); return TKC_ERR_FORMAT; }
            uint8_t b[40];
            memset(b, 0, sizeof b);
            size_t want = (size_t)(sz < sizeof b ? sz : sizeof b);
            if (fseeko(f, (off_t)body, SEEK_SET) != 0 ||
                fread(b, 1, want, f) != want) { fclose(f); return TKC_ERR_FORMAT; }
            fmt = rd_u16(b);
            channels = rd_u16(b + 2);
            rate = (int)rd_u32(b + 4);
            bits = rd_u16(b + 14);
            if (fmt == 0xFFFE) {
                if (sz < 40) { fclose(f); return TKC_ERR_FORMAT; }
                fmt = rd_u16(b + 24);   /* first 16 bits of the SubFormat GUID */
            }
        } else if (memcmp(ch8, "data", 4) == 0) {
            if (!have_data) { data_pos = body; data_len = sz; have_data = 1; }
        }
        pos = body + sz;
        if (sz & 1u) pos++;   /* RIFF chunks are word-aligned */
    }
    fclose(f);

    if (fmt < 0 || !have_data) return TKC_ERR_FORMAT;
    if (channels < 1 || channels > 64 || rate < 1 || rate > 768000) return TKC_ERR_FORMAT;
    int is_float = (fmt == 3);
    int bytes = 0;
    if (fmt == 1) {
        if (bits == 8 || bits == 16 || bits == 24 || bits == 32) bytes = bits / 8;
    } else if (is_float) {
        if (bits == 32 || bits == 64) bytes = bits / 8;
    }
    if (bytes == 0) return TKC_ERR_FORMAT;

    uint64_t frame_bytes = (uint64_t)bytes * (uint64_t)channels;
    uint64_t frames64 = data_len / frame_bytes;
    if (frames64 > (uint64_t)INT64_MAX) return TKC_ERR_MEM;
    int64_t frames = (int64_t)frames64;
    if (frames64 > SIZE_MAX / (size_t)channels / sizeof(float)) return TKC_ERR_MEM;
    size_t values = (size_t)frames64 * (size_t)channels;
    float *out = (float*)malloc((values ? values : 1) * sizeof(float));
    if (!out) return TKC_ERR_MEM;

    FILE *g = fopen(path, "rb");
    if (!g) { free(out); return TKC_ERR_FILE; }
    if (fseeko(g, (off_t)data_pos, SEEK_SET) != 0) { fclose(g); free(out); return TKC_ERR_FILE; }

    const uint64_t CHUNK_FRAMES = 16384;
    uint8_t *buf = (uint8_t*)malloc((size_t)(CHUNK_FRAMES * frame_bytes));
    if (!buf) { fclose(g); free(out); return TKC_ERR_MEM; }
    int64_t done = 0;
    int rc = TKC_OK;
    while (done < frames) {
        uint64_t todo = (uint64_t)(frames - done);
        if (todo > CHUNK_FRAMES) todo = CHUNK_FRAMES;
        size_t bytes_read = (size_t)(todo * frame_bytes);
        if (fread(buf, 1, bytes_read, g) != bytes_read) { rc = TKC_ERR_FILE; break; }
        for (uint64_t i = 0; i < todo; i++) {
            const uint8_t *p = buf + i * frame_bytes;
            float *dst = out + ((size_t)done + (size_t)i) * (size_t)channels;
            for (int c = 0; c < channels; c++)
                dst[c] = sample_to_float(p + (uint64_t)c * (uint64_t)bytes, bytes, is_float);
        }
        done += (int64_t)todo;
    }
    free(buf);
    fclose(g);
    if (rc != TKC_OK) { free(out); return rc; }

    *pcm = out;
    *n = frames;
    *sr = rate;
    *ch = channels;
    return TKC_OK;
}

int tkc_wav_read(const char *path, float **pcm, int64_t *n, int *sr, int *ch) {
    int rc = tkc_wav_read_interleaved(path, pcm, n, sr, ch);
    if (rc != TKC_OK) return rc;
    int channels = *ch;
    for (int64_t i = 0; channels > 1 && i < *n; i++) {
        double s = 0.0;
        for (int c = 0; c < channels; c++)
            s += (*pcm)[(size_t)i * (size_t)channels + c];
        (*pcm)[i] = (float)(s / channels);
    }
    *ch = 1;
    return TKC_OK;
}
