/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_img.c - base64, magic sniffing, and the two dependency-free decoders.
 *
 * The decoders here parse data that arrived over the network, so every length is
 * checked before it is used and every computed size is checked for overflow before
 * it is allocated. A malformed image must produce an error string, never a short
 * read into uninitialised memory: the raster feeds the vision tower, and the tower
 * would happily embed garbage pixels into the context.
 */
#include "k3_img.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef K3_HAVE_STB
/* NOT vendored by this module. See BUILD_NOTES.md: drop stb_image.h into
 * third_party/ and add -DK3_HAVE_STB to enable PNG/JPEG. */
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#include "stb_image.h"
#endif

/* ------------------------------------------------------------------- base64 ---- */

int k3_img_b64_decode(const char *in, size_t n, unsigned char *out)
{
    static signed char t[256];
    static int init = 0;
    if (!init) {
        for (int i = 0; i < 256; i++) t[i] = -1;
        const char *A =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) t[(unsigned char)A[i]] = (signed char)i;
        init = 1;
    }
    size_t o = 0;
    unsigned acc = 0;
    int bits = 0, done = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') { done = 1; continue; }
        if (done) return -1;               /* data after padding */
        signed char v = t[c];
        if (v < 0) return -1;
        acc = (acc << 6) | (unsigned)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[o++] = (unsigned char)((acc >> bits) & 0xFF);
        }
    }
    return (o > (size_t)INT_MAX) ? -1 : (int)o;
}

/* -------------------------------------------------------------------- sniff ---- */

K3ImgKind k3_img_sniff(const unsigned char *p, size_t n)
{
    if (n >= 8 && p[0] == 0x89 && p[1] == 'P' && p[2] == 'N' && p[3] == 'G')
        return K3_IMG_PNG;
    if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF)
        return K3_IMG_JPEG;
    if (n >= 2 && p[0] == 'B' && p[1] == 'M')
        return K3_IMG_BMP;
    if (n >= 2 && p[0] == 'P' && p[1] == '6')
        return K3_IMG_PPM;
    return K3_IMG_UNKNOWN;
}

/* ---------------------------------------------------------------------- PPM ---- */
/* P6, binary, maxval <= 255. Header tokens are whitespace-separated with
 * '#'-to-end-of-line comments permitted between them (the format's one quirk). */

static int ppm_token(const unsigned char *p, size_t n, size_t *i, long *out)
{
    /* skip whitespace and comments */
    for (;;) {
        while (*i < n && (p[*i] == ' ' || p[*i] == '\t' ||
                          p[*i] == '\r' || p[*i] == '\n')) (*i)++;
        if (*i < n && p[*i] == '#') {
            while (*i < n && p[*i] != '\n') (*i)++;
            continue;
        }
        break;
    }
    if (*i >= n || p[*i] < '0' || p[*i] > '9') return -1;
    long v = 0;
    while (*i < n && p[*i] >= '0' && p[*i] <= '9') {
        v = v * 10 + (p[*i] - '0');
        if (v > 1000000) return -1;    /* nothing legitimate is this large */
        (*i)++;
    }
    *out = v;
    return 0;
}

static int decode_ppm(const unsigned char *p, size_t n,
                      unsigned char **rgb, int *w, int *h,
                      char *err, size_t errsz)
{
    size_t i = 2;   /* past "P6" */
    long W, H, maxv;
    if (ppm_token(p, n, &i, &W) != 0 || ppm_token(p, n, &i, &H) != 0 ||
        ppm_token(p, n, &i, &maxv) != 0) {
        snprintf(err, errsz, "malformed PPM header");
        return -1;
    }
    if (maxv != 255) {
        snprintf(err, errsz, "PPM maxval %ld unsupported (only 255)", maxv);
        return -1;
    }
    if (W <= 0 || H <= 0 || W > 16384 || H > 16384) {
        snprintf(err, errsz, "PPM dimensions %ldx%ld out of range", W, H);
        return -1;
    }
    i++;   /* exactly one whitespace byte separates the header from the raster */
    size_t need = (size_t)W * (size_t)H * 3;
    if (n - i < need) {
        snprintf(err, errsz, "PPM raster truncated: need %zu bytes, have %zu",
                 need, n - i);
        return -1;
    }
    unsigned char *out = (unsigned char *)malloc(need);
    if (!out) { snprintf(err, errsz, "OOM (%zu bytes)", need); return -1; }
    memcpy(out, p + i, need);
    *rgb = out; *w = (int)W; *h = (int)H;
    return 0;
}

/* ---------------------------------------------------------------------- BMP ---- */
/* BITMAPINFOHEADER (or larger), 24/32 bpp, BI_RGB only. Rows are 4-byte aligned and
 * stored bottom-up unless the height is negative (top-down). Pixels are BGR(A). */

static unsigned rd16(const unsigned char *p) { return (unsigned)p[0] | ((unsigned)p[1] << 8); }
static unsigned rd32(const unsigned char *p)
{
    return (unsigned)p[0] | ((unsigned)p[1] << 8) |
           ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}

static int decode_bmp(const unsigned char *p, size_t n,
                      unsigned char **rgb, int *w, int *h,
                      char *err, size_t errsz)
{
    if (n < 54) { snprintf(err, errsz, "BMP header truncated"); return -1; }
    unsigned off  = rd32(p + 10);
    unsigned hsz  = rd32(p + 14);
    if (hsz < 40) { snprintf(err, errsz, "BMP header type %u unsupported", hsz); return -1; }
    int W  = (int)rd32(p + 18);
    int Hs = (int)rd32(p + 22);
    unsigned planes = rd16(p + 26);
    unsigned bpp    = rd16(p + 28);
    unsigned comp   = rd32(p + 30);
    int topdown = 0, H = Hs;
    if (Hs < 0) { topdown = 1; H = -Hs; }
    if (planes != 1 || comp != 0 || (bpp != 24 && bpp != 32)) {
        snprintf(err, errsz,
                 "BMP variant unsupported (planes=%u bpp=%u compression=%u); "
                 "only uncompressed 24/32-bit BI_RGB decodes here", planes, bpp, comp);
        return -1;
    }
    if (W <= 0 || H <= 0 || W > 16384 || H > 16384) {
        snprintf(err, errsz, "BMP dimensions %dx%d out of range", W, H);
        return -1;
    }
    size_t bypp   = bpp / 8;
    size_t stride = (((size_t)W * bypp) + 3) & ~(size_t)3;
    if (off > n || stride * (size_t)H > n - off) {
        snprintf(err, errsz, "BMP raster truncated");
        return -1;
    }
    size_t need = (size_t)W * (size_t)H * 3;
    unsigned char *out = (unsigned char *)malloc(need);
    if (!out) { snprintf(err, errsz, "OOM (%zu bytes)", need); return -1; }
    for (int y = 0; y < H; y++) {
        const unsigned char *row = p + off + stride * (size_t)(topdown ? y : (H - 1 - y));
        unsigned char *dst = out + (size_t)y * (size_t)W * 3;
        for (int x = 0; x < W; x++) {
            const unsigned char *px = row + (size_t)x * bypp;
            dst[x * 3 + 0] = px[2];   /* BGR(A) -> RGB */
            dst[x * 3 + 1] = px[1];
            dst[x * 3 + 2] = px[0];
        }
    }
    *rgb = out; *w = W; *h = H;
    return 0;
}

/* ------------------------------------------------------------------- decode ---- */

int k3_img_decode(const unsigned char *p, size_t n,
                  unsigned char **rgb, int *w, int *h,
                  char *err, size_t errsz)
{
    *rgb = NULL; *w = *h = 0;
    switch (k3_img_sniff(p, n)) {
        case K3_IMG_PPM: return decode_ppm(p, n, rgb, w, h, err, errsz);
        case K3_IMG_BMP: return decode_bmp(p, n, rgb, w, h, err, errsz);
        case K3_IMG_PNG:
        case K3_IMG_JPEG:
#ifdef K3_HAVE_STB
        {
            int c = 0;
            unsigned char *d = stbi_load_from_memory(p, (int)n, w, h, &c, 3);
            if (!d) {
                snprintf(err, errsz, "stb_image: %s", stbi_failure_reason());
                return -1;
            }
            /* stbi output with req_comp=3 is already packed RGB8; keep its buffer
             * (stbi uses malloc, so free() composes). */
            *rgb = d;
            return 0;
        }
#else
            snprintf(err, errsz,
                     "PNG/JPEG codec not built in: this build decodes PPM (P6) and "
                     "uncompressed BMP only. Rebuild with third_party/stb_image.h "
                     "and -DK3_HAVE_STB for PNG/JPEG (see src/server/BUILD_NOTES.md)");
            return -1;
#endif
        default:
            snprintf(err, errsz,
                     "unrecognised image format (magic bytes match none of "
                     "PNG/JPEG/BMP/PPM)");
            return -1;
    }
}
