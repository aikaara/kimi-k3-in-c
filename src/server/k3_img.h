/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_img.h - image bytes in, RGB8 rows out, for the vision splice.
 *
 * One function is the whole pipeline seam: the API layer hands k3_img_decode()
 * whatever bytes the client sent (already base64-decoded) and receives a tightly
 * packed RGB8 raster ready for k3_vit_encode(). Which codecs exist behind that seam
 * is a build-time question that never leaks into the API layer:
 *
 *   - PPM (P6, maxval 255) and uncompressed 24/32-bit BMP decode here, in this repo,
 *     dependency-free. They are the formats a test can construct in ten lines.
 *   - PNG and JPEG decode only when third_party/stb_image.h is present at build time
 *     (compile with -DK3_HAVE_STB). It is NOT vendored by this module; see
 *     src/server/BUILD_NOTES.md. Without it they return a clear "codec not built in"
 *     error instead of a corrupt raster.
 */
#ifndef K3_IMG_H
#define K3_IMG_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standard-alphabet base64, '='-padded, whitespace tolerated (JSON strings carrying
 * base64 sometimes wrap). Returns the decoded byte count, or -1 on a malformed
 * input. out must hold at least 3 * ((n + 3) / 4) bytes. */
int k3_img_b64_decode(const char *in, size_t n, unsigned char *out);

typedef enum {
    K3_IMG_UNKNOWN = 0,
    K3_IMG_PNG,
    K3_IMG_JPEG,
    K3_IMG_BMP,
    K3_IMG_PPM
} K3ImgKind;

/* Sniff the container by magic bytes, never by the client's media_type: clients lie
 * about content types constantly and the decoder must trust the bytes it parses. */
K3ImgKind k3_img_sniff(const unsigned char *p, size_t n);

/* Decode to a malloc'd, tightly packed RGB8 raster (3 bytes/pixel, row-major).
 * Returns 0 and fills rgb, w and h on success; -1 with a human-readable reason in
 * err otherwise. The caller frees the raster. */
int k3_img_decode(const unsigned char *p, size_t n,
                  unsigned char **rgb, int *w, int *h,
                  char *err, size_t errsz);

#ifdef __cplusplus
}
#endif

#endif /* K3_IMG_H */
