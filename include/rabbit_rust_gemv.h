/* Optional Rust GEMV ABI — used with dlopen when RABBIT_RUST_GEMV=1.
 * Default Rabbit build does not link Rust.
 */
#ifndef RABBIT_RUST_GEMV_H
#define RABBIT_RUST_GEMV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RABBIT_RUST_ABI_VERSION 1

#define RABBIT_RUST_OK           0
#define RABBIT_RUST_ERR_NULL    -1
#define RABBIT_RUST_ERR_DIM     -2
#define RABBIT_RUST_ERR_LEN     -3
#define RABBIT_RUST_ERR_OVERFLOW -4
#define RABBIT_RUST_ERR_PANIC   -5

typedef uint32_t (*rabbit_rust_abi_version_fn)(void);

typedef int (*rabbit_rust_gemv_int4_fn)(
    const uint8_t *w, size_t w_len,
    const float *x, size_t x_len,
    float *y, size_t y_len,
    int out_dim, int in_dim);

typedef int (*rabbit_rust_gemv_f32_fn)(
    const float *w, size_t w_len,
    const float *x, size_t x_len,
    float *y, size_t y_len,
    int out_dim, int in_dim);

#ifdef __cplusplus
}
#endif

#endif /* RABBIT_RUST_GEMV_H */
