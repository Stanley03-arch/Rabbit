/*
 * Optional loader for librabbit_gemv.so (Rust cdylib).
 * Enabled only when RABBIT_RUST_GEMV is set in the environment.
 * On failure or missing lib, callers keep using pure-C GEMV.
 */
#include "rabbit.h"
#include "../include/rabbit_rust_gemv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#define RABBIT_HAS_DLOPEN 1
#else
#define RABBIT_HAS_DLOPEN 0
#endif

static void *rust_handle;
static rabbit_rust_gemv_int4_fn rust_gemv_int4;
static int rust_tried;
static int rust_ok;

static void rabbit_rust_gemv_try_init(void) {
    if (rust_tried)
        return;
    rust_tried = 1;

    const char *env = getenv("RABBIT_RUST_GEMV");
    if (!env || !env[0] || env[0] == '0')
        return;

#if !RABBIT_HAS_DLOPEN
    fprintf(stderr, "rabbit: RABBIT_RUST_GEMV set but dlopen unavailable on this platform\n");
    return;
#else
    const char *path = getenv("RABBIT_RUST_GEMV_PATH");
    if (!path || !path[0]) {
#if defined(__APPLE__)
        path = "librabbit_gemv.dylib";
#else
        path = "librabbit_gemv.so";
#endif
    }

    rust_handle = dlopen(path, RTLD_NOW);
    if (!rust_handle) {
        fprintf(stderr, "rabbit: dlopen(%s) failed: %s\n", path, dlerror());
        return;
    }

    rabbit_rust_abi_version_fn abi =
        (rabbit_rust_abi_version_fn)dlsym(rust_handle, "rabbit_rust_abi_version");
    rust_gemv_int4 =
        (rabbit_rust_gemv_int4_fn)dlsym(rust_handle, "rabbit_rust_gemv_int4_grouped");

    if (!abi || !rust_gemv_int4) {
        fprintf(stderr, "rabbit: missing symbols in %s\n", path);
        dlclose(rust_handle);
        rust_handle = NULL;
        rust_gemv_int4 = NULL;
        return;
    }

    uint32_t v = abi();
    if (v != RABBIT_RUST_ABI_VERSION) {
        fprintf(stderr, "rabbit: Rust GEMV ABI %u != expected %u\n",
                (unsigned)v, (unsigned)RABBIT_RUST_ABI_VERSION);
        dlclose(rust_handle);
        rust_handle = NULL;
        rust_gemv_int4 = NULL;
        return;
    }

    rust_ok = 1;
    fprintf(stderr, "rabbit: using optional Rust GEMV (%s)\n", path);
#endif
}

int rabbit_rust_gemv_available(void) {
    rabbit_rust_gemv_try_init();
    return rust_ok;
}

/* Returns 1 if Rust handled the call, 0 if caller should use C. */
int rabbit_gemv_int4_grouped_rust(
    const uint8_t *W, size_t w_len,
    const float *x, float *y,
    int out_dim, int in_dim) {
    rabbit_rust_gemv_try_init();
    if (!rust_ok || !rust_gemv_int4 || out_dim <= 0 || in_dim <= 0)
        return 0;

    int rc = rust_gemv_int4(
        W, w_len,
        x, (size_t)in_dim,
        y, (size_t)out_dim,
        out_dim, in_dim);
    if (rc != RABBIT_RUST_OK) {
        fprintf(stderr, "rabbit: Rust GEMV returned %d — falling back to C\n", rc);
        return 0;
    }
    return 1;
}
