/* Brilliance (runtime review 2026-12-19, finding 1): copies to and from a REGISTERED VIEW, on a
 * card, through the copy kernels.
 *
 * rad_dev_map_file and rad_dev_map_shared map a file or a section and register the view with
 * hipHostRegister. On Windows the cards reach such a view at an address of their own, not at its
 * host address (measured 2026-11-17). The copy kernels (win/device/hip_copy.hip) dereference the
 * addresses they are handed, on the card, and were handed the view's host address: an address the
 * card never mapped. The backend now gives a kernel the card's address of the view plus the
 * offset, or no kernel at all (win/brt/hip_device.cpp, kernel_addr; the decision itself is
 * brt_copy_list_test's a_copy_kernel_is_never_given_the_host_address_of_a_view).
 *
 * Here, on one card, with the copy kernels on (BRILLIANCE_COPY_KERNELS=on): a small file view and
 * a small section view are read and written by rad_memcpy_async, rad_memcpy_2d_async and
 * rad_memcpy_2d_cvt_async (which has no runtime form: it is a kernel or a refusal), in both
 * directions, against device memory, pinned memory and the view itself, and every byte is checked
 * on the host, with the bytes around each destination.
 *
 * OPT-IN: runs only with BRL_VIEW_COPY_CARD_TEST=1, on the native HIP backend, with the copy
 * kernels on. It must never be run on a build without the fix: there the first copy hands a card
 * an unmapped address. Skips otherwise. */
#include "rad_test.h"

#include "rad_internal.h"
#include "device/cvt.h"
#include "device/device.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#endif

namespace {

constexpr int64_t kView = 1 << 20;        /* each view: 1 MiB */
constexpr int64_t kFileOff = 2 << 20;     /* the file view starts 2 MiB into its file */
constexpr uint8_t kGuard = 0xA5;

bool need_card() {
#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    const char* opt = std::getenv("BRL_VIEW_COPY_CARD_TEST");
    if (!opt || std::strcmp(opt, "1") != 0) {
        radtest::skip("opt-in: BRL_VIEW_COPY_CARD_TEST=1 on a build with the view-address fix");
        return false;
    }
    const char* k = std::getenv("BRILLIANCE_COPY_KERNELS");
    if (!k || std::strcmp(k, "on") != 0) {
        radtest::skip("needs BRILLIANCE_COPY_KERNELS=on, so the small copies are kernels");
        return false;
    }
    const char* name = rad::device_backend_name();
    if (!rad::device_is_host() && name && std::strcmp(name, "brt-hip") == 0) return true;
#endif
    radtest::skip("needs the native HIP backend on a card");
    return false;
}

struct Stream {
    RadStream s = nullptr;
    Stream() { rad_stream_create(&s, 0); }
    ~Stream() { if (s) rad_stream_destroy(s); }
};

template <class T> struct DevBuf {
    T* p;
    int kind;
    DevBuf(int64_t bytes, int k) : p((T*)rad_dev_alloc(bytes, k)), kind(k) {}
    ~DevBuf() { if (p) rad_dev_free(p, kind); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    operator T*() const { return p; }
};

void fill(uint8_t* p, int64_t n, uint32_t seed) {
    uint32_t x = seed | 1u;
    for (int64_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        p[i] = (uint8_t)(x >> 24);
    }
}

bool all_are(const uint8_t* p, int64_t n, uint8_t v) {
    for (int64_t i = 0; i < n; ++i)
        if (p[i] != v) return false;
    return true;
}

/* A registered view of a file or of a section, unmapped (and its file removed) on the way out. */
struct View {
    uint8_t*    p = nullptr;
    std::string path;
    const char* what = "";

    void file() {
        what = "file view";
#if defined(_WIN32)
        path = radtest::tmpdir() + "/view_copy_card_test.bin";
        const int fd = _open(path.c_str(), _O_BINARY | _O_RDWR | _O_CREAT | _O_TRUNC, _S_IREAD | _S_IWRITE);
        if (fd < 0) return;
        if (_chsize_s(fd, kFileOff + kView) == 0)
            p = (uint8_t*)rad_dev_map_file(fd, kFileOff, kView);
        _close(fd);   /* the mapping keeps the file */
#endif
    }
    void section() {
        what = "section view";
#if defined(_WIN32)
        const std::string name = "Local\\brl-view-copy-card-test-" + std::to_string(GetCurrentProcessId());
        int created = 0;
        p = (uint8_t*)rad_dev_map_shared(name.c_str(), kView, &created);
#endif
    }
    ~View() {
        if (p) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
        if (!path.empty()) std::remove(path.c_str());
    }
};

/* Said once a view: where the host and the card each reach it. A copy kernel handed the first
 * when the second differs is the fault this test is about. */
void say_addresses(const View& v) {
    void* card = rad_dev_device_ptr(v.p);
    std::fprintf(stderr, "  %s: host %p, card %p (%s)\n", v.what, (void*)v.p, card,
                 card == (void*)v.p ? "the same address" : "A DIFFERENT ADDRESS: translated for kernels");
}

/* rad_memcpy_async, n bytes: view -> device -> pinned (a kernel reads the view), device -> view
 * (a kernel writes it), view -> view, view -> pinned and pinned -> view. `a`, `b`, `c` are offsets
 * into the view, n + 128 apart at least. */
void plain(View& v, Stream& st, int64_t n, int64_t a, int64_t b, int64_t c) {
    DevBuf<uint8_t> dev(n, RAD_MEM_DEVICE), dev2(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> pin(n + 128, RAD_MEM_HOST_PINNED), src(n, RAD_MEM_HOST_PINNED);
    REQUIRE(dev && dev2 && pin && src);
    std::memset(v.p, kGuard, (size_t)kView);
    fill(v.p + a, n, 0x1001u + (uint32_t)n);
    fill(src, n, 0x2002u + (uint32_t)n);
    std::memset(pin, kGuard, (size_t)n + 128);

    /* The view read by a kernel, through device memory and straight to a pin. */
    CHECK_OK(rad_memcpy_async(dev, v.p + a, n, st.s));
    CHECK_OK(rad_memcpy_async(pin.p + 64, dev, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(pin.p + 64, v.p + a, (size_t)n), 0);
    CHECK(all_are(pin, 64, kGuard) && all_are(pin.p + 64 + n, 64, kGuard));
    std::memset(pin, kGuard, (size_t)n + 128);
    CHECK_OK(rad_memcpy_async(pin.p + 64, v.p + a, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(pin.p + 64, v.p + a, (size_t)n), 0);

    /* The view written by a kernel, from device memory and from a pin. */
    CHECK_OK(rad_memcpy_async(dev2, src, n, st.s));
    CHECK_OK(rad_memcpy_async(v.p + b, dev2, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(v.p + b, src, (size_t)n), 0);
    CHECK(all_are(v.p + b - 64, 64, kGuard) && all_are(v.p + b + n, 64, kGuard));
    std::memset(v.p + b, kGuard, (size_t)n);
    CHECK_OK(rad_memcpy_async(v.p + b, src, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(v.p + b, src, (size_t)n), 0);
    CHECK(all_are(v.p + b - 64, 64, kGuard) && all_are(v.p + b + n, 64, kGuard));

    /* Both ends in the view. */
    CHECK_OK(rad_memcpy_async(v.p + c, v.p + a, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(v.p + c, v.p + a, (size_t)n), 0);
    CHECK(all_are(v.p + c - 64, 64, kGuard) && all_are(v.p + c + n, 64, kGuard));
}

/* rad_memcpy_2d_async: rows of `w` bytes, the view at pitch `vp`, device memory at pitch `dp`. */
void pitched(View& v, Stream& st) {
    constexpr int64_t w = 1000, h = 37, vp = 1536, dp = 1024;
    const int64_t vext = (h - 1) * vp + w, dext = (h - 1) * dp + w;
    DevBuf<uint8_t> dev(dext, RAD_MEM_DEVICE);
    DevBuf<uint8_t> pin(dext, RAD_MEM_HOST_PINNED);
    REQUIRE(dev && pin);
    const int64_t a = 8192, b = a + vext + 4096;
    std::memset(v.p, kGuard, (size_t)kView);
    for (int64_t r = 0; r < h; ++r) fill(v.p + a + r * vp, w, 0x3003u + (uint32_t)r);
    std::memset(pin, kGuard, (size_t)dext);

    /* The view's rows read by a kernel into device memory, then out to a pin. */
    CHECK_OK(rad_memcpy_2d_async(dev, dp, v.p + a, vp, w, h, st.s));
    CHECK_OK(rad_memcpy_2d_async(pin, dp, dev, dp, w, h, st.s));
    /* And written back into the view, at another place and the view's pitch. */
    CHECK_OK(rad_memcpy_2d_async(v.p + b, vp, dev, dp, w, h, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    for (int64_t r = 0; r < h; ++r) {
        CHECK_EQ(std::memcmp(pin.p + r * dp, v.p + a + r * vp, (size_t)w), 0);
        CHECK_EQ(std::memcmp(v.p + b + r * vp, v.p + a + r * vp, (size_t)w), 0);
        /* Between the rows, and after the last, nothing was written. */
        if (r + 1 < h) {
            CHECK(all_are(pin.p + r * dp + w, dp - w, kGuard));
            CHECK(all_are(v.p + b + r * vp + w, vp - w, kGuard));
        }
    }
    CHECK(all_are(v.p + b - 64, 64, kGuard) && all_are(v.p + b + vext, 64, kGuard));
}

/* rad_memcpy_2d_cvt_async, which is a kernel or a refusal: f32 rows in the view narrowed onto the
 * card (the view read), device f32 narrowed into the view (the view written, narrow bytes), and
 * the view's narrow rows widened back into the view. */
void converting(View& v, Stream& st, int narrow_dtype) {
    constexpr int64_t n = 3000, h = 9;
    constexpr int64_t wide = n * 4, narrow = n * 2, wp = wide + 32, np = narrow + 16;
    const int64_t wext = (h - 1) * wp + wide, next = (h - 1) * np + narrow;
    DevBuf<uint8_t> dev_narrow(next, RAD_MEM_DEVICE), dev_wide(wext, RAD_MEM_DEVICE);
    DevBuf<uint8_t> pin(next, RAD_MEM_HOST_PINNED);
    REQUIRE(dev_narrow && dev_wide && pin);
    const int64_t a = 4096;                    /* f32 rows, written by the host */
    const int64_t b = a + wext + 4096;         /* narrow rows, written by a kernel */
    const int64_t c = b + next + 4096;         /* f32 rows, written by a kernel */
    REQUIRE(c + wext + 64 <= kView);
    std::memset(v.p, kGuard, (size_t)kView);
    std::vector<float> in((size_t)(n * h));
    uint32_t x = 0x4004u + (uint32_t)narrow_dtype;
    for (float& f : in) {
        x = x * 1664525u + 1013904223u;
        /* Finite values of every size up to a few thousand, some that do not survive narrowing. */
        f = (float)((int32_t)(x >> 8) - (1 << 23)) / 4096.0f;
    }
    for (int64_t r = 0; r < h; ++r) std::memcpy(v.p + a + r * wp, &in[(size_t)(r * n)], (size_t)wide);
    std::memset(pin, kGuard, (size_t)next);

    /* The view read by the converting kernel. */
    CHECK_OK(rad_memcpy_2d_cvt_async(dev_narrow, np, narrow_dtype, v.p + a, wp, RAD_F32, n, h, st.s));
    CHECK_OK(rad_memcpy_2d_async(pin, np, dev_narrow, np, narrow, h, st.s));
    /* The view written by it: device f32 narrowed into the view. */
    CHECK_OK(rad_memcpy_2d_async(dev_wide, wp, v.p + a, wp, wide, h, st.s));
    CHECK_OK(rad_memcpy_2d_cvt_async(v.p + b, np, narrow_dtype, dev_wide, wp, RAD_F32, n, h, st.s));
    /* Both ends in the view: its narrow rows widened into its f32 rows. */
    CHECK_OK(rad_memcpy_2d_cvt_async(v.p + c, wp, RAD_F32, v.p + b, np, narrow_dtype, n, h, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    int64_t bad_read = 0, bad_write = 0, bad_wide = 0;
    for (int64_t r = 0; r < h; ++r)
        for (int64_t i = 0; i < n; ++i) {
            const float f = in[(size_t)(r * n + i)];
            const uint16_t want = narrow_dtype == RAD_BF16 ? rad_cvt::f32_to_bf16(f)
                                                           : rad_cvt::f32_to_f16_sat(f);
            const float back = narrow_dtype == RAD_BF16 ? rad_cvt::bf16_to_f32(want)
                                                        : rad_cvt::f16_to_f32(want);
            uint16_t got_read, got_write;
            float got_wide;
            std::memcpy(&got_read, pin.p + r * np + i * 2, 2);
            std::memcpy(&got_write, v.p + b + r * np + i * 2, 2);
            std::memcpy(&got_wide, v.p + c + r * wp + i * 4, 4);
            bad_read += got_read != want;
            bad_write += got_write != want;
            bad_wide += std::memcmp(&got_wide, &back, 4) != 0;
        }
    CHECK_EQ(bad_read, (int64_t)0);
    CHECK_EQ(bad_write, (int64_t)0);
    CHECK_EQ(bad_wide, (int64_t)0);
    for (int64_t r = 0; r + 1 < h; ++r) {
        CHECK(all_are(v.p + b + r * np + narrow, np - narrow, kGuard));
        CHECK(all_are(v.p + c + r * wp + wide, wp - wide, kGuard));
    }
    CHECK(all_are(v.p + b - 64, 64, kGuard) && all_are(v.p + b + next, 64, kGuard));
    CHECK(all_are(v.p + c - 64, 64, kGuard) && all_are(v.p + c + wext, 64, kGuard));
}

void every_copy(void (View::*make)()) {
    View v;
    (v.*make)();
    if (!v.p) std::fprintf(stderr, "  %s: %s\n", v.what, rad_dev_last_error());
    REQUIRE(v.p != nullptr);
    say_addresses(v);
    Stream st;
    REQUIRE(st.s != nullptr);
    /* Aligned and whole 16-byte groups, then odd offsets and an odd length: the byte kernel. */
    plain(v, st, 128 << 10, 64 << 10, 256 << 10, 512 << 10);
    plain(v, st, 70001, 4099, 131075, 300001);
    plain(v, st, 48, 4096, 8192, 16384);
    pitched(v, st);
    converting(v, st, RAD_BF16);
    converting(v, st, RAD_F16);
}

}  /* namespace */

TEST(a_file_view_is_copied_by_kernels_at_the_cards_address) {
    if (!need_card()) return;
    every_copy(&View::file);
}

TEST(a_section_view_is_copied_by_kernels_at_the_cards_address) {
    if (!need_card()) return;
    every_copy(&View::section);
}

RAD_TEST_MAIN()
