/* Brilliance (runtime review 2026-12-18, finding 12b): the POSIX layer's mprotect over a range whose
 * pages are not all in one state (win/compat/src/compat_mman.cpp).
 *
 * An anonymous PROT_NONE mapping is reserved address space on Windows, and opening it up a piece at
 * a time leaves ranges that are part committed and part reserved. mprotect looked at the first page
 * only and treated the whole range as that page was: a range that began committed and ran on into
 * reserved pages failed with EINVAL, and PROT_NONE over pages still reserved failed too. No card,
 * no HIP, no model. */
#include "rad_test.h"
#include "os/temporary_map.h"

#include <sys/mman.h>

#include <windows.h>

#include <cerrno>
#include <cstring>

namespace {

size_t page() {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
}

struct PageState {
    DWORD state = 0, protect = 0;
};

PageState at(const void* p) {
    MEMORY_BASIC_INFORMATION mbi{};
    PageState s;
    if (VirtualQuery(p, &mbi, sizeof mbi)) {
        s.state = mbi.State;
        s.protect = mbi.Protect;
    }
    return s;
}

bool is(const void* p, DWORD state, DWORD protect) {
    const PageState s = at(p);
    return s.state == state && (state != MEM_COMMIT || s.protect == protect);
}

char* reserve(size_t pages) {
    void* p = mmap(nullptr, pages * page(), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : static_cast<char*>(p);
}

}  // namespace

TEST(mprotect_opens_a_range_that_is_part_committed_and_part_reserved) {
    const size_t pg = page();
    char* p = reserve(4);
    REQUIRE(p != nullptr);
    CHECK(is(p, MEM_RESERVE, 0));

    REQUIRE(mprotect(p, pg, PROT_READ | PROT_WRITE) == 0);
    CHECK(is(p, MEM_COMMIT, PAGE_READWRITE));
    CHECK(is(p + pg, MEM_RESERVE, 0));
    p[0] = 0x5a;

    /* Committed, then reserved: this was EINVAL. */
    errno = 0;
    CHECK_EQ(mprotect(p, 3 * pg, PROT_READ | PROT_WRITE), 0);
    CHECK_EQ(errno, 0);
    for (int i = 0; i < 3; ++i) CHECK(is(p + i * pg, MEM_COMMIT, PAGE_READWRITE));
    CHECK(is(p + 3 * pg, MEM_RESERVE, 0));
    CHECK(p[0] == 0x5a);   /* the page that was committed kept what it held */
    p[pg] = 0x11;
    p[2 * pg] = 0x22;

    /* Committed read-write, then reserved, made read-only together. */
    CHECK_EQ(mprotect(p + pg, 3 * pg, PROT_READ), 0);
    CHECK(is(p, MEM_COMMIT, PAGE_READWRITE));   /* outside the range: as it was */
    for (int i = 1; i < 4; ++i) CHECK(is(p + i * pg, MEM_COMMIT, PAGE_READONLY));
    CHECK(p[pg] == 0x11);
    CHECK(p[2 * pg] == 0x22);
    CHECK(p[3 * pg] == 0);

    /* All of it shut, and opened again with its contents. */
    CHECK_EQ(mprotect(p, 4 * pg, PROT_NONE), 0);
    for (int i = 0; i < 4; ++i) CHECK(is(p + i * pg, MEM_COMMIT, PAGE_NOACCESS));
    CHECK_EQ(mprotect(p, 4 * pg, PROT_READ | PROT_WRITE), 0);
    CHECK(p[0] == 0x5a);
    CHECK(p[2 * pg] == 0x22);

    /* munmap still takes the mapping whole, however mprotect split it. */
    CHECK_EQ(munmap(p, 4 * pg), 0);
}

TEST(mprotect_opens_a_range_that_is_part_reserved_and_then_committed) {
    const size_t pg = page();
    char* p = reserve(3);
    REQUIRE(p != nullptr);
    REQUIRE(mprotect(p + pg, pg, PROT_READ | PROT_WRITE) == 0);
    p[pg] = 0x33;
    CHECK_EQ(mprotect(p, 3 * pg, PROT_READ), 0);
    for (int i = 0; i < 3; ++i) CHECK(is(p + i * pg, MEM_COMMIT, PAGE_READONLY));
    CHECK(p[pg] == 0x33);
    CHECK(p[0] == 0);
    CHECK_EQ(munmap(p, 3 * pg), 0);
}

TEST(mprotect_none_over_reserved_pages_is_not_an_error) {
    const size_t pg = page();
    char* p = reserve(3);
    REQUIRE(p != nullptr);
    CHECK_EQ(mprotect(p, 3 * pg, PROT_NONE), 0);   /* nothing to take away; was EINVAL */
    for (int i = 0; i < 3; ++i) CHECK(is(p + i * pg, MEM_RESERVE, 0));
    REQUIRE(mprotect(p, pg, PROT_READ | PROT_WRITE) == 0);
    CHECK_EQ(mprotect(p, 3 * pg, PROT_NONE), 0);   /* one committed page shut, two left reserved */
    CHECK(is(p, MEM_COMMIT, PAGE_NOACCESS));
    CHECK(is(p + pg, MEM_RESERVE, 0));
    CHECK_EQ(mprotect(p, 0, PROT_READ | PROT_WRITE), 0);   /* an empty range changes nothing */
    CHECK(is(p, MEM_COMMIT, PAGE_NOACCESS));
    CHECK_EQ(munmap(p, 3 * pg), 0);
}

TEST(mprotect_past_the_end_of_a_mapping_is_enomem_and_changes_nothing) {
    const size_t pg = page();
    /* Two pages of a 64 KiB allocation unit: the rest of the unit is free, and stays free, since
     * no other allocation can start inside it. */
    char* p = reserve(2);
    REQUIRE(p != nullptr);
    REQUIRE(at(p + 2 * pg).state == MEM_FREE);
    errno = 0;
    CHECK_EQ(mprotect(p, 3 * pg, PROT_READ | PROT_WRITE), -1);
    CHECK_EQ(errno, ENOMEM);
    CHECK(is(p, MEM_RESERVE, 0));        /* refused before the first page was touched */
    CHECK(is(p + pg, MEM_RESERVE, 0));
    CHECK_EQ(munmap(p, 2 * pg), 0);
}

TEST(restoration_pages_are_writable_disk_backed_and_released_with_the_last_view) {
    CHECK(!rad::os::map_temporary_file(0));
    CHECK(!rad::os::map_temporary_file(SIZE_MAX));
    const size_t n = page() + 17;
    auto view = rad::os::map_temporary_file(n);
    REQUIRE(view != nullptr);
    auto* base = view.get();
    MEMORY_BASIC_INFORMATION mbi{};
    REQUIRE(VirtualQuery(base, &mbi, sizeof mbi) != 0);
    CHECK_EQ(mbi.Type, DWORD(MEM_MAPPED));
    base[0] = 7;
    base[n - 1] = 11;
    auto retained = view;
    view.reset();
    CHECK_EQ(retained.get()[0], 7);
    CHECK_EQ(retained.get()[n - 1], 11);
    retained.reset();
    CHECK_EQ(at(base).state, DWORD(MEM_FREE));
}

RAD_TEST_MAIN()
