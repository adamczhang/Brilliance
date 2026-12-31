// Windows only. No engine imports: the loader must never search for the engine
// by name, even if a copy is present on PATH or in the working directory.
#include <windows.h>

#include <bcrypt.h>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <iterator>
#include <string_view>

namespace {

struct Image {
    const wchar_t* name;
    const char* digest;
};

#define BRL_WIDE_(s) L##s
#define BRL_RANK_IMAGE(stem, hash) {BRL_WIDE_(#stem) L".dll", hash},
constexpr Image images[] = {
#include "rank_digests.h"
};
#undef BRL_RANK_IMAGE
#undef BRL_WIDE_
static_assert(std::size(images) == 3 &&
              std::wstring_view(images[0].name) == L"brl_engine.dll" &&
              std::wstring_view(images[1].name) == L"brl_service.dll" &&
              std::wstring_view(images[2].name) == L"brl_diagnostics.dll");

struct File {
    HANDLE handle = INVALID_HANDLE_VALUE;
    ~File() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }
};

bool matches(HANDLE file, const char* digest) {
    BCRYPT_HASH_HANDLE hash = nullptr;
    if (BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash, nullptr, 0, nullptr, 0, 0) < 0)
        return false;
    BYTE block[65536], value[32];
    DWORD count = 0;
    bool ok = false;
    while (ReadFile(file, block, sizeof block, &count, nullptr)) {
        if (!count) {
            ok = BCryptFinishHash(hash, value, sizeof value, 0) >= 0;
            break;
        }
        if (BCryptHashData(hash, block, count, 0) < 0) break;
    }
    BCryptDestroyHash(hash);
    if (!ok || std::strlen(digest) != 64) return false;
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i != sizeof value; ++i)
        if (hex[value[i] >> 4] != digest[2*i] || hex[value[i] & 15] != digest[2*i+1]) return false;
    return true;
}

int fail(const Image& image, const char* reason, DWORD error) {
    std::fprintf(stderr, "radiance: %ls beside radiance.exe: %s (Windows error %lu)\n",
                 image.name, reason, error);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    constexpr DWORD capacity = 32768;
    wchar_t path[capacity];
    const DWORD n = GetModuleFileNameW(nullptr, path, capacity);
    if (!n || n >= capacity) return fail(images[0], "cannot locate executable", GetLastError());
    auto* leaf = std::wcsrchr(path, L'\\');
    if (!leaf) return fail(images[0], "invalid executable path", ERROR_BAD_PATHNAME);
    ++leaf;

    // Verify the entire set before loading any member. Deny replacement while
    // the Windows loader resolves dependencies. The hashes pair this build's
    // outputs; independent release provenance is checked by the release kit.
    File files[std::size(images)];
    for (size_t i = 0; i < std::size(images); ++i) {
        const Image& image = images[i];
        if (leaf - path + std::wcslen(image.name) >= capacity)
            return fail(image, "invalid executable path", ERROR_BAD_PATHNAME);
        std::wcscpy(leaf, image.name);
        if (GetModuleHandleW(image.name)) return fail(image, "already loaded", ERROR_ALREADY_EXISTS);
        HANDLE h = files[i].handle = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return fail(image, "cannot open sibling", GetLastError());
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h, &info) || info.nNumberOfLinks != 1 ||
            (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)))
            return fail(image, "invalid sibling", ERROR_INVALID_DATA);
    }
    // Check the small leaves first. A partial or mixed installation must
    // fail without reading a potentially large engine unnecessarily.
    for (size_t step = 1; step <= std::size(images); ++step) {
        const auto i = step % std::size(images);
        if (!matches(files[i].handle, images[i].digest))
            return fail(images[i], "build mismatch", ERROR_INVALID_DATA);
    }

    // The engine depends on the leaves. Load each explicitly before it, so
    // imports can bind only to the verified set retained until process exit.
    HMODULE engine = nullptr;
    for (size_t step = 1; step <= std::size(images); ++step) {
        const Image& image = images[step % std::size(images)];
        std::wcscpy(leaf, image.name);
        if (GetModuleHandleW(image.name)) return fail(image, "unexpected import", ERROR_ALREADY_EXISTS);
        HMODULE module = LoadLibraryExW(path, nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) return fail(image, "cannot load sibling or its dependencies", GetLastError());
        wchar_t loaded[capacity];
        const DWORD count = GetModuleFileNameW(module, loaded, capacity);
        if (!count || count >= capacity || std::wcscmp(loaded, path) != 0 ||
            GetModuleHandleW(image.name) != module)
            return fail(image, "unexpected module", ERROR_INVALID_DLL);
        engine = module;
    }

    FARPROC entry = GetProcAddress(engine, "brl_engine_main_v1");
    MEMORY_BASIC_INFORMATION region{};
    if (!entry || !VirtualQuery(reinterpret_cast<const void*>(entry), &region, sizeof region) ||
        region.AllocationBase != engine || region.Type != MEM_IMAGE ||
        !(region.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)))
        return fail(images[0], "missing or invalid brl_engine_main_v1", ERROR_PROC_NOT_FOUND);

    // Keep the reference until process teardown. Plugin imports, callbacks and
    // exit handlers can still point into the engine after process_stop().
    using EngineMain = int (__cdecl *)(int, char**) noexcept;
    return reinterpret_cast<EngineMain>(entry)(argc, argv);
}
