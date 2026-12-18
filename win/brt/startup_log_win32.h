// Keep completed load phases in a directly redirected Windows error log.
// Flushing a pipe would wait for the reader (possibly Desktop) indefinitely.
#pragma once
#include <windows.h>
#include <cstdio>
#include <io.h>

namespace brl::brt {
inline bool flush_startup_log(std::FILE* stream = stderr) noexcept {
    const int fd = _fileno(stream);
    if (fd < 0) return false;
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (!handle || handle == INVALID_HANDLE_VALUE || GetFileType(handle) != FILE_TYPE_DISK)
        return false;
    return std::fflush(stream) == 0 && FlushFileBuffers(handle);
}
}  // namespace brl::brt
