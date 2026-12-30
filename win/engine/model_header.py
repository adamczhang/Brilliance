"""Safe .rad metadata header stream helper (low-level Windows I/O only, no Desktop state)."""

import ctypes
import os
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path


@contextmanager
def header_stream(path):
    if os.name != "nt":
        with open(path, "rb", buffering=0, opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as stream:
            yield stream, path.resolve(strict=True)
        return
    import msvcrt

    kernel = ctypes.windll.kernel32
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create("\\\\?\\" + str(path), 0x80000000, 7, None, 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise OSError("Could not open model header.")
    try:
        final_name = kernel.GetFinalPathNameByHandleW
        final_name.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
        buffer = ctypes.create_unicode_buffer(32768)
        count = final_name(handle, buffer, len(buffer), 0)
        if not 0 < count < len(buffer) or not buffer.value.startswith("\\\\?\\"):
            raise OSError("Could not identify model path.")
        final = Path(buffer.value[4:])
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        handle = None  # Ownership moved to the file descriptor.
        with os.fdopen(fd, "rb", buffering=0) as stream:
            yield stream, final
    finally:
        if handle is not None:
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel.CloseHandle(handle)
