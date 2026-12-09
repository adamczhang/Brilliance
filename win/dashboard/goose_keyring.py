"""Update a single key in the Windows credential used by pinned Goose."""

import ctypes
import json
import os
from contextlib import contextmanager
from ctypes import wintypes

# Goose v1.62.0, crates/goose/src/config/base.rs:32-34, 1068-1082.
# keyring-rs v3.6.3, src/windows.rs:224-274, 345-380, uses a UTF-16LE
# password, the target username.service, and enterprise persistence.
TARGET = "secrets.goose"
GENERIC = 1
PERSIST_ENTERPRISE = 3
NOT_FOUND = 1168
MAX_BLOB_BYTES = 2560


class Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME), ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.c_void_p), ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR), ("UserName", wintypes.LPWSTR),
    ]


def windows_error():
    return OSError(f"Windows Credential Manager failed ({ctypes.get_last_error()}).")


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key.")
        result[key] = value
    return result


class GooseKeyring:
    def __init__(self, target=TARGET):
        if os.name != "nt":
            raise OSError("Goose provider keys use Windows Credential Manager.")
        self.target = target
        self.credentials = ctypes.WinDLL("advapi32", use_last_error=True)
        self.credentials.CredReadW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                               ctypes.POINTER(ctypes.POINTER(Credential)))
        self.credentials.CredWriteW.argtypes = (ctypes.POINTER(Credential), wintypes.DWORD)
        self.credentials.CredFree.argtypes = (ctypes.c_void_p,)
        self.credentials.CredFree.restype = None

    @contextmanager
    def read_handle(self):
        handle = ctypes.POINTER(Credential)()
        if not self.credentials.CredReadW(self.target, GENERIC, 0, ctypes.byref(handle)):
            if ctypes.get_last_error() != NOT_FOUND:
                raise windows_error()
            yield None
            return
        try:
            yield handle.contents
        finally:
            self.credentials.CredFree(handle)

    def exists(self):
        with self.read_handle() as entry:
            return entry is not None

    def read_fields(self):
        with self.read_handle() as entry:
            if entry is None:
                return None
            try:
                raw = ctypes.string_at(entry.CredentialBlob, entry.CredentialBlobSize)
                fields = json.loads(raw.decode("utf-16-le"), object_pairs_hook=unique_fields)
                if isinstance(fields, dict):
                    return fields
            except (UnicodeError, ValueError):
                pass
            raise ValueError("The existing Goose credential is not a supported JSON object. It was left intact.")

    @contextmanager
    def lock(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.CreateMutexW(None, False, f"Local\\Brilliance.Goose.{self.target}")
        if not handle:
            raise windows_error()
        try:
            if kernel.WaitForSingleObject(handle, 3000) not in (0, 0x80):
                raise OSError("Another Brilliance window is saving a Goose credential. Try again.")
            try:
                yield
            finally:
                kernel.ReleaseMutex(handle)
        finally:
            kernel.CloseHandle(handle)

    def update(self, field, secret, *, require_new=False):
        with self.lock():
            if require_new:
                if self.exists():
                    raise ValueError("The Goose credential already exists.")
                fields = None
            else:
                fields = self.read_fields()
            if secret is None and (fields is None or field not in fields):
                return
            fields = fields or {}
            if secret is None:
                del fields[field]
            else:
                fields[field] = secret
            blob = bytearray(json.dumps(fields, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-16-le"))
            try:
                if len(blob) > MAX_BLOB_BYTES:
                    raise ValueError("The Goose credential exceeds Windows Credential Manager's size limit.")
                buffer = (ctypes.c_ubyte * len(blob)).from_buffer(blob)
                entry = Credential(Type=GENERIC, TargetName=self.target, Comment="keyring v3.6.3",
                                   CredentialBlobSize=len(blob), CredentialBlob=ctypes.addressof(buffer),
                                   Persist=PERSIST_ENTERPRISE, TargetAlias="", UserName="secrets")
                if not self.credentials.CredWriteW(ctypes.byref(entry), 0):
                    raise windows_error()
            finally:
                blob[:] = bytes(len(blob))
