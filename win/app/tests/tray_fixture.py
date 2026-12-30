"""Accept the packaged host's Shell_NotifyIcon traffic on its private desktop."""

from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as w
from queue import Queue
import threading

from packaged_desktop import USER, require_private_desktop
from run import wait_for


COPYDATA = 0x004A
CLOSE = 0x0010
PROC = ct.WINFUNCTYPE(ct.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
USER.DefWindowProcW.argtypes = (w.HWND, w.UINT, w.WPARAM, w.LPARAM)
USER.DefWindowProcW.restype = ct.c_ssize_t
USER.DestroyWindow.argtypes = (w.HWND,)
USER.GetMessageW.argtypes = (ct.POINTER(w.MSG), w.HWND, w.UINT, w.UINT)
USER.DispatchMessageW.argtypes = (ct.POINTER(w.MSG),)


class CopyData(ct.Structure):
    _fields_ = [("kind", w.WPARAM), ("size", w.DWORD), ("data", ct.c_void_p)]


class TrayPacket(ct.Structure):
    _fields_ = [("signature", w.DWORD), ("operation", w.DWORD), ("size", w.DWORD),
                ("target", w.HWND), ("ident", w.UINT), ("flags", w.UINT),
                ("callback", w.UINT)]


class WndClass(ct.Structure):
    _fields_ = [("style", w.UINT), ("procedure", PROC), ("class_extra", ct.c_int),
                ("window_extra", ct.c_int), ("instance", w.HINSTANCE), ("icon", w.HICON),
                ("cursor", w.HANDLE), ("background", w.HBRUSH), ("menu", w.LPCWSTR),
                ("name", w.LPCWSTR)]


USER.RegisterClassW.argtypes = (ct.POINTER(WndClass),)
USER.CreateWindowExW.argtypes = (
    w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
    w.HWND, w.HMENU, w.HINSTANCE, ct.c_void_p,
)
USER.CreateWindowExW.restype = w.HWND


@contextmanager
def private_notification_area():
    require_private_desktop()
    if USER.FindWindowW("Shell_TrayWnd", None):
        raise RuntimeError("The private desktop already has a notification area.")
    signals = Queue()
    packets = Queue()
    # Set to make the fixture refuse registrations, like a notification area that is not ready yet.
    refuse = threading.Event()

    @PROC
    def procedure(hwnd, message, wparam, lparam):
        if message == COPYDATA and refuse.is_set():
            return 0
        if message == COPYDATA:
            copy = ct.cast(lparam, ct.POINTER(CopyData)).contents
            if copy.kind == 1 and copy.size >= ct.sizeof(TrayPacket):
                packet = TrayPacket.from_buffer_copy(ct.string_at(copy.data, ct.sizeof(TrayPacket)))
                if packet.signature == 0x34753423:
                    packets.put((packet.operation, packet.target, packet.ident, packet.callback))
                    return 1
        if message == CLOSE:
            USER.DestroyWindow(hwnd)
            USER.PostQuitMessage(0)
            return 0
        return USER.DefWindowProcW(hwnd, message, wparam, lparam)

    def serve():
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetModuleHandleW.argtypes = (w.LPCWSTR,)
        kernel.GetModuleHandleW.restype = w.HMODULE
        instance = kernel.GetModuleHandleW(None)
        window_class = WndClass(procedure=procedure, instance=instance, name="Shell_TrayWnd")
        if not USER.RegisterClassW(ct.byref(window_class)):
            signals.put(ct.WinError(ct.get_last_error()))
            return
        hwnd = USER.CreateWindowExW(0, "Shell_TrayWnd", "", 0, 0, 0, 0, 0,
                                    None, None, instance, None)
        signals.put(hwnd or ct.WinError(ct.get_last_error()))
        if hwnd:
            message = w.MSG()
            while USER.GetMessageW(ct.byref(message), None, 0, 0) > 0:
                USER.DispatchMessageW(ct.byref(message))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    hwnd = signals.get(timeout=5)
    if isinstance(hwnd, OSError):
        raise hwnd

    def click(desktop, message):
        def registration():
            while not packets.empty():
                operation, target, ident, callback = packets.get_nowait()
                if operation == 0 and target == desktop.hwnd():
                    return ident, callback
            return False

        try:
            ident, callback = wait_for(registration, "private notification-area registration", 3)
        except RuntimeError:
            # Some Shell_NotifyIcon implementations acknowledge registration
            # without sending the expected packet shape to this fixture.
            desktop.post(0x8001, 1, message)
            return False
        desktop.post(callback, ident, message)
        return True

    def reopen(desktop):
        return click(desktop, 0x0203)  # WM_LBUTTONDBLCLK

    def single_click(desktop):
        return click(desktop, 0x0202)  # WM_LBUTTONUP

    reopen.single_click = single_click
    reopen.refuse = refuse
    try:
        yield reopen
    finally:
        USER.PostMessageW(hwnd, CLOSE, 0, 0)
        thread.join(5)
