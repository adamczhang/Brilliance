#include "common.h"
#include "companion.h"
#include "webview.h"

#include <objbase.h>
#include <shellapi.h>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <memory>
#include <utility>
#include <vector>

namespace app {
namespace {
constexpr UINT TrayMessage = WM_APP + 1;
constexpr UINT RecoverView = WM_APP + 2;
constexpr ULONGLONG RecoveryWindowMs = 120000;
constexpr size_t RecoveryLimit = 3;
constexpr UINT Background = 0x1100;
constexpr UINT OpenWindow = 0x1110;
constexpr UINT Quit = 0x1120;
constexpr UINT_PTR Poll = 1;
constexpr UINT_PTR NoticeExpiry = 2;
constexpr WORD SystemApplicationIcon = 32512;
constexpr WORD SystemArrowCursor = 32512;
constexpr WORD BrillianceIcon = 101;
constexpr int InitialWidthDip = 1120;
constexpr int InitialHeightDip = 760;
constexpr int MinWidthDip = 390;
constexpr int MinHeightDip = 520;

std::wstring instance_name(const fs::path& root) {
    auto path = root.native();
    // GetFinalPathNameByHandle normalizes aliases and preserves the on-disk name.
    // Uppercasing also handles case-insensitive spelling of the volume.
    CharUpperBuffW(path.data(), static_cast<DWORD>(path.size()));
    unsigned long long hash = 14695981039346656037ull;
    for (const wchar_t c : path) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    return L"BrillianceDashboard." + std::to_wstring(hash);
}

bool become_primary(const Handle& lock, const std::wstring& name, UINT focus_message) {
    const auto end = GetTickCount64() + 20000;
    do {
        switch (WaitForSingleObject(lock.get(), 100)) {
        case WAIT_OBJECT_0:
        case WAIT_ABANDONED:
            return true;
        case WAIT_TIMEOUT:
            break;
        default:
            win_error(L"Could not acquire the Brilliance instance lock");
        }
        if (const auto window = FindWindowW(name.c_str(), nullptr)) {
            DWORD pid = 0;
            GetWindowThreadProcessId(window, &pid);
            if (pid) AllowSetForegroundWindow(pid);
            if (PostMessageW(window, focus_message, 0, 0)) return false;
        }
    } while (GetTickCount64() < end);
    throw Error{L"Brilliance is already starting or closing. Open Brilliance Desktop.exe again in a moment."};
}

#ifdef D4_TEST_HOOKS
std::wstring test_mode() {
    wchar_t mode[32]{};
    const DWORD size = GetEnvironmentVariableW(L"BRILLIANCE_D4_TEST", mode, ARRAYSIZE(mode));
    return size && size < ARRAYSIZE(mode) ? mode : L"";
}

bool test_window_option(const std::wstring& mode, const wchar_t* name) {
    return mode == L"uat" && GetEnvironmentVariableW(name, nullptr, 0) > 1;
}
#else
std::wstring test_mode() { return {}; }
#endif

void trace(const Package& package, const std::wstring& mode, const std::wstring& message) {
#ifdef D4_TEST_HOOKS
    if (!mode.empty()) {
        std::ofstream log(package.state() / L"host-test.log", std::ios::app);
        const auto size = WideCharToMultiByte(CP_UTF8, 0, message.c_str(), -1, nullptr, 0, nullptr, nullptr);
        if (size > 1) {
            std::string utf8(size, '\0');
            WideCharToMultiByte(CP_UTF8, 0, message.c_str(), -1, utf8.data(), size, nullptr, nullptr);
            log << std::string_view(utf8.data(), size - 1) << '\n';
        }
    }
#else
    (void)package;
    (void)mode;
    (void)message;
#endif
}

class Apartment {
public:
    Apartment() {
        if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) {
            throw Error{L"Could not initialize the desktop window."};
        }
    }
    ~Apartment() { CoUninitialize(); }
};

class Window {
public:
    Window(Package package, std::wstring mode, UINT focus_message, std::wstring requested_port)
        : package_(std::move(package)), mode_(std::move(mode)), focus_message_(focus_message),
          taskbar_created_(RegisterWindowMessageW(L"TaskbarCreated")), requested_port_(std::move(requested_port)) {}

    int run(HINSTANCE instance, const std::wstring& instance_class) {
        WNDCLASSW type{};
        type.lpfnWndProc = window_proc;
        type.hInstance = instance;
        icon_ = LoadIconW(instance, MAKEINTRESOURCEW(BrillianceIcon));
        type.hIcon = icon_ ? icon_ : LoadIconW(nullptr, MAKEINTRESOURCEW(SystemApplicationIcon));
        type.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(SystemArrowCursor));
        type.hbrBackground = GetSysColorBrush(COLOR_WINDOW);
        type.lpszClassName = instance_class.c_str();
        if (!RegisterClassW(&type)) win_error(L"Could not register the desktop window");

        if (mode_ != L"instance") {
            view_ = std::make_unique<WebView>(package_, mode_ == L"missing");
            trace(package_, mode_, L"RUNTIME " + view_->runtime());
            if (mode_ == L"runtime") return 0;
        }
        HWND window = CreateWindowExW(0, type.lpszClassName, L"Brilliance Desktop",
                          WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, InitialWidthDip, InitialHeightDip,
                          nullptr, nullptr, instance, this);
        if (!window) win_error(L"Could not create the desktop window");
        place_initial_window();

        try {
            if (!SetTimer(window, Poll, 100, nullptr)) win_error(L"Could not monitor the dashboard companion");
            trace(package_, mode_, L"WINDOW " + std::to_wstring(GetCurrentProcessId()));
            if (mode_ != L"instance") companion_.start(package_, requested_port_);
        } catch (...) {
            DestroyWindow(window);
            throw;
        }

        MSG message{};
        BOOL result;
        while ((result = GetMessageW(&message, nullptr, 0, 0)) > 0) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if (result < 0) win_error(L"Could not read desktop window messages");
        return failed_ ? 1 : 0;
    }

    unsigned reopen_port() const { return reopen_ && !failed_ ? port_ : 0; }

private:
    static LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
        if (message == WM_NCCREATE) {
            const auto creation = reinterpret_cast<const CREATESTRUCTW*>(lparam);
            const auto self = static_cast<Window*>(creation->lpCreateParams);
            self->window_ = window;
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            return DefWindowProcW(window, message, wparam, lparam);
        }
        auto self = reinterpret_cast<Window*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (!self) return DefWindowProcW(window, message, wparam, lparam);
        try {
            return self->handle(message, wparam, lparam);
        } catch (const Error& error) {
            self->fault(error.message);
            return 0;
        }
    }

    LRESULT handle(UINT message, WPARAM wparam, LPARAM lparam) {
        if (message == focus_message_) {
            trace(package_, mode_, L"FOCUS");
            activate();
            return 0;
        }
        if (taskbar_created_ && message == taskbar_created_) {
            tray_ = false;
            finish_notice();
            if (background_) {
                if (!add_tray()) {
                    // Turn the setting off through the setter, so the saved tray-enabled marker
                    // (what the next launch and Settings read) matches the running window.
                    set_background(false);
                    trace(package_, mode_, L"TRAY_LOST");
                    activate();
                    notify(L"Windows restarted the taskbar, and Brilliance could not add its notification-area "
                           L"icon again. Keep running when closed is now off.");
                }
            }
            return 0;
        }

        switch (message) {
        case WM_CREATE:
            AppendMenuW(GetSystemMenu(window_, FALSE), MF_SEPARATOR, 0, nullptr);
            AppendMenuW(GetSystemMenu(window_, FALSE), MF_STRING, Background, L"Keep running when closed");
            if (file_exists(package_.state() / L"tray-enabled")) set_background(true);
            return 0;
        case WM_GETMINMAXINFO: {
            const auto size = reinterpret_cast<MINMAXINFO*>(lparam);
            // A high DPI minimum must never override the work-area clamp in SetWindowPos.
            const auto dpi = window_ ? GetDpiForWindow(window_) : 0;
            size->ptMinTrackSize.x = MulDiv(MinWidthDip, dpi ? dpi : USER_DEFAULT_SCREEN_DPI, USER_DEFAULT_SCREEN_DPI);
            size->ptMinTrackSize.y = MulDiv(MinHeightDip, dpi ? dpi : USER_DEFAULT_SCREEN_DPI, USER_DEFAULT_SCREEN_DPI);
            RECT work{};
            if (window_ && work_area(MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST), work)) {
                size->ptMinTrackSize.x = std::min(size->ptMinTrackSize.x, work.right - work.left);
                size->ptMinTrackSize.y = std::min(size->ptMinTrackSize.y, work.bottom - work.top);
            }
            return 0;
        }
        case WM_SIZE:
            if (view_) view_->resize();
            return 0;
        case WM_EXITSIZEMOVE:
            save_bounds();
            return 0;
        case WM_SETFOCUS:
            if (loaded_ && !closing_) view_->focus();
            return 0;
        case WM_DPICHANGED: {
            if (placing_initial_window_) return 0;
            const auto bounds = reinterpret_cast<const RECT*>(lparam);
            SetWindowPos(window_, nullptr, bounds->left, bounds->top, bounds->right - bounds->left,
                         bounds->bottom - bounds->top, SWP_NOZORDER | SWP_NOACTIVATE);
            return 0;
        }
        case WM_PAINT:
            paint();
            return 0;
        case WM_TIMER:
            // MessageBoxW runs a nested message loop. Leave companion events
            // queued until the dialog has finished using its owner window.
            if (wparam == Poll && !prompt_open_) poll();
            if (wparam == NoticeExpiry) finish_notice();
            return 0;
        case WM_CLOSE:
            save_bounds();
            if (background_ && loaded_ && !closing_ && !quit_failed_) {
                view_->visible(false);
                ShowWindow(window_, SW_HIDE);
            } else {
                request_quit();
            }
            return 0;
        case WM_SYSCOMMAND:
            if ((wparam & 0xFFF0) == Background) {
                toggle_background();
                return 0;
            }
            break;
        case WM_COMMAND:
            if (LOWORD(wparam) == OpenWindow) activate();
            if (LOWORD(wparam) == Quit) request_quit();
            return 0;
        case RecoverView:
            recover_view(static_cast<WebView::Failure>(wparam));
            return 0;
        case TrayMessage:
            if (lparam == NIN_BALLOONUSERCLICK && !notice_version_.empty() && !closing_) {
                const auto url = L"https://github.com/adamczhang/Brilliance/releases/tag/v" + notice_version_;
                finish_notice();
#ifdef D4_TEST_HOOKS
                if (!mode_.empty()) {
                    trace(package_, mode_, L"RELEASE_NOTES " + url);
                    return 0;
                }
#endif
                ShellExecuteW(window_, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            }
            if (lparam == NIN_BALLOONHIDE || lparam == NIN_BALLOONTIMEOUT) finish_notice();
            if (lparam == WM_LBUTTONDBLCLK) activate();
            if (lparam == WM_RBUTTONUP) tray_menu();
            return 0;
        case WM_DESTROY:
            save_bounds();
            remove_tray();
            view_.reset();
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(window_, message, wparam, lparam);
    }

    void paint() {
        PAINTSTRUCT paint{};
        const auto dc = BeginPaint(window_, &paint);
        RECT area{};
        GetClientRect(window_, &area);
        SelectObject(dc, GetStockObject(DEFAULT_GUI_FONT));
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, GetSysColor(COLOR_WINDOWTEXT));
        DrawTextW(dc, status_.c_str(), -1, &area, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        EndPaint(window_, &paint);
    }

    void activate() {
        if ((!mode_.empty() && mode_ != L"uat") || (!ready_ && !failed_)) return;
        ShowWindow(window_, IsIconic(window_) ? SW_RESTORE : SW_SHOW);
        if (!SetForegroundWindow(window_)) FlashWindow(window_, TRUE);
        if (view_ && loaded_ && !closing_) {
            view_->visible(true);
            view_->focus();
        }
    }

    bool add_tray() {
        if (tray_) return true;
        auto icon = tray_data();
        icon.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        icon.uCallbackMessage = TrayMessage;
        icon.hIcon = icon_ ? icon_ : LoadIconW(nullptr, MAKEINTRESOURCEW(SystemApplicationIcon));
        wcscpy_s(icon.szTip, L"Brilliance Desktop");
        tray_ = Shell_NotifyIconW(NIM_ADD, &icon) != FALSE;
        return tray_;
    }

    NOTIFYICONDATAW tray_data() {
        NOTIFYICONDATAW icon{};
        icon.cbSize = sizeof(icon);
        icon.hWnd = window_;
        icon.uID = 1;
        return icon;
    }

    void remove_tray() {
        if (!tray_) return;
        auto icon = tray_data();
        Shell_NotifyIconW(NIM_DELETE, &icon);
        tray_ = false;
    }

    void finish_notice() {
        KillTimer(window_, NoticeExpiry);
        notice_version_.clear();
        if (!background_) remove_tray();
    }

    bool show_update(std::string_view version) {
        // Only a version crosses the pipe. Build the release URL here, never
        // launch an arbitrary URL or command supplied by the update feed.
        if (closing_ || failed_ || !notice_version_.empty() || version.empty() || version.size() > 64 ||
            version.front() < '0' || version.front() > '9' ||
            version.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-")
                != std::string_view::npos) return false;
        if (!add_tray()) return false;
        notice_version_.assign(version.begin(), version.end());
        auto icon = tray_data();
        icon.uFlags = NIF_INFO;
        icon.dwInfoFlags = NIIF_INFO | NIIF_RESPECT_QUIET_TIME | NIIF_NOSOUND;
        wcscpy_s(icon.szInfoTitle, L"Brilliance update available");
        const auto text = L"Brilliance " + notice_version_ + L" is available. Click to read the release notes.";
        wcscpy_s(icon.szInfo, text.c_str());
        // Windows may suppress a notification or omit its dismissal callback.
        if (!SetTimer(window_, NoticeExpiry, 120000, nullptr) || !Shell_NotifyIconW(NIM_MODIFY, &icon)) {
            finish_notice();
            return false;
        }
        return true;
    }

    void toggle_background() {
        if (closing_) return;
        set_background(!background_);
    }

    void set_background(bool enabled, bool native_feedback = true) {
        if (enabled == background_) return;
        const auto preference = package_.state() / L"tray-enabled";
        if (!enabled) {
            finish_notice();
            remove_tray();
            background_ = false;
        } else {
            background_ = add_tray();
            if (!background_ && native_feedback) {
                notify(L"Could not add Brilliance to the notification area.");
            }
        }
        std::error_code error;
        if (background_) {
            std::ofstream saved(preference, std::ios::binary | std::ios::trunc);
        } else {
            fs::remove(preference, error);
        }
        CheckMenuItem(GetSystemMenu(window_, FALSE), Background,
                      MF_BYCOMMAND | (background_ ? MF_CHECKED : MF_UNCHECKED));
    }

    bool read_saved_bounds(RECT& saved) const {
        std::ifstream data(package_.state() / L"window-bounds.txt");
        if (!(data >> saved.left >> saved.top >> saved.right >> saved.bottom)) return false;
        const auto width = static_cast<long long>(saved.right) - saved.left;
        const auto height = static_cast<long long>(saved.bottom) - saved.top;
        return width >= 390 && height >= 520 && width <= 32000 && height <= 32000;
    }

    bool work_area(HMONITOR monitor, RECT& work) const {
        MONITORINFO info{};
        info.cbSize = sizeof(info);
        if (!GetMonitorInfoW(monitor, &info)) return false;
        work = info.rcWork;
#ifdef D4_TEST_HOOKS
        if (test_window_option(mode_, L"BRILLIANCE_D4_TEST_SMALL_WORK_AREA")) {
            work.right = std::min(work.right, work.left + 1500);
            work.bottom = std::min(work.bottom, work.top + 1000);
        }
#endif
        return work.right > work.left && work.bottom > work.top;
    }

    void place_initial_window() {
        RECT bounds{};
        const bool restored = read_saved_bounds(bounds);
        if (!restored && !GetWindowRect(window_, &bounds)) return;
        const auto monitor = restored ? MonitorFromRect(&bounds, MONITOR_DEFAULTTONEAREST) :
                                        MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST);
        RECT work{};
        if (!work_area(monitor, work)) return;
        const auto window_dpi = GetDpiForWindow(window_);
        const auto dpi = window_dpi ? window_dpi : USER_DEFAULT_SCREEN_DPI;
        const LONG width = restored
            ? std::max<LONG>(bounds.right - bounds.left, MulDiv(MinWidthDip, dpi, USER_DEFAULT_SCREEN_DPI))
            : MulDiv(InitialWidthDip, dpi, USER_DEFAULT_SCREEN_DPI);
        const LONG height = restored
            ? std::max<LONG>(bounds.bottom - bounds.top, MulDiv(MinHeightDip, dpi, USER_DEFAULT_SCREEN_DPI))
            : MulDiv(InitialHeightDip, dpi, USER_DEFAULT_SCREEN_DPI);
        const auto w = std::min(width, work.right - work.left);
        const auto h = std::min(height, work.bottom - work.top);
        // Saved bounds are physical pixels for the destination monitor. Moving
        // there can synchronously send WM_DPICHANGED with a different size.
        placing_initial_window_ = true;
        SetWindowPos(window_, nullptr, std::clamp(bounds.left, work.left, work.right - w),
                     std::clamp(bounds.top, work.top, work.bottom - h), w, h, SWP_NOZORDER | SWP_NOACTIVATE);
        placing_initial_window_ = false;
    }

    void save_bounds() {
        if (!loaded_ || !IsWindowVisible(window_) || IsIconic(window_) || IsZoomed(window_)) return;
        RECT bounds{};
        if (!GetWindowRect(window_, &bounds)) return;
        std::ofstream file(package_.state() / L"window-bounds.txt", std::ios::trunc);
        file << bounds.left << ' ' << bounds.top << ' ' << bounds.right << ' ' << bounds.bottom << '\n';
    }

    void tray_menu() {
        const auto menu = CreatePopupMenu();
        if (!menu) return;
        AppendMenuW(menu, MF_STRING, OpenWindow, L"Open Brilliance Desktop");
        AppendMenuW(menu, MF_STRING, Quit, L"Quit Brilliance Desktop");
        POINT point{};
        GetCursorPos(&point);
        SetForegroundWindow(window_);
        const auto action = TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                                            point.x, point.y, 0, window_, nullptr);
        DestroyMenu(menu);
        PostMessageW(window_, WM_NULL, 0, 0);
        if (action) PostMessageW(window_, WM_COMMAND, action, 0);
    }

    void status(std::wstring text) {
        status_ = std::move(text);
        InvalidateRect(window_, nullptr, TRUE);
    }

    void notify(const std::wstring& error) {
        auto detail = error + L"\n\nDashboard log:\n" + (package_.state() / L"companion.log").wstring();
        trace(package_, mode_, L"ERROR " + detail);
        if (mode_.empty() && !prompt_open_) {
            prompt_open_ = true;
            show_error(window_, detail);
            prompt_open_ = false;
        }
    }

    void request_quit() {
        if (closing_) return;
        if (!companion_.started()) {
            DestroyWindow(window_);
            return;
        }
        closing_ = true;
        quit_failed_ = false;
        if (view_) view_->visible(false);
        status(L"Closing Brilliance. Waiting for active work to finish...");
        send_quit(false);
    }

    void send_quit(bool cancel_download) {
        try {
            companion_.quit(cancel_download);
        } catch (const Error& error) {
            closing_ = false;
            activate();
            notify(error.message + L"\nBrilliance is still running. Close the window to retry.");
        }
    }

    void confirm_download_quit() {
        prompt_open_ = true;
        activate();
        const int choice = MessageBoxW(window_,
            L"Cancel the download and close Brilliance? The partial files can resume next time.",
            L"Brilliance Desktop", MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2);
        prompt_open_ = false;
        if (choice == IDYES) {
            send_quit(true);
        } else {
            closing_ = false;
            activate();
        }
    }

    void fault(const std::wstring& error) {
        if (failed_) return;
        failed_ = true;
        activate();
        request_quit();
        notify(error);
    }

    void ready(std::string_view number) {
        unsigned port = 0;
        const auto parsed = std::from_chars(number.data(), number.data() + number.size(), port);
        if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() || !port || port > 65535 || ready_) {
            fault(L"The dashboard companion reported an invalid address.");
            return;
        }
        ready_ = true;
        port_ = port;
        trace(package_, mode_, L"READY " + std::to_wstring(port));
        if (closing_) return;
        if (mode_.empty() || mode_ == L"uat") ShowWindow(window_, SW_SHOWNORMAL);
        open_view();
    }

    void open_view() {
        const auto window = window_;
        view_->on_failure([window](WebView::Failure kind) {
            // Recover outside WebView2's event callback: recovery can destroy the view.
            PostMessageW(window, RecoverView, static_cast<WPARAM>(kind), 0);
        });
        view_->open(window_, L"http://127.0.0.1:" + std::to_wstring(port_), package_.state() / L"webview2",
            [this](std::wstring error) {
                if (closing_) return;
                if (!error.empty()) {
                    fault(error);
                    return;
                }
                loaded_ = true;
                trace(package_, mode_, L"NAVIGATED");
                if (mode_ == L"smoke") request_quit();
                else if (IsWindowVisible(window_)) {
                    view_->visible(true);
                    if (GetForegroundWindow() == window_) view_->focus();
                }
            });
    }

    // A WebView2 renderer or browser process stopped after the page had loaded. The companion and
    // any running model are unaffected, so restore the page instead of leaving a dead window.
    void recover_view(WebView::Failure kind) {
        if (closing_ || failed_ || view_failed_ || !view_ || !loaded_) return;
        const wchar_t* name = kind == WebView::Failure::renderer_exited ? L"renderer-exited" :
                              kind == WebView::Failure::renderer_unresponsive ? L"renderer-unresponsive" :
                                                                                L"browser-exited";
        trace(package_, mode_, std::wstring(L"WEBVIEW_FAILED ") + name);
        const auto now = GetTickCount64();
        std::erase_if(recoveries_, [now](ULONGLONG at) { return now - at > RecoveryWindowMs; });
        if (recoveries_.size() >= RecoveryLimit) {
            // Stop retrying. Closing the window now quits (cooperatively) instead of hiding it.
            view_failed_ = true;
            loaded_ = false;
            view_->visible(false);
            trace(package_, mode_, L"WEBVIEW_GAVE_UP");
            status(L"The Brilliance page stopped working. Close this window, then open Brilliance Desktop again.");
            activate();
            notify(L"The Brilliance page stopped working three times in two minutes. Close the window to quit "
                   L"Brilliance cooperatively, then open Brilliance Desktop again.");
            return;
        }
        recoveries_.push_back(now);
        if (kind != WebView::Failure::browser_exited) {
            trace(package_, mode_, L"WEBVIEW_RELOAD");
            view_->reload();
            return;
        }
        // The browser process took the controller with it. Start a new WebView on the same companion.
        trace(package_, mode_, L"WEBVIEW_REOPEN");
        loaded_ = false;
        status(L"Reopening the Brilliance page...");
        view_.reset();
        view_ = std::make_unique<WebView>(package_, false);
        started_ = GetTickCount64();
        open_view();
    }

    void drain_failed(bool benchmark = false) {
        closing_ = false;
        quit_failed_ = true;
#ifdef D4_TEST_HOOKS
        // The smoke fixture has no Explorer tray on its isolated desktop.
        // Exercise a retry as if the first Quit came from the tray menu.
        if (mode_ == L"smoke") background_ = true;
#endif
        trace(package_, mode_, L"DRAIN_FAILED");
        activate();
        if (benchmark) {
            status(L"BetterBench is still running.");
            notify(L"BetterBench is still running. You can quit Brilliance after the run finishes.");
            return;
        }
        status(L"Brilliance could not finish shutting down. Close the window to retry.");
        notify(L"Brilliance could not finish shutting down. Review the dashboard log and close again to retry.");
    }

#if defined(D4_TEST_HOOKS) && !defined(D4_NO_WEBVIEW2)
    void poll_test_devtools() {
        const auto state = package_.state();
        const auto request = state / L"uat-devtools-request";
        std::ifstream file(request, std::ios::binary);
        if (!file) return;
        std::string method;
        std::string params;
        std::getline(file, method);
        std::getline(file, params);
        file.close();
        std::error_code error;
        if (!fs::remove(request, error)) return;
        const auto write_result = [state](HRESULT code, const wchar_t* json) {
            const auto temporary = state / L"uat-devtools-temp";
            const auto result = state / L"uat-devtools-result";
            std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
            if (SUCCEEDED(code) && json) {
                const auto size = WideCharToMultiByte(CP_UTF8, 0, json, -1, nullptr, 0, nullptr, nullptr);
                if (size > 0) {
                    std::string text(size, '\0');
                    WideCharToMultiByte(CP_UTF8, 0, json, -1, text.data(), size, nullptr, nullptr);
                    output.write(text.data(), size - 1);
                }
            } else {
                output << "{\"uatError\":" << code << '}';
            }
            output.close();
            MoveFileExW(temporary.c_str(), result.c_str(), MOVEFILE_REPLACE_EXISTING);
        };
        if (method.empty() || method.size() > 80 || params.size() > (1u << 20)) {
            write_result(E_INVALIDARG, nullptr);
            return;
        }
        // Test clients write ASCII JSON (escaped Unicode) in one complete file.
        view_->test_devtools(std::wstring(method.begin(), method.end()),
                             std::wstring(params.begin(), params.end()), write_result);
    }
#endif

    void poll() {
#if defined(D4_TEST_HOOKS) && !defined(D4_NO_WEBVIEW2)
        if (mode_ == L"uat" && loaded_ && !closing_) poll_test_devtools();
#endif
        if (mode_ == L"instance" && GetTickCount64() - started_ > 30000) {
            DestroyWindow(window_);
            return;
        }
        if (!companion_.started()) return;

        for (const auto& message : companion_.messages()) {
            if (message.starts_with("READY ") && !failed_) ready(std::string_view(message).substr(6));
            else if (message == "DRAIN_FAILED" && closing_) drain_failed();
            else if (message == "BENCHMARK_RUNNING" && closing_) drain_failed(true);
            else if (message == "CONFIRM_DOWNLOAD_CANCEL" && closing_) confirm_download_quit();
            else if (message.starts_with("TRAY 1 ") || message.starts_with("TRAY 0 ")) {
                if (!closing_) set_background(message[5] == '1', false);
                companion_.send("TRAY_RESULT " + message.substr(7) + (background_ ? " 1\n" : " 0\n"));
            }
            else if (message.starts_with("UPDATE ")) {
                const auto split = message.find(' ', 7);
                if (split == std::string::npos || message.size() - split != 17 ||
                    message.find_first_not_of("0123456789abcdef", split + 1) != std::string::npos) continue;
                const bool accepted = show_update(std::string_view(message).substr(7, split - 7));
                companion_.send("TRAY_RESULT " + message.substr(split + 1) + (accepted ? " 1\n" : " 0\n"));
            }
            else if (message == "REOPEN" && ready_ && !failed_) {
                reopen_ = true;
                closing_ = true;  // The companion has drained and is now exiting on its own.
                view_->visible(false);
                status(L"Reopening Brilliance...");
            }
        }
        if (companion_.exited()) {
            KillTimer(window_, Poll);
            const auto code = companion_.exit_code();
            trace(package_, mode_, L"EXIT " + std::to_wstring(code));
            if (!failed_ && (code || !closing_ || quit_failed_)) {
                failed_ = true;
                if (code == 0xC0000106u) {  // STATUS_NAME_TOO_LONG during private runtime startup
                    notify(package_.path_remedy());
                } else {
                    notify(L"The dashboard companion exited unexpectedly.");
                }
            }
            DestroyWindow(window_);
        } else if (!loaded_ && !closing_ && !quit_failed_ && !view_failed_ && GetTickCount64() - started_ > 45000) {
            fault(L"Brilliance Desktop did not finish starting.");
        }
    }

    Package package_;
    std::wstring mode_;
    UINT focus_message_;
    UINT taskbar_created_;
    std::wstring requested_port_;
    unsigned port_ = 0;
    HWND window_ = nullptr;
    std::unique_ptr<WebView> view_;
    Companion companion_;
    ULONGLONG started_ = GetTickCount64();
    std::wstring status_ = L"Starting Brilliance...";
    bool tray_ = false;
    std::wstring notice_version_;
    HICON icon_ = nullptr;
    bool background_ = false;
    bool ready_ = false;
    bool loaded_ = false;
    bool closing_ = false;
    bool prompt_open_ = false;
    bool failed_ = false;
    bool quit_failed_ = false;
    bool reopen_ = false;
    bool view_failed_ = false;
    bool placing_initial_window_ = false;
    std::vector<ULONGLONG> recoveries_;
};
}
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    using namespace app;
    Package package;
    const auto mode = test_mode();
    try {
#ifdef D4_TEST_HOOKS
        if (test_window_option(mode, L"BRILLIANCE_D4_TEST_DPI96") &&
            !SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_UNAWARE)) {
            win_error(L"Could not simulate 96 DPI for the desktop test.");
        }
#endif
        const auto args = arguments();
        if ((args.size() != 2 && (args.size() != 4 || args[2] != L"--reopen-port"))
                || args[0] != L"--install-root") {
            throw Error{L"Open Brilliance Desktop.exe at the top of the extracted folder."};
        }
        // The bootstrap resolved the version before it started us. Keep that version pinned for
        // this session even if an updater changes the junction.
        package = {real_directory(args[1]), real_directory(executable_path().parent_path()).parent_path()};
        package.check_path_length();
        std::error_code error;
        fs::create_directories(package.state(), error);
        if (error) throw Error{L"Brilliance needs a writable folder for its data:\n" + package.state().wstring()};

        const auto name = instance_name(package.root);
        const auto focus_message = RegisterWindowMessageW((name + L".Focus").c_str());
        if (!focus_message) win_error(L"Could not register desktop focus");
        Handle lock(CreateMutexW(nullptr, FALSE, (L"Local\\" + name).c_str()));
        if (!lock) win_error(L"Could not create the Brilliance instance lock");
        if (!become_primary(lock, name, focus_message)) return 0;

        const Apartment apartment;
        int result;
        unsigned reopen_port;
        {
            Window window(package, mode, focus_message, args.size() == 4 ? args[3] : L"0");
            result = window.run(instance, name);
            reopen_port = window.reopen_port();
        }
        ReleaseMutex(lock.get());
        if (reopen_port) {
            try {
                launch(package.root / L"Brilliance Desktop.exe", package.root, {L"--reopen-port", std::to_wstring(reopen_port)});
            } catch (const Error& error) {
                throw Error{error.message + L"\n\nTo open the updated version, run:\n"
                            + (package.root / L"Brilliance Desktop.exe").wstring()};
            }
        }
        return result;
    } catch (const Error& error) {
        if (!mode.empty()) {
            if (!package.root.empty()) trace(package, mode, L"ERROR " + error.message);
            return 1;
        }
        return show_error(nullptr, error.message);
    }
}
