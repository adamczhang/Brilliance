#include "webview.h"

#ifndef D4_NO_WEBVIEW2
#include <objbase.h>
#include <shellapi.h>
#include <wrl.h>

#include "WebView2.h"
#endif

#include <utility>

namespace app {
namespace {
std::wstring recovery(const fs::path& root) {
    return L"Windows 11's WebView2 is missing or disabled. Microsoft Edge WebView2 Runtime is required.\n\n"
           L"Install Microsoft's Evergreen Standalone Installer (x64), then reopen Brilliance Desktop.exe:\n"
           L"https://developer.microsoft.com/microsoft-edge/webview2/#download-section\n\n"
           L"For a private runtime, extract Microsoft's Windows x64 Fixed Version WebView2 Runtime "
           L"into the folder below. Put msedgewebview2.exe directly inside it, then reopen Brilliance Desktop.exe.\n\n" +
           (root / L"WebView2Runtime").wstring();
}
}

#ifdef D4_NO_WEBVIEW2
struct WebView::Impl {};

WebView::WebView(const Package& package, bool) {
    throw Error{recovery(package.root)};
}
const std::wstring& WebView::runtime() const {
    static const std::wstring missing;
    return missing;
}
void WebView::open(HWND, const std::wstring&, const fs::path&, std::function<void(std::wstring)>) {}
void WebView::on_failure(std::function<void(Failure)>) {}
void WebView::reload() {}
void WebView::resize() {}
void WebView::visible(bool) {}
void WebView::focus() {}
#else
using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;

namespace {
std::wstring error_code(HRESULT code) {
    wchar_t text[16]{};
    swprintf_s(text, L"0x%08lX", static_cast<unsigned long>(code));
    return text;
}

std::wstring version(decltype(&GetAvailableCoreWebView2BrowserVersionString) probe,
                     const wchar_t* folder) {
    LPWSTR value = nullptr;
    const HRESULT result = probe(folder, &value);
    const std::wstring detected = SUCCEEDED(result) && value ? value : L"";
    CoTaskMemFree(value);
    return detected;
}

void open_external(PWSTR uri) {
    if (uri && std::wstring_view(uri).starts_with(L"https://")) {
        ShellExecuteW(nullptr, L"open", uri, nullptr, nullptr, SW_SHOWNORMAL);
    }
}
}

struct WebView::Impl : std::enable_shared_from_this<WebView::Impl> {
    decltype(&CreateCoreWebView2EnvironmentWithOptions) create = nullptr;
    fs::path folder;
    std::wstring detected;
    ComPtr<ICoreWebView2Controller> controller;
    ComPtr<ICoreWebView2> page;
    HWND window = nullptr;
    std::wstring origin;
    std::function<void(std::wstring)> completed;
    std::function<void(Failure)> failed;

    ~Impl() {
        if (controller) controller->Close();
    }

    void complete(std::wstring error = {}) {
        if (auto notify = std::move(completed)) notify(std::move(error));
    }

    void resize() {
        if (controller) {
            RECT bounds{};
            GetClientRect(window, &bounds);
            controller->put_Bounds(bounds);
        }
    }

    HRESULT configure(ICoreWebView2Controller* new_controller) {
        controller = new_controller;
        auto code = controller->get_CoreWebView2(&page);
        if (FAILED(code)) return code;

        ComPtr<ICoreWebView2Settings> settings;
        code = page->get_Settings(&settings);
        if (FAILED(code)) return code;
        settings->put_AreHostObjectsAllowed(FALSE);
        settings->put_IsWebMessageEnabled(FALSE);

        const auto prefix = origin + L"/";
        const auto restrict_navigation = Callback<ICoreWebView2NavigationStartingEventHandler>(
            [prefix](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* event) -> HRESULT {
                LPWSTR uri = nullptr;
                event->get_Uri(&uri);
                const bool allowed = uri && std::wstring_view(uri).starts_with(prefix);
                CoTaskMemFree(uri);
                return allowed ? S_OK : event->put_Cancel(TRUE);
            });
        EventRegistrationToken token{};
        code = page->add_NavigationStarting(restrict_navigation.Get(), &token);
        if (FAILED(code)) return code;
        code = page->add_FrameNavigationStarting(restrict_navigation.Get(), &token);
        if (FAILED(code)) return code;

        const auto new_window = Callback<ICoreWebView2NewWindowRequestedEventHandler>(
            [](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* event) -> HRESULT {
                event->put_Handled(TRUE);
                BOOL user_initiated = FALSE;
                event->get_IsUserInitiated(&user_initiated);
                if (user_initiated) {
                    LPWSTR uri = nullptr;
                    event->get_Uri(&uri);
                    open_external(uri);
                    CoTaskMemFree(uri);
                }
                return S_OK;
            });
        code = page->add_NewWindowRequested(new_window.Get(), &token);
        if (FAILED(code)) return code;

        const auto navigation_completed = Callback<ICoreWebView2NavigationCompletedEventHandler>(
            [weak = weak_from_this()](ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs* event) -> HRESULT {
                if (const auto self = weak.lock()) {
                    BOOL succeeded = FALSE;
                    event->get_IsSuccess(&succeeded);
                    if (succeeded) {
                        int http_status = 0;
                        ComPtr<ICoreWebView2NavigationCompletedEventArgs2> status;
                        if (SUCCEEDED(event->QueryInterface(IID_PPV_ARGS(&status)))) {
                            status->get_HttpStatusCode(&http_status);
                        }
                        if (!http_status || http_status == 200) {
                            self->complete();
                            return S_OK;
                        }
                    }
                    self->complete(L"WebView2 could not load Brilliance Desktop.");
                }
                return S_OK;
            });
        code = page->add_NavigationCompleted(navigation_completed.Get(), &token);
        if (FAILED(code)) return code;

        // Without this the window stays open on a crashed page (or none at all) while the
        // companion keeps running. The host decides how to recover.
        const auto process_failed = Callback<ICoreWebView2ProcessFailedEventHandler>(
            [weak = weak_from_this()](ICoreWebView2*, ICoreWebView2ProcessFailedEventArgs* event) -> HRESULT {
                const auto self = weak.lock();
                if (!self || !self->failed) return S_OK;
                COREWEBVIEW2_PROCESS_FAILED_KIND kind{};
                if (FAILED(event->get_ProcessFailedKind(&kind))) return S_OK;
                switch (kind) {
                case COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED:
                    self->failed(Failure::renderer_exited);
                    break;
                case COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_UNRESPONSIVE:
                    self->failed(Failure::renderer_unresponsive);
                    break;
                case COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED:
                    self->failed(Failure::browser_exited);
                    break;
                default:
                    break;
                }
                return S_OK;
            });
        code = page->add_ProcessFailed(process_failed.Get(), &token);
        if (FAILED(code)) return code;
        controller->put_IsVisible(FALSE);
        resize();
        return page->Navigate(prefix.c_str());
    }
};

WebView::WebView(const Package& package, bool simulate_missing) : impl_(std::make_shared<Impl>()) {
    const auto loader = package.active / L"bin" / L"WebView2Loader.dll";
    // Keep the loader mapped through asynchronous WebView2 teardown.
    const HMODULE library = LoadLibraryExW(loader.c_str(), nullptr,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!library) win_error(L"Could not load " + loader.wstring());
    const auto probe = reinterpret_cast<decltype(&GetAvailableCoreWebView2BrowserVersionString)>(
        GetProcAddress(library, "GetAvailableCoreWebView2BrowserVersionString"));
    impl_->create = reinterpret_cast<decltype(impl_->create)>(
        GetProcAddress(library, "CreateCoreWebView2EnvironmentWithOptions"));
    if (!probe || !impl_->create) throw Error{L"The packaged WebView2Loader.dll is incompatible."};

    auto installed = simulate_missing ? L"" : version(probe, nullptr);
    // A browser preview channel can be returned with a suffix such as "canary".
    if (!installed.empty() && installed.find(L' ') == std::wstring::npos) {
        impl_->detected = L"evergreen " + installed;
        return;
    }
    for (const auto& folder : {package.active / L"runtime" / L"webview2", package.root / L"WebView2Runtime"}) {
        if (!file_exists(folder / L"msedgewebview2.exe")) continue;
        auto fixed = version(probe, folder.c_str());
        if (fixed.empty()) continue;
        impl_->folder = folder;
        impl_->detected = L"fixed " + fixed;
        return;
    }
    throw Error{recovery(package.root)};
}

const std::wstring& WebView::runtime() const {
    return impl_->detected;
}

void WebView::open(HWND window, const std::wstring& origin, const fs::path& profile,
                   std::function<void(std::wstring)> completed) {
    impl_->window = window;
    impl_->origin = origin;
    impl_->completed = std::move(completed);
    const auto environment = Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
        [weak = std::weak_ptr(impl_)](HRESULT code, ICoreWebView2Environment* env) -> HRESULT {
            const auto self = weak.lock();
            if (!self) return S_OK;
            if (FAILED(code) || !env) {
                self->complete(L"Could not initialize WebView2 (" + error_code(code) + L").");
                return S_OK;
            }
            const auto created = Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
                [weak](HRESULT code, ICoreWebView2Controller* controller) -> HRESULT {
                    if (const auto self = weak.lock()) {
                        if (SUCCEEDED(code) && controller) code = self->configure(controller);
                        else if (SUCCEEDED(code)) code = E_POINTER;
                        if (FAILED(code)) self->complete(L"Could not open WebView2 (" + error_code(code) + L").");
                    } else if (controller) {
                        controller->Close();
                    }
                    return S_OK;
                });
            code = env->CreateCoreWebView2Controller(self->window, created.Get());
            if (FAILED(code)) self->complete(L"Could not create the WebView2 controller (" + error_code(code) + L").");
            return S_OK;
        });
    const auto folder = impl_->folder.empty() ? nullptr : impl_->folder.c_str();
    const HRESULT code = impl_->create(folder, profile.c_str(), nullptr, environment.Get());
    if (FAILED(code)) impl_->complete(L"Could not start WebView2 (" + error_code(code) + L").");
}

void WebView::on_failure(std::function<void(Failure)> failed) { impl_->failed = std::move(failed); }

void WebView::reload() {
    if (impl_->page) impl_->page->Reload();
}

void WebView::resize() { impl_->resize(); }

void WebView::visible(bool show) {
    if (impl_->controller) impl_->controller->put_IsVisible(show);
}

void WebView::focus() {
    if (impl_->controller) impl_->controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
}
#ifdef D4_TEST_HOOKS
void WebView::test_devtools(const std::wstring& method, const std::wstring& parameters,
                            std::function<void(HRESULT, const wchar_t*)> completed) {
    const auto callback = Callback<ICoreWebView2CallDevToolsProtocolMethodCompletedHandler>(
        [completed](HRESULT code, LPCWSTR json) -> HRESULT {
            completed(code, json);
            return S_OK;
        });
    const auto code = impl_->page->CallDevToolsProtocolMethod(method.c_str(), parameters.c_str(), callback.Get());
    if (FAILED(code)) completed(code, nullptr);
}
#endif
#endif
}
