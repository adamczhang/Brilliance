#include "webview.h"

#ifndef D4_NO_WEBVIEW2
#include <objbase.h>
#include <shellapi.h>
#include <wrl.h>

#include "WebView2.h"
#endif

#include <algorithm>
#include <iterator>
#include <sstream>
#include <utility>

namespace app {
namespace {
std::wstring recovery(const fs::path& root) {
    return L"Brilliance Desktop could not find a usable Microsoft Edge WebView2 Runtime.\n\n"
           L"Run Microsoft's Evergreen Standalone Installer (x64), then reopen Brilliance Desktop.exe.\n"
           L"https://developer.microsoft.com/microsoft-edge/webview2/#download-section\n\n"
           L"For a private runtime, extract the entire Windows x64 Fixed Version package from the same page. "
           L"Keep its subfolders intact, with msedgewebview2.exe directly in the folder below. "
           L"Then reopen Brilliance Desktop.exe.\n\n" +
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
void WebView::open(HWND, const std::wstring&, const std::wstring&, const fs::path&, std::function<void(std::wstring)>) {}
void WebView::on_failure(std::function<void(Failure)>) {}
void WebView::reload() {}
void WebView::resize() {}
void WebView::visible(bool) {}
void WebView::focus() {}
#else
using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;

namespace {
// WebView2 reads these independently of its DevTools UI setting. Rebuild the
// argument list from known switches before loading the SDK or starting Python.
// Private UAT uses the hooks-only file bridge and needs no debugger listener.
void restrict_browser_environment() {
    constexpr auto arguments = L"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS";
    std::wstring buffer(32768, L'\0');
    const auto length = GetEnvironmentVariableW(arguments, buffer.data(), static_cast<DWORD>(buffer.size()));
    std::wstring allowed;
    if (length && length < buffer.size()) {
        buffer.resize(length);
        std::wistringstream input(std::move(buffer));
        for (std::wstring flag; input >> flag;) {
            if (flag == L"--disable-gpu" || flag == L"--disable-gpu-compositing" ||
                flag == L"--force-renderer-accessibility") {
                if (!allowed.empty()) allowed += L' ';
                allowed += flag;
            }
        }
    }
    for (const auto name : {arguments, L"WEBVIEW2_PIPE_FOR_SCRIPT_DEBUGGER", L"WEBVIEW2_WAIT_FOR_SCRIPT_DEBUGGER"}) {
        if (!SetEnvironmentVariableW(name, nullptr) && GetLastError() != ERROR_ENVVAR_NOT_FOUND) {
            win_error(L"Could not clear WebView2 debugging options");
        }
    }
    if (!allowed.empty() && !SetEnvironmentVariableW(arguments, allowed.c_str())) {
        win_error(L"Could not set WebView2 rendering options");
    }
}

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
    // The loader can report a browser preview channel (e.g. "... canary").
    // Apply the same checks to Evergreen and both Fixed Version locations.
    if (detected == L"0.0.0.0" || detected.find_first_not_of(L"0123456789.") != std::wstring::npos) return {};
    return detected;
}

void open_external(PWSTR uri) {
    if (uri && std::wstring_view(uri).starts_with(L"https://")) {
        ShellExecuteW(nullptr, L"open", uri, nullptr, nullptr, SW_SHOWNORMAL);
    }
}

// Keep editing, clipboard, selection and save commands; drop browser chrome.
constexpr const wchar_t* AllowedContextItems[] = {
    L"undo", L"redo", L"cut", L"copy", L"paste", L"selectAll",
    L"spellCheck", L"saveAs", L"copyLink", L"copyImage", L"copyImageLink"
};

bool allowed_context_item(ICoreWebView2ContextMenuItem* item) {
    LPWSTR name = nullptr;
    if (FAILED(item->get_Name(&name)) || !name) return false;
    const std::wstring_view value(name);
    const bool allowed = std::any_of(std::begin(AllowedContextItems), std::end(AllowedContextItems),
                                     [value](const wchar_t* candidate) { return value == candidate; });
    CoTaskMemFree(name);
    return allowed;
}

void filter_context_items(ICoreWebView2ContextMenuItemCollection* items) {
    UINT count = 0;
    if (FAILED(items->get_Count(&count))) return;
    for (UINT index = count; index > 0; --index) {
        ComPtr<ICoreWebView2ContextMenuItem> item;
        if (FAILED(items->GetValueAtIndex(index - 1, &item))) continue;
        COREWEBVIEW2_CONTEXT_MENU_ITEM_KIND kind{};
        if (FAILED(item->get_Kind(&kind))) continue;
        if (kind == COREWEBVIEW2_CONTEXT_MENU_ITEM_KIND_SEPARATOR) continue;
        bool keep = allowed_context_item(item.Get());
        if (keep && kind == COREWEBVIEW2_CONTEXT_MENU_ITEM_KIND_SUBMENU) {
            ComPtr<ICoreWebView2ContextMenuItemCollection> children;
            if (SUCCEEDED(item->get_Children(&children)) && children) {
                filter_context_items(children.Get());
                UINT child_count = 0;
                if (SUCCEEDED(children->get_Count(&child_count)) && child_count == 0) keep = false;
            }
        }
        if (!keep) items->RemoveValueAtIndex(index - 1);
    }
    // Remove leading, trailing and consecutive separators left behind by pruning.
    if (FAILED(items->get_Count(&count))) return;
    bool previous_separator = true;
    for (UINT index = count; index > 0; --index) {
        ComPtr<ICoreWebView2ContextMenuItem> item;
        if (FAILED(items->GetValueAtIndex(index - 1, &item))) continue;
        COREWEBVIEW2_CONTEXT_MENU_ITEM_KIND kind{};
        if (FAILED(item->get_Kind(&kind))) continue;
        const bool separator = kind == COREWEBVIEW2_CONTEXT_MENU_ITEM_KIND_SEPARATOR;
        if (separator && previous_separator) items->RemoveValueAtIndex(index - 1);
        previous_separator = separator;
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
    std::wstring origin, session;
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
        code = settings->put_AreDevToolsEnabled(FALSE);
        if (FAILED(code)) return code;
        ComPtr<ICoreWebView2Settings3> settings3;
        code = settings.As(&settings3);
        if (FAILED(code)) return code;
        code = settings3->put_AreBrowserAcceleratorKeysEnabled(FALSE);
        if (FAILED(code)) return code;
        code = settings->put_AreHostObjectsAllowed(FALSE);
        if (FAILED(code)) return code;
        code = settings->put_IsWebMessageEnabled(FALSE);
        if (FAILED(code)) return code;
        settings->put_IsStatusBarEnabled(FALSE);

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
        // Inject only for the exact companion origin and fetches with our existing marker.
        // Keep both the filter and the independent, slash-delimited URI check.
        const auto api = prefix + L"api/";
        code = page->AddWebResourceRequestedFilter((api + L"*").c_str(), COREWEBVIEW2_WEB_RESOURCE_CONTEXT_ALL);
        if (FAILED(code)) return code;
        const auto authorize = Callback<ICoreWebView2WebResourceRequestedEventHandler>(
            [api, credential = L"Bearer " + session](ICoreWebView2*, ICoreWebView2WebResourceRequestedEventArgs* e) -> HRESULT {
                ComPtr<ICoreWebView2WebResourceRequest> req;
                ComPtr<ICoreWebView2HttpRequestHeaders> headers;
                LPWSTR uri = nullptr;
                if (FAILED(e->get_Request(&req)) || FAILED(req->get_Uri(&uri))) return E_FAIL;
                const bool local = uri && std::wstring_view(uri).starts_with(api);
                CoTaskMemFree(uri);
                if (!local || FAILED(req->get_Headers(&headers))) return S_OK;
                LPWSTR marker = nullptr;
                const auto hr = headers->GetHeader(L"X-Brilliance-Dashboard", &marker);
                const bool ok = SUCCEEDED(hr) && marker && std::wstring_view(marker) == L"1";
                CoTaskMemFree(marker);
                return ok ? headers->SetHeader(L"Authorization", credential.c_str()) : S_OK;
            });
        code = page->add_WebResourceRequested(authorize.Get(), &token);
        if (FAILED(code)) return code;
        code = page->add_NavigationStarting(restrict_navigation.Get(), &token);
        if (FAILED(code)) return code;
        code = page->add_FrameNavigationStarting(restrict_navigation.Get(), &token);
        if (FAILED(code)) return code;

        ComPtr<ICoreWebView2_11> page11;
        if (SUCCEEDED(page->QueryInterface(IID_PPV_ARGS(&page11)))) {
            const auto context_menu = Callback<ICoreWebView2ContextMenuRequestedEventHandler>(
                [](ICoreWebView2*, ICoreWebView2ContextMenuRequestedEventArgs* event) -> HRESULT {
                    ComPtr<ICoreWebView2ContextMenuItemCollection> items;
                    if (SUCCEEDED(event->get_MenuItems(&items)) && items) {
                        filter_context_items(items.Get());
                        UINT count = 0;
                        if (SUCCEEDED(items->get_Count(&count))) event->put_Handled(count == 0);
                    }
                    return S_OK;
                });
            code = page11->add_ContextMenuRequested(context_menu.Get(), &token);
            if (FAILED(code)) return code;
        }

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
    restrict_browser_environment();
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
    if (!installed.empty()) {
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

void WebView::open(HWND window, const std::wstring& origin, const std::wstring& session, const fs::path& profile,
                   std::function<void(std::wstring)> completed) {
    impl_->window = window;
    impl_->origin = origin;
    impl_->session = session;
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
