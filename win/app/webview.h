#pragma once

#include "common.h"

#include <functional>
#include <memory>

namespace app {
class WebView {
public:
    // A WebView2 process the page depends on stopped after the page opened.
    enum class Failure { renderer_exited, renderer_unresponsive, browser_exited };

    // Empty folder selects Evergreen. A nonempty folder selects a private Fixed Version.
    WebView(const Package& package, bool simulate_missing);
    const std::wstring& runtime() const;
    void open(HWND window, const std::wstring& origin, const std::wstring& session, const fs::path& profile,
              std::function<void(std::wstring)> completed);
    // Called on the window thread for each failure. Frame, GPU and utility process failures are
    // left to WebView2, which restarts those itself.
    void on_failure(std::function<void(Failure)> failed);
    // Reload the page in a new renderer after a renderer failure.
    void reload();
    void resize();
    void visible(bool show);
    void focus();
#if defined(D4_TEST_HOOKS) && !defined(D4_NO_WEBVIEW2)
    void test_devtools(const std::wstring& method, const std::wstring& parameters,
                        std::function<void(HRESULT, const wchar_t*)> completed);
#endif

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
}
