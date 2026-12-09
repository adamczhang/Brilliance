#pragma once

#include "common.h"

#include <functional>
#include <memory>

namespace app {
class WebView {
public:
    // Empty folder selects Evergreen. A nonempty folder selects a private Fixed Version.
    WebView(const Package& package, bool simulate_missing);
    const std::wstring& runtime() const;
    void open(HWND window, const std::wstring& origin, const fs::path& profile,
              std::function<void(std::wstring)> completed);
    void resize();
    void visible(bool show);
    void focus();

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
}
