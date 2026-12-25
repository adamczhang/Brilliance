#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace app {
namespace fs = std::filesystem;

class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE handle) : handle_(handle) {}
    ~Handle() { reset(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& other) noexcept;
    Handle& operator=(Handle&& other) noexcept;
    HANDLE get() const { return handle_; }
    explicit operator bool() const { return handle_ && handle_ != INVALID_HANDLE_VALUE; }
    void reset();

private:
    HANDLE handle_ = nullptr;
};

struct Error {
    std::wstring message;
};

[[noreturn]] void win_error(std::wstring_view operation, DWORD code = GetLastError());
fs::path executable_path();
fs::path real_directory(const fs::path& path);
bool file_exists(const fs::path& path);
std::vector<std::wstring> arguments();
Handle launch(const fs::path& exe, const fs::path& cwd, std::initializer_list<std::wstring> args);
int show_error(HWND window, const std::wstring& message);

struct Package {
    fs::path root;
    fs::path active;
    // The longest shipped relative filename is 112 UTF-16 units. The ZIP audit
    // enforces the budget of 146 + separator + 112 + terminator = MAX_PATH.
    static constexpr size_t MaxActivePath = 146;
    std::wstring path_remedy() const;
    void check_path_length() const;
    fs::path user() const { return root / L"user"; }
    fs::path state() const { return user() / L"dashboard"; }
    fs::path host() const { return active / L"bin" / L"BrillianceDashboard.exe"; }
    fs::path script() const { return active / L"dashboard" / L"dashboard.py"; }
    fs::path python() const { return active / L"runtime" / L"python" / L"python.exe"; }
    fs::path goose() const { return active / L"tools" / L"goose" / L"goose-acp.exe"; }
};

Package resolve_package(const fs::path& install_root);
std::wstring quote(std::wstring_view arg);
std::wstring command_line(const fs::path& exe, std::initializer_list<std::wstring> args);
}
