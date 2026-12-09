#include "common.h"

#include <shellapi.h>
#include <utility>

namespace app {
Handle::Handle(Handle&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}

Handle& Handle::operator=(Handle&& other) noexcept {
    if (this != &other) {
        reset();
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

void Handle::reset() {
    if (*this) CloseHandle(handle_);
    handle_ = nullptr;
}

void win_error(std::wstring_view operation, DWORD code) {
    throw Error{std::wstring(operation) + L" (Windows error " + std::to_wstring(code) + L")."};
}

fs::path executable_path() {
    std::wstring path(32768, L'\0');
    const DWORD size = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!size || size >= path.size()) win_error(L"Could not locate the executable");
    path.resize(size);
    return path;
}

static fs::path resolve_directory(const fs::path& path, bool allow_missing) {
    const Handle directory(CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    if (!directory) {
        const DWORD error = GetLastError();
        if (allow_missing && (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND)) return {};
        win_error(L"Could not open " + path.wstring(), error);
    }
    std::wstring name(32768, L'\0');
    const DWORD size = GetFinalPathNameByHandleW(directory.get(), name.data(),
                                                 static_cast<DWORD>(name.size()), FILE_NAME_NORMALIZED);
    if (!size || size >= name.size()) win_error(L"Could not resolve " + path.wstring());
    name.resize(size);
    // Python and the PowerShell engine launcher also use this path.
    if (name.starts_with(L"\\\\?\\UNC\\")) return L"\\\\" + name.substr(8);
    if (name.starts_with(L"\\\\?\\")) return name.substr(4);
    return name;
}

fs::path real_directory(const fs::path& path) {
    return resolve_directory(path, false);
}

bool file_exists(const fs::path& path) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring Package::path_remedy() const {
    const auto active_size = active.native().size();
    const auto root_size = root.native().size();
    const auto extra = active_size > root_size ? active_size - root_size : 0;
    const auto maximum = extra < MaxActivePath ? MaxActivePath - extra : 0;
    return L"Windows could not open Brilliance from this folder. Its path is " +
           std::to_wstring(root_size) + L" characters long. Use a writable folder path of at most " +
           std::to_wstring(maximum) + L" characters for this package.\n\n" +
           L"Move the entire portable folder, including user, to a shorter location and reopen Brilliance Desktop.exe.\n\n" +
           root.wstring();
}

void Package::check_path_length() const {
    if (active.native().size() > MaxActivePath) throw Error{path_remedy()};
}

Package resolve_package(const fs::path& install_root) {
    const auto root = real_directory(install_root);
    for (const wchar_t* name : {L"current", L"current.old"}) {
        const auto active = resolve_directory(root / name, true);
        if (active.empty()) continue;
        Package versioned{root, active};
        if (file_exists(versioned.host())) return versioned;
        throw Error{L"The active Brilliance package does not contain the desktop host.\n\n"
                    L"Extract a Brilliance ZIP that contains the Dashboard."};
    }
    Package flat{root, root};
    if (file_exists(flat.host())) return flat;
    throw Error{L"Brilliance could not find its desktop files.\n\n"
                L"Extract the entire Brilliance ZIP to a writable folder and open Brilliance Desktop.exe there."};
}

std::vector<std::wstring> arguments() {
    int count = 0;
    auto argv = CommandLineToArgvW(GetCommandLineW(), &count);
    if (!argv) win_error(L"Could not read the command line");
    std::vector<std::wstring> args(argv + 1, argv + count);
    LocalFree(argv);
    return args;
}

static std::wstring quote(std::wstring_view arg) {
    std::wstring result = L"\"";
    size_t backslashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        result.append(backslashes * (c == L'"' ? 2 : 1), L'\\');
        backslashes = 0;
        if (c == L'"') result += L'\\';
        result += c;
    }
    result.append(backslashes * 2, L'\\');
    result += L'"';
    return result;
}

std::wstring command_line(const fs::path& exe, std::initializer_list<std::wstring> args) {
    auto line = quote(exe.native());
    for (const auto& arg : args) {
        line += L' ';
        line += quote(arg);
    }
    return line;
}

Handle launch(const fs::path& exe, const fs::path& cwd, std::initializer_list<std::wstring> args) {
    auto line = command_line(exe, args);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(exe.c_str(), line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED,
                        nullptr, cwd.c_str(), &startup, &child)) {
        win_error(L"Could not start " + exe.wstring());
    }
    const Handle thread(child.hThread);
    Handle process(child.hProcess);
    // Transfer Explorer's foreground permission before the child can try to focus the window.
    AllowSetForegroundWindow(child.dwProcessId);
    if (ResumeThread(thread.get()) == DWORD(-1)) win_error(L"Could not start the desktop process");
    return process;
}

int show_error(HWND window, const std::wstring& message) {
    MessageBoxW(window, message.c_str(), L"Brilliance", MB_OK | MB_ICONERROR);
    return 1;
}
}
