// Brilliance whole-product updater. Use the active package's isolated Python management CLI.
// Keep update.ps1 independent for recovery and earlier packages, and serve.ps1 -Update for
// legacy installs. Never replay an operation after its process starts.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct Error {
    std::wstring message;
};

HANDLE std_handle(DWORD which) { return GetStdHandle(which); }

bool is_console(HANDLE h) {
    DWORD mode = 0;
    return h && h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode) != 0;
}

bool interactive_input() { return is_console(std_handle(STD_INPUT_HANDLE)); }

std::string to_utf8(std::wstring_view text) {
    if (text.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                         nullptr, 0, nullptr, nullptr);
    if (size <= 0) return {};
    std::string result(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                        result.data(), size, nullptr, nullptr);
    return result;
}

std::wstring from_utf8(std::string_view text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                         nullptr, 0);
    if (size <= 0) return {};
    std::wstring result(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                        result.data(), size);
    return result;
}

void write_bytes(HANDLE h, const char* data, size_t size) {
    if (!h || h == INVALID_HANDLE_VALUE) return;
    size_t done = 0;
    while (done < size) {
        DWORD wrote = 0;
        if (!WriteFile(h, data + done, static_cast<DWORD>(size - done), &wrote, nullptr) || !wrote) break;
        done += wrote;
    }
}

void emit(std::wstring_view text, bool err = false) {
    const HANDLE h = std_handle(err ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
    if (is_console(h)) {
        size_t done = 0;
        while (done < text.size()) {
            DWORD wrote = 0;
            if (!WriteConsoleW(h, text.data() + done, static_cast<DWORD>(text.size() - done),
                               &wrote, nullptr) || !wrote) break;
            done += wrote;
        }
    } else {
        const auto bytes = to_utf8(text);
        write_bytes(h, bytes.data(), bytes.size());
    }
}

void pause_if_interactive() {
    const HANDLE h = std_handle(STD_INPUT_HANDLE);
    if (!is_console(h)) return;
    emit(L"\nPress Enter to close...\n");
    std::wstring line;
    std::getline(std::wcin, line);
}

struct ConsoleUtf8 {
    UINT previous = 0;
    bool changed = false;
    ConsoleUtf8() {
        const HANDLE h = std_handle(STD_OUTPUT_HANDLE);
        if (is_console(h)) {
            previous = GetConsoleOutputCP();
            changed = SetConsoleOutputCP(CP_UTF8) != 0;
        }
    }
    ~ConsoleUtf8() {
        if (changed) SetConsoleOutputCP(previous);
    }
};

bool same_ascii_ci(std::wstring_view a, std::wstring_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        wchar_t x = a[i];
        wchar_t y = b[i];
        if (x >= L'A' && x <= L'Z') x += L'a' - L'A';
        if (y >= L'A' && y <= L'Z') y += L'a' - L'A';
        if (x != y) return false;
    }
    return true;
}

std::wstring trim_ascii_space(std::wstring_view text) {
    size_t first = 0;
    size_t last = text.size();
    while (first < last && (text[first] == L' ' || text[first] == L'\t')) ++first;
    while (last > first && (text[last - 1] == L' ' || text[last - 1] == L'\t')) --last;
    return std::wstring(text.substr(first, last - first));
}

std::wstring strip_separator(std::wstring_view path) {
    size_t end = path.size();
    while (end > 1 && (path[end - 1] == L'\\' || path[end - 1] == L'/')) --end;
    if (end == 2 && path[1] == L':') return std::wstring(path.substr(0, 3));
    if (end == 1 && path[0] == L'\\') return L"\\";
    return std::wstring(path.substr(0, end));
}

std::wstring parent_of(std::wstring_view path) {
    const std::wstring cleaned = strip_separator(path);
    const size_t pos = cleaned.find_last_of(L"\\/");
    if (pos == std::wstring::npos) return {};
    if (pos == 0) return L"\\";
    if (pos == 2 && cleaned[1] == L':') return cleaned.substr(0, 3);
    return cleaned.substr(0, pos);
}

std::wstring leaf_of(std::wstring_view path) {
    const std::wstring cleaned = strip_separator(path);
    const size_t pos = cleaned.find_last_of(L"\\/");
    return pos == std::wstring::npos ? cleaned : cleaned.substr(pos + 1);
}

std::wstring join_path(const std::wstring& dir, std::wstring_view name) {
    if (dir.empty()) return std::wstring(name);
    if (dir.back() == L'\\' || dir.back() == L'/') return dir + std::wstring(name);
    return dir + L"\\" + std::wstring(name);
}

bool path_exists(const std::wstring& path, bool directory) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES) return false;
    return directory ? ((attributes & FILE_ATTRIBUTE_DIRECTORY) != 0)
                     : ((attributes & FILE_ATTRIBUTE_DIRECTORY) == 0);
}

bool is_reparse_point(const std::wstring& path) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
}

std::wstring final_directory(const std::wstring& dir) {
    HANDLE handle = CreateFileW(dir.c_str(), FILE_READ_ATTRIBUTES,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return strip_separator(dir);
    std::wstring name(32768, L'\0');
    const DWORD size = GetFinalPathNameByHandleW(handle, name.data(), static_cast<DWORD>(name.size()),
                                                 FILE_NAME_NORMALIZED);
    CloseHandle(handle);
    if (!size || size >= name.size()) return strip_separator(dir);
    name.resize(size);
    if (name.starts_with(L"\\\\?\\UNC\\")) name = L"\\\\" + name.substr(8);
    else if (name.starts_with(L"\\\\?\\")) name = name.substr(4);
    return strip_separator(name);
}

std::wstring executable_path() {
    std::wstring name(32768, L'\0');
    const DWORD size = GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
    if (!size || size >= name.size()) throw Error{L"Could not locate Updater.exe."};
    name.resize(size);
    return name;
}

// A side-by-side root holds the whole versions\<version> packages and update-state.json.
// Previous installs also carry serve.ps1; new installs do not need it.
bool side_by_side_root(const std::wstring& dir) {
    if (!path_exists(join_path(dir, L"versions"), true)) return false;
    return path_exists(join_path(dir, L"update-state.json"), false) ||
           path_exists(join_path(dir, L"serve.ps1"), false);
}

bool safe_version_name(std::wstring_view name) {
    if (name.empty() || name == L"." || name == L"..") return false;
    for (const wchar_t c : name) {
        if (c < 32 || c == L'\\' || c == L'/' || c == L':') return false;
    }
    return true;
}

// A current/current.old switch must be a junction to an immediate child of <root>\versions.
// Anything else (a real folder, a junction out of the install, a deeper or redirected target)
// is malformed or unsafe, and never redirects to root or an old package.
std::wstring active_version(const std::wstring& root, std::wstring_view name) {
    const std::wstring link = join_path(root, name);
    const DWORD attrs = GetFileAttributesW(link.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) return {};
    const std::wstring versions = join_path(root, L"versions");
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0 || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0) {
        throw Error{L"Brilliance Updater refused a malformed installation: " + link +
                    L" is not the junction -Update makes. Nothing was changed."};
    }
    const std::wstring target = final_directory(link);
    if (!same_ascii_ci(parent_of(target), versions) || !safe_version_name(leaf_of(target))) {
        throw Error{L"Brilliance Updater refused an unsafe installation: " + link +
                    L" points outside " + versions + L". Nothing was changed."};
    }
    return target;
}

struct Installation {
    std::wstring root;
    std::wstring active_package;
    std::wstring script;
    std::wstring cwd;
    std::wstring python;
    std::wstring manage;
    bool legacy = false;  // only the root serve.ps1 -Update interface is available
};

// Package root always comes from Updater.exe's own location, never the current directory.
// Covers a flat ZIP (<root>\Updater.exe), a side-by-side install
// (<root>\current\Updater.exe, <root>\current.old\Updater.exe) and a version folder
// (<root>\versions\<version>\Updater.exe) only when the parent is a known side-by-side root.
// The script always comes from the active package, never from the folder holding the running
// executable, so running from current.old or an older version still redirects to the active
// whole installation.
Installation locate_installation(const std::wstring& exe, bool recovery) {
    const std::wstring logical = parent_of(exe);
    const std::wstring leaf = leaf_of(logical);
    const std::wstring parent = parent_of(logical);
    const std::wstring grand = parent_of(parent);
    std::wstring root_logical = logical;
    if ((same_ascii_ci(leaf, L"current") || same_ascii_ci(leaf, L"current.old")) &&
        side_by_side_root(parent)) {
        root_logical = parent;
    } else if (!parent.empty() && !grand.empty() &&
               same_ascii_ci(leaf_of(parent), L"versions") && side_by_side_root(grand) &&
               path_exists(join_path(grand, L"update-state.json"), false)) {
        root_logical = grand;
    }
    Installation inst;
    inst.root = final_directory(root_logical);

    const std::wstring versions = join_path(inst.root, L"versions");
    if (is_reparse_point(versions)) {
        throw Error{L"Brilliance Updater refused a redirected versions folder: " + versions +
                    L". Nothing was changed."};
    }
    if (path_exists(versions, true)) {
        const std::wstring cur = active_version(inst.root, L"current");
        const std::wstring old = active_version(inst.root, L"current.old");
        if (!cur.empty()) {
            inst.active_package = cur;
        } else if (!old.empty()) {
            // Interrupted upgrade: current was moved to current.old before the switch.
            inst.active_package = old;
        } else if (path_exists(join_path(inst.root, L"serve.ps1"), false)) {
            // Previous side-by-side layout without a switch: serve.ps1 -Update still owns the
            // whole root. A modern versioned install has no such fallback.
            inst.active_package = inst.root;
        } else {
            throw Error{L"Brilliance Updater refused a malformed installation: " + inst.root +
                        L" has a versions folder without an active current junction. "
                        L"Nothing was changed."};
        }
    } else {
        inst.active_package = inst.root;
    }

    const std::wstring libexec = join_path(inst.active_package, L"libexec");
    const std::wstring libexec_brilliance = join_path(libexec, L"brilliance");
    const std::wstring script = join_path(libexec_brilliance, L"update.ps1");
    for (const std::wstring* redirected : {&libexec, &libexec_brilliance, &script}) {
        if (is_reparse_point(*redirected)) {
            throw Error{L"Brilliance Updater refused a redirected update path: " + *redirected +
                        L". Nothing was changed."};
        }
    }
    inst.cwd = inst.active_package;
    if (path_exists(script, false)) {
        inst.script = script;
    } else if (recovery) {
        throw Error{L"-Recovery requires the active package's libexec\\brilliance\\update.ps1."};
    }
    // The normal manager can verify and repair a missing recovery script.
    // Explicit recovery must not even probe the installed Python runtime.
    if (recovery) return inst;
    const auto engine = join_path(inst.active_package, L"engine");
    const auto manage = join_path(engine, L"manage.py");
    const auto runtime = join_path(inst.active_package, L"runtime");
    const auto python_dir = join_path(runtime, L"python");
    const auto python = join_path(python_dir, L"python.exe");
    for (const auto* path : {&engine, &manage, &runtime, &python_dir, &python}) {
        if (is_reparse_point(*path)) {
            throw Error{L"Brilliance Updater refused a redirected update path: " + *path +
                        L". Nothing was changed."};
        }
    }
    if (path_exists(manage, false) && path_exists(python, false)) {
        inst.python = python;
        inst.manage = manage;
        return inst;
    }
    if (!inst.script.empty()) return inst;
    const std::wstring legacy_script = join_path(inst.root, L"serve.ps1");
    if (path_exists(legacy_script, false) && !path_exists(manage, false)) {
        if (is_reparse_point(legacy_script)) {
            throw Error{L"Brilliance Updater refused a redirected update path: " + legacy_script +
                        L". Nothing was changed."};
        }
        inst.script = legacy_script;
        inst.cwd = inst.root;
        inst.legacy = true;
    } else {
        throw Error{L"Updater.exe must be run from an extracted Brilliance folder beside "
                    L"libexec\\brilliance\\update.ps1 (or serve.ps1 for older installations).\n\n"
                    L"Extract the whole Brilliance ZIP to a writable folder and open Updater.exe there."};
    }
    return inst;
}

std::wstring system_powershell() {
    std::wstring dir(32768, L'\0');
    const UINT size = GetSystemDirectoryW(dir.data(), static_cast<UINT>(dir.size()));
    if (!size || size >= dir.size()) throw Error{L"Could not locate the Windows system directory."};
    dir.resize(size);
    const std::wstring ps = join_path(join_path(join_path(dir, L"WindowsPowerShell"), L"v1.0"),
                                      L"powershell.exe");
    if (!path_exists(ps, false)) throw Error{L"Windows PowerShell 5.1 was not found at " + ps + L"."};
    return ps;
}

std::wstring shell_quote(std::wstring_view arg) {
    std::wstring result = L"\"";
    size_t backslashes = 0;
    for (const wchar_t c : arg) {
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

constexpr size_t kCaptureLimit = 64 * 1024;

void pump_pipe(HANDLE read, HANDLE destination, std::string* capture) {
    char buffer[4096];
    for (;;) {
        DWORD got = 0;
        if (!ReadFile(read, buffer, sizeof(buffer), &got, nullptr) || got == 0) break;
        if (capture && capture->size() < kCaptureLimit) {
            const size_t take = std::min(static_cast<size_t>(got), kCaptureLimit - capture->size());
            capture->append(buffer, take);
        }
        write_bytes(destination, buffer, got);
    }
    CloseHandle(read);
}

// The update script's up-to-date line, e.g. "update: Brilliance 0.4.2 is up to date (stable releases)".
bool preview_is_up_to_date(const std::string& text) {
    constexpr std::string_view prefix = "update: Brilliance ";
    constexpr std::string_view middle = " is up to date";
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t end = text.find('\n', pos);
        const size_t stop = end == std::string::npos ? text.size() : end;
        std::string_view line(text.data() + pos, stop - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.starts_with(prefix)) {
            const std::string_view rest = line.substr(prefix.size());
            const size_t at = rest.find(middle);
            if (at != std::string_view::npos) {
                const std::string_view version = rest.substr(0, at);
                if (!version.empty() && version.find(' ') == std::string_view::npos) return true;
            }
        }
        if (stop == text.size()) break;
        pos = stop + 1;
    }
    return false;
}

// No shell, no string interpolation from input: fixed switches plus absolute paths, quoted for
// CreateProcessW. Both backends run hidden with no inherited stdin.
int run_script(const std::wstring& program, const std::wstring& cwd,
               const std::vector<std::wstring_view>& switches, std::string* capture,
               DWORD* launch_error = nullptr) {
    std::wstring line = shell_quote(program);
    for (const auto option : switches) {
        line += L' ';
        line += shell_quote(option);
    }

    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE out_read = nullptr;
    HANDLE out_write = nullptr;
    HANDLE err_read = nullptr;
    HANDLE err_write = nullptr;
    if (!CreatePipe(&out_read, &out_write, &inheritable, 0) ||
        !CreatePipe(&err_read, &err_write, &inheritable, 0)) {
        throw Error{L"Could not create the updater output pipes (Windows error " +
                    std::to_wstring(GetLastError()) + L")."};
    }
    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_read, HANDLE_FLAG_INHERIT, 0);
    HANDLE null_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &inheritable, OPEN_EXISTING, 0, nullptr);
    if (null_in == INVALID_HANDLE_VALUE) {
        const DWORD code = GetLastError();
        CloseHandle(out_read); CloseHandle(out_write);
        CloseHandle(err_read); CloseHandle(err_write);
        throw Error{L"Could not open NUL (Windows error " + std::to_wstring(code) + L")."};
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = null_in;
    startup.hStdOutput = out_write;
    startup.hStdError = err_write;
    PROCESS_INFORMATION child{};
    const bool started = CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW, nullptr, cwd.c_str(), &startup, &child);
    const DWORD start_error = GetLastError();
    CloseHandle(null_in);
    CloseHandle(out_write);
    CloseHandle(err_write);
    if (!started) {
        CloseHandle(out_read);
        CloseHandle(err_read);
        if (launch_error) {
            *launch_error = start_error;
            return 1;
        }
        throw Error{L"Could not start " + program + L" (Windows error " +
                    std::to_wstring(start_error) + L")."};
    }
    CloseHandle(child.hThread);

    std::thread out_thread(pump_pipe, out_read, std_handle(STD_OUTPUT_HANDLE), capture);
    std::thread err_thread(pump_pipe, err_read, std_handle(STD_ERROR_HANDLE), nullptr);
    const DWORD waited = WaitForSingleObject(child.hProcess, INFINITE);
    DWORD code = 1;
    if (waited == WAIT_OBJECT_0 && !GetExitCodeProcess(child.hProcess, &code)) code = 1;
    CloseHandle(child.hProcess);
    out_thread.join();
    err_thread.join();
    return static_cast<int>(code);
}

enum class Mode { Guided, Help, WhatIf, Update, Rollback, Notice, Inspect, Verify, Repair };

constexpr std::wstring_view HELP =
    L"Brilliance Updater - whole-product updates only. Full stays Full and Server stays Server.\n"
    L"Double-click Updater.exe in the Brilliance folder to check for the latest release and confirm.\n"
    L"Explicit -Update and -Rollback take the named whole-product action without a prompt.\n"
    L"-Inspect, -Verify and -Repair are exclusive whole-product actions on new installations.\n"
    L"\nOptions:\n"
    L"  -Help               show this help\n"
    L"  -WhatIf             check the offered whole-package update; change nothing\n"
    L"  -Update             check and install the whole package\n"
    L"  -Update -WhatIf     same as -WhatIf\n"
    L"  -Rollback           return to the previous whole package\n"
    L"  -Notice             check at most once daily and print an available update (new installs)\n"
    L"  -Inspect            inspect the active package (new installs)\n"
    L"  -Verify             verify the active package (new installs)\n"
    L"  -Repair             repair the active package (new installs)\n"
    L"  -Recovery <action>  use packaged update.ps1 without Python, e.g. -Recovery -Verify\n"
    L"\nComponent, Desktop-only and KTQ-only updates are not supported.\n";

constexpr std::wstring_view REFUSAL =
    L"Brilliance Updater supports whole-product updates only.\n"
    L"Allowed arguments: -Help, -WhatIf, -Update, -Update -WhatIf, -Rollback, "
    L"-Notice, -Inspect, -Verify, -Repair. Prefix an action with -Recovery to use update.ps1.\n"
    L"-Inspect, -Verify and -Repair are exclusive and require a new installation.\n"
    L"Component updates and arbitrary arguments are refused.\n";

bool parse_arguments(int argc, wchar_t** argv, Mode& mode, bool& recovery) {
    std::vector<std::wstring_view> args(argv + 1, argv + argc);
    if (args.empty()) {
        mode = Mode::Guided;
        return true;
    }
    recovery = same_ascii_ci(args[0], L"-Recovery");
    if (recovery) args.erase(args.begin());
    if (args.size() == 1) {
        if (!recovery && (same_ascii_ci(args[0], L"-Help") || same_ascii_ci(args[0], L"-?") ||
            same_ascii_ci(args[0], L"--help"))) { mode = Mode::Help; return true; }
        if (same_ascii_ci(args[0], L"-WhatIf")) { mode = Mode::WhatIf; return true; }
        if (same_ascii_ci(args[0], L"-Update")) { mode = Mode::Update; return true; }
        if (same_ascii_ci(args[0], L"-Rollback")) { mode = Mode::Rollback; return true; }
        if (same_ascii_ci(args[0], L"-Notice")) { mode = Mode::Notice; return true; }
        if (same_ascii_ci(args[0], L"-Inspect")) { mode = Mode::Inspect; return true; }
        if (same_ascii_ci(args[0], L"-Verify")) { mode = Mode::Verify; return true; }
        if (same_ascii_ci(args[0], L"-Repair")) { mode = Mode::Repair; return true; }
        return false;
    }
    if (args.size() == 2 && same_ascii_ci(args[0], L"-Update") &&
        same_ascii_ci(args[1], L"-WhatIf")) {
        mode = Mode::WhatIf;
        return true;
    }
    return false;
}

std::wstring_view mode_switch(Mode mode) {
    switch (mode) {
        case Mode::WhatIf: return L"-WhatIf";
        case Mode::Rollback: return L"-Rollback";
        case Mode::Notice: return L"-Notice";
        case Mode::Inspect: return L"-Inspect";
        case Mode::Verify: return L"-Verify";
        case Mode::Repair: return L"-Repair";
        default: return {};
    }
}

bool confirm_guided() {
    // Only the no-argument double-click flow asks for confirmation. Explicit -Update and
    // -Rollback are headless consent; redirected stdin is never read.
    if (!interactive_input()) {
        emit(L"\nUpdater.exe needs an interactive console to confirm the whole-product update.\n"
             L"Nothing was changed. Use Updater.exe -Update or -Rollback for headless use.\n", true);
        return false;
    }
    emit(L"\nThis will update the ENTIRE installed edition of Brilliance "
         L"to the latest whole-package release on your channel.\n"
         L"Stop servers in this installation first. If you use Full, quit Brilliance Desktop too.\n"
         L"Type UPDATE ALL to continue, or press Enter to cancel: ");
    std::wstring line;
    if (std::getline(std::wcin, line) &&
        same_ascii_ci(trim_ascii_space(line), L"UPDATE ALL")) {
        return true;
    }
    emit(L"\nCancelled. Nothing was changed.\n");
    return false;
}

int run(Mode mode, bool recovery) {
    const Installation inst = locate_installation(executable_path(), recovery);
    if (inst.legacy && (mode == Mode::Notice || mode == Mode::Inspect ||
                        mode == Mode::Verify || mode == Mode::Repair)) {
        emit(L"Brilliance Updater: -Notice, -Inspect, -Verify and -Repair are supported only on new "
             L"installations with libexec\\brilliance\\update.ps1.\n"
             L"Whole-product updates only; nothing was changed.\n", true);
        return 2;
    }

    // Select once, including for preview/confirmation and refresh/notice pairs. Only a
    // failure to create the very first child proves no Python code could have run.
    bool use_python = !inst.python.empty();
    bool first = true;
    auto invoke = [&](std::initializer_list<std::wstring_view> options, std::string* capture = nullptr) {
        if (use_python) {
            std::vector<std::wstring_view> args{L"-I", L"-B", inst.manage, L"update"};
            args.insert(args.end(), options);
            DWORD launch_error = 0;
            const int status = run_script(inst.python, inst.cwd, args, capture, first ? &launch_error : nullptr);
            first = false;
            if (!launch_error) {
                if (status != 0 && mode != Mode::Notice && !inst.script.empty()) {
                    emit(L"If bundled Python is broken, use Updater.exe -Recovery -Verify to check "
                         L"the installation independently.\n", true);
                }
                return status;
            }
            if (inst.script.empty()) {
                throw Error{L"Could not start bundled Python (Windows error " + std::to_wstring(launch_error) +
                            L") and the packaged update.ps1 is missing. Nothing was changed."};
            }
            use_python = false;
            if (mode != Mode::Notice) {
                emit(L"Could not start bundled Python (Windows error " + std::to_wstring(launch_error) +
                     L"). Using the packaged update.ps1.\n", true);
            }
        }
        std::vector<std::wstring_view> args{L"-NoProfile", L"-NonInteractive", L"-ExecutionPolicy",
                                            L"Bypass", L"-File", inst.script};
        if (inst.legacy) args.push_back(L"-Update");
        else args.insert(args.end(), {L"-PackageDir", inst.active_package});
        args.insert(args.end(), options);
        return run_script(system_powershell(), inst.cwd, args, capture);
    };

    if (mode == Mode::Notice) {
        const int status = invoke({L"-StartRefresh", L"-WaitRefresh"});
        if (status != 0) return status;
    }

    // Only a person choosing whether to install needs a preview. For explicit commands
    // the script owns the entire operation, including feed selection, output and exit code.
    if (mode == Mode::Guided) {
        emit(L"Brilliance Updater\nChecking for the latest whole-package update on your channel...\n");
        std::string preview;
        const int checked = invoke({L"-WhatIf"}, &preview);
        if (checked != 0) return checked;
        if (preview_is_up_to_date(preview)) return 0;
        if (!confirm_guided()) return 3;
    } else if (const auto flag = mode_switch(mode); !flag.empty()) {
        return invoke({flag});
    }
    return invoke({});
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    // A damaged runtime (e.g. a missing Python DLL) must not open a loader dialog.
    SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    ConsoleUtf8 console;
    Mode mode = Mode::Guided;
    bool recovery = false;
    if (!parse_arguments(argc, argv, mode, recovery)) {
        emit(REFUSAL, true);
        return 2;
    }
    if (mode == Mode::Help) {
        emit(HELP);
        return 0;
    }
    int result = 0;
    try {
        result = run(mode, recovery);
    } catch (const Error& error) {
        emit(L"Brilliance Updater: " + error.message + L"\n", true);
        result = 1;
    } catch (const std::exception& error) {
        emit(L"Brilliance Updater: " + from_utf8(error.what()) + L"\n", true);
        result = 1;
    }
    // Keep the console open for any double-click result, success or failure.
    if (mode == Mode::Guided) pause_if_interactive();
    return result;
}
