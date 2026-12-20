// Brilliance POSIX layer: posix_spawn and waitpid over CreateProcessW (see spawn.h).

#include <windows.h>
#include <errno.h>
#include <io.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "brl_compat.h"
#include "compat_internal.h"
#include "spawn.h"
#include "sys/wait.h"

namespace {

std::wstring widen(const char* s) {
    if (!s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t)n - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &w[0], n);
    return w;
}

// One argument quoted as the CRT will split it back into argv.
void append_quoted(std::wstring& cmd, const std::wstring& a) {
    if (!a.empty() && a.find_first_of(L" \t\"") == std::wstring::npos) {
        cmd += a;
        return;
    }
    cmd += L'"';
    for (size_t i = 0;; ++i) {
        size_t nbs = 0;
        while (i < a.size() && a[i] == L'\\') {
            ++i;
            ++nbs;
        }
        if (i == a.size()) {
            cmd.append(nbs * 2, L'\\');
            break;
        }
        if (a[i] == L'"') {
            cmd.append(nbs * 2 + 1, L'\\');
            cmd += L'"';
        } else {
            cmd.append(nbs, L'\\');
            cmd += a[i];
        }
    }
    cmd += L'"';
}

// A CHILD THIS LAYER STARTED. Its process handle is closed when the last holder lets go: the table
// holds one reference and every waitpid in progress holds one. A wait therefore never sits on a
// handle another waitpid has closed -- a value Windows may have handed to a new object since -- and
// the handle is closed once, however many waiters there were.
struct Child {
    HANDLE h;
    explicit Child(HANDLE process) : h(process) {}
    ~Child() { CloseHandle(h); }
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;
};

std::mutex                                           g_mu;
std::unordered_map<pid_t, std::shared_ptr<Child>>    g_children;

// Take an ended child out of the table and report its status. False when it is no longer there:
// another waitpid reaped it first, and POSIX gives the later caller ECHILD.
bool reap(pid_t pid, const std::shared_ptr<Child>& c, int* status) {
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_children.find(pid);
        if (it == g_children.end() || it->second != c) return false;
        g_children.erase(it);
    }
    DWORD code = 0;
    GetExitCodeProcess(c->h, &code);
    if (status) *status = (int)code;
    return true;
}

// posix_spawn_file_actions_t points at one of these: the dup2s, in order.
struct Actions {
    std::vector<std::pair<int, int>> dup2;   // (fd, newfd), newfd 0..2
};

// An inheritable duplicate of `h` for the child, or null when `h` is not a handle.
HANDLE inheritable(HANDLE h) {
    if (!h || h == INVALID_HANDLE_VALUE) return nullptr;
    HANDLE d = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &d, 0, TRUE,
                         DUPLICATE_SAME_ACCESS))
        return nullptr;
    return d;
}

int spawn(pid_t* pid, const std::wstring& app, char* const argv[], char* const envp[],
          const Actions* actions = nullptr) {
    std::wstring cmd;
    for (int i = 0; argv && argv[i]; ++i) {
        if (i) cmd += L' ';
        append_quoted(cmd, widen(argv[i]));
    }
    std::vector<wchar_t> env;
    if (envp) {
        for (int i = 0; envp[i]; ++i) {
            const std::wstring e = widen(envp[i]);
            env.insert(env.end(), e.begin(), e.end());
            env.push_back(L'\0');
        }
        env.push_back(L'\0');
    }
    // THE CHILD INHERITS ITS THREE STANDARD HANDLES AND NOTHING ELSE. Each is this process's own,
    // or the descriptor a dup2 names, as an inheritable duplicate closed again once the child has
    // it (posix_spawn's dup2 likewise leaves the parent's descriptors as they were). They are named
    // in a handle list: bInheritHandles alone would give the child every inheritable handle this
    // process holds at that instant -- every descriptor the CRT has open, other children's pipes --
    // which is what POSIX does with descriptors not marked close-on-exec, and on Windows it leaves
    // files that cannot be deleted and pipes that never reach end of file while the child lives.
    // No caller passes a child anything but 0, 1 and 2.
    //
    // A descriptor that is not open is EBADF. The CRT's own _get_osfhandle ends the process on one
    // (compat_internal.h, QuietCrt).
    const DWORD which[3] = { STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE };
    HANDLE src[3];
    for (int i = 0; i < 3; ++i) src[i] = GetStdHandle(which[i]);
    const bool redirected = actions && !actions->dup2.empty();
    if (redirected) {
        for (const auto& a : actions->dup2) {
            const HANDLE h = brl::osfhandle(a.first);
            if (h == INVALID_HANDLE_VALUE) return EBADF;
            src[a.second] = h;
        }
    }
    HANDLE std3[3] = { nullptr, nullptr, nullptr };
    std::vector<HANDLE> list;
    for (int i = 0; i < 3; ++i) {
        std3[i] = inheritable(src[i]);
        if (std3[i]) list.push_back(std3[i]);
    }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si.StartupInfo;
    if (redirected || !list.empty()) {
        si.StartupInfo.dwFlags |= STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = std3[0];
        si.StartupInfo.hStdOutput = std3[1];
        si.StartupInfo.hStdError = std3[2];
    }
    std::vector<unsigned char> attr_buf;
    LPPROC_THREAD_ATTRIBUTE_LIST attrs = nullptr;
    DWORD err = 0;
    if (!list.empty()) {
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        attr_buf.resize(bytes);
        auto* made_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
        if (!InitializeProcThreadAttributeList(made_list, 1, 0, &bytes)) {
            err = GetLastError();
        } else {
            attrs = made_list;
            if (!UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, list.data(),
                                           list.size() * sizeof(HANDLE), nullptr, nullptr))
                err = GetLastError();
        }
        si.StartupInfo.cb = sizeof si;
        si.lpAttributeList = attrs;
    }
    PROCESS_INFORMATION pi{};
    BOOL made = FALSE;
    if (!err) {   // a list that cannot be built fails the spawn; it does not inherit everything
        made = CreateProcessW(app.empty() ? nullptr : app.c_str(), cmd.empty() ? nullptr : &cmd[0], nullptr,
                              nullptr, list.empty() ? FALSE : TRUE,
                              CREATE_UNICODE_ENVIRONMENT | (attrs ? EXTENDED_STARTUPINFO_PRESENT : 0),
                              envp ? env.data() : nullptr, nullptr, &si.StartupInfo, &pi);
        if (!made) err = GetLastError();
    }
    if (attrs) DeleteProcThreadAttributeList(attrs);
    for (HANDLE h : std3)
        if (h) CloseHandle(h);
    if (!made) return brl_errno_from_win32(err);
    CloseHandle(pi.hThread);
    std::lock_guard<std::mutex> lk(g_mu);
    g_children[(pid_t)pi.dwProcessId] = std::make_shared<Child>(pi.hProcess);
    if (pid) *pid = (pid_t)pi.dwProcessId;
    return 0;
}

}  // namespace

extern "C" {

int posix_spawn_file_actions_init(posix_spawn_file_actions_t* fa) {
    if (!fa) return EINVAL;
    *fa = new (std::nothrow) Actions;
    return *fa ? 0 : ENOMEM;
}

int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t* fa) {
    if (!fa) return EINVAL;
    delete static_cast<Actions*>(*fa);
    *fa = nullptr;
    return 0;
}

int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t* fa, int fd, int newfd) {
    if (!fa || !*fa || fd < 0 || newfd < 0 || newfd > 2) return EINVAL;
    static_cast<Actions*>(*fa)->dup2.emplace_back(fd, newfd);
    return 0;
}

int posix_spawn(pid_t* pid, const char* path, const posix_spawn_file_actions_t* actions,
                const posix_spawnattr_t* attr, char* const argv[], char* const envp[]) {
    if (attr && *attr) return ENOTSUP;
    return spawn(pid, widen(path), argv, envp,
                 actions && *actions ? static_cast<const Actions*>(*actions) : nullptr);
}

// `file` IS THE PROGRAM; argv[0] is only what the child is told its name is. A name with a
// directory in it is used as it stands. A bare name is looked for where Windows looks for a program
// (this program's directory, the system directories, the current directory, then PATH), with .exe
// added when it has no extension, and is ENOENT when it is nowhere. (This used to pass no program
// at all, which made CreateProcessW search for argv[0] instead.)
int posix_spawnp(pid_t* pid, const char* file, const posix_spawn_file_actions_t* actions,
                 const posix_spawnattr_t* attr, char* const argv[], char* const envp[]) {
    if (attr && *attr) return ENOTSUP;
    if (!file || !*file) return ENOENT;
    std::wstring app = widen(file);
    if (app.find_first_of(L"/\\") == std::wstring::npos) {
        const DWORD need = SearchPathW(nullptr, app.c_str(), L".exe", 0, nullptr, nullptr);
        if (!need) return ENOENT;
        std::wstring full(need, L'\0');
        const DWORD got = SearchPathW(nullptr, app.c_str(), L".exe", need, &full[0], nullptr);
        if (!got || got >= need) return ENOENT;
        full.resize(got);
        app = std::move(full);
    }
    return spawn(pid, app, argv, envp,
                 actions && *actions ? static_cast<const Actions*>(*actions) : nullptr);
}

pid_t waitpid(pid_t pid, int* status, int options) {
    const bool poll = (options & WNOHANG) != 0;
    if (pid == -1) {
        // Any child: the first of them to end. WaitForMultipleObjects takes 64 at a time, so more
        // children than that are polled a group at a time.
        for (;;) {
            std::vector<pid_t> ids;
            std::vector<std::shared_ptr<Child>> held;
            std::vector<HANDLE> hs;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                for (const auto& c : g_children) {
                    ids.push_back(c.first);
                    held.push_back(c.second);
                    hs.push_back(c.second->h);
                }
            }
            if (hs.empty()) {
                errno = ECHILD;
                return -1;
            }
            const DWORD wait_ms = poll ? 0 : (hs.size() <= MAXIMUM_WAIT_OBJECTS ? INFINITE : 10);
            bool taken = false;   // an ended child that another waitpid reaped first: look again
            for (size_t at = 0; at < hs.size() && !taken; at += MAXIMUM_WAIT_OBJECTS) {
                const DWORD n = (DWORD)std::min<size_t>(MAXIMUM_WAIT_OBJECTS, hs.size() - at);
                const DWORD w = WaitForMultipleObjects(n, hs.data() + at, FALSE, wait_ms);
                if (w == WAIT_FAILED) {
                    errno = brl_errno_from_win32(GetLastError());
                    return -1;
                }
                if (w < WAIT_OBJECT_0 + n) {
                    const size_t i = at + (w - WAIT_OBJECT_0);
                    if (reap(ids[i], held[i], status)) return ids[i];
                    taken = true;
                }
            }
            if (poll && !taken) return 0;
        }
    }
    // One child. The reference keeps its handle open for this wait whatever another waitpid does.
    std::shared_ptr<Child> c;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_children.find(pid);
        if (it == g_children.end()) {
            errno = ECHILD;
            return -1;
        }
        c = it->second;
    }
    const DWORD w = WaitForSingleObject(c->h, poll ? 0 : INFINITE);
    if (w == WAIT_TIMEOUT) return 0;
    if (w != WAIT_OBJECT_0) {   // WAIT_FAILED: no status was read, and the child stays in the table
        errno = brl_errno_from_win32(GetLastError());
        return -1;
    }
    if (!reap(pid, c, status)) {
        errno = ECHILD;
        return -1;
    }
    return pid;
}

}  // extern "C"
