// Brilliance: the handles a child process inherits -- its three standard handles and nothing else.
//
// CreateProcess with bInheritHandles = TRUE hands the child EVERY inheritable handle this process
// holds at that instant: another thread's pipe end, another rank's log file, a file a plugin opened
// through the CRT (whose descriptors are inheritable by default). A child that lives for hours then
// keeps those objects open -- a log that cannot be rotated or deleted, a pipe whose reader never sees
// the end of file because a stranger holds the write end. PROC_THREAD_ATTRIBUTE_HANDLE_LIST is the
// way to name the handles instead, and this is that list for the common case: a child that needs its
// standard handles only.
//
//     os::ChildHandles hs;
//     if (!hs.prepare(true, in, out, err)) ...;           // GetLastError() says why
//     STARTUPINFOEXW si{};
//     hs.fill(si);
//     CreateProcessW(app, cmd, nullptr, nullptr, hs.inherit(), flags | hs.creation_flags(), env,
//                    nullptr, &si.StartupInfo, &pi);
//
// The object must outlive the CreateProcess call (it owns the attribute list and any duplicate).
// Windows only; this header includes <windows.h>, which os.h does not.
#pragma once

#include <windows.h>

#include <algorithm>
#include <vector>

namespace rad::os {

class ChildHandles {
public:
    ChildHandles() = default;
    ~ChildHandles() {
        if (list_) DeleteProcThreadAttributeList(list_);
        for (HANDLE h : dups_) CloseHandle(h);
    }
    ChildHandles(const ChildHandles&) = delete;
    ChildHandles& operator=(const ChildHandles&) = delete;

    // NAME THE CHILD'S STANDARD HANDLES. `given` says the three were chosen for this child (what
    // STARTF_USESTDHANDLES means); without it the child gets this process's own, as it would have
    // by default. A handle that is null, INVALID_HANDLE_VALUE or not a handle at all is passed as
    // none. One that is valid but not inheritable is duplicated as inheritable for the length of
    // the launch, so the child still gets it: only handles in the list are inherited, and the list
    // takes inheritable handles only. Call once. False, with the error in GetLastError(), when the
    // list cannot be built: the caller fails the launch rather than inheriting everything.
    bool prepare(bool given, HANDLE in, HANDLE out, HANDLE err) {
        std_[0] = given ? in : GetStdHandle(STD_INPUT_HANDLE);
        std_[1] = given ? out : GetStdHandle(STD_OUTPUT_HANDLE);
        std_[2] = given ? err : GetStdHandle(STD_ERROR_HANDLE);
        dups_.reserve(3);
        inherit_.reserve(3);
        for (int i = 0; i < 3; ++i) {
            HANDLE& h = std_[i];
            DWORD fl = 0;
            if (!h || h == INVALID_HANDLE_VALUE || !GetHandleInformation(h, &fl)) {
                h = nullptr;
                continue;
            }
            if (!(fl & HANDLE_FLAG_INHERIT)) {
                // The same source twice (stdout and stderr on one file) shares one duplicate.
                HANDLE dup = nullptr;
                for (int j = 0; j < i; ++j)
                    if (src_[j] == h) dup = std_[j];
                if (!dup) {
                    if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup, 0, TRUE,
                                         DUPLICATE_SAME_ACCESS)) {
                        h = nullptr;
                        continue;   // as a handle that is not one
                    }
                    dups_.push_back(dup);
                }
                src_[i] = h;
                h = dup;
            }
            if (std::find(inherit_.begin(), inherit_.end(), h) == inherit_.end()) inherit_.push_back(h);
        }
        if (inherit_.empty()) return true;   // nothing to inherit: bInheritHandles = FALSE, no list
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        buf_.resize(bytes);
        auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buf_.data());
        if (!InitializeProcThreadAttributeList(list, 1, 0, &bytes)) return false;
        list_ = list;
        return UpdateProcThreadAttribute(list_, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit_.data(),
                                         inherit_.size() * sizeof(HANDLE), nullptr, nullptr) != 0;
    }

    // What the startup record and the CreateProcess call take. With nothing to inherit the child is
    // made with bInheritHandles = FALSE and no standard-handle flag, which gives a console child
    // its console's handles and any other child none.
    BOOL inherit() const { return inherit_.empty() ? FALSE : TRUE; }
    DWORD creation_flags() const { return list_ ? EXTENDED_STARTUPINFO_PRESENT : 0; }
    DWORD startup_flags() const { return inherit_.empty() ? 0 : STARTF_USESTDHANDLES; }
    HANDLE in() const { return std_[0]; }
    HANDLE out() const { return std_[1]; }
    HANDLE err() const { return std_[2]; }
    LPPROC_THREAD_ATTRIBUTE_LIST list() const { return list_; }
    size_t count() const { return inherit_.size(); }

    // Fill a STARTUPINFOEXA or STARTUPINFOEXW: its size, the standard handles and the list. Other
    // dwFlags bits the caller set are kept.
    template <class StartupInfoEx>
    void fill(StartupInfoEx& si) const {
        si.StartupInfo.cb = list_ ? sizeof si : sizeof si.StartupInfo;
        si.StartupInfo.dwFlags = (si.StartupInfo.dwFlags & ~static_cast<DWORD>(STARTF_USESTDHANDLES)) | startup_flags();
        si.StartupInfo.hStdInput = in();
        si.StartupInfo.hStdOutput = out();
        si.StartupInfo.hStdError = err();
        si.lpAttributeList = list_;
    }

private:
    HANDLE std_[3] = {nullptr, nullptr, nullptr};
    HANDLE src_[3] = {nullptr, nullptr, nullptr};   // the non-inheritable original a duplicate stands for
    std::vector<HANDLE> inherit_;
    std::vector<HANDLE> dups_;
    std::vector<unsigned char> buf_;
    LPPROC_THREAD_ATTRIBUTE_LIST list_ = nullptr;
};

}   // namespace rad::os
