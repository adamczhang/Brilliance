#include "companion.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace app {
namespace {
struct Pipe {
    Handle read;
    Handle write;

    Pipe() {
        HANDLE reader, writer;
        SECURITY_ATTRIBUTES attributes{sizeof(attributes), nullptr, TRUE};
        if (!CreatePipe(&reader, &writer, &attributes, 0)) win_error(L"Could not create a companion pipe");
        read = Handle(reader);
        write = Handle(writer);
    }
};

class ChildHandles {
public:
    ChildHandles(HANDLE (&handles)[3]) {
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        storage_.resize(bytes);
        auto data = get();
        if (!InitializeProcThreadAttributeList(data, 1, 0, &bytes)) {
            win_error(L"Could not prepare companion handles");
        }
        if (!UpdateProcThreadAttribute(data, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                       handles, sizeof(handles), nullptr, nullptr)) {
            const auto error = GetLastError();
            DeleteProcThreadAttributeList(data);
            win_error(L"Could not configure companion handles", error);
        }
    }

    ~ChildHandles() { DeleteProcThreadAttributeList(get()); }
    LPPROC_THREAD_ATTRIBUTE_LIST get() {
        return reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage_.data());
    }

private:
    std::vector<std::byte> storage_;
};
}

void Companion::start(const Package& package, const std::wstring& port) {
    for (const auto& file : {package.python(), package.script(), package.goose()}) {
        if (!file_exists(file)) {
            throw Error{L"A private dashboard file is missing:\n" + file.wstring() +
                        L"\n\nExtract the entire Brilliance ZIP to a writable folder."};
        }
    }
    Pipe commands;
    Pipe events;
    SECURITY_ATTRIBUTES attributes{sizeof(attributes), nullptr, TRUE};
    Handle log(CreateFileW((package.state() / L"companion.log").c_str(), GENERIC_WRITE,
                           FILE_SHARE_READ, &attributes, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!log) win_error(L"Could not open the dashboard companion log");
    HANDLE inherited[] = {commands.read.get(), events.write.get(), log.get()};
    ChildHandles handles(inherited);
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = inherited[0];
    startup.StartupInfo.hStdOutput = inherited[1];
    startup.StartupInfo.hStdError = inherited[2];
    startup.lpAttributeList = handles.get();

    auto line = command_line(package.python(), {L"-E", L"-s", L"-B", L"-u",
        package.script().native(), L"--desktop", L"--port", port,
        L"--user-dir", package.user().native(), L"--state-dir", package.state().native(),
        L"--goose", package.goose().native()});
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(package.python().c_str(), line.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                        package.active.c_str(), &startup.StartupInfo, &child)) {
        win_error(L"Could not start the private Python companion");
    }
    const Handle thread(child.hThread);
    process_ = Handle(child.hProcess);
    input_ = std::move(commands.write);
    output_ = std::move(events.read);
}

std::vector<std::string> Companion::messages() {
    std::vector<std::string> result;
    if (!output_) return result;
    DWORD available = 0;
    if (!PeekNamedPipe(output_.get(), nullptr, 0, nullptr, &available, nullptr)) {
        if (GetLastError() == ERROR_BROKEN_PIPE) {
            output_.reset();
            return result;
        }
        win_error(L"Could not read dashboard companion status");
    }
    if (available) {
        char buffer[1024];
        DWORD got = 0;
        if (!ReadFile(output_.get(), buffer, (std::min)(available, DWORD(sizeof(buffer))), &got, nullptr)) {
            win_error(L"Could not read dashboard companion status");
        }
        pending_.append(buffer, got);
    }
    for (size_t end; (end = pending_.find('\n')) != std::string::npos;) {
        auto line = pending_.substr(0, end);
        pending_.erase(0, end + 1);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        result.push_back(std::move(line));
    }
    if (pending_.size() > 1024) throw Error{L"The dashboard companion sent an invalid status."};
    return result;
}

void Companion::quit(bool cancel_download) {
    send(cancel_download ? "QUIT_CANCEL_DOWNLOAD\n" : "QUIT\n");
}

void Companion::send(std::string_view command) {
    if (exited()) return;
    DWORD written = 0;
    if (!WriteFile(input_.get(), command.data(), static_cast<DWORD>(command.size()), &written, nullptr)) {
        // If the command channel closed while the process was exiting, wait for its exit.
        if (GetLastError() != ERROR_BROKEN_PIPE) win_error(L"Could not send a command to the dashboard companion");
    }
}

bool Companion::exited() const {
    return process_ && WaitForSingleObject(process_.get(), 0) == WAIT_OBJECT_0;
}

DWORD Companion::exit_code() const {
    DWORD code = 1;
    if (!GetExitCodeProcess(process_.get(), &code)) return 1;
    return code;
}
}
