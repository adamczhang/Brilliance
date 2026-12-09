#pragma once

#include "common.h"

namespace app {
class Companion {
public:
    void start(const Package& package, const std::wstring& port);
    std::vector<std::string> messages();
    void quit(bool cancel_download);
    void send(std::string_view command);
    bool started() const { return static_cast<bool>(process_); }
    bool exited() const;
    DWORD exit_code() const;

private:
    Handle process_;
    Handle input_;
    Handle output_;
    std::string pending_;
};
}
