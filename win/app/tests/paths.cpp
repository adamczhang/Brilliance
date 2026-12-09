#include "../common.h"

#include <shellapi.h>

#include <iostream>
#include <stdexcept>

using namespace app;

void require(bool condition, const char* label) {
    if (!condition) throw std::runtime_error(label);
    std::cout << "RESULT " << label << " pass\n";
}

int main() {
    try {
        const auto args = arguments();
        if (args.size() != 4) return 2;
        const auto flat = resolve_package(args[0]);
        require(flat.active == real_directory(args[0]) && flat.root == flat.active, "flat-root");
        require(flat.user() == flat.root / L"user" && flat.state() == flat.user() / L"dashboard", "flat-user-data");
        Package limit{fs::path(std::wstring(Package::MaxActivePath, L'x')), {}};
        limit.active = limit.root;
        limit.check_path_length();
        limit.active += L"x";
        bool refused = false;
        try {
            limit.check_path_length();
        } catch (const Error& error) {
            refused = error.message.find(L"shorter location") != std::wstring::npos;
        }
        require(refused, "install-folder-path-budget");

        const auto updated = resolve_package(args[1]);
        require(updated.active == real_directory(args[2]) && updated.root == real_directory(args[1]), "current-junction");
        require(updated.user() == updated.root / L"user" && updated.state().parent_path() == updated.user(),
                "versioned-user-data");
        require(updated.python() == updated.active / L"runtime/python/python.exe" &&
                updated.goose() == updated.active / L"tools/goose/goose-acp.exe", "private-runtime-paths");
        require(updated.root.filename() == L"Brilliance 日本語 é with spaces", "unicode-and-spaces");

        const auto previous = resolve_package(args[3]);
        require(previous.active == real_directory(fs::path(args[3]) / L"versions" / L"0.4.1"), "interrupted-switch");
        const auto line = command_line(updated.host(), {L"x\"y", L"C:\\with spaces\\", L"", updated.root.native()});
        int count = 0;
        auto values = CommandLineToArgvW(line.c_str(), &count);
        const bool roundtrip = values && count == 5 && values[0] == updated.host().native() &&
            std::wstring_view(values[1]) == L"x\"y" && std::wstring_view(values[2]) == L"C:\\with spaces\\" &&
            std::wstring_view(values[3]).empty() && values[4] == updated.root.native();
        LocalFree(values);
        require(roundtrip, "command-line-roundtrip");
        return 0;
    } catch (const Error& error) {
        std::wcerr << error.message << L'\n';
    } catch (const std::exception& error) {
        std::cerr << "Failed: " << error.what() << '\n';
    }
    return 1;
}
