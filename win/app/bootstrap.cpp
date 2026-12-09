#include "common.h"

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    try {
        const auto package = app::resolve_package(app::executable_path().parent_path());
        package.check_path_length();
        const auto args = app::arguments();
        if (args.size() == 2 && args[0] == L"--reopen-port") {
            app::launch(package.host(), package.active,
                        {L"--install-root", package.root.native(), L"--reopen-port", args[1]});
        } else {
            app::launch(package.host(), package.active, {L"--install-root", package.root.native()});
        }
        return 0;
    } catch (const app::Error& error) {
        return app::show_error(nullptr, error.message);
    }
}
