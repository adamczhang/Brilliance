#include "common.h"

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    try {
        const auto package = app::resolve_package(app::executable_path().parent_path());
        package.check_path_length();
        app::launch(package.host(), package.active, {L"--install-root", package.root.native()});
        return 0;
    } catch (const app::Error& error) {
        return app::show_error(nullptr, error.message);
    }
}
