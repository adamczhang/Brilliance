#include "rad_test.h"
#include "device/transport.h"
#include "plugin/registry.h"

#include <algorithm>
#include <string>
#include <windows.h>

namespace {
namespace transport = rad::transport;

HMODULE loaded(std::string path) {
    std::replace(path.begin(), path.end(), '/', '\\');
    return GetModuleHandleA(path.c_str());
}

TEST(missing_required_kernel_export_is_refused_before_transport_setup) {
    rad::Registry registry;
    CHECK_EQ(registry.load_plugin(BROKEN_DLL, 0), RAD_E_INVAL);
    CHECK(registry.plugins().empty());
    CHECK(!loaded(BROKEN_DLL));
    CHECK_EQ(transport::poll(nullptr, 0), 0);
}

TEST(selected_handle_wins_over_a_loaded_namesake_and_private_exports) {
    rad::Registry other;
    REQUIRE_OK(other.load_plugin(PARTIAL_DLL, 0));
    rad::Registry registry;
    REQUIRE_OK(registry.load_plugin(PRIVATE_DLL, 0));
    REQUIRE_OK(registry.load_plugin(FULL_DLL, 1));
    REQUIRE_OK(registry.load_plugin(REFERENCE_DLL, 2));
    REQUIRE(loaded(PARTIAL_DLL) && loaded(FULL_DLL) && loaded(PARTIAL_DLL) != loaded(FULL_DLL));
    transport::bind(registry.plugins());
    CHECK_EQ(transport::poll(nullptr, 0), 1);
    {
        const transport::View hooks;
        REQUIRE(hooks->traffic && hooks->capture && hooks->ranges && hooks->dump && hooks->counters);
        REQUIRE(hooks->open_gates && hooks->abort_ref);
        CHECK_EQ(hooks->traffic(0, nullptr, 0, nullptr, 0, nullptr), 3);
        REQUIRE_EQ(hooks->defaults.size(), 2u);
        CHECK_EQ(hooks->defaults[0](0, 0, 0, 0), 3);
        CHECK_EQ(hooks->defaults[1](0, 0, 0, 0), 1);
        CHECK_EQ(hooks->open_gates(), 1);
        /* A plugin's own gates: every kernel plugin's, in load order. */
        REQUIRE_EQ(hooks->plugin_gates.size(), 2u);
        CHECK_EQ(hooks->plugin_gates[0](), 13);
        CHECK_EQ(hooks->plugin_gates[1](), 11);
        CHECK_EQ(hooks->abort_ref(), 4);
        CHECK_EQ(hooks->ranges(nullptr, 0), 1);
        CHECK_EQ(hooks->dump(nullptr, 0), 1);
        CHECK_EQ(hooks->counters(nullptr, 0), 1);
    }
    other.close();
    CHECK(!loaded(PARTIAL_DLL));
    auto rank = registry.share();
    registry.close();
    CHECK(loaded(FULL_DLL));
    CHECK_EQ(transport::poll(nullptr, 0), 1);
    const auto generation = transport::View()->generation;
    rank->close();
    CHECK(!loaded(FULL_DLL));
    CHECK_EQ(transport::poll(nullptr, 0), 0);
    CHECK(!transport::View()->dump);
    REQUIRE_OK(registry.load_plugin(PARTIAL_DLL, 0));
    transport::bind(registry.plugins());
    const transport::View hooks;
    CHECK(hooks->generation != generation);
    CHECK_EQ(transport::poll(nullptr, 0), 2);
    CHECK(!hooks->traffic && hooks->defaults.empty());
    CHECK(!hooks->capture && !hooks->ranges && !hooks->dump && !hooks->counters);
    CHECK(!hooks->open_gates && !hooks->abort_ref && hooks->plugin_gates.empty());
}

TEST(host_reference_only_has_no_device_hooks) {
    rad::Registry registry;
    REQUIRE_OK(registry.load_plugin(REFERENCE_DLL, 0));
    transport::bind(registry.plugins());
    const transport::View hooks;
    REQUIRE(hooks->abort_ref);
    CHECK_EQ(hooks->abort_ref(), 4);
    CHECK(!hooks->open_gates && !hooks->counters && !hooks->traffic);
    CHECK_EQ(transport::poll(nullptr, 0), 0);
}
}

RAD_TEST_MAIN()
