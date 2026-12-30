/* Brilliance (issue #7): radiance --list-cards (list_cards.h says what it prints and why). It took
 * the place of a PowerShell probe that compiled these three HIP calls with Add-Type, which antivirus
 * heuristics read as a loader. Built into every Windows radiance; without HIP it says so. */
#if defined(_WIN32)

#include "list_cards.h"
#include "os/os.h"
#include "brt/brt.h"   /* Brilliance (BRT W1): the device gate, before the first HIP call */

#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
#include <hip/hip_runtime.h>
#endif

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace rad {

namespace {

std::string cards_text() {
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    /* The first HIP call is next. radiance's main started the host and decided the selection
     * (core/main.cpp, list_cards_hosted), so this passes through and records the device as
     * reached; a caller with no host has the selection decided here, and anything but the
     * reference ends the process with exit 2 before HIP is asked (win/brt/brt.h). */
    brl::brt::device_gate();
    int n = 0;
    const hipError_t rc = hipGetDeviceCount(&n);
    if (rc == hipErrorNoDevice) return "count 0\n";
    if (rc != hipSuccess) return "error hipGetDeviceCount " + std::to_string((int)rc) + "\n";
    std::string s = "count " + std::to_string(n) + "\n";
    for (int d = 0; d < n; ++d) {
        int integrated = 0;
        if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, d) != hipSuccess) integrated = -1;
        char id[64] = {};
        if (hipDeviceGetPCIBusId(id, (int)sizeof id, d) == hipSuccess && id[0])
            s += "device " + std::to_string(d) + " " + id + " " + std::to_string(integrated) + "\n";
        else
            s += "device " + std::to_string(d) + " ? " + std::to_string(integrated) + "\n";
    }
    return s;
#else
    return "error no HIP runtime in this build\n";
#endif
}

int usage(const char* what) {
    std::fprintf(stderr, "radiance --list-cards: %s\n"
                         "usage: radiance --list-cards [--out FILE [--for-pid PID]]\n"
                         "  the HIP runtime's devices with their PCI addresses (Brilliance Server.cmd option -Bus)\n", what);
    return 2;
}

}   // namespace

int list_cards_main(int argc, char** argv) {
    std::string out;
    long long for_pid = -1;
    for (int i = 2; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--out" && i + 1 < argc && *argv[i + 1] && out.empty()) {
            out = argv[++i];
        } else if (s == "--for-pid" && i + 1 < argc && for_pid < 0) {
            char* end = nullptr;
            errno = 0;
            const long long v = std::strtoll(argv[++i], &end, 10);
            if (!end || *end || errno || v <= 0) return usage("--for-pid takes a process id");
            for_pid = v;
        } else {
            return usage(("'" + s + "' is not taken here").c_str());
        }
    }
    if (for_pid > 0 && out.empty()) return usage("--for-pid goes with --out");

    const std::string text = cards_text();
    if (out.empty()) {
        std::fputs(text.c_str(), stdout);
        std::fflush(stdout);
        return 0;
    }
    const std::string part = out + ".part";
    FILE* f = std::fopen(part.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "radiance --list-cards: cannot write %s: %s\n", part.c_str(), std::strerror(errno));
        return 1;
    }
    const bool wrote = std::fputs(text.c_str(), f) >= 0;
    const bool closed = std::fclose(f) == 0;
    if (!wrote || !closed) {
        std::remove(part.c_str());
        std::fprintf(stderr, "radiance --list-cards: cannot write %s\n", part.c_str());
        return 1;
    }
    // Whoever asked has gone (it stopped waiting): nothing will read the answer.
    if (for_pid > 0 && !os::process_alive(for_pid)) {
        std::remove(part.c_str());
        return 0;
    }
    std::remove(out.c_str());
    if (std::rename(part.c_str(), out.c_str()) != 0) {
        std::fprintf(stderr, "radiance --list-cards: cannot rename %s to %s: %s\n", part.c_str(), out.c_str(),
                     std::strerror(errno));
        std::remove(part.c_str());
        return 1;
    }
    return 0;
}

}   // namespace rad

#endif  // _WIN32
