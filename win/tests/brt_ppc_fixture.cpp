// Stand-in for both child roles. No engine, HIP, model access or listener.
#if !defined(_WIN32) || defined(RAD_HAVE_HIP)
#error Windows host fixture only
#endif
#include <windows.h>
#include "../brt/ppc_release.h"
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
std::string env(const char* name) {
    const char* p = std::getenv(name);
    return p ? p : "";
}

bool receipt(const std::string& role, const std::string& text) {
    HANDLE file = CreateFileA((role + ".seen").c_str(), GENERIC_WRITE, 0, nullptr,
                              CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    DWORD n = 0;
    const BOOL ok = WriteFile(file, text.data(), static_cast<DWORD>(text.size()), &n, nullptr);
    CloseHandle(file);
    return ok && n == text.size();
}
// No OS processes here. Exercise the same publish/abort/resume gate as the host.
bool release_cases() {
    auto check = [](size_t owned, size_t world, bool staged, int publication,
                    int failed_resume, bool expected, const char* order) {
        std::string trace;
        trace.reserve(16);
        const bool ok = brl::brt::release_ranks(owned, world, staged,
            [&] {
                trace += 'P';
                if (publication < 0) throw 1;
                return publication == 1;
            },
            [&] { trace += 'A'; },
            [&](size_t r) {
                trace += static_cast<char>('0' + r);
                return static_cast<int>(r) != failed_resume;
            });
        return ok == expected && trace == order;
    };
    return check(2, 2, true, 1, -1, true, "P01") &&
           check(4, 4, true, 1, -1, true, "P0123") &&
           check(0, 2, false, 1, -1, false, "A") &&
           check(1, 2, true, 1, -1, false, "A0") &&
           check(2, 2, false, 1, -1, false, "A01") &&
           check(3, 3, true, 1, -1, false, "A012") &&
           check(2, 2, true, 0, -1, false, "PA01") &&
           check(2, 2, true, -1, -1, false, "PA01") &&
           check(4, 4, true, 1, 1, false, "P01A23");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--release-cases") return release_cases() ? 0 : 14;
    if (std::getenv("BRL_BRT_PPC_BOUND") || std::getenv("BRL_BRT_PPC_GENERATION")) {
        receipt("unexpected-bound", "bound child launched with unqualified inputs");
        return 15;
    }
    wchar_t image[32768];
    const DWORD n = GetModuleFileNameW(nullptr, image, 32768);
    if (!n || n >= 32768 || !std::wstring(image, n).ends_with(L"\\bin\\radiance.exe")) {
        receipt("wrong-image", "unexpected child location");
        return 7;
    }
    const auto job = env("BRILLIANCE_PPC_JOB");
    const auto visible = env("HIP_VISIBLE_DEVICES");
    if (argc == 2 && std::string(argv[1]) == "--ppc-probe") {
        if (!job.empty()) return 8;
        if (visible == "5" || visible == "2") {
            if (visible == "5" || !env("FIXTURE_DUPLICATE").empty())
                std::puts("ppc-probe total=1 cards=0 buses=9 bdfs=0000:09:00.0");
            else
                std::puts("ppc-probe total=1 cards=0 buses=3 bdfs=0000:03:00.0");
            return 0;
        }
        // A probe with no list would show the runtime cards the operator left out.
        if (visible.empty()) return receipt("unlisted", "-") ? 8 : 9;
        // The second probe of a list out of order: the same cards, in rising order.
        if (visible == "2,5" && GetFileAttributesA("probe.seen") != INVALID_FILE_ATTRIBUTES) {
            if (!receipt("whole", visible)) return 8;
            if (!env("FIXTURE_SLOW_WHOLE").empty()) Sleep(8000);
            std::puts("ppc-probe total=2 cards=0,1 buses=3,9 bdfs=0000:03:00.0,0000:09:00.0");
            return env("FIXTURE_BAD_WHOLE").empty() ? 0 : 9;
        }
        if (!receipt("probe", visible)) return 8;
        std::puts("ppc-probe total=2 cards=0,1 buses=3,9 bdfs=0000:03:00.0,0000:09:00.0");
        return env("FIXTURE_BAD_PROBE").empty() ? 0 : 9;
    }
    if (argc != 5 || std::string(argv[1]) != "--config" || std::string(argv[2]) != "my profile.yaml" ||
        std::string(argv[3]) != "--ppc-rank") return 10;
    const std::string rank = argv[4];
    if ((rank != "0" && rank != "1") || env("BRILLIANCE_PPC_RANK") != rank ||
        env("BRILLIANCE_PPC_WORLD") != "2" || job.empty()) return 11;
    const auto name = "Local\\Brilliance-" + job + "-ctl";
    const HANDLE ctl = OpenFileMappingA(FILE_MAP_READ, FALSE, name.c_str());
    if (!ctl) return 12;
    CloseHandle(ctl);
    const auto policy = env("FIXTURE_OMP");
    if (!policy.empty() && policy != env("OMP_NUM_THREADS") + "/" + env("OMP_WAIT_POLICY") +
                                      "/" + env("KMP_BLOCKTIME") + "/" + env("KMP_LIBRARY")) return 16;
    const auto resort = env("FIXTURE_LAST_RESORT");
    if (!resort.empty() && resort != env("BRILLIANCE_PPC_LAST_RESORT") + "/") return 17;
    const auto fetched = env("FIXTURE_FETCHED");
    if (!fetched.empty() && fetched != env("BRILLIANCE_PPC_MODELS")) return 18;
    const auto report = job + " " + env("BRILLIANCE_PPC_SUPERVISOR") + " " + visible +
                        " " + env("BRILLIANCE_PPC_RANK_CARD");
    return receipt("rank" + rank, report) ? 0 : 13;
}
