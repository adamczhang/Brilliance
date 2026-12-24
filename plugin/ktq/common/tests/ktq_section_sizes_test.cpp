/* ktq_section_sizes_test.cpp -- Brilliance: each KTQ all-reduce sizes its process-per-card section by the
 * block count its own buffers use. Reads the kernel sources; argv[1] is plugin/ktq/plugins.
 *
 * The kernels index the flags and the counters by a block count fixed in each plugin's build_inst. The
 * section path there has to use the count the in-process path uses. KTQ r0.7.7 moved the two-rank flags
 * from max_blocks (64) to flag_blocks (256) and the section path merged without a conflict on the old one:
 * the kernels would have written past the section's flags. */
#include <cstdio>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <string>

static std::set<std::string> counts(const std::string& t) {
    static const std::regex word("in->([a-z]+_blocks)");
    std::set<std::string> out;
    for (std::sregex_iterator i(t.begin(), t.end(), word), e; i != e; ++i) out.insert((*i)[1].str());
    return out;
}

int main(int argc, char** argv) {
    if (argc != 2) return std::fprintf(stderr, "usage: ktq_section_sizes_test <plugin/ktq/plugins>\n"), 2;
    int bad = 0;
    for (const char* f : { "libr4d_nemochonk/r4d_ar_wres_write.hip", "libr4d_nemochonk/r4d_ar_wres_nrank.hip",
                           "libr4d_museglimmer/r4d_muse_ar_sandwich.hip" }) {
        std::ifstream in(std::string(argv[1]) + "/" + f, std::ios::binary);
        const std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const size_t none = std::string::npos;
        const size_t at = s.find("if (ktq_ppc::on()) {"), end = at == none ? none : s.find("#endif", at);
        size_t stop = end == none ? none : s.find("struct CacheKey", end);
        if (end != none && stop == none) stop = s.find("struct ArnKey", end);
        if (stop == none) {
            std::printf("FAIL %s: %s\n", f, s.empty() ? "cannot be read" : "its section path was not found");
            ++bad;
            continue;
        }
        const std::set<std::string> section = counts(s.substr(at, end - at)), own = counts(s.substr(end, stop - end));
        const bool ok = section.size() == 1 && section == own;
        std::printf("%s %s: the section uses", ok ? "ok  " : "FAIL", f);
        for (const std::string& w : section) std::printf(" %s", w.c_str());
        std::printf(", its own buffers");
        for (const std::string& w : own) std::printf(" %s", w.c_str());
        std::printf("\n");
        bad += !ok;
    }
    return bad ? 1 : 0;
}
