/* ppc_refusals_test.cpp -- what process-per-card refuses, and where it names a model.
 *
 * Brilliance. One process per card exists only to give Windows more pinned memory: it must refuse
 * nothing one process serves, and know no model. Both lists below are therefore exact, so that they
 * shrink on purpose and never grow by accident:
 *   - the refusals (core/ppc/refusals.h), one line a text;
 *   - every line of code that names a model or a model's file in the process-per-card code.
 * A stage that closes a gap deletes its lines here in the same change. Do not add one to make a
 * build pass: a new refusal or a new model name is a decision, not a fix. Host only, no device. */
#include "rad_test.h"
#include "ppc/refusals.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace rad::ppc;
namespace fs = std::filesystem;

namespace {

std::string said_by(unsigned s) {
    std::string out;
    if (s & kSaidByLauncher) out += "launcher ";
    if (s & kSaidAtStart) out += "start ";
    if (s & kSaidPerRequest) out += "request ";
    return out;
}

/* ------------------------------------------------------------------ the model names */

/* From the build: __FILE__ is a mapped path (/brilliance/src), not one on this disk. */
std::string source_root() { return RAD_PPC_SOURCE_ROOT; }

/* The code without its comments, line for line; strings stay (a name is compared as a string). */
std::vector<std::string> code_lines(const std::string& s) {
    std::vector<std::string> out(1);
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 2, "//") == 0) {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (s.compare(i, 2, "/*") == 0) {
            for (i += 2; i < s.size() && s.compare(i, 2, "*/") != 0; ++i)
                if (s[i] == '\n') out.emplace_back();
            i = std::min(i + 2, s.size());
        } else if (s[i] == '"' || s[i] == '\'') {
            const char q = s[i];
            out.back() += s[i++];
            while (i < s.size() && s[i] != q && s[i] != '\n') {
                if (s[i] == '\\' && i + 1 < s.size()) out.back() += s[i++];
                out.back() += s[i++];
            }
            if (i < s.size() && s[i] == q) out.back() += s[i++];
        } else if (s[i] == '\n') {
            out.emplace_back();
            ++i;
        } else {
            out.back() += s[i++];
        }
    }
    return out;
}

/* Lower case, found anywhere in a line. The last two are functions that decide by model name. */
const char* const kNames[] = {
    "deepseek", "ds41", "ds1214", "dspark", "ernie", "glm", "qwen", "nemochonk", "nemosand",
    "nemotron", "bailing", "gemma", "lfm", "llama", "minimax", "hy4", "hunyuan", "kimi", "inkling",
    "mistral", "gptoss", "mimo", "laguna", "solar", "exaone", "spark25", "pearce", "bakon",
    "matilda", "quokka", "exl3", "granite", "falcon", "olmo", "requires_binding", "default_hybrid_off",
};
const char* const kPpc[] = { "ppc_", "ppc::", "link_ctl", "process_per_card", "kEnvPpc", "bound_rank" };

/* The files that hold process-per-card code. `near` 0 reads the whole file; otherwise only lines
 * within that many of a process-per-card condition, for files that serve every model anyway. */
struct Source { const char* path; int near; };
const Source kSources[] = {
    { "core/ppc/advise.cpp", 0 }, { "core/ppc/advise.h", 0 }, { "core/ppc/auto.cpp", 0 },
    { "core/ppc/auto.h", 0 }, { "core/ppc/choose.cpp", 0 },
    { "core/ppc/choose.h", 0 }, { "core/ppc/ctl.cpp", 0 },
    { "core/ppc/ctl.h", 0 }, { "core/ppc/job.cpp", 0 }, { "core/ppc/job.h", 0 },
    { "core/ppc/life.cpp", 0 }, { "core/ppc/life.h", 0 }, { "core/ppc/load_share.cpp", 0 },
    { "core/ppc/load_share.h", 0 }, { "core/ppc/loan.h", 0 }, { "core/ppc/refusals.cpp", 0 },
    { "core/ppc/refusals.h", 0 }, { "core/ppc/rows.cpp", 0 }, { "core/ppc/rows.h", 0 },
    { "core/ppc/session.cpp", 0 }, { "core/ppc/session.h", 0 },
    { "core/ppc/stats.cpp", 0 }, { "core/ppc/stats.h", 0 },
    { "core/ppc/supervise.cpp", 0 }, { "core/ppc/supervise.h", 0 },
    { "core/ppc/wire.cpp", 0 }, { "core/ppc/wire.h", 0 },
    { "core/engine_ppc.cpp", 0 }, { "core/engine.cpp", 0 },
    { "core/build/startup.cpp", 8 }, { "core/build/startup.h", 8 }, { "core/config.cpp", 8 },
    { "core/engine.h", 8 }, { "core/engine_bringup.cpp", 8 }, { "core/engine_draft.cpp", 8 },
    { "core/engine_gen.cpp", 8 }, { "core/gen/replica.cpp", 0 },
    { "core/engine_kld.cpp", 8 }, { "core/engine_kv.cpp", 8 }, { "core/engine_linkprobe.cpp", 8 },
    { "core/engine_load.cpp", 8 }, { "core/engine_lora.cpp", 8 }, { "core/engine_mm.cpp", 8 },
    { "core/engine_rows.cpp", 0 }, { "core/engine_server.cpp", 8 }, { "core/fleet/config.cpp", 8 },
    { "core/fleet/config.h", 8 }, { "core/fleet/fleet.cpp", 8 }, { "core/hf_model.cpp", 8 },
    { "core/entry/arguments.cpp", 8 }, { "core/entry/diagnostics.cpp", 8 },
    { "core/entry/entry.h", 8 }, { "core/entry/ppc_coordinator.cpp", 0 },
    { "core/entry/preflight.cpp", 8 }, { "core/entry/rank.cpp", 0 }, { "core/entry/run.cpp", 8 },
    { "core/main.cpp", 8 }, { "core/mem/vram_budget.cpp", 8 },
    { "core/plugin/loader.cpp", 8 }, { "core/rad_core.h", 8 }, { "core/runtime/ctx.cpp", 8 },
    { "core/sample/sampler.cpp", 8 }, { "core/sched/batch.cpp", 8 }, { "core/sched/batch.h", 8 },
    { "core/sched/scheduler.h", 8 },
    { "win/brt/ppc_agreement_win32.h", 0 }, { "win/brt/ppc_consume_win32.h", 0 },
    { "win/brt/ppc_expert_win32.h", 0 }, { "win/brt/ppc_host.cpp", 0 },
    { "win/brt/ppc_identity_win32.h", 0 }, { "win/brt/ppc_images_win32.h", 0 },
    { "win/brt/ppc_inputs_win32.h", 0 }, { "win/brt/ppc_inspect_win32.h", 0 },
    { "win/brt/ppc_launch.h", 0 }, { "win/brt/ppc_mailbox_win32.h", 0 },
    { "win/brt/ppc_order_win32.h", 0 }, { "win/brt/ppc_profiles.h", 0 },
    { "win/brt/ppc_rank_device_win32.h", 0 }, { "win/brt/ppc_rank_win32.h", 0 },
    { "win/brt/ppc_release.h", 0 }, { "win/brt/ppc_round_win32.h", 0 },
    { "win/brt/ppc_sample_win32.h", 0 }, { "win/brt/ppc_trace_win32.h", 0 },
};

bool has_ppc(const std::string& line) {
    return std::any_of(std::begin(kPpc), std::end(kPpc),
                       [&](const char* w) { return line.find(w) != std::string::npos; });
}

/* "<file> <name> <lines of code naming it>", sorted. */
std::vector<std::string> model_name_sites() {
    std::vector<std::string> out;
    for (const Source& s : kSources) {
        const std::vector<std::string> lines = code_lines(read_file(source_root() + "/" + s.path));
        if (lines.size() < 2) {
            out.push_back(std::string(s.path) + " is missing: update kSources");
            continue;
        }
        std::vector<char> read(lines.size(), s.near == 0);
        for (size_t i = 0; s.near && i < lines.size(); ++i)
            if (has_ppc(lines[i]))
                for (size_t k = i > (size_t)s.near ? i - s.near : 0;
                     k < lines.size() && k <= i + s.near; ++k)
                    read[k] = 1;
        std::map<std::string, int> n;
        for (size_t i = 0; i < lines.size(); ++i) {
            if (!read[i]) continue;
            std::string low = lines[i];
            for (char& c : low) c = (char)std::tolower((unsigned char)c);
            for (const char* name : kNames)
                if (low.find(name) != std::string::npos) ++n[name];
        }
        for (const auto& [name, count] : n)
            out.push_back(std::string(s.path) + " " + name + " " + std::to_string(count));
    }
    std::sort(out.begin(), out.end());
    return out;
}

void check_same(const std::vector<std::string>& want, const std::vector<std::string>& got,
                const char* what) {
    std::vector<std::string> gone, fresh;
    std::set_difference(want.begin(), want.end(), got.begin(), got.end(), std::back_inserter(gone));
    std::set_difference(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(fresh));
    for (const std::string& s : gone) fprintf(stderr, "    no longer there; delete it here: %s\n", s.c_str());
    for (const std::string& s : fresh) fprintf(stderr, "    new %s: %s\n", what, s.c_str());
    CHECK(gone.empty());
    CHECK(fresh.empty());
}

}  /* namespace */

/* Group, id, who says it, and "config" when the configuration alone shows it. */
TEST(the_refusals_are_exactly_these) {
    std::vector<std::string> want = {
        "E generator-adapters: start",
        "F model-placement: launcher request config",
        "F model-placement: launcher request config",
        "F model-placement: request",
        "F pipeline-prototype: start",
        "F pipeline-prototype: start",
        "- mailbox-sections-off: start",
        "- p2p-on: launcher config",
        "- p2p-on: start config",
        "- p2p-on: start config",
    };
    std::vector<std::string> got;
    size_t n = 0;
    const Refusal* all = refusals(&n);
    for (size_t i = 0; i < n; ++i) {
        std::string s = std::string(1, (char)all[i].group) + " " + all[i].id + ": " + said_by(all[i].said);
        if (all[i].config) s += "config";
        while (s.back() == ' ') s.pop_back();
        got.push_back(s);
    }
    std::sort(want.begin(), want.end());
    std::sort(got.begin(), got.end());
    check_same(want, got, "refusal");
}

TEST(a_refusal_is_said_as_its_row_has_it) {
    CHECK_EQ(refusal_text(Refuse::GeneratorAdapters),
             std::string("a generator's LoRA adapters are not carried yet; start it without --lora, --lora-dir "
                         "and --max-loras"));
    /* An argument is taken as it is, even one that looks like a placeholder. */
    CHECK_EQ(refusal_text(Refuse::MailboxSections, { "{}" }).substr(0, 30),
             std::string("BRILLIANCE_MAILBOX_SECTIONS={}"));
    size_t n = 0;
    const Refusal* all = refusals(&n);
    std::set<std::string> texts;
    std::map<std::string, Group> group;
    for (size_t i = 0; i < n; ++i) {
        CHECK(&refusal(all[i].key) == &all[i]);
        CHECK(texts.insert(all[i].text).second);
        CHECK(all[i].said != 0);
        CHECK(group.emplace(all[i].id, all[i].group).first->second == all[i].group);
    }
}

TEST(the_process_per_card_code_names_only_these_models) {
    std::vector<std::string> want = {
        "core/build/startup.cpp deepseek 1",
        "core/engine.h ds41 1",
        "core/engine_bringup.cpp qwen 3",
        "win/brt/ppc_agreement_win32.h dspark 3",
        "win/brt/ppc_agreement_win32.h ernie 5",
        "win/brt/ppc_agreement_win32.h glm 3",
        "win/brt/ppc_expert_win32.h dspark 1",
        "win/brt/ppc_expert_win32.h ernie 1",
        "win/brt/ppc_expert_win32.h glm 1",
        "win/brt/ppc_host.cpp ds1214 1",
        "win/brt/ppc_identity_win32.h bailing 2",
        "win/brt/ppc_identity_win32.h bakon 12",
        "win/brt/ppc_identity_win32.h deepseek 8",
        "win/brt/ppc_identity_win32.h ds1214 10",
        "win/brt/ppc_identity_win32.h ds41 1",
        "win/brt/ppc_identity_win32.h dspark 6",
        "win/brt/ppc_identity_win32.h ernie 5",
        "win/brt/ppc_identity_win32.h exl3 2",
        "win/brt/ppc_identity_win32.h glm 5",
        "win/brt/ppc_identity_win32.h gptoss 1",
        "win/brt/ppc_identity_win32.h hy4 1",
        "win/brt/ppc_identity_win32.h mistral 1",
        "win/brt/ppc_identity_win32.h pearce 4",
        "win/brt/ppc_identity_win32.h qwen 4",
        "win/brt/ppc_images_win32.h dspark 5",
        "win/brt/ppc_images_win32.h ernie 8",
        "win/brt/ppc_images_win32.h glm 3",
        "win/brt/ppc_inputs_win32.h ernie 3",
        "win/brt/ppc_inputs_win32.h glm 3",
        "win/brt/ppc_order_win32.h bailing 7",
        "win/brt/ppc_order_win32.h deepseek 1",
        "win/brt/ppc_order_win32.h dspark 1",
        "win/brt/ppc_order_win32.h ernie 11",
        "win/brt/ppc_order_win32.h exl3 4",
        "win/brt/ppc_order_win32.h gemma 4",
        "win/brt/ppc_order_win32.h glm 6",
        "win/brt/ppc_order_win32.h gptoss 1",
        "win/brt/ppc_order_win32.h hunyuan 1",
        "win/brt/ppc_order_win32.h inkling 1",
        "win/brt/ppc_order_win32.h lfm 2",
        "win/brt/ppc_order_win32.h llama 1",
        "win/brt/ppc_order_win32.h minimax 2",
        "win/brt/ppc_order_win32.h mistral 4",
        "win/brt/ppc_order_win32.h nemotron 2",
        "win/brt/ppc_order_win32.h qwen 17",
        "win/brt/ppc_order_win32.h spark25 1",
        "win/brt/ppc_profiles.h dspark 23",
        "win/brt/ppc_profiles.h ernie 11",
        "win/brt/ppc_profiles.h glm 6",
        "win/brt/ppc_rank_win32.h ds1214 2",
        "win/brt/ppc_trace_win32.h dspark 1",
        "win/brt/ppc_trace_win32.h ernie 8",
        "win/brt/ppc_trace_win32.h glm 4",
    };
    std::sort(want.begin(), want.end());
    check_same(want, model_name_sites(), "model name in the process-per-card code");
}

/* A core file that starts to branch on process-per-card joins kSources, so its names are read. */
TEST(every_core_file_with_process_per_card_code_is_read) {
    std::set<std::string> listed;
    for (const Source& s : kSources) listed.insert(s.path);
    const std::string root = source_root();
    size_t seen = 0;
    for (const char* dir : { "/core", "/win/brt" })
        for (const auto& e : fs::recursive_directory_iterator(root + dir)) {
            const std::string ext = e.path().extension().string();
            if (!e.is_regular_file() || (ext != ".cpp" && ext != ".h")) continue;
            const std::string rel = e.path().generic_string().substr(root.size() + 1);
            const bool brt = rel.compare(0, 8, "win/brt/") == 0;
            if (brt && rel.compare(0, 12, "win/brt/ppc_") != 0) continue;
            const std::vector<std::string> lines = code_lines(read_file(e.path().string()));
            if (!brt && rel.compare(0, 9, "core/ppc/") != 0 &&
                std::none_of(lines.begin(), lines.end(), has_ppc)) continue;
            ++seen;
            if (!listed.count(rel)) fprintf(stderr, "    not in kSources: %s\n", rel.c_str());
            CHECK(listed.count(rel));
        }
    CHECK_EQ(seen, listed.size());
}

RAD_TEST_MAIN()
