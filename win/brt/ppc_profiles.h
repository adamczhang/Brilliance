/* Private W6 desk classifier. Input is the untouched fleet::parse result after
 * resolve_beside, before assigning a rank. No file opens, environment reads,
 * plugin loads or launch decision. Keep DS1214's separate policy intact. */
#pragma once

#include "brt/ppc_launch.h"
#include "fleet/config.h"
#include "ppc/supervise.h"
#include "util/kernel_list.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace brl::brt::ppc_profiles {

enum class Family { Unsupported, Ernie55Iq3rsDspark, Glm53FlashMtp };

// Same fields and units as bind117.py's stat record. These identify stale
// observations only. They cannot substitute for a protected Win32 FileStamp.
struct RecordedFile {
    std::uint64_t bytes{}, mtime_ns{}, file_id{};
    bool operator==(const RecordedFile&) const = default;
};

// Caller supplies independent roots and observations for the exact inputs.
struct Inputs {
    std::string profiles_root, build_root;
    ppc_launch::Digest profile_sha{}, expert_sha{};
    std::uint64_t expert_bytes{};
    RecordedFile model;
    std::optional<RecordedFile> external_template;
};

namespace detail {
struct Rule {
    Family family;
    const char *yaml, *name, *model, *expert, *chat, *kernels;
    RecordedFile container;
    std::optional<RecordedFile> external_template;
    std::uint64_t expert_bytes;
    const char *profile_sha, *expert_sha;
};

// bind117 inputs.json, cross-checked with the native126 and plugins126
// profile hashes. These are configured kernels, before import expansion.
inline constexpr Rule ernie{
    Family::Ernie55Iq3rsDspark, "ernie55-4card-iq3rs-ppc-dspark-b32.yaml", "ernie-5.5-flash",
    "D:/models/hf/gostar77/ernie-5.5-flash-iq8r-dspark-radiance/ernie55-iq3rs-iq8r-h8-dspark-experimental.rad",
    "ernie55-expert-profile.json",
    "D:/models/hf/gostar77/ernie-5.5-flash-iq8r-dspark-radiance/ernie55-chat-template.jinja",
    "libr4d_ernie55,libr4d", {128977899840ull, 1796593064914612700ull, 1125899906848772ull},
    RecordedFile{3114, 1795975401359288800ull, 4785074604542841ull}, 235705,
    "fc80d801714bb43c39ea7f58f5baa0f8e0df94adee4c5761aa4ef01f1ceb281c",
    "5977c0d946a9469f0d8797fbeffe561f88529b73a24280d5f0fd71a68d1cc6d0"
};
inline constexpr Rule glm{
    Family::Glm53FlashMtp, "glm53-flash-4card-ppc-decode-mtp-b32.yaml", "glm-5.3-flash",
    "D:/models/hf/AustinM731/glm-5.3-flash-iqr-v4-mtp/glm53-flash-iqr-v4-mtp.rad",
    "glm53-expert-profile.json", "", "glm,libr4d,libavx,libref",
    {174594022936ull, 1796733103600070200ull, 1125899906846774ull}, std::nullopt, 146589,
    "c1df177e51c11ab58d1ec0e042299c8b776c767ba1b209b5a2093305f8143bad",
    "2d544bd97d048f0e369c626a5d9e3cb53982f8fe50622d7d9d5285057c7f59f7"
};

inline bool digest(const ppc_launch::Digest& bytes, std::string_view hex) {
    constexpr char digits[] = "0123456789abcdef";
    if (hex.size() != 2 * bytes.size()) return false;
    for (std::size_t i = 0; i < bytes.size(); ++i)
        if (hex[2 * i] != digits[bytes[i] >> 4] || hex[2 * i + 1] != digits[bytes[i] & 15]) return false;
    return true;
}

// Canonical Windows spelling only. This lexical check cannot establish file identity.
inline bool root(std::string_view s) {
    if (s.size() < 4 || s.size() > 4000 || s[0] < 'A' || s[0] > 'Z' || s.substr(1, 2) != ":\\" ||
        s.find_first_of(":/;*?\"<>|", 2) != s.npos || s.back() == '\\') return false;
    for (unsigned char c : s) if (c < 32) return false;
    s.remove_prefix(3);
    while (!s.empty()) {
        const auto split = s.find('\\');
        const auto part = s.substr(0, split);
        if (part.empty() || part.back() == '.' || part.back() == ' ') return false;
        if (split == s.npos) break;
        s.remove_prefix(split + 1);
    }
    return true;
}

inline bool single(const rad::fleet::FleetConfig& f) {
    if (f.models.size() != 1 || !f.virtuals.empty() || !f.groups.empty() || !f.cards.empty() ||
        !f.card_headroom_mib.empty() || f.log_set || !f.capabilities_cache.empty() ||
        f.host_mib || !f.disk_tier.empty() || f.pinned_numa_node != -1 || f.queue_reserve ||
        f.load_timeout_ms != 1200000 || f.drain_timeout_ms != 30000 || f.swap_hold_ms ||
        f.keepalive_ms != 10000 || f.stuck_exit_ms != 60000 || !f.warm_up || f.max_in_flight)
        return false;
    const auto& m = f.models.front();
    return m.preloads(1) && m.preload == rad::fleet::ModelEntry::Preload::Auto && !m.pin &&
           !m.priority && !m.ttl_ms && m.cards.empty() && m.card_headroom_mib.empty() &&
           m.aliases.empty() && m.capabilities.empty() && m.metadata.empty() &&
           m.flex == rad::fleet::FlexSpec{} && m.park == rad::fleet::ParkSpec{};
}

// Mirror Reader::build_model ordering, including the flag-only booleans.
// weights-disk-tier: false contributes no argument. Its YAML bytes are pinned.
inline bool arguments(const rad::fleet::ModelEntry& m, const Rule& r, const std::string& expert) {
    const bool dspark = r.family == Family::Ernie55Iq3rsDspark;
    std::vector<std::string> args{
        "--host", "127.0.0.1", "--port", "8000", "--kernels", r.kernels,
        "--process-per-card", "true", "--ppc-pin-limit-gib", "100", "--gpu-headroom-mib", "960",
        "--served-model-name", r.name
    };
    const std::string model = "models." + m.name;
    std::map<std::string, std::string> given{
        {"--host", "server.host"}, {"--port", "server.port"}, {"--kernels", "server.kernels"},
        {"--process-per-card", "server.process-per-card"}, {"--ppc-pin-limit-gib", "server.ppc-pin-limit-gib"},
        {"--gpu-headroom-mib", "memory.gpu-headroom-mib"}, {"--served-model-name", model},
        {"--radiance-home", "environment (RADIANCE_HOME)"}
    };
    const auto add = [&](const std::string& key, const std::string& value) {
        args.push_back("--" + key);
        given.emplace(args.back(), model + "." + key);
        if (!value.empty()) args.push_back(value);
    };
    add("deterministic", "");
    if (dspark) add("draft-window", "adaptive");
    add("expert-profile", expert);
    add("expert-ram-mib", "0");
    add("host-pool-mib", dspark ? "20480" : "57344");
    if (!dspark) add("kv-cache-dtype", "i8");
    add("max-model-len", dspark ? "32768" : "65536");
    add("max-num-batched-tokens", "2048");
    add("max-num-seqs", "1");
    if (!dspark) add("mm-max-patches", "0");
    add("model", r.model);
    add("num-speculative-tokens", dspark ? "7" : "2");
    if (dspark) add("override-chat-template", r.chat);
    add("p2p", "off");
    add("placement", "expert_tiered");
    add("prefill-stage", dspark ? "on" : "auto");
    if (dspark) {
        add("shard-attn", "on");
        add("shard-trunk", "on");
    }
    add("tp", "4");
    add("tp-wire", "exact");
    add("weight-prefetch", "off");
    return m.args == args && m.cfg.given == given;
}

// Only the bundled head and the two window settings below are in scope.
// Compare even the inactive controls, which can become effective on retune.
inline auto draft_controls(const rad::Config& c) {
    return std::tie(c.spec_ngram, c.spec_ngram_min, c.spec_ngram_max, c.draft_short_from,
        c.draft_max_lanes, c.draft_min_accept, c.draft_depth0, c.draft_probe, c.draft_probe_backoff,
        c.draft_hybrid, c.draft_hybrid_match, c.draft_hybrid_max, c.dspark_walk, c.draft_coupling,
        c.draft_verify_block, c.draft_verify_traversal, c.draft_depth_adaptive, c.draft_depth_max,
        c.draft_depth_min, c.draft_depth_lag, c.draft_depth_stat, c.draft_depth_stop,
        c.draft_depth_lawless, c.draft_depth_load, c.draft_depth_load_from, c.draft_depth_load_min,
        c.draft_depth_explore, c.draft_depth_load_late, c.draft_depth_load_online,
        c.draft_depth_load_tok_ms, c.draft_depth_load_row_ms, c.draft_depth_load_round_ms,
        c.draft_depth_load_jump_ms, c.draft_suffix, c.draft_suffix_min_match, c.draft_suffix_max,
        c.draft_suffix_min_score, c.n_spec_head, c.pipe_remote_drafter, c.checkpoint_draft_window,
        c.draft_model, c.draft_expert_placement, c.draft_expert_placement_given, c.debug_draft_oracle);
}

inline bool common(const rad::Config& c) {
    const rad::Config defaults;
    return c.process_per_card && c.ppc_rank == -1 && c.tp == 4 && c.devices.empty() &&
           c.ppc_pin_limit_gib == 100.0 && c.tp_wire_exact == 1 && c.p2p == rad::RAD_P2P_OFF &&
           !c.tp_attn_rows && c.tp_wire_min_kb == defaults.tp_wire_min_kb &&
           c.deterministic && !c.weight_prefetch && c.row_prefetch &&
           c.host == "127.0.0.1" && c.port == 8000 && c.api_key.empty() && c.api_key_env.empty() &&
           !c.keyless_remote_access && c.allow_hosts.empty() && c.trusted_proxies.empty() &&
           c.max_seqs == 1 && c.max_tok == 2048 && c.placement == "expert_tiered" &&
           c.gpu_headroom_mib == 960 && !c.gpu_memory_mib && c.card_headroom_mib.empty() &&
           c.host_headroom_mib == defaults.host_headroom_mib && c.host_pool_noncoherent &&
           !c.weights_disk_tier && !c.weights_file_relayout && !c.expert_ram_mib &&
           c.expert_split.empty() && c.expert_pin_top == 0 && !c.vram_weights_mib && !c.vram_kv_mib &&
           !c.kv_resident && !c.kv_streams && !c.kv_host_tokens && !c.prefix_cache_mib &&
           c.ngram_placement == rad::TablePlacement::Auto && !c.ngram_warm &&
           c.ngram_resolved == defaults.ngram_resolved && !c.embedding_host_mib &&
           c.ngram_share_dir.empty() && c.ngram_disk_dir.empty() &&
           c.embedding_placement == defaults.embedding_placement && !c.embedding_placement_given &&
           c.tower_placement == defaults.tower_placement && !c.tower_placement_given &&
           !c.plan_only && c.plan_estimate_bus == -1 && c.plan_profile_label.empty() &&
           !c.copyless_residents && !c.debug_graph && !c.proceed_incompatible && !c.accept_reference_kernels &&
           c.prefill_model.empty() && c.plugin_options.empty() && c.weight_sidecar.empty() &&
           c.download_dir.empty() && c.model_revision.empty() && c.override_add_bos == -1 &&
           c.generation_config.empty() && c.chat_template_kwargs.empty() && !c.media_flags_set() &&
           c.lora.dir.empty() && !c.lora.max_rank && c.lora.targets.empty() &&
           !c.documents && c.mm_audio_frames == -1 && !c.autodiagnose && !c.live_view &&
           c.control_vector_file.empty() && !c.control_vector_slots && !c.control_vector_given &&
           draft_controls(c) == draft_controls(defaults) && rad::ppc::config_refusals(c).empty();
}
}  // namespace detail

// A match identifies a candidate only. Auto n-gram placement, a nonempty
// expert profile and speculation all remain outside the bound rank contract.
[[nodiscard]] inline Family classify(const rad::fleet::FleetConfig& f, const Inputs& in) {
    constexpr auto no = Family::Unsupported;
    if (!detail::single(f) || !detail::root(in.profiles_root) || !detail::root(in.build_root)) return no;
    const auto& m = f.models.front();
    const auto& c = m.cfg;
    const bool dspark = m.name == detail::ernie.name;
    const auto& r = dspark ? detail::ernie : detail::glm;
    if (m.name != r.name || c.served_model_name != r.name || c.model != r.model ||
        c.override_chat_template != r.chat || in.model != r.container ||
        in.expert_bytes != r.expert_bytes || in.external_template != r.external_template ||
        !detail::digest(in.profile_sha, r.profile_sha) || !detail::digest(in.expert_sha, r.expert_sha))
        return no;

    const auto dir = in.profiles_root + "\\red\\";
    const auto expert = dir + "../" + r.expert;  // resolve_beside preserves the relative tail
    const auto stock = in.build_root + "\\radiance_home";
    const auto homes = dspark ? in.build_root + "\\radiance_home_ernie55;" + stock : stock;
    if (f.path != dir + r.yaml || c.expert_profile != expert || c.radiance_home != homes ||
        c.kernel_hierarchy != rad::rad_split_kernel_list(r.kernels) ||
        !detail::arguments(m, r, expert) || !detail::common(c)) return no;

    // config_parse divides the YAML pool across all four ranks.
    if (c.host_pool_mib != (dspark ? 5120 : 14336) || c.max_ctx != (dspark ? 32768 : 65536) ||
        c.kv_cache_dtype != (dspark ? "bf16" : "i8") || c.mm_max_patches != (dspark ? -1 : 0) ||
        c.prefill_stage_static != dspark || c.shard_attn != (dspark ? 1 : 0) ||
        c.shard_trunk != (dspark ? 1 : 0) || c.n_spec != (dspark ? 7 : 2) ||
        c.draft_window != (dspark ? rad::DraftWindow::Adaptive : rad::DraftWindow::Fixed)) return no;
    return r.family;
}

}  // namespace brl::brt::ppc_profiles
