/* abi_layout_test.cpp -- the ABI's struct layouts, pinned.
 *
 * Plugins are built apart from the engine, so a struct's layout is the contract: a field that moves
 * or changes size under one RAD_ABI_VERSION is read at the wrong offset by every plugin built
 * before it, and a field appended past a struct's end is read past the end of an older engine's
 * copy, so either bumps the version (rad_abi.h) -- a change on a feature branch does not pick that
 * number; the release that ships it assigns the number and regenerates abi_layout_table.h together
 * with the bump. The on-disk structs of rad_format.h (and the encoding records serialised into a
 * container) are the .rad format itself.
 *
 * Checked: a C translation unit (abi_c_test.c, strict C11) lays every struct out as C++ does; every
 * struct's listed fields account for its size, so the list in rad_abi_layout_rows.h is complete; and
 * the layout agrees with the table below, taken at RAD_ABI_VERSION 54 and RAD_FORMAT_VER 2. Under
 * those versions a listed field may not move or change size, an ABI struct may only grow by fields
 * past its old end, and an on-disk struct may not change at all. The table is a snapshot of the
 * headers: nothing else states the layout. When it disagrees the test prints the live table.
 */
#include "rad_test.h"

#include "rad_abi.h"
#include "rad_builder.h"
#include "rad_device.h"
#include "rad_encoding.h"
#include "rad_expert_split.h"
#include "rad_format.h"
#include "rad_philox.h"
#include "rad_planes.h"
#include "rad_plugin.h"
#include "rad_quant.h"
#include "rad_runtime.h"
#include "rad_sample.h"
#include "rad_spechub.h"
#include "rad_types.h"
#include "rad_yarn.h"

#include "abi_layout.h"
#include "plugin/plugin_abi_check.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

struct Row {
    std::string type, field;
    size_t offset = 0, size = 0, align = 1;
};

/* The C++ view, from the same row list as abi_c_test.c. */
std::vector<Row> cpp_rows() {
    return {
#define ABI_STRUCT(T)   Row{ #T, "", 0, sizeof(T), alignof(T) },
#define ABI_FIELD(T, f) Row{ #T, #f, offsetof(T, f), sizeof(((T*)0)->f), \
                             alignof(decltype(((T*)0)->f)) },
#include "rad_abi_layout_rows.h"
#undef ABI_STRUCT
#undef ABI_FIELD
    };
}

/* The layout at RAD_ABI_VERSION 54 / RAD_FORMAT_VER 2 (see the file header). */
constexpr uint32_t kTableAbi = 54, kTableFormat = 2;
const AbiRow kTable[] = {
#include "abi_layout_table.h"
};

/* The .rad container's records: they may not change at all under one RAD_FORMAT_VER. */
const std::set<std::string> kOnDisk = { "RadEncPlane", "RadEncoding", "RadFileEntry",
                                        "RadFileHeader", "RadFileKV", "RadFilePlane",
                                        "RadFileProfile", "RadVocabHeader", "RadVocabStep" };

void print_table(const std::vector<Row>& rows) {
    fprintf(stderr, "    the live table (abi_layout_table.h):\n");
    for (const Row& r : rows)
        fprintf(stderr, "{ \"%s\", \"%s\", %zu, %zu },\n", r.type.c_str(), r.field.c_str(),
                r.offset, r.size);
}

}  /* namespace */

#if defined(_WIN64) && (defined(_M_X64) || defined(__x86_64__))
TEST(the_windows_loader_requires_the_current_abi_fingerprint) {
    CHECK_EQ(RAD_ABI_VERSION, 54u);
    CHECK_EQ(rad_abi_layout(), 0xf1388a94613a4442ull);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    CHECK(!rad::plugin_abi_layout_matches(0xf522516bd1b5d30bull));
    CHECK(!rad::plugin_abi_layout_matches(0x9590ed9d8b3fea05ull));
    CHECK(rad::plugin_abi_layout_matches(rad_abi_layout()));
    CHECK(!rad::plugin_abi_layout_matches(0x9c9e47f4e54c4b19ull));
    CHECK(!rad::plugin_abi_layout_matches(0x7f149ddad09b7e69ull));
    CHECK(!rad::plugin_abi_layout_matches(0x9a22f6fcbbdfb824ull));  /* ABI 51 (Radiance 2.10.1) */
    CHECK(!rad::plugin_abi_layout_matches(0x93378f09242847a1ull));  /* ABI 52 (Radiance 2.11.0) */
    CHECK(!rad::plugin_abi_layout_matches(0x22b3adddab06a1cfull));  /* ABI 52 (Radiance 2.12.1) */
    CHECK(!rad::plugin_abi_layout_matches(0x5488a4a0ed44592aull));  /* ABI 53 (Radiance 2.13.0) */
    CHECK(!rad::plugin_abi_layout_matches(0xed75eaf9bb5fc7f8ull));  /* stock Radiance ABI 54 */
}

TEST(the_windows_sdk_descriptor_is_bounded_and_identical_in_c_and_cpp) {
    const uint8_t expected[] = { 'B','R','L','1', 28,0,0,0, 2,0,0,0, 54,0,0,0,
                                 232,0,0,0, 0,1,0,0, 64,2,0,0 };
    for (auto query : { brl_plugin_sdk_v1, brl_write_plugin_sdk_v1 }) {
        uint8_t bytes[30];
        std::memset(bytes, 0xab, sizeof bytes);
        CHECK_EQ(query(nullptr, UINT32_MAX), 28u);
        for (uint32_t count = 0; count < 28; ++count) CHECK_EQ(query(bytes + 1, count), 28u);
        for (auto byte : bytes) CHECK_EQ(byte, 0xab);
        CHECK_EQ(query(bytes + 1, 29), 28u);
        CHECK_EQ(std::memcmp(bytes + 1, expected, sizeof expected), 0);
        CHECK_EQ(bytes[0], 0xab);
        CHECK_EQ(bytes[29], 0xab);
    }
}

TEST(the_first_bad_export_stops_the_windows_abi_check) {
    using rad::AbiFailure;
    static uint32_t count, baseline;
    static uint64_t hash;
    static int corrupt, calls;
    auto check = [](AbiFailure expected, int lookups, int invocations, const char* absent = "") {
        int resolved = 0;
        calls = 0;
        const auto result = rad::check_plugin_abi([&](const char* name) -> void* {
            ++resolved;
            if (!std::strcmp(name, absent)) return nullptr;
            if (!std::strcmp(name, "rad_plugin_abi_version"))
                return reinterpret_cast<void*>(+[] { ++calls; return baseline; });
            if (!std::strcmp(name, "brl_plugin_sdk_v1"))
                return reinterpret_cast<void*>(+[](void* dst, uint32_t capacity) {
                    ++calls;
                    if (capacity != 28) return 0u;
                    brl_plugin_sdk_v1(dst, capacity);
                    if (corrupt >= 0) static_cast<uint8_t*>(dst)[corrupt] ^= 1;
                    return count;
                });
            if (!std::strcmp(name, "rad_plugin_abi_layout"))
                return reinterpret_cast<void*>(+[] { ++calls; return hash; });
            return nullptr;
        });
        CHECK(result.failure == expected);
        CHECK_EQ(resolved, lookups);
        CHECK_EQ(calls, invocations);
    };
    baseline = 49;
    check(AbiFailure::missing_version, 1, 0, "rad_plugin_abi_version");
    check(AbiFailure::version, 1, 1);
    baseline = 53;
    check(AbiFailure::version, 1, 1);
    baseline = RAD_ABI_VERSION;
    check(AbiFailure::missing_sdk, 2, 1, "brl_plugin_sdk_v1");
    corrupt = 0;
    for (uint32_t bad : { 0u, 12u, 29u, UINT32_MAX }) {
        count = bad;
        check(AbiFailure::response_size, 2, 2);
    }
    count = 28;
    for (auto failure : { AbiFailure::magic, AbiFailure::descriptor_size, AbiFailure::epoch,
                          AbiFailure::baseline, AbiFailure::probe, AbiFailure::context, AbiFailure::batch }) {
        check(failure, 2, 2);
        corrupt += 4;
    }
    corrupt = -1;
    check(AbiFailure::missing_layout, 3, 2, "rad_plugin_abi_layout");
    hash = rad_plugin_abi_layout() ^ 1u;
    check(AbiFailure::layout, 3, 3);
    hash = rad_plugin_abi_layout();
    check(AbiFailure::none, 3, 3);
}
#endif

/* C and C++ lay every struct out alike: the ABI promises plain C, and a plugin written in C reads
 * the same bytes the engine writes. */
TEST(c_and_cpp_lay_out_every_abi_struct_alike) {
    const std::vector<Row> cpp = cpp_rows();
    REQUIRE_EQ(cpp.size(), (size_t)abi_c_n_rows);
    int bad = 0;
    for (size_t i = 0; i < cpp.size(); ++i) {
        const AbiRow& c = abi_c_rows[i];
        if (cpp[i].type != c.type || cpp[i].field != c.field || cpp[i].offset != c.offset ||
            cpp[i].size != c.size) {
            fprintf(stderr, "    %s.%s: C++ %zu+%zu, C %zu+%zu\n", cpp[i].type.c_str(),
                    cpp[i].field.c_str(), cpp[i].offset, cpp[i].size, c.offset, c.size);
            ++bad;
        }
    }
    CHECK_EQ(bad, 0);
    CHECK(cpp.size() > 400);
}

/* Each struct's listed fields tile it: every field starts at the end of the one before, rounded up
 * to its own alignment, and the struct ends at the last field's end rounded up to the struct's. A
 * field missing from rad_abi_layout_rows.h leaves a hole and fails here. */
TEST(the_row_list_accounts_for_every_byte_of_every_struct) {
    std::map<std::string, std::vector<Row>> fields;
    std::map<std::string, Row> whole;
    for (const Row& r : cpp_rows()) {
        if (r.field.empty()) whole[r.type] = r;
        else                 fields[r.type].push_back(r);
    }
    int bad = 0;
    for (const auto& [type, w] : whole) {
        std::vector<Row> f = fields[type];
        std::sort(f.begin(), f.end(),
                  [](const Row& a, const Row& b) { return a.offset < b.offset; });
        size_t end = 0;
        for (const Row& r : f) {
            const size_t want = (end + r.align - 1) / r.align * r.align;
            if (r.offset != want) {
                fprintf(stderr, "    %s.%s at %zu; the fields before it end at %zu\n", type.c_str(),
                        r.field.c_str(), r.offset, end);
                ++bad;
            }
            end = r.offset + r.size;
        }
        if ((end + w.align - 1) / w.align * w.align != w.size) {
            fprintf(stderr, "    %s is %zu bytes; its listed fields end at %zu\n", type.c_str(),
                    w.size, end);
            ++bad;
        }
    }
    CHECK_EQ(bad, 0);
    CHECK(whole.size() >= 45);
}

/* The layout agrees with the table: under the table's versions no listed field moves or changes
 * size, an ABI struct grows only by fields past its old end, and an on-disk struct is unchanged. */
TEST(the_abi_layout_matches_the_table_for_its_version) {
    const std::vector<Row> live = cpp_rows();
    if (RAD_ABI_VERSION != kTableAbi || RAD_FORMAT_VER != kTableFormat) {
        fprintf(stderr, "    the table is for ABI %u / format %u and the headers are ABI %u / "
                        "format %u: regenerate abi_layout_table.h from the printout and update "
                        "kTableAbi / kTableFormat\n", kTableAbi, kTableFormat,
                (unsigned)RAD_ABI_VERSION, (unsigned)RAD_FORMAT_VER);
        print_table(live);
        CHECK(false);
        return;
    }
    std::map<std::pair<std::string, std::string>, const Row*> by;
    for (const Row& r : live) by[{ r.type, r.field }] = &r;
    std::map<std::string, size_t> old_size;
    std::set<std::pair<std::string, std::string>> listed;
    int bad = 0;
    for (const AbiRow& t : kTable) {
        listed.insert({ t.type, t.field });
        if (!*t.field) old_size[t.type] = t.size;
        const auto it = by.find({ t.type, t.field });
        if (it == by.end()) {
            fprintf(stderr, "    %s.%s is gone\n", t.type, t.field);
            ++bad;
            continue;
        }
        const Row& r = *it->second;
        const bool disk = kOnDisk.count(t.type) != 0;
        const bool ok = !*t.field ? (disk ? r.size == t.size : r.size >= t.size)
                                  : r.offset == t.offset && r.size == t.size;
        if (!ok) {
            fprintf(stderr, "    %s%s%s: %zu+%zu, the table has %zu+%zu\n", t.type,
                    *t.field ? "." : "", t.field, r.offset, r.size, t.offset, t.size);
            ++bad;
        }
    }
    /* A field the table does not list is an addition: allowed past the struct's old end, on a
     * struct that is not on disk. */
    for (const Row& r : live) {
        if (r.field.empty() || listed.count({ r.type, r.field })) continue;
        const auto os = old_size.find(r.type);
        if (os == old_size.end()) continue;     /* a struct the table predates */
        if (kOnDisk.count(r.type) || r.offset < os->second) {
            fprintf(stderr, "    %s.%s is new at %zu, inside the struct's old %zu bytes\n",
                    r.type.c_str(), r.field.c_str(), r.offset, os->second);
            ++bad;
        }
    }
    if (bad) print_table(live);
    CHECK_EQ(bad, 0);
}

/* rad_yarn.h's C form computes what its C++ form does, bit for bit, over a sweep of coefficients
 * and rotary indices, and both validate alike: one is what a C plugin's kernel runs, the other
 * what libref, libavx and libr4d run. */
TEST(rad_yarn_is_the_same_function_in_c_and_cpp) {
    int bad = 0, n = 0;
    for (float factor : { 0.0f, 1.0f, 2.0f, 4.0f, 40.0f })
        for (float low : { 0.0f, 3.25f, 10.0f })
            for (float high : { 0.0f, 3.25f, 17.5f, 32.0f }) {
                RadYarn y{};
                y.factor = factor;
                y.low = low;
                y.high = high;
                y.magnitude = 1.07f;
                for (int i = 0; i < 64; ++i)
                    for (float inv : { 1.0f, 0.37f, 1e-4f }) {
                        ++n;
                        const float a = y.frequency(inv, i);
                        const float b = abi_c_yarn_frequency(factor, low, high, 1.07f, inv, i);
                        bad += std::memcmp(&a, &b, sizeof a) != 0;
                    }
            }
    CHECK(n > 10000);
    CHECK_EQ(bad, 0);
    const float cases[][4] = { { 0, 0, 0, 1 }, { 2, 1, 5, 1.1f }, { 0.5f, 1, 5, 1 },
                               { 2, 5, 1, 1 }, { 2, 1, 5, 0 }, { NAN, 1, 5, 1 },
                               { 2, NAN, 5, 1 }, { INFINITY, 1, 5, 1 } };
    for (const auto& c : cases) {
        RadYarn y{};
        y.factor = c[0]; y.low = c[1]; y.high = c[2]; y.magnitude = c[3];
        CHECK_EQ((int)rad_yarn_valid(y), abi_c_yarn_valid(c[0], c[1], c[2], c[3]));
    }
}

/* ABI 42: --prefill-span-pass's field sits past the build context's old end, at the offset a plugin
 * built against these headers reads it from. */
TEST(the_span_pass_field_is_appended_past_the_build_contexts_end) {
    CHECK_EQ(offsetof(RadBuildCtx, span_pass_step), (size_t)200);
}

/* ABI 44: the prompt-lookup head-off flag takes span_pass_step's tail padding; the expert split
 * and the DSpark walk sit past the old 208-byte end. ABI 46 appends kv_host_tokens at 224. */
TEST(the_draft_head_and_expert_split_fields_are_appended_past_the_old_end) {
    CHECK_EQ(offsetof(RadBuildCtx, draft_head_off), (size_t)204);
    CHECK_EQ(offsetof(RadBuildCtx, expert_split), (size_t)208);
    CHECK_EQ(offsetof(RadBuildCtx, dspark_walk), (size_t)216);
    CHECK_EQ(offsetof(RadBuildCtx, kv_host_tokens), (size_t)224);
    CHECK_EQ(offsetof(RadBuildCtx, gen_max_frames), (size_t)240);   /* ABI 54 */
    CHECK_EQ(offsetof(RadBuildCtx, gen_max_steps), (size_t)248);    /* ABI 54 */
    CHECK_EQ(sizeof(RadBuildCtx), (size_t)256);
}

/* ABI 43: a checkpoint inside the step. The probe's flag takes the tail padding behind gen_shape;
 * the batch's cut and bounds sit past its old end. (The probe has since outgrown its 128 bytes --
 * see the shard trade test below -- so only its size moved.) */
TEST(the_checkpoint_cut_fields_are_appended_past_the_old_ends) {
    CHECK_EQ(offsetof(RadArchProbe, ckpt_snap_ok), (size_t)124);
    CHECK_EQ(offsetof(RadArchProbe, gen_filter), (size_t)188);   /* ABI 49 */
    CHECK_EQ(offsetof(RadArchProbe, step_rows), (size_t)192);   /* after ABI 50 */
    CHECK_EQ(offsetof(RadArchProbe, slice_layers_ok), (size_t)200);      /* Brilliance */
    CHECK_EQ(offsetof(RadArchProbe, control_vector_glp), (size_t)208);   /* after ABI 52 */
    CHECK_EQ(offsetof(RadArchProbe, gen_max_frames), (size_t)216);       /* ABI 54 */
    CHECK_EQ(offsetof(RadArchProbe, gen_max_steps), (size_t)224);        /* ABI 54 */
    CHECK_EQ(sizeof(RadArchProbe), (size_t)232);
    CHECK_EQ(offsetof(RadBatch, ckpt_cut), (size_t)480);
    CHECK_EQ(offsetof(RadBatch, ckpt_cu), (size_t)488);
}

/* Brilliance (the Hy4-flash port), appended after upstream's own fields: a chunk planned as
 * layer-sliced sub-steps, and the prefill tail's host mirror. The probe's slicing flag is past
 * upstream's fields, including ABI 49's image-filter fields. The build context's slice set uses the
 * tail padding behind dspark_walk (kv_host_tokens is 8-aligned at 224; 2.6.0's trunk_shard and
 * attn_shard follow it), and the batch's tail mirror and layer range past ABI 46's mm_aux -- all
 * read at these offsets by a plugin built against these headers. Later upstream fields follow
 * the Brilliance extensions. */
TEST(the_slice_layer_fields_are_appended_past_the_old_ends) {
    CHECK_EQ(offsetof(RadArchProbe, ar_slots_bounded), (size_t)184);
    CHECK_EQ(offsetof(RadArchProbe, gen_filter), (size_t)188);
    CHECK_EQ(offsetof(RadArchProbe, slice_layers_ok), (size_t)200);
    CHECK_EQ(sizeof(RadArchProbe), (size_t)232);
    CHECK_EQ(offsetof(RadBuildCtx, dspark_walk), (size_t)216);
    CHECK_EQ(offsetof(RadBuildCtx, layer_slices), (size_t)220);
    CHECK_EQ(offsetof(RadBuildCtx, kv_host_tokens), (size_t)224);
    CHECK_EQ(offsetof(RadBuildCtx, trunk_shard), (size_t)232);
    CHECK_EQ(sizeof(RadBuildCtx), (size_t)256);
    CHECK_EQ(offsetof(RadBatch, vl_mask), (size_t)496);
    CHECK_EQ(offsetof(RadBatch, n_mm_aux), (size_t)504);
    CHECK_EQ(offsetof(RadBatch, mm_aux), (size_t)512);
    CHECK_EQ(offsetof(RadEncoderDecl, n_aux), (size_t)64);
    CHECK_EQ(offsetof(RadEncoderDecl, aux_out), (size_t)72);
    CHECK_EQ(offsetof(RadBatch, filt_b), (size_t)544);
    CHECK_EQ(offsetof(RadBatch, prefill_tail_h), (size_t)552);
    CHECK_EQ(offsetof(RadBatch, layer_lo), (size_t)560);
    CHECK_EQ(offsetof(RadBatch, layer_hi), (size_t)564);
    CHECK_EQ(offsetof(RadBatch, mm_cu), (size_t)568);            /* Radiance's ABI 52 field, after Brilliance's */
    CHECK_EQ(sizeof(RadBatch), (size_t)576);
}

/* Forced alignment: RadAudioFormat's three fields sit past its old end (n_languages), so an
 * engine reads them only from a plugin whose struct_size covers them. */
TEST(the_alignment_fields_are_appended_past_the_audio_formats_end) {
    CHECK(offsetof(RadAudioFormat, align_prompt) >=
          offsetof(RadAudioFormat, n_languages) + sizeof(uint32_t));
    CHECK(offsetof(RadAudioFormat, align_marker) > offsetof(RadAudioFormat, align_prompt));
    CHECK(offsetof(RadAudioFormat, align_unit_ms) > offsetof(RadAudioFormat, align_marker));
}

/* Krea 2 reference attention: the generator batch's bias and per-span timestep pointers sit past
 * its old 408-byte end, in that order, at the offsets a plugin built against these headers reads
 * them from. */
TEST(the_reference_fields_are_appended_past_the_generator_batchs_end) {
    CHECK_EQ(offsetof(RadGenBatch, ref_log_bias), (size_t)408);
    CHECK_EQ(offsetof(RadGenBatch, mode_sigma), (size_t)416);
    CHECK_EQ(offsetof(RadGenBatch, sigma_prev2), (size_t)424);
    CHECK_EQ(sizeof(RadGenBatch), (size_t)432);
}

/* ABI 45/48: a schedule's own lower bound sits past the generator declaration's old end,
 * followed by the dual-resolution vision reference area and edit drop prefix. */
TEST(the_schedule_lower_bound_is_appended_past_the_generator_declarations_end) {
    CHECK_EQ(offsetof(RadGeneratorDecl, sigma_lower), (size_t)376);
    CHECK_EQ(offsetof(RadGeneratorDecl, vit_ref_area), (size_t)384);
    CHECK_EQ(offsetof(RadGeneratorDecl, drop_prefix_edit), (size_t)392);
}

/* ABI 50: the logit-normal schedule, the Qwen-VL rotary scheme and a reference token's own scale
 * sit past the generator declaration's old 400-byte end. */
TEST(the_logit_normal_schedule_and_qwen_positions_are_appended_past_the_declarations_end) {
    CHECK_EQ(offsetof(RadGeneratorDecl, ln_mu), (size_t)400);
    CHECK_EQ(offsetof(RadGeneratorDecl, ln_base_px), (size_t)424);
    CHECK_EQ(offsetof(RadGeneratorDecl, ln_logsnr_max), (size_t)440);
    CHECK_EQ(offsetof(RadGeneratorDecl, rope_scheme), (size_t)448);
    CHECK_EQ(offsetof(RadGeneratorDecl, rope_img_offset), (size_t)452);
    CHECK_EQ(offsetof(RadGeneratorDecl, ref_latent_scale), (size_t)456);
}

/* FLUX.2's reference axis, its schedule's mu, and its text encoder's padding positions
 * and truncation, followed by the generation canvas and short-edge reference bounds,
 * appended past the declaration's ABI 50 end. */
TEST(the_flux2_fields_are_appended_past_the_generator_declarations_end) {
    CHECK_EQ(offsetof(RadGeneratorDecl, rope_ref_t_stride), (size_t)464);
    CHECK_EQ(offsetof(RadGeneratorDecl, shift_empirical_mu), (size_t)472);
    CHECK_EQ(offsetof(RadGeneratorDecl, pad_positions), (size_t)476);
    CHECK_EQ(offsetof(RadGeneratorDecl, max_text_tokens), (size_t)480);
    CHECK_EQ(offsetof(RadGeneratorDecl, min_gen_area), (size_t)488);
    CHECK_EQ(offsetof(RadGeneratorDecl, ref_short_min), (size_t)496);
    CHECK_EQ(offsetof(RadGeneratorDecl, ref_short_max), (size_t)504);
    CHECK_EQ(offsetof(RadGeneratorDecl, vit_short_min), (size_t)512);
    CHECK_EQ(offsetof(RadGeneratorDecl, vit_short_max), (size_t)520);
    CHECK_EQ(offsetof(RadGeneratorDecl, ref_crop_top_left), (size_t)528);
    CHECK_EQ(offsetof(RadGeneratorDecl, text_rows), (size_t)536);
    CHECK_EQ(sizeof(RadGeneratorDecl), (size_t)544);
}

/* Covered-mode flag on RadKVStream, appended past its ABI 50 72-byte end. */
TEST(kv_stream_covered_is_appended_past_the_abi50_end) {
    CHECK_EQ(offsetof(RadKVStream, covered), (size_t)72);
    CHECK_EQ(sizeof(RadKVStream), (size_t)80);
}

/* The CPU tail's expert format and the sort's inverse sit past RadCpuTail's old 104-byte end. The
 * struct is in rad_abi_layout_rows.h, so the fingerprint moved with them and a plugin that passes
 * the shorter struct is refused instead of read past its end. */
TEST(the_cpu_tails_format_fields_are_appended_and_in_the_fingerprint) {
    CHECK_EQ(offsetof(RadCpuTail, as), (size_t)100);
    CHECK_EQ(offsetof(RadCpuTail, format), (size_t)104);
    CHECK_EQ(offsetof(RadCpuTail, inv), (size_t)108);
    CHECK_EQ(sizeof(RadCpuTail), (size_t)112);
    int listed = 0;
    for (const Row& r : cpp_rows()) listed += r.type == "RadCpuTail" && !r.field.empty();
    CHECK_EQ(listed, 17);
}

/* What sharding a model's replicated trunk trades, and what it answers with: the plugin's shard
 * fields take the probe's bytes past its old 128 (so a plugin built without them leaves the
 * engine's zeroed probe saying it declares no shard), the build context's flag for the engine's
 * answer falls in the context's padding past the size the table recorded, and a device's memory
 * bandwidth is past the props' old 216. Appended fields, so the version holds: the layout
 * fingerprint moves with them, and nothing a plugin built either way reads has moved. */
TEST(the_trunk_shard_trade_fields_are_appended_past_the_old_ends) {
    CHECK_EQ(offsetof(RadArchProbe, trunk_shard_ok), (size_t)128);
    CHECK_EQ(offsetof(RadArchProbe, shard_bytes), (size_t)136);
    CHECK_EQ(offsetof(RadArchProbe, shard_ar_bytes), (size_t)144);
    CHECK_EQ(offsetof(RadArchProbe, shard_ar_hops), (size_t)152);
    CHECK_EQ(offsetof(RadArchProbe, attn_shard_ok), (size_t)156);
    CHECK_EQ(offsetof(RadArchProbe, attn_shard_bytes), (size_t)160);
    CHECK_EQ(offsetof(RadArchProbe, attn_shard_ar_bytes), (size_t)168);
    CHECK_EQ(offsetof(RadArchProbe, attn_shard_ar_hops), (size_t)176);
    CHECK_EQ(offsetof(RadArchProbe, attn_shard_groups), (size_t)180);
    CHECK_EQ(offsetof(RadBuildCtx, trunk_shard), (size_t)232);
    CHECK_EQ(offsetof(RadBuildCtx, attn_shard), (size_t)236);
    CHECK_EQ(offsetof(RadDeviceProps, mem_bw_bytes_per_s), (size_t)216);
}

TEST(abi_inline_helpers_guard_edge_cases) {
    /* rad_args_geti / rad_args_gets handle null parameter table and null keys safely. */
    RadArgs null_args{};
    null_args.p = nullptr;
    null_args.n_p = 3;
    long long iv = 99;
    CHECK_EQ(rad_args_geti(&null_args, "M", &iv), 0);
    CHECK_EQ(iv, 99LL);
    CHECK(rad_args_gets(&null_args, "dtype") == nullptr);

    RadParam ps[2] = {};
    ps[0].key = nullptr;
    ps[0].kind = RAD_P_INT;
    ps[0].ival = 7;
    ps[1].key = "ok";
    ps[1].kind = RAD_P_STR;
    ps[1].sval = "bf16";
    RadArgs a{};
    a.p = ps;
    a.n_p = 2;
    CHECK_EQ(rad_args_geti(&a, "ok", &iv), 0);
    CHECK(rad_args_gets(&a, "ok") != nullptr);
    CHECK_EQ(std::string(rad_args_gets(&a, "ok")), std::string("bf16"));
    CHECK(rad_args_gets(&a, nullptr) == nullptr);

    /* rad_dtype_bytes / rad_tensor_numel / rad_tensor_is_contiguous guard overflow and rank. */
    CHECK_EQ(rad_dtype_bytes(RAD_F32, 0), (int64_t)0);
    CHECK_EQ(rad_dtype_bytes(RAD_F32, -4), (int64_t)0);
    CHECK_EQ(rad_dtype_bytes(RAD_F32, INT64_MAX / 4), (int64_t)0);

    RadTensor bad_rank{};
    bad_rank.rank = RAD_MAX_RANK + 1;
    CHECK_EQ(rad_tensor_numel(&bad_rank), (int64_t)0);
    CHECK_EQ(rad_tensor_is_contiguous(&bad_rank), 0);

    RadTensor ovf{};
    ovf.rank = 2;
    ovf.shape[0] = (int64_t)1 << 40;
    ovf.shape[1] = (int64_t)1 << 40;
    ovf.stride[0] = ovf.shape[1];
    ovf.stride[1] = 1;
    CHECK_EQ(rad_tensor_numel(&ovf), (int64_t)0);
    CHECK_EQ(rad_tensor_is_contiguous(&ovf), 0);

    /* rad_expert_split rejects trailing commas, leading spaces, ERANGE, and sum overflow. */
    int64_t n = 0, base = 0;
    bool given = false;
    CHECK(!rad_expert_split(16, 2, 0, 2, "8,8,", &n, &base, &given));
    CHECK(!rad_expert_split(16, 2, 0, 2, " 8,8", &n, &base, &given));
    CHECK(!rad_expert_split(16, 2, 0, 2, "99999999999999999999,8", &n, &base, &given));
    CHECK(!rad_expert_split(16, 2, 0, 2, "4611686018427387904,4611686018427387904",
                            &n, &base, &given));
    CHECK(rad_expert_split(16, 2, 1, 2, "10,6", &n, &base, &given));
    CHECK(given);
    CHECK_EQ(n, (int64_t)6);
    CHECK_EQ(base, (int64_t)10);
}

RAD_TEST_MAIN()

/* Brilliance (draft-042b, --draft-hybrid-max): the head's depth reaches a plugin as the model
 * metadata key RAD_META_DRAFT_HEAD_SPEC. RadBuildCtx keeps its ABI 54 layout.
 * A plugin that ignores the key declares max_spec. */
TEST(the_draft_head_spec_key_leaves_the_build_ctx_layout_alone) {
    CHECK_EQ(sizeof(RadBuildCtx), (size_t)256);
    CHECK_EQ(offsetof(RadBuildCtx, attn_shard), (size_t)236);
    size_t rows = 0;
    for (const Row& r : cpp_rows()) {
        if (r.type != "RadBuildCtx") continue;
        ++rows;
        CHECK(r.field.find("head_spec") == std::string::npos);
        if (r.field.empty()) CHECK_EQ(r.size, (size_t)256);
    }
    CHECK(rows > 1);
    CHECK_EQ(std::string(RAD_META_DRAFT_HEAD_SPEC), std::string("brilliance.draft_head_spec"));
}
