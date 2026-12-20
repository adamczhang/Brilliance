// Windows host-only ggufimport ABI check. Run via pack_windows_test.py --native.
// Its generated two-shard fixture contains no model data. No GPU runtime or libggml.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "rad_abi_layout.h"
#include <cstdio>
#include <cstring>
#include <vector>

using Bytes = std::vector<uint8_t>;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

// Invert the plane layout independently of the plugin's pack/unpack functions.
static Bytes reconstruct(const std::vector<Bytes>& p, int type) {
    Bytes raw;
    if (type == 14) {  // Q6_K, two blocks. Unbias 6-bit codes, rebuild llama.cpp's low/high arrays.
        raw.resize(420);
        for (int b = 0; b < 2; ++b) {
            auto* block = raw.data() + b * 210;
            for (int i = 0; i < 256; ++i) {
                const int bit = i * 6;
                const auto* codes = p[0].data() + b * 192;
                unsigned value = codes[bit / 8] >> (bit % 8);
                if (bit % 8 > 2) value |= unsigned(codes[bit / 8 + 1]) << (8 - bit % 8);
                value = (value + 32) & 63;
                const int half = i / 128, lane = i % 32, part = i / 32 % 4;
                block[64 * half + lane + 32 * (part % 2)] |= uint8_t((value & 15) << (4 * (part / 2)));
                block[128 + 32 * half + lane] |= uint8_t((value >> 4) << (2 * part));
            }
            std::memcpy(block + 192, p[1].data() + b * 16, 16);
            std::memcpy(block + 208, p[2].data() + b * 2, 2);
        }
    } else {
        const int bytes = type == 42 ? 16 : 32;
        const auto& scales = p.back();
        for (int b = 0; b < 2; ++b) {
            raw.insert(raw.end(), scales.begin() + 2*b, scales.begin() + 2*b + 2);
            raw.insert(raw.end(), p[0].begin() + bytes*b, p[0].begin() + bytes*(b+1));
        }
    }
    return raw;
}

static int check_rows(const RadQuantizerInfo* q, RadParam opt, const char* name,
                      int type, const std::vector<int>& ids) {
    std::fprintf(stderr, "%s\n", name);
    RadQuantWeight w{};
    w.name = name;
    w.rank = 2;
    w.layer = w.expert = -1;
    w.rows = w.shape[0] = int64_t(ids.size());
    w.cols = w.shape[1] = type == 42 ? 128 : type == 14 ? 512 : 64;
    RadEncoding e{};
    CHECK(q->encoding(&opt, 1, &w, &e) == RAD_OK && rad_enc_valid(&e));
    CHECK(e.n_planes == (type == 8 ? 2 : 3));
    const std::vector<int> sizes = type == 42 ? std::vector<int>{32, 4, 4} :
                                   type == 14 ? std::vector<int>{384, 32, 4} :
                                                std::vector<int>{64, 4};
    for (int64_t r = 0; r < w.rows; ++r) {
        std::vector<Bytes> planes(e.n_planes);
        std::vector<void*> ptr(e.n_planes);
        for (int i = 0; i < e.n_planes; ++i) {
            CHECK(rad_enc_plane_bytes(&e.plane[i], 1, w.cols) == sizes[i]);
            planes[i].resize(sizes[i], 0);
            ptr[i] = planes[i].data();
        }
        // No input floats. A nonzero band start must select the right source row.
        CHECK(q->quantize(&opt, 1, &w, nullptr, r, 1, ptr.data()) == RAD_OK);
        if (type == 42) CHECK(planes[1] == Bytes({255, 0, 1, 2}));
        Bytes raw = reconstruct(planes, type);
        for (size_t i = 0; i < raw.size(); ++i)
            CHECK(raw[i] == uint8_t(ids[r] * 53 + i * 29 + i / 7));
    }
    ++w.cols;
    ++w.shape[1];
    CHECK(q->encoding(&opt, 1, &w, &e) == RAD_E_SHAPE);
    return 0;
}

int wmain(int argc, wchar_t** argv) {
    CHECK(argc == 2);
    HMODULE dll = LoadLibraryExW(argv[1], nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    CHECK(dll);
    auto version = reinterpret_cast<decltype(&rad_plugin_abi_version)>(GetProcAddress(dll, "rad_plugin_abi_version"));
    auto layout = reinterpret_cast<uint64_t(*)()>(GetProcAddress(dll, "rad_plugin_abi_layout"));
    auto at = reinterpret_cast<decltype(&rad_quant_at)>(GetProcAddress(dll, "rad_quant_at"));
    CHECK(version && version() == RAD_ABI_VERSION && layout && layout() == rad_abi_layout() && at);
    const auto* q = at(0);
    CHECK(q && !std::strcmp(q->name, "ggufimport") && q->encoding && q->quantize);
    RadParam opt{};
    opt.key = "src";
    opt.kind = RAD_P_STR;
    opt.sval = "fixture-00001-of-00002.gguf";
    CHECK(!check_rows(q, opt, "blk.0.ffn_gate_up_exps.1.weight", 42, {12, 13, 22, 23}));
    CHECK(!check_rows(q, opt, "blk.1.attn_gate.weight", 8, {30, 32, 31, 33}));
    CHECK(!check_rows(q, opt, "blk.1.ssm_out.weight", 14, {40, 41}));
    RadQuantWeight w{};
    w.name = "missing.weight";
    RadEncoding enc{};
    CHECK(q->encoding(&opt, 1, &w, &enc) == RAD_E_INVAL);
    w.name = "float.weight";
    CHECK(q->encoding(&opt, 1, &w, &enc) == RAD_E_UNSUPPORTED);
    return 0;
}
