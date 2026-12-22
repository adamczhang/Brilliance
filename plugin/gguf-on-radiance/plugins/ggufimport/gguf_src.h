/* gguf_src.h -- a minimal read-only GGUF reader for the importer.
 *
 * Radiance's own reader cannot be used: it names tensor type 42 `rad4_q8` (32 values, 34 bytes),
 * while llama.cpp's type 42 is Q2_0 (64 values, 18 bytes). Reads one file or a split set
 * (`...-00001-of-0000N.gguf`), maps it, and keeps only the metadata the importer needs. */
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ggufimp {

static_assert(sizeof(size_t) == 8, "GGUF mappings require a 64-bit address space");

enum : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q5_0 = 6, T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23, T_BF16 = 30,
    T_IQ1_M = 29, T_Q2_0 = 42,
};

struct TypeInfo { uint32_t id; int64_t block; int64_t bytes; const char* name; };

/* Only the types this importer accepts; any other is refused by number. */
inline const TypeInfo* type_info(uint32_t id) {
    static const TypeInfo k[] = {
        { T_F32, 1, 4, "f32" },          { T_F16, 1, 2, "f16" },         { T_BF16, 1, 2, "bf16" },
        { T_Q4_0, 32, 18, "q4_0" },      { T_Q8_0, 32, 34, "q8_0" },     { T_Q4_K, 256, 144, "q4_K" },
        { T_Q5_K, 256, 176, "q5_K" },    { T_Q6_K, 256, 210, "q6_K" },   { T_IQ3_XXS, 256, 98, "iq3_xxs" },
        { T_IQ4_NL, 32, 18, "iq4_nl" },  { T_IQ3_S, 256, 110, "iq3_s" }, { T_IQ2_S, 256, 82, "iq2_s" },
        { T_IQ4_XS, 256, 136, "iq4_xs" },{ T_Q2_0, 64, 18, "q2_0" },
        { T_Q5_0, 32, 22, "q5_0" },      { T_Q3_K, 256, 110, "q3_K" },   { T_IQ2_XXS, 256, 66, "iq2_xxs" },
        { T_IQ2_XS, 256, 74, "iq2_xs" }, { T_IQ1_M, 256, 56, "iq1_m" },
    };
    for (const TypeInfo& t : k)
        if (t.id == id) return &t;
    return nullptr;
}

struct Tensor {
    std::string    name;
    uint32_t       type = 0;
    uint32_t       n_dims = 0;
    int64_t        ne[4] = { 1, 1, 1, 1 };   /* GGUF order: ne[0] is the row length */
    const uint8_t* data = nullptr;
    int64_t        elements = 1;             /* validated even for unhandled types */
};

class Source {
public:
    /* Throws std::runtime_error with the reason. */
    explicit Source(const std::string& path) {
        const size_t at = path.rfind("-00001-of-");
#if defined(_WIN32)
        const bool gguf = path.size() >= 5 && _stricmp(path.c_str() + path.size() - 5, ".gguf") == 0;
#else
        const bool gguf = path.ends_with(".gguf");
#endif
        if (!gguf || at == std::string::npos || path.size() - at != 20) {
            load(path);
            return;
        }
        int n = 0;
        for (size_t j = at + 10; j < at + 15; ++j) {
            if (path[j] < '0' || path[j] > '9') throw std::runtime_error("bad GGUF shard count");
            n = 10 * n + (path[j] - '0');
        }
        if (!n) throw std::runtime_error("zero GGUF shard count");
        std::string shard = path;
        for (int i = 1; i <= n; ++i) {
            char number[16];
            std::snprintf(number, sizeof number, "%05d", i);
            shard.replace(at + 1, 5, number);
            load(shard);
        }
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    const Tensor* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    /* An integer metadata value, or `dflt`. */
    int64_t meta(const std::string& key, int64_t dflt) const {
        auto it = ints_.find(key);
        return it == ints_.end() ? dflt : it->second;
    }

private:
    // Each mapping owns its view even while the enclosing Source is under construction.
    struct Mapping {
        const uint8_t* base = nullptr;
        size_t size = 0;

        explicit Mapping(const std::string& path) {
#if defined(_WIN32)
            // Recipe text is UTF-8. Use wide file APIs and a 64-bit size on LLP64.
            const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1,
                                              nullptr, 0);
            if (!n) throw std::runtime_error("invalid UTF-8 GGUF path");
            std::wstring wide(n, L'\0');
            if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1,
                                     wide.data(), n))
                throw std::runtime_error("cannot convert GGUF path");
            struct Handle {
                HANDLE h;
                ~Handle() { if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h); }
            };
            Handle file{CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)};
            if (file.h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
            LARGE_INTEGER length{};
            if (!GetFileSizeEx(file.h, &length) || length.QuadPart < 24)
                throw std::runtime_error(path + " is not a GGUF file");
            size = static_cast<size_t>(length.QuadPart);
            Handle section{CreateFileMappingW(file.h, nullptr, PAGE_READONLY, 0, 0, nullptr)};
            if (section.h)
                base = static_cast<const uint8_t*>(MapViewOfFile(section.h, FILE_MAP_READ, 0, 0, size));
            if (!base) throw std::runtime_error("cannot map " + path);
#else
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("cannot open " + path);
            struct stat st{};
            if (fstat(fd, &st) != 0 || st.st_size < 24 || uint64_t(st.st_size) > INT64_MAX) {
                ::close(fd);
                throw std::runtime_error(path + " is not a GGUF file");
            }
            size = static_cast<size_t>(st.st_size);
            void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            ::close(fd);
            if (map == MAP_FAILED) throw std::runtime_error("cannot map " + path);
            base = static_cast<const uint8_t*>(map);
#endif
        }
        Mapping(const Mapping&) = delete;
        Mapping& operator=(const Mapping&) = delete;
        ~Mapping() {
#if defined(_WIN32)
            UnmapViewOfFile(base);
#else
            munmap(const_cast<uint8_t*>(base), size);
#endif
        }
    };

    struct Cursor {
        const uint8_t* p;
        const uint8_t* end;
        const uint8_t* take(size_t n) {
            if (n > (size_t)(end - p)) throw std::runtime_error("truncated GGUF header");
            const uint8_t* r = p;
            p += n;
            return r;
        }
        template <class T> T get() {
            T v;
            std::memcpy(&v, take(sizeof v), sizeof v);
            return v;
        }
        std::string name(size_t limit) {
            const uint64_t n = get<uint64_t>();
            if (!n || n > limit) throw std::runtime_error("invalid GGUF name length");
            const char* text = reinterpret_cast<const char*>(take(n));
            if (std::memchr(text, 0, n)) throw std::runtime_error("NUL in GGUF name");
            return std::string(text, n);
        }
    };

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: throw std::runtime_error("unknown GGUF metadata type");
        }
    }

    void load(const std::string& path) {
        maps_.push_back(std::make_unique<Mapping>(path));
        const uint8_t* base = maps_.back()->base;
        const size_t size = maps_.back()->size;
        Cursor c{ base, base + size };
        if (std::memcmp(c.take(4), "GGUF", 4) != 0) throw std::runtime_error(path + ": no GGUF magic");
        const uint32_t version = c.get<uint32_t>();
        if (version != 2 && version != 3) throw std::runtime_error(path + ": unsupported GGUF version");
        const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
        // Minimum record sizes, before names, padding and tensor data.
        if (n_kv > (size - 24) / 13 || n_tensors > (size - 24 - n_kv * 13) / 32)
            throw std::runtime_error(path + ": impossible GGUF record counts");
        uint64_t align = 32;
        bool have_align = false;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = c.name(65535);
            const bool alignment = key == "general.alignment";
            const bool geometry = key == "qwen4exp.ssm.inner_size" ||
                                  key == "qwen4exp.ssm.group_count" ||
                                  key == "qwen4exp.ssm.time_step_rank";
            const uint32_t t = c.get<uint32_t>();
            if ((alignment || geometry) && ((t >= 6 && t <= 9) || t == 12))
                throw std::runtime_error(path + ": expected integer " + key);
            if (t == 8) {
                c.take(c.get<uint64_t>());
            } else if (t == 9) {
                const uint32_t et = c.get<uint32_t>();
                const uint64_t n = c.get<uint64_t>();
                const size_t remaining = (size_t)(c.end - c.p);
                if (et == 8) {
                    if (n > remaining / 8) throw std::runtime_error(path + ": bad string count");
                    for (uint64_t k = 0; k < n; ++k) c.take(c.get<uint64_t>());
                } else {
                    const size_t es = scalar_size(et);
                    if (n > remaining / es) throw std::runtime_error(path + ": bad array length");
                    c.take((size_t)n * es);
                }
            } else {
                const size_t es = scalar_size(t);
                const uint8_t* p = c.take(es);
                if (alignment || geometry) {
                    uint64_t u = 0;
                    std::memcpy(&u, p, es);
                    const bool signed_type = t == 1 || t == 3 || t == 5 || t == 11;
                    if (!u || u > INT64_MAX || (signed_type && (p[es - 1] & 0x80)))
                        throw std::runtime_error(path + ": invalid " + key);
                    if (alignment) {
                        if (have_align || u > UINT32_MAX || u % 8)
                            throw std::runtime_error(path + ": invalid GGUF alignment");
                        align = u;
                        have_align = true;
                    } else {
                        auto [it, inserted] = ints_.emplace(key, (int64_t)u);
                        if (!inserted && it->second != (int64_t)u)
                            throw std::runtime_error(path + ": conflicting " + key);
                    }
                }
            }
        }
        std::vector<std::pair<Tensor, uint64_t>> infos;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor t;
            t.name = c.name(64);
            t.n_dims = c.get<uint32_t>();
            if (t.n_dims < 1 || t.n_dims > 4) throw std::runtime_error(path + ": bad rank");
            for (uint32_t d = 0; d < t.n_dims; ++d) {
                const uint64_t v = c.get<uint64_t>();
                if (!v || v > uint64_t(INT64_MAX / t.elements))
                    throw std::runtime_error(path + ": bad dimensions for " + t.name);
                t.ne[d] = static_cast<int64_t>(v);
                t.elements *= t.ne[d];
            }
            t.type = c.get<uint32_t>();
            infos.push_back({ t, c.get<uint64_t>() });
        }
        const size_t header = (size_t)(c.p - base);
        const size_t pad = (align - header % align) % align;
        if (pad > size - header) throw std::runtime_error(path + ": missing GGUF padding");
        const size_t data = header + pad;
        for (auto& it : infos) {
            Tensor& t = it.first;
            const uint64_t offset = it.second;
            if (offset % align || offset > size - data)
                throw std::runtime_error(path + ": bad offset for " + t.name);
            /* An unknown type has no data pointer and is refused on use. Check in blocks
             * before multiplying, so every row address also fits a signed 64-bit offset. */
            if (const TypeInfo* ti = type_info(t.type)) {
                const size_t available = size - data - offset;
                if (t.ne[0] % ti->block || uint64_t(t.elements / ti->block) > available / ti->bytes)
                    throw std::runtime_error(path + ": tensor " + t.name + " does not fit the file");
                t.data = base + data + offset;
            }
            if (!tensors_.emplace(t.name, t).second)
                throw std::runtime_error(path + ": tensor " + t.name + " listed twice");
        }
    }

    std::map<std::string, Tensor>         tensors_;
    std::map<std::string, int64_t>        ints_;
    std::vector<std::unique_ptr<Mapping>> maps_;
};

}  // namespace ggufimp
