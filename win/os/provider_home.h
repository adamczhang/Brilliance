// Windows package discovery only. A provider supplies extra plugins, never a
// replacement for the stock home. Keep kernel ranking in the existing loader.
#pragma once

#include "os/os.h"
#include <cstring>
#include <string_view>

namespace rad::os {

enum class Provider { Stock, Ktq };

inline std::string discover_home(const std::string& root) {
    // Never pair a packaged provider with a leftover legacy or build tree.
    const auto stock = root + "/share/radiance";
    if (is_dir(stock + "-ktq")) return full_path(stock);
    // A partial split install still owns its stock home. A stale build or
    // legacy directory beside it must not become the active plugin tree.
    MappedFile catalog;
    if (catalog.map_readonly(root + "/libexec/brilliance/package.tsv") && catalog.size()) {
        const std::string_view rows(reinterpret_cast<const char*>(catalog.data()), (size_t)catalog.size());
        if (rows.find("\tradiance-ktq\t") != rows.npos) return full_path(stock);
    }
    for (const char* rel : {"/share/brilliance", "/radiance_home", "/share/radiance"})
        if (is_dir(root + rel)) return full_path(root + rel);
    return {};
}

// Use only the validated reader to identify KTQ containers.
template<class Container>
Provider container_provider(const Container& file) {
    const auto& h = file.header();
    const std::string_view arch = file.str(h.arch_id), quant = file.str(h.quant);
    if (arch != "qwen4" && arch != "qwen4exp" && arch != "qwen4moe" &&
        arch != "hyv4flash" && arch != "museglimmer" && arch != "bailinghybrid" &&
        arch != "mistrallarge5" && arch != "nemosand" &&
        arch != "gemma4" && arch != "mistral3") return Provider::Stock;
    if (quant == "ktq" || quant == "exl3") return Provider::Ktq;
    // Some packed models keep the unquantised source descriptor.
    if (quant.empty()) {
        for (int64_t i = 0; i < file.encoding_count(); ++i) {
            const std::string_view scheme = file.encoding_at(i).scheme;
            if (scheme == "ktqi" || scheme == "exl3i" ||
                scheme == "ktq_eblock" || scheme == "heph.d1/mxfp4/e2s2048")
                return Provider::Ktq;
        }
    }
    return Provider::Stock;
}

// Called only for implicit homes. Neither a legacy package nor a build tree
// uses split provider directories. Match library names as the loader does.
inline std::string provider_home(const std::string& stock, const std::vector<std::string>& hierarchy,
                                 Provider fallback = Provider::Stock) {
    if (!stock.ends_with("\\share\\radiance") || stock.find(kPathListSep) != std::string::npos)
        return stock;
    bool ktq = fallback == Provider::Ktq;
    for (const auto& path : hierarchy) {
        std::string name = path_basename(path);
        if (name.size() > 4 && !_stricmp(name.c_str() + name.size() - 4, ".dll"))
            name.resize(name.size() - 4);
        else if (name.ends_with(".so")) name.resize(name.size() - 3);
        if (name.starts_with("lib")) name.erase(0, 3);
        ktq |= name == "ktqi" || name == "sand_mem" || name == "r4d_heph" ||
               name == "r4d_bailing" || name == "r4d_hy4flash" ||
               name == "r4d_nemochonk" || name == "r4d_museglimmer";
    }
    if (!ktq) return stock;
    const std::string extra = stock + "-ktq";
    return is_dir(extra) ? extra + kPathListSep + stock : stock;
}

// Sandbox shares the first loaded registry. Its stock and KTQ entries can
// load in either order, even when some files are absent during YAML parsing.
template<class Models>
void select_fleet_home(Models& models) {
    if (models.size() < 2) return;
    const auto& first = models.front().cfg;
    if (first.given.count("--radiance-home") || !first.kernel_hierarchy.empty()) return;
    const auto home = provider_home(first.radiance_home, {}, Provider::Ktq);
    for (auto& model : models) model.cfg.radiance_home = home;
}

}  // namespace rad::os
