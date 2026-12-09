/* declare_meta.h -- Brilliance (draft-042b, --draft-hybrid-max): the model metadata one declare
 * sees, when the engine has something to state to a plugin that no abi/ struct carries.
 *
 * The engine's own metadata (Engine::meta_) is never changed: model identity, the startup report,
 * the expert map and every other reader keep the container's keys. A declare gets a copy with one
 * key added (or replaced, when the container happens to carry the same name), held in a DeclareMeta
 * that outlives every Program declared from it (RadModelMeta holds bare pointers into it). */
#pragma once

#include "rad_builder.h"

#include <string>
#include <vector>

namespace rad {

struct DeclareMeta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};
};

/* Fills `out` with `src` plus `key` = `val`, and returns out->meta. `src` and the strings it points
 * to are only read. */
inline const RadModelMeta& declare_meta_with(const RadModelMeta& src, const char* key,
                                             const std::string& val, DeclareMeta* out) {
    out->k.clear(); out->v.clear();
    for (int i = 0; i < src.n_kv; ++i) {
        if (src.kv_key[i] && std::string(src.kv_key[i]) == key) continue;
        out->k.emplace_back(src.kv_key[i] ? src.kv_key[i] : "");
        out->v.emplace_back(src.kv_val[i] ? src.kv_val[i] : "");
    }
    out->k.emplace_back(key);
    out->v.push_back(val);
    out->kp.clear(); out->vp.clear();
    for (const std::string& s : out->k) out->kp.push_back(s.c_str());
    for (const std::string& s : out->v) out->vp.push_back(s.c_str());
    out->meta = src;
    out->meta.n_kv = (int)out->kp.size();
    out->meta.kv_key = out->kp.data();
    out->meta.kv_val = out->vp.data();
    return out->meta;
}

}  /* namespace rad */
