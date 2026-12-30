/* expert_history.h -- local, per-model record of which experts decode selected in past sessions.
 *
 * The engine supplies an opaque identity (model path + size + mtime / sidecar / architecture) to
 * expert_history_key(). Only a hash of it and the layer/expert dimensions are kept: no path, model
 * text, prompt or reply ever reaches the file. Counts are trunk decode selections by model-wide
 * expert id, rendered as RadFileProfile shares like xs_profile_load does.
 *
 * Load never creates a directory and never throws: a missing, wrong, corrupt or unreadable history
 * simply leaves `*out` empty and returns false. Update is called once on a clean session; it takes a
 * nonblocking exclusive lock, reads the latest version, halves the prior counts, adds the session's
 * decode counts with a bounded per-layer mass, and replaces the file atomically. Any failure returns
 * false without blocking serving. */
#pragma once
#include "xstats.h"   /* XsSnapshot, and rad_core.h -> RadFileProfile */

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

struct ExpertHistory {
    std::string key;                 /* opaque hash of identity + dimensions */
    std::string path;                /* absolute path of the history file; empty on invalid input */
    int32_t     layers = 0;          /* trunk layers */
    int32_t     experts = 0;         /* model-wide expert ids are [0, experts) */
};

/* Hashes `identity` with `layers` and `experts` into an opaque key under the local per-user cache
 * directory (BRILLIANCE_EXPERT_HISTORY_DIR override, %LOCALAPPDATA%\Brilliance\expert-history on
 * Windows, XDG_CACHE_HOME or HOME/.cache otherwise). Returns empty path/key on invalid input,
 * including a relative or malformed override (no fallback to the real cache). Creates nothing. */
ExpertHistory expert_history_key(const std::string& identity, int32_t layers, int32_t experts);

/* Reads the history into RadFileProfile shares for `h`. Returns false (with `*out` cleared) on a
 * missing, wrong-identity/dimension, corrupt or unreadable file. */
bool expert_history_load(const ExpertHistory& h, std::vector<RadFileProfile>* out);

/* Records one clean session's trunk decode counts from `sample`. Ignores samples with fewer than
 * 32 decoded tokens, and validates trunk shape against `h` strictly (draft layers may differ).
 * Returns false without changing the file when it cannot lock, read, bound or write it. */
bool expert_history_update(const ExpertHistory& h, const XsSnapshot& sample);

}  /* namespace rad */
