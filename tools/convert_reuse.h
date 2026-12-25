#pragma once

#include "format/radfile.h"
#include <string>
#include <string_view>

namespace rad {

// Mesh 2.10.1 wrote some MTP block projections with a second scope.
// Only a new output may rename them. Keep in-place directory identity exact.
inline const RadFileEntry* convert_reuse_entry(const RadFile& file, const std::string& name,
                                              bool in_place) {
    const auto* exact = file.find(name);
    if (exact || in_place || name.compare(0, 8, "mtp.blk.") != 0 ||
        std::string_view(file.str(file.header().arch_id)) != "mistrallarge5")
        return exact;
    return file.find("mtp." + name);
}

}  // namespace rad
