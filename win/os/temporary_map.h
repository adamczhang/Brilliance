#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace rad::os {

// Writable, disk-backed storage. The last view releases the temporary file.
std::shared_ptr<uint8_t> map_temporary_file(size_t bytes);

}
