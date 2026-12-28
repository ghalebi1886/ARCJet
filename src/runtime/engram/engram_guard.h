#pragma once

#include <string>

#include "arcjet/types.h"

namespace arcjet::runtime {

/// Pure policy check for Engram storage path (testable across macOS and Linux).
/// Rejects rotational HDD devices (`is_rotational == true`)
/// unless `allow_hdd_override` is explicitly true.
Result<void> validate_engram_mount_policy(const std::string& resolved_path,
                                          const std::string& mount_point,
                                          bool is_rotational,
                                          bool allow_hdd_override = false);

/// Inspects the filesystem path, `/proc/mounts`, and Linux sysfs `queue/rotational`
/// so Engram tables are not memory-mapped or streamed directly from rotational HDDs.
Result<void> check_engram_storage_path(const std::string& path,
                                       bool allow_hdd_override = false);

}  // namespace arcjet::runtime
