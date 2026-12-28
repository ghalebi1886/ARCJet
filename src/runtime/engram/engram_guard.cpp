#include "engram_guard.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#if defined(__linux__)
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif

namespace arcjet::runtime {

namespace {

std::string resolve_best_effort_path(const std::string& path) {
  std::error_code ec;
  std::filesystem::path p(path);
  if (std::filesystem::exists(p, ec)) {
    auto canon = std::filesystem::canonical(p, ec);
    if (!ec) return canon.string();
  }
  auto parent = p.parent_path();
  if (!parent.empty() && std::filesystem::exists(parent, ec)) {
    auto canon_parent = std::filesystem::canonical(parent, ec);
    if (!ec) return (canon_parent / p.filename()).string();
  }
  return p.lexically_normal().string();
}

#if defined(__linux__)

std::string find_mount_point_linux(const std::string& resolved_path) {
  std::ifstream f("/proc/mounts");
  if (!f.is_open()) return {};
  std::string best_mp;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream iss(line);
    std::string dev, mp;
    if (!(iss >> dev >> mp)) continue;
    if (mp == "/" || resolved_path == mp ||
        (resolved_path.size() > mp.size() &&
         resolved_path.compare(0, mp.size(), mp) == 0 &&
         resolved_path[mp.size()] == '/')) {
      if (mp.size() > best_mp.size()) best_mp = mp;
    }
  }
  return best_mp;
}

bool read_rotational_flag(const std::filesystem::path& sys_block_dir) {
  std::ifstream rf(sys_block_dir / "queue/rotational");
  int val = 0;
  if (rf >> val) return val != 0;
  return false;
}

bool is_rotational_dev_linux(const std::string& path) {
  struct stat st{};
  std::string target = path;
  if (::stat(target.c_str(), &st) != 0) {
    std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (parent.empty() || ::stat(parent.c_str(), &st) != 0) return false;
  }
  const unsigned int maj = major(st.st_dev);
  const unsigned int min = minor(st.st_dev);
  const std::filesystem::path dev_sys =
      "/sys/dev/block/" + std::to_string(maj) + ":" + std::to_string(min);

  if (read_rotational_flag(dev_sys)) return true;
  if (read_rotational_flag(dev_sys / "..")) return true;

  std::error_code ec;
  const std::filesystem::path slaves_dir = dev_sys / "slaves";
  if (std::filesystem::exists(slaves_dir, ec)) {
    for (const auto& entry : std::filesystem::directory_iterator(slaves_dir, ec)) {
      if (read_rotational_flag(entry.path())) return true;
      if (read_rotational_flag(entry.path() / "..")) return true;
    }
  }
  return false;
}

#endif  // __linux__

}  // namespace

Result<void> validate_engram_mount_policy(const std::string& resolved_path,
                                          const std::string& /*mount_point*/,
                                          bool is_rotational,
                                          bool allow_hdd_override) {
  if (allow_hdd_override) {
    return Result<void>::Ok();
  }
  if (is_rotational) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "Refusing Engram mmap on rotational HDD device (ROTA=1) at " + resolved_path +
            ". Place .arcjet-engram on an NVMe/SSD volume (or pass allow_hdd_override).");
  }
  return Result<void>::Ok();
}

Result<void> check_engram_storage_path(const std::string& path, bool allow_hdd_override) {
  const std::string resolved = resolve_best_effort_path(path);
  std::string mount_point;
  bool is_rotational = false;
#if defined(__linux__)
  mount_point = find_mount_point_linux(resolved);
  is_rotational = is_rotational_dev_linux(resolved);
#endif
  return validate_engram_mount_policy(resolved, mount_point, is_rotational, allow_hdd_override);
}

}  // namespace arcjet::runtime
