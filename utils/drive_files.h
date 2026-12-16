// drive_files.h -- delete the files a run left on the drives.

#ifndef DRIVE_FILES_H
#define DRIVE_FILES_H

#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "utils/file_utils.h"

// Remove every file on every drive whose name begins with one of `prefixes`.
// A chunk_seq does not own its files: they stay on the drives until deleted.
inline void remove_drive_files(const std::vector<std::string>& prefixes) {
  for (const std::string& dir : GetSSDList()) {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
      const std::string name = e.path().filename().string();
      for (const std::string& p : prefixes)
        if (name.rfind(p, 0) == 0) {
          std::filesystem::remove(e.path(), ec);
          break;
        }
    }
  }
}

#endif  // DRIVE_FILES_H
