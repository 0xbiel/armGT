#pragma once

#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <fcntl.h>
#include <string_view>

namespace armgt {

// The native launcher passes one anonymous direct-memory object to both processes.
inline constexpr char kNativeDirectBacking[] = "armgt:direct-memory";
inline constexpr char kNativeDirectFdEnv[] = "ARMGT_NATIVE_DIRECT_FD";

inline int OpenNativeMemoryBacking(const char* path, int flags) {
    if (std::string_view(path) != kNativeDirectBacking) return ::open(path, flags);
    const char* value = std::getenv(kNativeDirectFdEnv);
    const std::string_view text = value ? value : "";
    int fd = -1;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), fd);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || fd < 3) {
        errno = EBADF;
        return -1;
    }
    if (::fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) return -1;
    return ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
}

} // namespace armgt
