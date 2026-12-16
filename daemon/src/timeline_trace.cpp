#include "armgt/timeline_trace.hpp"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

namespace armgt {
namespace {

std::FILE* OpenTimeline() {
    const char* path = std::getenv("ARMGT_TRACE_TIMELINE");
    if (!path || !*path) return nullptr;
    // Never overwrite earlier evidence.
    const int fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        std::fprintf(stderr, "[armgt-timeline] cannot create %s\n", path);
        return nullptr;
    }
    std::FILE* file = ::fdopen(fd, "w");
    if (file) std::setvbuf(file, nullptr, _IOFBF, 1 << 20);
    return file;
}

std::FILE* Timeline() {
    static std::FILE* file = OpenTimeline();
    return file;
}

} // namespace

bool TimelineEnabled() noexcept {
    return Timeline() != nullptr;
}

void TimelineEvent(const char* tag, std::uint64_t a, std::uint64_t b) noexcept {
    std::FILE* file = Timeline();
    if (!file) return;
    timespec now{};
    ::clock_gettime(CLOCK_MONOTONIC_RAW, &now);
    const auto ns = static_cast<unsigned long long>(now.tv_sec) * 1'000'000'000ull + now.tv_nsec;
    std::fprintf(file, "%llu %s %llu %llu\n", ns, tag, static_cast<unsigned long long>(a),
                 static_cast<unsigned long long>(b));
}

void TimelineClose() noexcept {
    if (std::FILE* file = Timeline()) std::fflush(file);
}

} // namespace armgt
