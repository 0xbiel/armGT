#pragma once

#include <cstdint>

namespace armgt {

// Optional event timeline for diagnosing CPU/GPU pipelining (ARMGT_TRACE_TIMELINE=<new file>).
// Each line is "<monotonic ns> <tag> <a> <b>". Not thread-safe across writers beyond stdio locking.
bool TimelineEnabled() noexcept;
void TimelineEvent(const char* tag, std::uint64_t a = 0, std::uint64_t b = 0) noexcept;
void TimelineClose() noexcept;

} // namespace armgt
