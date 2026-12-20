#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace armgt {
// Session-private, single outstanding input request. Only the renderer writes
// the reply, only the runtime writes the prompt. No change to the GPU ring ABI.
struct TextInput {
    static constexpr unsigned capacity = 512;
    std::atomic<uint32_t> available, request, reply, buttons;
    std::atomic<uint32_t> limit;
    uint32_t accepted;
    // The guest may replace the prompt before AppKit finishes reading it.
    std::atomic<char16_t> initial[capacity+1];
    char16_t result[capacity+1];
};
static_assert(std::atomic<char16_t>::is_always_lock_free);
static_assert(sizeof(TextInput) <= 4096 && std::atomic<uint32_t>::is_always_lock_free);

inline TextInput* text_input() {
    static TextInput* channel = []() -> TextInput* {
        const auto* path = std::getenv("ARMGT_TEXT_INPUT");
        if (!path) return nullptr;
        int fd = open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) return nullptr;
        struct stat st{};
        void* p = MAP_FAILED;
        if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
            !(st.st_mode & 077) && st.st_size == 4096)
            p = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        return p == MAP_FAILED ? nullptr : static_cast<TextInput*>(p);
    }();
    return channel;
}
} // namespace armgt
