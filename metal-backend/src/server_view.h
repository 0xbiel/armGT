#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <time.h>

// A dedicated LAN Battle server runs GT7 without a window or picture. ARMGT_SERVER_VIEW_FILE names
// a small file that says how much to show, so the launcher can change it while the server runs.
// Fences, labels, copies and flips always run, because GT7 waits for them.
namespace armgt {
enum class ServerView : int {
    shown = 0,      // A normal window.
    noDraws = 1,    // Hidden. GT7 still loads and lays out its menus, which need compute work.
    noPicture = 2,  // Hidden, and compute work is skipped as well. Use it once the room is open.
};

class ServerViewFile {
public:
    explicit ServerViewFile(const char* path, std::uint64_t interval_ns = 500'000'000)
        : path_(path), interval_(interval_ns) {}
    bool enabled() const { return path_ != nullptr; }
    ServerView view(std::uint64_t now) {
        if (!path_) return ServerView::shown;
        auto due = next_.load(std::memory_order_relaxed);
        if (now >= due && next_.compare_exchange_strong(due, now + interval_, std::memory_order_relaxed)) {
            if (FILE* file = std::fopen(path_, "r")) {
                int value = 0;
                // Keep the last value while the launcher replaces the file.
                if (std::fscanf(file, "%d", &value) == 1 && value >= 0 && value <= 2)
                    value_.store(value, std::memory_order_relaxed);
                std::fclose(file);
            }
        }
        return ServerView(value_.load(std::memory_order_relaxed));
    }
    // Closing a server's window hides it. Only the launcher stops the server.
    void hide() {
        if (!path_) return;
        if (FILE* file = std::fopen(path_, "w")) { std::fputs("1\n", file); std::fclose(file); }
        value_.store(int(ServerView::noDraws), std::memory_order_relaxed);
    }

private:
    const char* path_;
    std::uint64_t interval_;
    std::atomic<std::uint64_t> next_{0};
    std::atomic<int> value_{int(ServerView::noDraws)};
};

inline ServerViewFile& server_view_file() {
    static ServerViewFile file{std::getenv("ARMGT_SERVER_VIEW_FILE")};
    return file;
}
inline bool is_server() { return server_view_file().enabled(); }
inline ServerView server_view() {
    auto& file = server_view_file();
    return file.enabled() ? file.view(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) : ServerView::shown;
}
}  // namespace armgt
