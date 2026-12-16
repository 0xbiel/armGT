#pragma once

#include <crt_externs.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace armgt {

// The app owning the Metal window must also own the CPU process. Otherwise
// macOS may apply the terminal's background scheduling cap to every guest
// thread when the game goes fullscreen. Keep all policy in the launcher,
// including the final disk, memory and game-directory checks before 'S'.
class LaunchGuest {
public:
    LaunchGuest() = default;
    LaunchGuest(const LaunchGuest&) = delete;
    LaunchGuest& operator=(const LaunchGuest&) = delete;

    ~LaunchGuest() {
        stopping_ = true;
        if (watcher_.joinable()) watcher_.join();
        if (socket_ >= 0) ::close(socket_);
        if (output_ >= 0) ::close(output_);
    }

    bool Attach(int channel, int memory, int output) {
        socket_ = channel;
        memory_ = memory;
        output_ = output;
        // Snapshot before the renderer starts workers or modifies its environment.
        for (auto entry = *_NSGetEnviron(); *entry; ++entry) {
            const std::string_view var(*entry);
            if (var.starts_with("ARMGT_NATIVE_DIRECT_FD=") || var.starts_with("ARMGT_LAUNCH_") ||
                var.starts_with("TMPDIR=")) continue;
            environment_.emplace_back(var);
        }
        environment_.emplace_back("ARMGT_NATIVE_DIRECT_FD=3");
        if (const auto* path = std::getenv("ARMGT_LAUNCH_TMPDIR"))
            environment_.emplace_back(std::string("TMPDIR=") + path);
        const int on = 1;
        return output >= 3 && ::fcntl(channel, F_SETFD, FD_CLOEXEC) == 0 &&
               ::fcntl(output, F_SETFD, FD_CLOEXEC) == 0 &&
               ::setsockopt(channel, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)) == 0;
    }

    bool Start(std::atomic<bool>& stop) {
        if (socket_ < 0) return true;
        char command{};
        if (::recv(socket_, &command, 1, MSG_WAITALL) != 1 || command != 'S' || stop.load()) {
            errno = ECANCELED;
            return false;
        }
        const char* program = std::getenv("ARMGT_LAUNCH_GAME");
        if (!program || *program != '/' || !std::string_view(program).ends_with("/armgt-game")) {
            errno = EINVAL;
            return false;
        }
        pid_t pid{};
        const int error = Spawn(program, pid);
        if (error) {
            Report(-error);
            errno = error;
            return false;
        }
        ::close(output_);
        output_ = -1;
        if (!Report(pid)) {
            StopChild(pid);
            return false;
        }
        try {
            watcher_ = std::thread([this, pid, &stop] { Watch(pid, stop); });
        } catch (...) {
            StopChild(pid);
            throw;
        }
        return true;
    }

private:
    int Spawn(const char* program, pid_t& pid) {
        posix_spawn_file_actions_t files;
        posix_spawnattr_t attr;
        int rc = ::posix_spawn_file_actions_init(&files);
        if (rc) return rc;
        if ((rc = ::posix_spawnattr_init(&attr))) {
            ::posix_spawn_file_actions_destroy(&files);
            return rc;
        }
        // Only stdio and the anonymous direct-memory descriptor cross exec.
        // Do the redirections before assigning fd 3, which may be in use.
        rc = ::posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
        if (!rc) rc = ::posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0);
        if (!rc) rc = ::posix_spawn_file_actions_adddup2(&files, output_, 1);
        if (!rc) rc = ::posix_spawn_file_actions_adddup2(&files, output_, 2);
        if (!rc) rc = ::posix_spawn_file_actions_adddup2(&files, memory_, 3);
        if (!rc) {
            std::vector<char*> env;
            for (auto& var : environment_) env.push_back(var.data());
            env.push_back(nullptr);
            char* argv[] = {const_cast<char*>(program), nullptr};
            rc = ::posix_spawn(&pid, program, &files, &attr, argv, env.data());
        }
        ::posix_spawnattr_destroy(&attr);
        ::posix_spawn_file_actions_destroy(&files);
        return rc;
    }

    // Both ends run on the same host. Report the PID, then the exit code
    // with subprocess.Popen's negative-signal convention.
    bool Report(std::int32_t value) const {
        const auto* bytes = reinterpret_cast<const char*>(&value);
        std::size_t sent = 0;
        while (sent < sizeof(value)) {
            const auto n = ::send(socket_, bytes + sent, sizeof(value) - sent, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            sent += n;
        }
        return true;
    }

    static void StopChild(pid_t pid) {
        ::kill(pid, SIGTERM);
        for (int i = 0; i < 25; ++i) {
            const auto ret = ::waitpid(pid, nullptr, WNOHANG);
            if (ret == pid || (ret < 0 && errno == ECHILD)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ::kill(pid, SIGKILL);
        while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
    }

    void Watch(pid_t pid, std::atomic<bool>& stop) {
        pollfd fd{socket_, POLLIN, 0};
        while (!stopping_.load()) {
            int status{};
            auto done = ::waitpid(pid, &status, WNOHANG);
            if (done == pid) {
                Report(WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status));
                return;
            }
            if (done < 0 && errno != EINTR) {
                Report(127);
                return;
            }
            const auto n = ::poll(&fd, 1, 50);
            if (n > 0 || (n < 0 && errno != EINTR)) {
                // The supervising process disconnected. Do not leave either
                // participant running without the memory and storage guard.
                stop.store(true);
                break;
            }
        }
        StopChild(pid);
    }

    int socket_ = -1;
    int memory_ = -1;
    int output_ = -1;
    std::vector<std::string> environment_;
    std::thread watcher_;
    std::atomic<bool> stopping_{false};
};

} // namespace armgt
