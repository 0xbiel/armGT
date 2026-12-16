#pragma once

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include "launch_guest.hpp"

namespace armgt {

// Launch Services doesn't inherit file descriptors from the launcher. Keep
// direct memory anonymous, as in the subprocess path. The private socket
// carries a single launch. In fullscreen mode it also reports guest status.
// Any failure here is fatal at startup, before creating threads or the window.
inline bool ImportLaunchDescriptors(LaunchGuest& guest) {
    const char* path = std::getenv("ARMGT_LAUNCH_SOCKET");
    if (!path) return true;
    sockaddr_un server{};
    if (!*path || std::strlen(path) >= sizeof(server.sun_path)) return false;
    server.sun_family = AF_UNIX;
    server.sun_len = sizeof(server);
    std::strcpy(server.sun_path, path);
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr*>(&server), sizeof(server)) < 0) return false;
    uid_t uid;
    gid_t gid;
    if (::getpeereid(fd, &uid, &gid) != 0 || uid != ::geteuid()) return false;
    const timeval timeout{10, 0};
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0) return false;

    char tag = 0;
    iovec iov{&tag, 1};
    std::array<int, 3> descriptors{};
    alignas(cmsghdr) std::array<unsigned char, CMSG_SPACE(sizeof(descriptors))> control{};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.data();
    msg.msg_controllen = control.size();
    ssize_t count;
    do {
        count = ::recvmsg(fd, &msg, 0);
    } while (count < 0 && errno == EINTR);
    if (count != 1 || (tag != 'A' && tag != 'G') || (msg.msg_flags & MSG_CTRUNC)) return false;
    const auto bytes = (tag == 'G' ? 3 : 2) * sizeof(int);
    const auto* cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS ||
        cmsg->cmsg_len != CMSG_LEN(bytes)) return false;
    std::memcpy(descriptors.data(), CMSG_DATA(cmsg), bytes);
    const auto [memory, log, guest_log] = descriptors;
    if (memory < 3 || log < 3 || ::fcntl(memory, F_SETFD, FD_CLOEXEC) < 0 ||
        ::dup2(log, STDERR_FILENO) < 0 || ::dup2(log, STDOUT_FILENO) < 0) return false;
    ::close(log);
    ::unsetenv("ARMGT_LAUNCH_SOCKET");
    if (tag == 'G') {
        if (!guest.Attach(fd, memory, guest_log)) return false;
    } else {
        ::close(fd);
    }
    char value[32];
    std::snprintf(value, sizeof(value), "%d", memory);
    return ::setenv("ARMGT_NATIVE_DIRECT_FD", value, 1) == 0;
}

} // namespace armgt
