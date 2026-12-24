#include <atomic>
// libkernel and libScePosix: files, time, and process services.
//
// Guest paths are translated through mount points: /app0 and /hostapp map to the game
// directory (ARMGT_APP0); /download0, /savedata0, /temp0, and /data map to directories
// under ARMGT_GUEST_DATA. Guest file descriptors are host descriptors.

#include "aot_services.hpp"
#include "aot_local_shop.hpp"
#include "aot_threads.hpp"
#include "native_sync.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace {

using armgt::aot::kernel_error;
using armgt::aot::ServiceCall;

struct Mount {
    std::string guest;  // "/app0"
    std::filesystem::path host;
    bool writable;
};

const std::vector<Mount>& mounts() {
    static const std::vector<Mount> table = [] {
        std::vector<Mount> result;
        const char* app0 = std::getenv("ARMGT_APP0");
        const char* data = std::getenv("ARMGT_GUEST_DATA");
        if (app0 && *app0) {
            result.push_back({"/app0", app0, false});
            result.push_back({"/hostapp", app0, false});
        }
        if (data && *data) {
            for (const char* name : {"download0", "savedata0", "temp0", "data"}) {
                std::filesystem::path host = std::filesystem::path(data) / name;
                std::error_code error;
                std::filesystem::create_directories(host, error);
                result.push_back({std::string("/") + name, host, true});
            }
        }
        return result;
    }();
    return table;
}

bool trace_files() {
    static const bool enabled = [] {
        const char* value = std::getenv("ARMGT_TRACE_FILES");
        return value && *value && *value != '0';
    }();
    return enabled;
}

void report_unmapped(const std::string& path) {
    static std::mutex mutex;
    static std::unordered_set<std::string> reported;
    std::lock_guard lock(mutex);
    if (reported.insert(path).second) std::fprintf(stderr, "Guest path has no mount: %s\n", path.c_str());
}

// Lexically normalized host path for a guest path, or nullopt (errno set) when unmapped.
std::optional<std::string> host_path(const char* guest, bool write) {
    if (!guest) {
        errno = EFAULT;
        return std::nullopt;
    }
    std::string path(guest);
    if (path.empty() || path[0] != '/') {
        path = "/app0/" + path;  // the process working directory is /app0
    }
    std::filesystem::path normal = std::filesystem::path(path).lexically_normal();
    std::string text = normal.generic_string();
    if (text == armgt::aot::local_shop::mount_path) {
        if (const char* summary = std::getenv("ARMGT_LOCAL_SHOP_FILE")) {
            if (write) { errno = EROFS; return std::nullopt; }
            return summary;
        }
    }
    for (const Mount& mount : mounts()) {
        if (text == mount.guest || text.starts_with(mount.guest + "/")) {
            if (write && !mount.writable) {
                errno = EROFS;
                return std::nullopt;
            }
            std::string rest = text.substr(mount.guest.size());
            while (!rest.empty() && rest.front() == '/') rest.erase(rest.begin());
            return (mount.host / rest).string();
        }
    }
    report_unmapped(text);
    errno = ENOENT;
    return std::nullopt;
}

// FreeBSD open flags used by the PS4.
int host_open_flags(int flags) {
    int result = 0;
    switch (flags & 3) {
    case 0: result = O_RDONLY; break;
    case 1: result = O_WRONLY; break;
    default: result = O_RDWR; break;
    }
    if (flags & 0x0004) result |= O_NONBLOCK;
    if (flags & 0x0008) result |= O_APPEND;
    if (flags & 0x0080) result |= O_SYNC;
    if (flags & 0x0200) result |= O_CREAT;
    if (flags & 0x0400) result |= O_TRUNC;
    if (flags & 0x0800) result |= O_EXCL;
    if (flags & 0x1000) result |= O_DSYNC;
    if (flags & 0x20000) result |= O_DIRECTORY;
    return result | O_CLOEXEC;
}

// Directory streams for sceKernelGetdents, keyed by descriptor.
std::mutex directory_mutex;
std::unordered_map<int, DIR*> directories;

int open_file(const char* guest, int flags, int mode) {
    bool write = (flags & 3) != 0 || (flags & (0x0200 | 0x0400));
    auto path = host_path(guest, write);
    if (!path) return -1;
    int fd = ::open(path->c_str(), host_open_flags(flags), mode & 0777);
    if (trace_files()) std::fprintf(stderr, "open %s -> %d%s%s\n", guest, fd, fd < 0 ? " " : "", fd < 0 ? std::strerror(errno) : "");
    return fd;
}

int close_file(int fd) {
    {
        std::lock_guard lock(directory_mutex);
        if (auto it = directories.find(fd); it != directories.end()) {
            closedir(it->second);  // owns a duplicate of fd
            directories.erase(it);
        }
    }
    if (fd <= 2) return 0;  // keep the host's standard streams
    return ::close(fd);
}

// PS4 (FreeBSD) struct stat.
struct OrbisStat {
    uint32_t dev, ino;
    uint16_t mode, nlink;
    uint32_t uid, gid, rdev;
    int64_t atime_sec, atime_nsec, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
    int64_t size, blocks;
    uint32_t blksize, flags, gen;
    int32_t lspare;
    int64_t birth_sec, birth_nsec;
};
static_assert(sizeof(OrbisStat) == 120);

void convert_stat(const struct stat& host, OrbisStat* out) {
    OrbisStat result{};
    result.dev = uint32_t(host.st_dev);
    result.ino = uint32_t(host.st_ino);
    result.mode = uint16_t(host.st_mode);
    result.nlink = uint16_t(host.st_nlink);
    result.size = host.st_size;
    result.blocks = host.st_blocks;
    result.blksize = 0x10000;
    result.atime_sec = host.st_atimespec.tv_sec;
    result.atime_nsec = host.st_atimespec.tv_nsec;
    result.mtime_sec = host.st_mtimespec.tv_sec;
    result.mtime_nsec = host.st_mtimespec.tv_nsec;
    result.ctime_sec = host.st_ctimespec.tv_sec;
    result.ctime_nsec = host.st_ctimespec.tv_nsec;
    result.birth_sec = host.st_birthtimespec.tv_sec;
    result.birth_nsec = host.st_birthtimespec.tv_nsec;
    std::memcpy(out, &result, sizeof(result));
}

int stat_path(const char* guest, OrbisStat* out) {
    auto path = host_path(guest, false);
    if (!path) return -1;
    struct stat host;
    if (::stat(path->c_str(), &host) != 0) return -1;
    convert_stat(host, out);
    return 0;
}

int stat_fd(int fd, OrbisStat* out) {
    struct stat host;
    if (::fstat(fd, &host) != 0) return -1;
    convert_stat(host, out);
    return 0;
}

// FreeBSD dirent records: d_fileno u32, d_reclen u16, d_type u8, d_namlen u8, d_name[256].
int64_t read_directory(int fd, char* buffer, uint64_t size, int64_t* base) {
    std::lock_guard lock(directory_mutex);
    DIR*& stream = directories[fd];
    if (!stream) {
        int copy = ::dup(fd);
        if (copy < 0 || !(stream = fdopendir(copy))) {
            if (copy >= 0) ::close(copy);
            directories.erase(fd);
            errno = ENOTDIR;
            return -1;
        }
    }
    if (base) *base = telldir(stream);
    uint64_t used = 0;
    while (true) {
        long position = telldir(stream);
        errno = 0;
        dirent* entry = readdir(stream);
        if (!entry) {
            if (errno) return -1;
            break;
        }
        size_t length = std::min<size_t>(entry->d_namlen, 255);
        uint16_t record = uint16_t((8 + length + 1 + 7) & ~size_t(7));
        if (used + record > size) {
            seekdir(stream, position);
            if (!used) {
                errno = EINVAL;
                return -1;
            }
            break;
        }
        char* out = buffer + used;
        std::memset(out, 0, record);
        uint32_t fileno = uint32_t(entry->d_ino);
        std::memcpy(out, &fileno, 4);
        std::memcpy(out + 4, &record, 2);
        out[6] = char(entry->d_type);
        out[7] = char(length);
        std::memcpy(out + 8, entry->d_name, length);
        used += record;
    }
    return int64_t(used);
}

// sce* functions report PS4 kernel error codes; posix_* functions return -1 and set errno.
void sce_result(ServiceCall& call, int64_t value) {
    if (value < 0) call.status(kernel_error(errno));
    else call.result(uint64_t(value));
}
void posix_result(ServiceCall& call, int64_t value) {
    if (value < 0) *armgt::aot::guest_errno() = errno;
    call.result(uint64_t(value));
}

int64_t seek(int fd, int64_t offset, int whence) {
    if (whence < 0 || whence > 2) {  // SEEK_SET, SEEK_CUR, SEEK_END
        errno = EINVAL;
        return -1;
    }
    return ::lseek(fd, offset, whence);
}

int make_directory(const char* guest, int mode) {
    auto path = host_path(guest, true);
    return path ? ::mkdir(path->c_str(), mode & 0777) : -1;
}
int remove_directory(const char* guest) {
    auto path = host_path(guest, true);
    return path ? ::rmdir(path->c_str()) : -1;
}
int unlink_file(const char* guest) {
    auto path = host_path(guest, true);
    return path ? ::unlink(path->c_str()) : -1;
}
int rename_file(const char* from, const char* to) {
    auto source = host_path(from, true);
    auto target = source ? host_path(to, true) : std::nullopt;
    return source && target ? ::rename(source->c_str(), target->c_str()) : -1;
}

ssize_t safe_read(int fd, void* buf, size_t len) {
    armgt::aot::prepare_guest_memory_access(buf, len, true);
    return ::read(fd, buf, len);
}
ssize_t safe_write(int fd, const void* buf, size_t len) {
    armgt::aot::prepare_guest_memory_access(buf, len, false);
    return ::write(fd, buf, len);
}
ssize_t safe_pread(int fd, void* buf, size_t len, off_t off) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        armgt::aot::prepare_guest_memory_access(buf, len, true);
        ssize_t n = ::pread(fd, buf, len, off);
        if (n >= 0 || errno != EFAULT) return n;
    }
    return ::pread(fd, buf, len, off);
}
ssize_t safe_pwrite(int fd, const void* buf, size_t len, off_t off) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        armgt::aot::prepare_guest_memory_access(buf, len, false);
        ssize_t n = ::pwrite(fd, buf, len, off);
        if (n >= 0 || errno != EFAULT) return n;
    }
    return ::pwrite(fd, buf, len, off);
}

ARMGT_SERVICE(sceKernelOpen) { sce_result(call, open_file(call.pointer<const char>(0), call.i32(1), call.i32(2))); return true; }
ARMGT_SERVICE(posix_open) { posix_result(call, open_file(call.pointer<const char>(0), call.i32(1), call.i32(2))); return true; }
ARMGT_SERVICE(sceKernelClose) { sce_result(call, close_file(call.i32(0))); return true; }
ARMGT_SERVICE(posix_close) { posix_result(call, close_file(call.i32(0))); return true; }
ARMGT_SERVICE(sceKernelRead) { sce_result(call, safe_read(call.i32(0), call.pointer<void>(1), call.arg(2))); return true; }
ARMGT_SERVICE(posix_read) { posix_result(call, safe_read(call.i32(0), call.pointer<void>(1), call.arg(2))); return true; }
ARMGT_SERVICE(sceKernelWrite) { sce_result(call, safe_write(call.i32(0), call.pointer<const void>(1), call.arg(2))); return true; }
ARMGT_SERVICE(posix_write) { posix_result(call, safe_write(call.i32(0), call.pointer<const void>(1), call.arg(2))); return true; }
ARMGT_SERVICE(sceKernelPread) { sce_result(call, safe_pread(call.i32(0), call.pointer<void>(1), call.arg(2), int64_t(call.arg(3)))); return true; }
ARMGT_SERVICE(posix_pread) { posix_result(call, safe_pread(call.i32(0), call.pointer<void>(1), call.arg(2), int64_t(call.arg(3)))); return true; }
ARMGT_SERVICE(sceKernelPwrite) { sce_result(call, safe_pwrite(call.i32(0), call.pointer<const void>(1), call.arg(2), int64_t(call.arg(3)))); return true; }
ARMGT_SERVICE(sceKernelLseek) { sce_result(call, seek(call.i32(0), int64_t(call.arg(1)), call.i32(2))); return true; }
ARMGT_SERVICE(posix_lseek) { posix_result(call, seek(call.i32(0), int64_t(call.arg(1)), call.i32(2))); return true; }
ARMGT_SERVICE(sceKernelFstat) { sce_result(call, stat_fd(call.i32(0), call.pointer<OrbisStat>(1))); return true; }
ARMGT_SERVICE(posix_fstat) { posix_result(call, stat_fd(call.i32(0), call.pointer<OrbisStat>(1))); return true; }
ARMGT_SERVICE(sceKernelStat) { sce_result(call, stat_path(call.pointer<const char>(0), call.pointer<OrbisStat>(1))); return true; }
ARMGT_SERVICE(posix_stat) { posix_result(call, stat_path(call.pointer<const char>(0), call.pointer<OrbisStat>(1))); return true; }
ARMGT_SERVICE(sceKernelMkdir) { sce_result(call, make_directory(call.pointer<const char>(0), call.i32(1))); return true; }
ARMGT_SERVICE(posix_mkdir) { posix_result(call, make_directory(call.pointer<const char>(0), call.i32(1))); return true; }
ARMGT_SERVICE(sceKernelRmdir) { sce_result(call, remove_directory(call.pointer<const char>(0))); return true; }
ARMGT_SERVICE(posix_rmdir) { posix_result(call, remove_directory(call.pointer<const char>(0))); return true; }
ARMGT_SERVICE(sceKernelUnlink) { sce_result(call, unlink_file(call.pointer<const char>(0))); return true; }
ARMGT_SERVICE(posix_unlink) { posix_result(call, unlink_file(call.pointer<const char>(0))); return true; }
ARMGT_SERVICE(sceKernelRename) { sce_result(call, rename_file(call.pointer<const char>(0), call.pointer<const char>(1))); return true; }
ARMGT_SERVICE(posix_rename) { posix_result(call, rename_file(call.pointer<const char>(0), call.pointer<const char>(1))); return true; }
ARMGT_SERVICE(sceKernelFtruncate) { sce_result(call, ::ftruncate(call.i32(0), int64_t(call.arg(1)))); return true; }
ARMGT_SERVICE(sceKernelFsync) { sce_result(call, ::fsync(call.i32(0))); return true; }
ARMGT_SERVICE(posix_fsync) { posix_result(call, ::fsync(call.i32(0))); return true; }
ARMGT_SERVICE(sceKernelGetdents) {
    sce_result(call, read_directory(call.i32(0), call.pointer<char>(1), call.arg(2), nullptr));
    return true;
}
ARMGT_SERVICE(sceKernelGetdirentries) {
    int64_t base = 0;
    int64_t used = read_directory(call.i32(0), call.pointer<char>(1), call.arg(2), &base);
    if (used >= 0 && call.arg(3)) std::memcpy(call.pointer<void>(3), &base, 8);
    sce_result(call, used);
    return true;
}
ARMGT_SERVICE(__Error) { call.result(reinterpret_cast<uint64_t>(armgt::aot::guest_errno())); return true; }

// Time. PS4 clock ids follow FreeBSD.
clockid_t host_clock(int id) {
    switch (id) {
    case 0: case 9: case 10: case 13: return CLOCK_REALTIME;
    case 14: return CLOCK_THREAD_CPUTIME_ID;
    case 2: case 15: return CLOCK_PROCESS_CPUTIME_ID;
    default: return CLOCK_MONOTONIC;  // MONOTONIC, UPTIME, and their PRECISE/FAST variants
    }
}

int clock_time(int id, timespec* out) {
    if (!out) {
        errno = EFAULT;
        return -1;
    }
    timespec value;
    if (::clock_gettime(host_clock(id), &value) != 0) return -1;
    if (id == 13) value.tv_nsec = 0;  // CLOCK_SECOND
    int64_t fields[2] = {value.tv_sec, value.tv_nsec};
    std::memcpy(out, fields, sizeof(fields));
    return 0;
}

// PS4 struct timeval holds two 64-bit fields (Darwin's tv_usec is 32-bit).
int time_of_day(void* out) {
    if (!out) return 0;
    timeval value;
    ::gettimeofday(&value, nullptr);
    int64_t fields[2] = {value.tv_sec, value.tv_usec};
    std::memcpy(out, fields, sizeof(fields));
    return 0;
}

int sleep_for(const void* request, void* remaining) {
    int64_t fields[2];
    std::memcpy(fields, request, sizeof(fields));
    timespec wanted{fields[0], fields[1]}, left{};
    int result = ::nanosleep(&wanted, &left);
    if (remaining) {
        int64_t rest[2] = {left.tv_sec, left.tv_nsec};
        std::memcpy(remaining, rest, sizeof(rest));
    }
    return result;
}

ARMGT_SERVICE(sceKernelClockGettime) { sce_result(call, clock_time(call.i32(0), call.pointer<timespec>(1))); return true; }
ARMGT_SERVICE(posix_clock_gettime) { posix_result(call, clock_time(call.i32(0), call.pointer<timespec>(1))); return true; }
ARMGT_SERVICE(sceKernelGettimeofday) { sce_result(call, time_of_day(call.pointer<void>(0))); return true; }
ARMGT_SERVICE(posix_gettimeofday) { posix_result(call, time_of_day(call.pointer<void>(0))); return true; }
ARMGT_SERVICE(sceKernelUsleep) { sce_result(call, ::usleep(useconds_t(call.arg(0) & 0xffffffff))); return true; }
ARMGT_SERVICE(posix_usleep) { posix_result(call, ::usleep(useconds_t(call.arg(0) & 0xffffffff))); return true; }
ARMGT_SERVICE(posix_nanosleep) { posix_result(call, sleep_for(call.pointer<const void>(0), call.pointer<void>(1))); return true; }
// sceKernelReadTsc counts mach_absolute_time ticks.
ARMGT_SERVICE(sceKernelGetTscFrequency) {
    mach_timebase_info_data_t timebase;
    mach_timebase_info(&timebase);
    call.result(1000000000ull * timebase.denom / timebase.numer);
    return true;
}
ARMGT_SERVICE(posix_getpid) { call.result(uint64_t(::getpid())); return true; }
ARMGT_SERVICE(sceCoredumpRegisterCoredumpHandler) { call.result(0); return true; }

// --- UTC/Localtime conversion & timezone ---
struct OrbisTimesec {
    int64_t t;
    uint32_t west_sec;
    uint32_t dst_sec;
};

ARMGT_SERVICE(sceKernelConvertUtcToLocaltime) {
    time_t utc = static_cast<time_t>(call.arg(0));
    auto* local_out = call.pointer<int64_t>(1);
    auto* st = call.pointer<OrbisTimesec>(2);
    auto* dst_out = call.pointer<uint64_t>(3);
    struct tm local_tm{};
    localtime_r(&utc, &local_tm);
    long gmtoff = local_tm.tm_gmtoff;
    uint32_t dst_sec = local_tm.tm_isdst > 0 ? 3600u : 0u;
    if (local_out) *local_out = static_cast<int64_t>(utc) + gmtoff;
    if (st) {
        st->t = static_cast<int64_t>(utc);
        st->west_sec = static_cast<uint32_t>(gmtoff);
        st->dst_sec = dst_sec;
    }
    if (dst_out) *dst_out = dst_sec;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelGettimezone) {
    auto* tz = call.pointer<int32_t>(0);
    if (!tz) { call.status(kernel_error(EFAULT)); return true; }
    time_t now = ::time(nullptr);
    struct tm local_tm{};
    localtime_r(&now, &local_tm);
    tz[0] = static_cast<int32_t>(-local_tm.tm_gmtoff / 60);
    tz[1] = local_tm.tm_isdst > 0 ? 1 : 0;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelConvertLocaltimeToUtc) {
    int64_t local_t = static_cast<int64_t>(call.arg(0));
    auto* seconds_out = call.pointer<int64_t>(2);
    auto* tz = call.pointer<int32_t>(3);
    auto* dst_out = call.pointer<int32_t>(4);
    if (!tz) { call.status(kernel_error(EINVAL)); return true; }
    time_t now = ::time(nullptr);
    struct tm local_tm{};
    localtime_r(&now, &local_tm);
    tz[0] = static_cast<int32_t>(-local_tm.tm_gmtoff / 60);
    tz[1] = local_tm.tm_isdst > 0 ? 1 : 0;
    int64_t utc = local_t - local_tm.tm_gmtoff;
    if (seconds_out) *seconds_out = utc;
    if (dst_out) *dst_out = local_tm.tm_isdst > 0 ? 3600 : 0;
    call.result(0);
    return true;
}

// --- OpenPsId & dynamic PRX loading ---
ARMGT_SERVICE(sceKernelGetOpenPsId) {
    auto* out = call.pointer<uint8_t>(0);
    if (!out) { call.status(kernel_error(EFAULT)); return true; }
    static constexpr uint8_t kOpenPsId[16] = {
        0x41, 0x52, 0x4D, 0x47, 0x54, 0x00, 0x01, 0x07,
        0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80
    };
    std::memcpy(out, kOpenPsId, sizeof(kOpenPsId));
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelLoadStartModule) {
    const char* name = call.pointer<const char>(0);
    if (name) if (const int32_t id = armgt::aot::load_optional_module(name)) { call.status(id); return true; }
    static std::mutex log_mu;
    static std::unordered_set<std::string> logged;
    if (name) {
        std::lock_guard lock(log_mu);
        if (logged.insert(name).second) {
            std::fprintf(stderr, "sceKernelLoadStartModule(%s) -> ENOENT (not dynamically loaded)\n", name);
        }
    }
    call.status(kernel_error(ENOENT));
    return true;
}

// --- Pthread helpers ---
ARMGT_SERVICE(scePthreadRename) { call.result(0); return true; }
ARMGT_SERVICE(scePthreadGetname) {
    if (auto* buf = call.pointer<char>(1)) std::strcpy(buf, "armGT");
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePthreadSetprio) {
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 128) {
        std::fprintf(stderr, "[armgt-thread] setprio thread=%#llx prio=%d\n",
                     static_cast<unsigned long long>(call.arg(0)), call.i32(1));
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePthreadGetprio) {
    if (auto* prio = call.pointer<int32_t>(1)) *prio = 700;
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePthreadGetschedparam) {
    if (auto* policy = call.pointer<int32_t>(1)) *policy = 1;  // FIFO
    if (auto* prio = call.pointer<int32_t>(2)) *prio = 700;
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePthreadSetschedparam) { call.result(0); return true; }
ARMGT_SERVICE(scePthreadEqual) { call.result(call.arg(0) == call.arg(1)); return true; }
ARMGT_SERVICE(scePthreadYield) {
    static const uint32_t kBackoffUs = [] {
        if (const char* env = std::getenv("ARMGT_YIELD_BACKOFF_US")) {
            return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
        }
        return 150u;
    }();
    if (kBackoffUs > 0) {
        thread_local uint64_t last_ns = 0;
        thread_local uint32_t streak = 0;
        const uint64_t now = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        // Only back off tight spin-loops (>=4 rapid yields within 2 ms each) so active
        // render/sim threads yielding 1-3 times per frame stay instant and never stall.
        if (now - last_ns < 2'000'000ull) {
            if (streak < 16) ++streak;
        } else {
            streak = 0;
        }
        last_ns = now;
        if (streak >= 4) {
            const uint32_t shift = streak - 4 < 3 ? streak - 4 : 3;
            const uint32_t step = 25u << shift;
            const uint32_t us = step < kBackoffUs ? step : kBackoffUs;
            std::this_thread::sleep_for(std::chrono::microseconds(us));
            call.result(0);
            return true;
        }
    }
    std::this_thread::yield();
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePthreadSetaffinity) { call.result(0); return true; }
ARMGT_SERVICE(scePthreadGetaffinity) {
    if (auto* mask = call.pointer<uint64_t>(1)) *mask = ThreadAttrs::kDefaultAffinity;
    call.result(0);
    return true;
}

// --- Pthread RWLock (PS4 OrbisPthreadRwlock = pointer stored in *rwlock) ---
struct NativeRwlock {
    std::shared_timed_mutex lock;
    std::atomic<std::thread::id> writer_owner{};
};

std::mutex g_rwlock_static_mutex;
constexpr uint64_t kRwlockDestroyed = 1u;

static int ensure_rwlock(uint64_t* slot, NativeRwlock*& out) {
    if (!slot) return EINVAL;
    uint64_t val = *slot;
    if (val == kRwlockDestroyed) return EINVAL;
    if (val == 0) {
        std::lock_guard lock(g_rwlock_static_mutex);
        val = *slot;
        if (val == kRwlockDestroyed) return EINVAL;
        if (val == 0) {
            auto* rw = new (std::nothrow) NativeRwlock();
            if (!rw) return ENOMEM;
            val = reinterpret_cast<uint64_t>(rw);
            *slot = val;
        }
    }
    out = reinterpret_cast<NativeRwlock*>(val);
    return 0;
}

static void rwlock_result(ServiceCall& call, int err, bool orbis) {
    if (orbis) call.status(err ? kernel_error(err) : 0);
    else call.result(uint64_t(err));
}

static int rwlock_init_impl(uint64_t* slot) {
    if (!slot) return EINVAL;
    auto* rw = new (std::nothrow) NativeRwlock();
    if (!rw) return ENOMEM;
    *slot = reinterpret_cast<uint64_t>(rw);
    return 0;
}

static int rwlock_destroy_impl(uint64_t* slot) {
    if (!slot) return EINVAL;
    uint64_t val = *slot;
    if (val == 0) return 0;
    if (val == kRwlockDestroyed) return EINVAL;
    *slot = kRwlockDestroyed;
    delete reinterpret_cast<NativeRwlock*>(val);
    return 0;
}

static int rwlock_rdlock_impl(uint64_t* slot, bool try_only, const int64_t* abstime, uint32_t rel_us, bool has_rel) {
    NativeRwlock* rw = nullptr;
    if (int err = ensure_rwlock(slot, rw)) return err;
    if (rw->lock.try_lock_shared()) return 0;
    if (try_only) return EBUSY;
    if (has_rel) {
        return rw->lock.try_lock_shared_for(std::chrono::microseconds(rel_us)) ? 0 : ETIMEDOUT;
    }
    if (abstime) {
        if (abstime[1] < 0 || abstime[1] >= 1000000000) return EINVAL;
        auto tp = std::chrono::system_clock::time_point(
            std::chrono::duration_cast<std::chrono::system_clock::duration>(
                std::chrono::seconds(abstime[0]) + std::chrono::nanoseconds(abstime[1])));
        return rw->lock.try_lock_shared_until(tp) ? 0 : ETIMEDOUT;
    }
    rw->lock.lock_shared();
    return 0;
}

static int rwlock_wrlock_impl(uint64_t* slot, bool try_only, const int64_t* abstime, uint32_t rel_us, bool has_rel) {
    NativeRwlock* rw = nullptr;
    if (int err = ensure_rwlock(slot, rw)) return err;
    if (rw->lock.try_lock()) {
        rw->writer_owner.store(std::this_thread::get_id(), std::memory_order_relaxed);
        return 0;
    }
    if (try_only) return EBUSY;
    if (has_rel) {
        if (!rw->lock.try_lock_for(std::chrono::microseconds(rel_us))) return ETIMEDOUT;
        rw->writer_owner.store(std::this_thread::get_id(), std::memory_order_relaxed);
        return 0;
    }
    if (abstime) {
        if (abstime[1] < 0 || abstime[1] >= 1000000000) return EINVAL;
        auto tp = std::chrono::system_clock::time_point(
            std::chrono::duration_cast<std::chrono::system_clock::duration>(
                std::chrono::seconds(abstime[0]) + std::chrono::nanoseconds(abstime[1])));
        if (!rw->lock.try_lock_until(tp)) return ETIMEDOUT;
        rw->writer_owner.store(std::this_thread::get_id(), std::memory_order_relaxed);
        return 0;
    }
    rw->lock.lock();
    rw->writer_owner.store(std::this_thread::get_id(), std::memory_order_relaxed);
    return 0;
}

static int rwlock_unlock_impl(uint64_t* slot) {
    if (!slot || *slot <= kRwlockDestroyed) return EINVAL;
    auto* rw = reinterpret_cast<NativeRwlock*>(*slot);
    if (rw->writer_owner.load(std::memory_order_relaxed) == std::this_thread::get_id()) {
        rw->writer_owner.store(std::thread::id{}, std::memory_order_relaxed);
        rw->lock.unlock();
    } else {
        rw->lock.unlock_shared();
    }
    return 0;
}

ARMGT_SERVICE(scePthreadRwlockInit) { rwlock_result(call, rwlock_init_impl(call.pointer<uint64_t>(0)), true); return true; }
ARMGT_SERVICE(pthread_rwlock_init) { rwlock_result(call, rwlock_init_impl(call.pointer<uint64_t>(0)), false); return true; }
ARMGT_SERVICE(scePthreadRwlockDestroy) { rwlock_result(call, rwlock_destroy_impl(call.pointer<uint64_t>(0)), true); return true; }
ARMGT_SERVICE(pthread_rwlock_destroy) { rwlock_result(call, rwlock_destroy_impl(call.pointer<uint64_t>(0)), false); return true; }
ARMGT_SERVICE(scePthreadRwlockRdlock) { rwlock_result(call, rwlock_rdlock_impl(call.pointer<uint64_t>(0), false, nullptr, 0, false), true); return true; }
ARMGT_SERVICE(pthread_rwlock_rdlock) { rwlock_result(call, rwlock_rdlock_impl(call.pointer<uint64_t>(0), false, nullptr, 0, false), false); return true; }
ARMGT_SERVICE(scePthreadRwlockTryrdlock) { rwlock_result(call, rwlock_rdlock_impl(call.pointer<uint64_t>(0), true, nullptr, 0, false), true); return true; }
ARMGT_SERVICE(pthread_rwlock_tryrdlock) { rwlock_result(call, rwlock_rdlock_impl(call.pointer<uint64_t>(0), true, nullptr, 0, false), false); return true; }
ARMGT_SERVICE(scePthreadRwlockTimedrdlock) { rwlock_result(call, rwlock_rdlock_impl(call.pointer<uint64_t>(0), false, call.pointer<int64_t>(1), 0, false), true); return true; }
ARMGT_SERVICE(scePthreadRwlockReltimedrdlockNp) { rwlock_result(call, rwlock_rdlock_impl(call.pointer<uint64_t>(0), false, nullptr, static_cast<uint32_t>(call.arg(1)), true), true); return true; }
ARMGT_SERVICE(scePthreadRwlockWrlock) { rwlock_result(call, rwlock_wrlock_impl(call.pointer<uint64_t>(0), false, nullptr, 0, false), true); return true; }
ARMGT_SERVICE(pthread_rwlock_wrlock) { rwlock_result(call, rwlock_wrlock_impl(call.pointer<uint64_t>(0), false, nullptr, 0, false), false); return true; }
ARMGT_SERVICE(scePthreadRwlockTrywrlock) { rwlock_result(call, rwlock_wrlock_impl(call.pointer<uint64_t>(0), true, nullptr, 0, false), true); return true; }
ARMGT_SERVICE(pthread_rwlock_trywrlock) { rwlock_result(call, rwlock_wrlock_impl(call.pointer<uint64_t>(0), true, nullptr, 0, false), false); return true; }
ARMGT_SERVICE(scePthreadRwlockTimedwrlock) { rwlock_result(call, rwlock_wrlock_impl(call.pointer<uint64_t>(0), false, call.pointer<int64_t>(1), 0, false), true); return true; }
ARMGT_SERVICE(scePthreadRwlockReltimedwrlockNp) { rwlock_result(call, rwlock_wrlock_impl(call.pointer<uint64_t>(0), false, nullptr, static_cast<uint32_t>(call.arg(1)), true), true); return true; }
ARMGT_SERVICE(scePthreadRwlockUnlock) { rwlock_result(call, rwlock_unlock_impl(call.pointer<uint64_t>(0)), true); return true; }
ARMGT_SERVICE(pthread_rwlock_unlock) { rwlock_result(call, rwlock_unlock_impl(call.pointer<uint64_t>(0)), false); return true; }
ARMGT_SERVICE(scePthreadRwlockattrInit) {
    if (auto* p = call.pointer<uint64_t>(0)) *p = 1;
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePthreadRwlockattrDestroy) { call.result(0); return true; }
ARMGT_SERVICE(scePthreadRwlockattrSettype) { call.result(0); return true; }
ARMGT_SERVICE(scePthreadRwlockattrGettype) {
    if (auto* p = call.pointer<int32_t>(1)) *p = 0;
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePthreadCondSignalto) {
    auto* sync = armgt::aot::active_native_sync();
    int err = sync ? sync->call(armgt::aot::SyncOp::CondSignalTo, call.pointer<uint64_t>(0), call.arg(1)) : EINVAL;
    call.status(err ? kernel_error(err) : 0);
    return true;
}

ARMGT_SERVICE(pthread_cond_signalto_np) {
    auto* sync = armgt::aot::active_native_sync();
    int err = sync ? sync->call(armgt::aot::SyncOp::CondSignalTo, call.pointer<uint64_t>(0), call.arg(1)) : EINVAL;
    call.result(uint64_t(err));
    return true;
}

ARMGT_SERVICE(scePthreadCondTimedwait) {
    auto* sync = armgt::aot::active_native_sync();
    int err = sync ? sync->cond_timedwait_us(call.pointer<uint64_t>(0), call.pointer<uint64_t>(1),
                                             static_cast<uint32_t>(call.arg(2)), armgt::aot::current_guest_thread()) : EINVAL;
    call.status(err ? kernel_error(err) : 0);
    return true;
}

ARMGT_SERVICE(pthread_cond_timedwait) {
    auto* sync = armgt::aot::active_native_sync();
    auto* ts = call.pointer<int64_t>(2);
    int err = (!sync || !ts) ? EINVAL
                             : sync->cond_timedwait_abs(call.pointer<uint64_t>(0), call.pointer<uint64_t>(1),
                                                        ts[0], ts[1], armgt::aot::current_guest_thread());
    call.result(uint64_t(err));
    return true;
}

static int pthread_once_impl(uint32_t* once_state_ptr, Address init_routine) {
    if (!once_state_ptr) return EINVAL;
    auto* state_atom = reinterpret_cast<std::atomic<uint32_t>*>(once_state_ptr);
    constexpr uint32_t kNeverDone = 0;
    constexpr uint32_t kDone = 1;
    constexpr uint32_t kInProgress = 2;
    constexpr uint32_t kWait = 3;
    for (;;) {
        uint32_t st = state_atom->load(std::memory_order_acquire);
        if (st == kDone) return 0;
        if (st == kNeverDone) {
            if (state_atom->compare_exchange_strong(st, kInProgress, std::memory_order_acq_rel)) {
                break;
            }
        } else if (st == kInProgress) {
            if (state_atom->compare_exchange_strong(st, kWait, std::memory_order_acq_rel)) {
                state_atom->wait(kWait, std::memory_order_acquire);
            }
        } else if (st == kWait) {
            state_atom->wait(kWait, std::memory_order_acquire);
        } else {
            return EINVAL;
        }
    }
    if (init_routine) {
        armgt::aot::run_guest_callback(init_routine, 0);
    }
    uint32_t prev = state_atom->exchange(kDone, std::memory_order_release);
    if (prev == kWait) state_atom->notify_all();
    return 0;
}

ARMGT_SERVICE(scePthreadOnce) {
    int err = pthread_once_impl(call.pointer<uint32_t>(0), call.arg(1));
    call.status(err ? kernel_error(err) : 0);
    return true;
}

ARMGT_SERVICE(pthread_once) {
    int err = pthread_once_impl(call.pointer<uint32_t>(0), call.arg(1));
    call.result(uint64_t(err));
    return true;
}

const armgt::aot::NamedService services[] = {
#define S(name) {#name, name},
    S(sceKernelOpen) S(posix_open) S(sceKernelClose) S(posix_close) S(sceKernelRead) S(posix_read)
    S(sceKernelWrite) S(posix_write) S(sceKernelPread) S(posix_pread) S(sceKernelPwrite) S(sceKernelLseek)
    S(posix_lseek) S(sceKernelFstat) S(posix_fstat) S(sceKernelStat) S(posix_stat) S(sceKernelMkdir)
    S(posix_mkdir) S(sceKernelRmdir) S(posix_rmdir) S(sceKernelUnlink) S(posix_unlink) S(sceKernelRename)
    S(posix_rename) S(sceKernelFtruncate) S(sceKernelFsync) S(posix_fsync) S(sceKernelGetdents)
    S(sceKernelGetdirentries) S(__Error) S(sceKernelClockGettime) S(posix_clock_gettime)
    S(sceKernelGettimeofday) S(posix_gettimeofday) S(sceKernelUsleep) S(posix_usleep) S(posix_nanosleep)
    S(sceKernelGetTscFrequency) S(posix_getpid) S(sceCoredumpRegisterCoredumpHandler)
    S(sceKernelConvertUtcToLocaltime) S(sceKernelGettimezone) S(sceKernelConvertLocaltimeToUtc)
    S(sceKernelGetOpenPsId) S(sceKernelLoadStartModule)
    S(scePthreadRename) S(scePthreadGetname) S(scePthreadSetprio) S(scePthreadGetprio)
    S(scePthreadGetschedparam) S(scePthreadSetschedparam) S(scePthreadEqual)
    S(scePthreadYield) S(scePthreadSetaffinity) S(scePthreadGetaffinity)
    S(scePthreadRwlockInit) S(pthread_rwlock_init) S(scePthreadRwlockDestroy) S(pthread_rwlock_destroy)
    S(scePthreadRwlockRdlock) S(pthread_rwlock_rdlock) S(scePthreadRwlockTryrdlock) S(pthread_rwlock_tryrdlock)
    S(scePthreadRwlockTimedrdlock) S(scePthreadRwlockReltimedrdlockNp)
    S(scePthreadRwlockWrlock) S(pthread_rwlock_wrlock) S(scePthreadRwlockTrywrlock) S(pthread_rwlock_trywrlock)
    S(scePthreadRwlockTimedwrlock) S(scePthreadRwlockReltimedwrlockNp)
    S(scePthreadRwlockUnlock) S(pthread_rwlock_unlock)
    S(scePthreadRwlockattrInit) S(scePthreadRwlockattrDestroy)
    S(scePthreadRwlockattrSettype) S(scePthreadRwlockattrGettype)
#undef S
    // PS4 symbols with the POSIX names.
    {"open", posix_open}, {"close", posix_close}, {"read", posix_read}, {"write", posix_write},
    {"pread", posix_pread}, {"lseek", posix_lseek}, {"fstat", posix_fstat}, {"stat", posix_stat},
    {"mkdir", posix_mkdir}, {"rmdir", posix_rmdir}, {"unlink", posix_unlink}, {"rename", posix_rename},
    {"fsync", posix_fsync}, {"clock_gettime", posix_clock_gettime}, {"gettimeofday", posix_gettimeofday},
    {"usleep", posix_usleep}, {"nanosleep", posix_nanosleep}, {"getpid", posix_getpid},
};
const bool registered = [] {
    armgt::aot::register_services(std::begin(services), std::end(services));
    armgt::aot::register_nid_service("o69RpYO-Mu0", scePthreadCondSignalto);
    armgt::aot::register_nid_service("CI6Qy73ae10", pthread_cond_signalto_np);
    armgt::aot::register_nid_service("BmMjYxmew1w", scePthreadCondTimedwait);
    armgt::aot::register_nid_service("27bAgiJmOh0", pthread_cond_timedwait);
    armgt::aot::register_nid_service("14bOACANTBo", scePthreadOnce);
    armgt::aot::register_nid_service("Z4QosVuAsA0", pthread_once);
    return true;
}();

}  // namespace
