#include "armgt/metal_shader_preparation.hpp"
#include "armgt/process_usage.h"
#include "metal_msl_library.h"
#include "metal_pipeline_catalog.h"
#include "metal_slim_textures.h"
#include "metal_stage_file.h"
#include "metal_warm_record.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <copyfile.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/clonefile.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>

extern char** environ;

namespace armgt {
namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using namespace stage_file;

// Keep open descriptors and immutable record offsets. A multi-GB history should
// require only an index and a single decompressed program per active worker.
struct Descriptor {
    int fd;
    explicit Descriptor(int fd) : fd(fd) {}
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;
    ~Descriptor() { if (fd >= 0) ::close(fd); }
};

struct Source {
    int fd;
    off_t offset;
    std::uint32_t count;
    bool packed, patch_fragment;

    bool Read(std::string& output) const {
        auto pos = offset;
        if (packed) {
            std::vector<std::uint8_t> block(count);
            if (!ReadStageBytes(fd, pos, block.data(), count) || !stage_payload::UnpackSource(block, output))
                return false;
        } else {
            output.resize(count);
            if (!ReadStageBytes(fd, pos, output.data(), count)) return false;
        }
        // Same migration as SpirvMslDiskCache::Find, before hashing and on reread.
        if (patch_fragment) NormalizeMetalFragmentSource(output);
        return true;
    }
};

struct Job {
    Source source;
    std::string digest;
    std::vector<std::string> entries;
    bool ready = false;
};

struct Index {
    metal::FragmentAliasBuilder aliases;
    std::vector<std::unique_ptr<Descriptor>> files;
    std::vector<Job> jobs;
    std::unordered_map<std::string, std::size_t> seen;
    std::size_t invalid = 0;
    bool full = false;
    int seed_fd = -1;
    const char* seed_file = nullptr;
    struct stat seed_stat{};

    bool Record(int fd, off_t& cursor, off_t end, std::uint32_t magic) {
        const bool warm = magic == msl::kWarmListMagic;
        msl::WarmKey key{};
        StageRecordHeader h{};
        if (warm) {
            if (!ReadStageBytes(fd, cursor, &key, sizeof(key))) return false;
            h.ep_len = key.entry_bytes;
            h.src_len = key.source_bytes;
        } else {
            if (!ReadStageBytes(fd, cursor, &h, kStageHeaderBytes)) return false;
            const auto kind = h.key.kind_extra >> 24;
            if (kind < kStageKindVertex || kind > kStageKindTessMeta) return false;
        }
        if (!h.Valid(magic == kPackedMslMagic) ||
            StagePayloadBytes(h) > static_cast<std::size_t>(end - cursor)) return false;
        auto start = cursor;
        cursor += StagePayloadBytes(h);
        const auto kind = h.key.kind_extra >> 24;
        if (kind == kStageKindTessMeta) return true;
        if (kind == kStageKindTessDomain && (h.key.kind_extra & 0x00ffffff) != kDomainSimdWidth)
            return true; // Older domain keys cannot match this renderer.
        Source source{fd, start + h.ep_len, h.src_len, (h.flags & h.kPackedSource) != 0,
                      kind == kStageKindFragment || kind == kStageKindTessFragment};
        MetalMslSource program;
        program.entry_point.resize(h.ep_len);
        if (!ReadStageBytes(fd, start, program.entry_point.data(), h.ep_len) ||
            program.entry_point.find('\0') != std::string::npos ||
            !source.Read(program.source) || program.source.find('\0') != std::string::npos ||
            (warm && key != msl::SourceKey(program))) {
            ++invalid;
            return true;
        }
        if (!warm && source.patch_fragment) {
            aliases.Observe(fd, magic, source.offset - h.ep_len - kStageHeaderBytes, h, program);
        }
        const auto digest = msl::LibraryDigest(program);
        auto [it, first] = seen.try_emplace(digest, jobs.size());
        if (first) jobs.push_back({source, digest, {}});
        auto& entries = jobs[it->second].entries;
        if (std::find(entries.begin(), entries.end(), program.entry_point) == entries.end()) {
            if (entries.size() < 1024) entries.emplace_back(std::move(program.entry_point));
            else ++invalid;
        }
        // Neither the file header nor a damaged cache can request unbounded allocations.
        full = jobs.size() >= 262144;
        return true;
    }

    template<class Continue>
    void Scan(const fs::path& directory, Continue more, bool seed = false) {
        if (directory.empty()) return;
        for (const char* name : {"armgt_msl_warm_v1.bin", "armgt_spirv_msl_v2.bin", "armgt_spirv_msl_v1.bin"}) {
            if (!more() || full) break;
            const int fd = ::open((directory / name).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
            if (fd < 0) {
                if (errno != ENOENT) ++invalid;
                continue;
            }
            files.emplace_back(std::make_unique<Descriptor>(fd));
            struct stat st{};
            off_t cursor = 0;
            std::uint32_t magic = 0;
            const auto expected = std::string_view{name} == "armgt_msl_warm_v1.bin" ? msl::kWarmListMagic :
                                  std::string_view{name} == "armgt_spirv_msl_v2.bin" ? kPackedMslMagic : kMslMagic;
            if (fstat(fd, &st) || !S_ISREG(st.st_mode) ||
                !ReadStageBytes(fd, cursor, &magic, sizeof(magic)) ||
                magic != expected) {
                ++invalid;
                continue;
            }
            const auto before = invalid;
            while (cursor < st.st_size && !full && more()) {
                if (!Record(fd, cursor, st.st_size, magic)) {
                    ++invalid;
                    break; // Unknown record boundary. Other files are still usable.
                }
            }
            if (seed && !seed_file && magic != msl::kWarmListMagic && before == invalid &&
                cursor == st.st_size && cursor > sizeof(magic) && cursor <= (off_t{8} << 30)) {
                seed_fd = fd;
                seed_file = name;
                seed_stat = st;
            }
        }
    }
};

struct Progress {
    const std::atomic<bool>& stop;
    std::size_t total = 0, ready = 0, compiled = 0, failed = 0;
    pipeline_catalog::Progress pipelines;
    const char* limit = nullptr;
    std::chrono::steady_clock::time_point next{};

    // Only the coordinator writes to stdout. Messages are constant strings
    // without user data, paths, compiler diagnostics or shader source.
    void Report(const char* state, const char* message) {
        if (std::printf("{\"state\":\"%s\",\"total\":%zu,\"ready\":%zu,\"compiled\":%zu,"
                        "\"failed\":%zu,\"pipelines_total\":%zu,\"pipelines_ready\":%zu,"
                        "\"pipelines_skipped\":%zu,\"message\":\"%s\"}\n",
                        state, total, ready, compiled, failed, pipelines.total, pipelines.ready,
                        pipelines.skipped, message) < 0 || std::fflush(stdout) != 0)
            limit = "The launcher disconnected.";
        next = std::chrono::steady_clock::now() + 250ms;
    }

    int End(const char* state, const char* message, int code) {
        if (stop.load()) {
            Report("cancelled", "Stopped. Saved libraries and pipeline blocks can be reused.");
            return 130;
        }
        if (limit) {
            Report("limited", limit);
            return 3;
        }
        Report(state, message);
        return code;
    }
};

// Keep the compiler process in a private group. Cancellation and the resource
// guard can reap its driver and subcommands without affecting any other app.
pid_t Launch(std::initializer_list<const char*> args) {
    std::vector<char*> argv;
    for (auto arg : args) argv.push_back(const_cast<char*>(arg));
    argv.push_back(nullptr);
    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr)) return -1;
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions)) {
        posix_spawnattr_destroy(&attr);
        return -1;
    }
    pid_t pid = -1;
    if (posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT) ||
        posix_spawnattr_setpgroup(&attr, 0) ||
        posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0) ||
        posix_spawn_file_actions_addopen(&actions, 1, "/dev/null", O_WRONLY, 0) ||
        posix_spawn_file_actions_adddup2(&actions, 1, 2) ||
        posix_spawn(&pid, argv.front(), &actions, &attr, argv.data(), environ)) pid = -1;
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attr);
    return pid;
}

void Cancel(pid_t pid) {
    if (pid <= 0) return;
    ::kill(-pid, SIGTERM);
    // Keep the leader unreaped until after the last group signal.
    std::this_thread::sleep_for(50ms);
    ::kill(-pid, SIGKILL);
    while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
}

bool Available(std::initializer_list<const char*> args, const Progress& progress) {
    const auto pid = Launch(args);
    if (pid < 0) return false;
    int status;
    const auto deadline = std::chrono::steady_clock::now() + 15s;
    while (!progress.stop.load() && std::chrono::steady_clock::now() < deadline) {
        const auto result = ::waitpid(pid, &status, WNOHANG);
        if (result > 0) return WIFEXITED(status) && WEXITSTATUS(status) == 0;
        if (result < 0 && errno != EINTR) return false;
        std::this_thread::sleep_for(10ms);
    }
    Cancel(pid);
    return false;
}

bool ValidLibrary(id<MTLDevice> device, const fs::path& path, const Job& job) {
    @autoreleasepool {
        struct stat st{};
        if (::lstat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            st.st_size > 64 * 1024 * 1024) return false;
        auto url = [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:NO relativeToURL:nil];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:nullptr];
        if (!library) return false;
        for (auto& entry : job.entries) {
            NSString* name = [NSString stringWithUTF8String:entry.c_str()];
            if (!name || ![library newFunctionWithName:name]) return false;
        }
        return true;
    }
}

// One private staging directory per running compiler. Nothing partial can be
// observed by a renderer. Existing invalid or foreign files are left untouched.
struct Slot {
    pid_t pid = -1;
    Job* job = nullptr;
    bool slim = false;
    fs::path scratch, target;

    ~Slot() {
        Cancel(pid);
        if (!scratch.empty()) {
            ::unlink((scratch / "input.metal").c_str());
            ::unlink((scratch / "result.metallib").c_str());
            ::rmdir(scratch.c_str());
        }
    }

    bool MakeScratch(const fs::path& directory) {
        if (!scratch.empty()) return true;
        auto temp = (directory / ".prepare.XXXXXXXX").string();
        if (!::mkdtemp(temp.data())) return false;
        scratch = temp;
        return true;
    }

    bool Publish(id<MTLDevice> device) const {
        const auto path = scratch / "result.metallib";
        if (ValidLibrary(device, path, *job) &&
            ::renamex_np(path.c_str(), target.c_str(), RENAME_EXCL) == 0) return true;
        ::unlink(path.c_str());
        return false;
    }

    bool Compile(bool allow_slim = true) {
        const auto input = scratch / "input.metal";
        const auto output = scratch / "result.metallib";
        MetalMslSource program;
        if (!job->source.Read(program.source) || msl::LibraryDigest(program) != job->digest) return false;
        // The library is filed under its original source. Both forms build the same code.
        slim = false;
        if (allow_slim) {
            if (auto text = metal::SlimTextures::Rewrite(program.source)) {
                program.source = std::move(*text);
                slim = true;
            }
        }
        std::unique_ptr<FILE, decltype(&std::fclose)> f(std::fopen(input.c_str(), "wb"), &std::fclose);
        if (!f || std::fwrite(program.source.data(), 1, program.source.size(), f.get()) != program.source.size() ||
            std::fclose(f.release())) return false;
        // Match scripts/precompile_metal_libraries.py and the runtime cache namespace.
        pid = Launch({"/usr/bin/xcrun", "metal", "-w", "-std=metal3.1", "-fmetal-math-mode=safe",
                      "-fmetal-math-fp32-functions=fast", "-mmacosx-version-min=14.0",
                      "-o", output.c_str(), input.c_str()});
        return pid > 0;
    }

    void Finish(id<MTLDevice> device, Progress& p) {
        int status = 0;
        const auto result = ::waitpid(pid, &status, WNOHANG);
        if (result == 0 || (result < 0 && errno == EINTR)) return;
        pid = -1;
        if (result > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0 && Publish(device)) {
            job->ready = true;
            ++p.ready;
            ++p.compiled;
        } else {
            ::unlink((scratch / "result.metallib").c_str());
            if (slim && Compile(false)) return;
            ++p.failed;
        }
    }
};

using Slots = std::array<Slot, 4>;

bool WithinBudget(Progress& p, const Slots& slots, const fs::path& directory) {
    std::uint64_t total = 0, available = 0;
    int other = 0;
    if (armgt_startup_free(&available) || available <= 25000000000ULL) {
        p.limit = "Stopped at the 25 GB free space reserve.";
        return false;
    }
    struct statvfs volume{};
    if (!directory.empty() && (::statvfs(directory.c_str(), &volume) ||
        volume.f_bavail * std::uint64_t(volume.f_frsize) < 128u * 1024u * 1024u)) {
        p.limit = "The shader cache volume has too little free space.";
        return false;
    }
    if (armgt_compilers(&total, &other)) {
        p.limit = "Unable to check Metal compiler memory.";
        return false;
    }
    auto count = [&](pid_t pid) {
        std::uint64_t bytes = 0;
        const auto err = armgt_footprint(pid, &bytes);
        if (!err) total += bytes;
        else if (err != ESRCH) p.limit = "Unable to check shader preparation memory.";
    };
    count(::getpid());
    if (::getppid() > 1) count(::getppid());
    for (const auto& slot : slots) {
        if (slot.pid <= 0) continue;
        // The driver can spawn intermediate compiler and linker processes.
        // All of them inherit our dedicated compiler process group.
        pid_t members[32]{};
        const int bytes = ::proc_listpids(PROC_PGRP_ONLY, slot.pid, members, sizeof(members));
        if (bytes <= 0) count(slot.pid);
        else if (bytes >= int(sizeof(members))) p.limit = "Unable to count all shader compiler processes.";
        else for (int i = 0; i < bytes / int(sizeof(pid_t)); ++i) if (members[i] > 0) count(members[i]);
    }
    if (total >= 11000000000ULL) p.limit = "Stopped at the 11 GB memory limit.";
    return !p.limit;
}

// A clean installation also benefits from completed SPIR-V translations.
// Never append to, merge or replace either version of a user's live store.
// Clone from the scanned inode when possible and publish only a complete file.
bool InstallStages(const Index& index, const fs::path& cache, const fs::path& scratch,
                   Progress& p, const Slots& slots) {
    if (!index.seed_file) return true;
    for (const char* name : {"armgt_spirv_msl_v1.bin", "armgt_spirv_msl_v2.bin"}) {
        struct stat st{};
        if (::lstat((cache / name).c_str(), &st) == 0 || errno != ENOENT) return true;
    }
    const auto target = cache / index.seed_file;
    const auto path = scratch / "stages.tmp";
    struct Cleanup {
        const fs::path& path;
        ~Cleanup() { ::unlink(path.c_str()); }
    } cleanup{path};
    p.Report("preparing", "Installing translated shader stages.");
    if (::fclonefileat(index.seed_fd, AT_FDCWD, path.c_str(), 0) != 0) {
        Descriptor fd(::open(path.c_str(), O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL, 0600));
        if (fd.fd < 0) return false;
        std::vector<char> buf(1u << 20);
        off_t pos = 0;
        while (pos < index.seed_stat.st_size) {
            if (p.stop.load() || p.limit) return false;
            if (std::chrono::steady_clock::now() >= p.next) {
                if (!WithinBudget(p, slots, cache)) return false;
                p.Report("preparing", "Installing translated shader stages.");
            }
            const auto size = std::min<std::size_t>(buf.size(), index.seed_stat.st_size - pos);
            if (!ReadStageBytes(index.seed_fd, pos, buf.data(), size) ||
                ::write(fd.fd, buf.data(), size) != static_cast<ssize_t>(size)) return false;
        }
    }
    struct stat st{};
    const auto& original = index.seed_stat;
    if (p.stop.load() || fstat(index.seed_fd, &st) || original.st_size != st.st_size ||
        original.st_mtimespec.tv_sec != st.st_mtimespec.tv_sec ||
        original.st_mtimespec.tv_nsec != st.st_mtimespec.tv_nsec ||
        ::lstat(path.c_str(), &st) || st.st_size != original.st_size ||
        ::chmod(path.c_str(), 0600) != 0) return false;
    return ::renamex_np(path.c_str(), target.c_str(), RENAME_EXCL) == 0;
}

int Prepare(Progress& p, const fs::path& cache, const fs::path& seed) {
    Index index;
    Slots slots;
    p.Report("scanning", "Checking recorded shaders and local installation data.");
    auto more = [&] {
        if (p.stop.load() || p.limit) return false;
        if (std::chrono::steady_clock::now() >= p.next) {
            if (!WithinBudget(p, slots, {})) return false;
            p.total = index.jobs.size();
            p.Report("scanning", "Checking recorded shaders and local installation data.");
        }
        return true;
    };
    index.Scan(cache, more);
    if (seed != cache) index.Scan(seed, more, true);
    p.total = index.jobs.size();
    if (p.stop.load() || p.limit) return p.End("cancelled", "", 130);
    if (index.jobs.empty()) return p.End("error", index.invalid ?
        "No readable shader records. New shaders will be learned during play." :
        "No shader records yet. Play to learn new shaders.", 2);
    const auto output = cache / msl::kLibraryFolder;
    std::error_code ec;
    fs::create_directories(output, ec);
    if (ec) return p.End("error", "Could not create the shader cache.", 2);
    Descriptor lock(::open(output.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW));
    if (lock.fd < 0 || flock(lock.fd, LOCK_EX | LOCK_NB) != 0)
        return p.End("error", "The shader cache is unavailable or already in use.", 2);

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return p.End("error", "No Metal device is available.", 2);
    bool checked = false, compiler = false;
    std::size_t next = 0;
    p.Report("preparing", "Validating Metal libraries on this Mac.");
    if (!WithinBudget(p, slots, output)) return p.End("limited", "", 3);
    const bool stages_ready = !index.seed_file || (slots.front().MakeScratch(output) &&
        InstallStages(index, cache, slots.front().scratch, p, slots));
    while (!p.stop.load() && !p.limit) {
        if (std::chrono::steady_clock::now() >= p.next) {
            if (!WithinBudget(p, slots, output)) break;
            p.Report("preparing", checked && compiler ? "Preparing Metal libraries on this Mac." :
                                                       "Validating Metal libraries on this Mac.");
        }
        bool running = false, advanced = false;
        for (auto& slot : slots) {
            if (p.stop.load() || p.limit) break;
            if (slot.pid > 0) slot.Finish(device, p);
            if (slot.pid > 0) {
                running = true;
                continue;
            }
            if (next == index.jobs.size()) continue;
            advanced = true;
            auto& job = index.jobs[next++];
            const auto file = job.digest + ".metallib";
            slot.job = &job;
            slot.target = output / file;
            struct stat st{};
            if (::lstat(slot.target.c_str(), &st) == 0) {
                job.ready = ValidLibrary(device, slot.target, job);
                if (job.ready) ++p.ready;
                else ++p.failed;
                continue;
            }
            if (errno != ENOENT || !slot.MakeScratch(output)) {
                ++p.failed;
                continue;
            }
            if (!seed.empty()) {
                const auto source = seed / msl::kLibraryFolder / file;
                const auto temp = slot.scratch / "result.metallib";
                if (::lstat(source.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
                    st.st_size > 0 && st.st_size <= 64 * 1024 * 1024 &&
                    ::copyfile(source.c_str(), temp.c_str(), nullptr,
                               COPYFILE_DATA | COPYFILE_CLONE | COPYFILE_EXCL | COPYFILE_NOFOLLOW) == 0 &&
                    slot.Publish(device)) {
                    job.ready = true;
                    ++p.ready;
                    continue;
                }
                ::unlink(temp.c_str());
            }
            if (!checked) {
                // Check the selected developer directory before running xcrun,
                // to avoid a command-line tools install prompt on a clean Mac.
                compiler = Available({"/usr/bin/xcode-select", "-p"}, p) &&
                           Available({"/usr/bin/xcrun", "--find", "metal"}, p) &&
                           Available({"/usr/bin/xcrun", "metal", "--version"}, p);
                checked = true;
            }
            if (p.stop.load()) break;
            if (compiler && slot.Compile()) running = true;
            else ++p.failed;
        }
        if (!advanced && !running) break;
        if (!advanced) std::this_thread::sleep_for(10ms);
    }
    // Always reap before publishing the terminal progress event.
    for (auto& slot : slots) {
        Cancel(slot.pid);
        slot.pid = -1;
    }
    if (p.stop.load() || p.limit) return p.End("cancelled", "", 130);
    if (stages_ready) {
        const auto count = index.aliases.Publish(cache, [&](const std::string& digest) {
            const auto it = index.seen.find(digest);
            return it != index.seen.end() && index.jobs[it->second].ready;
        }, [&] {
            if (p.stop.load() || p.limit) return false;
            if (std::chrono::steady_clock::now() >= p.next) {
                if (!WithinBudget(p, slots, output)) return false;
                p.Report("preparing", "Indexing prepared fragment libraries.");
            }
            return true;
        });
        if (count) std::fprintf(stderr, "[armgt-fragment-alias] indexed=%zu\n", count);
    }
    if (p.stop.load() || p.limit) return p.End("cancelled", "", 130);
    if (seed != cache && !seed.empty()) {
        const auto recipes = pipeline_catalog::Read(seed);
        if (!recipes.empty() && !pipeline_catalog::Merge(cache, recipes))
            return p.End("limited", "Could not import the pipeline list. Prepared libraries are still usable.", 3);
    }
    if (stages_ready && !pipeline_catalog::Read(cache).empty()) {
        OpenMetalSpirvMslCache(cache, true, seed);
        auto report = [&](const pipeline_catalog::Progress& counts) {
            const bool start = !p.pipelines.total;
            p.pipelines = counts;
            if (start || std::chrono::steady_clock::now() >= p.next) {
                if (!WithinBudget(p, slots, output)) return false;
                p.Report("preparing", "Preparing recorded render pipelines for this Mac.");
            }
            return !p.limit && !p.stop.load();
        };
        const auto result = pipeline_catalog::Prepare(device, cache, p.stop, report);
        OpenMetalSpirvMslCache({});
        if (p.limit || p.stop.load()) return p.End("cancelled", "", 130);
        if (result == pipeline_catalog::Result::Capacity) {
            return p.End("limited", "Reached the 4 GiB pipeline cache limit. Other pipelines will compile during play.", 3);
        }
        if (result != pipeline_catalog::Result::Complete)
            return p.End("limited", "Could not save another pipeline block. Saved work is still usable.", 3);
    }
    if (p.failed && checked && !compiler)
        return p.End("limited", "The Metal compiler is unavailable. Remaining shaders will compile during play.", 3);
    if (p.failed) return p.End("limited", "Some libraries could not be prepared. Those shaders will compile during play.", 3);
    if (!stages_ready) return p.End("limited", "Libraries are ready. Shader stages will be translated during play.", 3);
    if (index.full) return p.End("limited", "The first 262144 unique libraries are ready. Additional shaders will compile during play.", 3);
    if (p.pipelines.skipped)
        return p.End("complete", "Compatible pipelines are ready. Unavailable combinations will compile during play.", 0);
    if (p.pipelines.ready)
        return p.End("complete", "Known libraries and render pipelines are ready. New combinations will compile during play.", 0);
    return p.End("complete", index.invalid ?
        "Readable shaders are ready. Damaged records were skipped." :
        "Known shaders are ready. New combinations will compile during play.", 0);
}

} // namespace

int PrepareMetalShaders(int argc, char** argv, const std::atomic<bool>& stop) {
    @autoreleasepool {
        Progress p{stop};
        fs::path cache, seed;
        for (int i = 2; i < argc; i += 2) {
            const std::string_view flag = argv[i];
            if (i + 1 >= argc) return p.End("error", "Missing shader preparation path.", 2);
            if (flag == "--user-dir" && cache.empty()) cache = argv[i + 1];
            else if (flag == "--shader-seed" && seed.empty()) seed = argv[i + 1];
            else return p.End("error", "Invalid shader preparation arguments.", 2);
        }
        if (!cache.is_absolute() || cache.lexically_normal() == "/" ||
            (!seed.empty() && (!seed.is_absolute() || seed.filename() != "armgt_msl_warm_v1.bin")))
            return p.End("error", "Invalid shader cache or installation path.", 2);
        if (@available(macOS 15.0, *)) {
            return Prepare(p, cache, seed.parent_path());
        }
        return p.End("error", "Precompiled Metal libraries require macOS 15 or later.", 2);
    }
}

} // namespace armgt
