#include "metal_pipeline_catalog.h"
#include "metal_archive_blocks.h"
#include "metal_archive_prime.h"
#include <limits>
#include "metal_fragment_alias.h"
#include "metal_msl_library.h"
#include "metal_pipeline_archives.h"
#include "metal_race_archive.h"
#include "metal_pipeline_demand_trace.h"
#include "metal_stage_file.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace armgt::pipeline_catalog {
namespace {
using Recipe = MetalRaceRecipe;
static_assert(sizeof(Recipe) == 192 && std::is_trivially_copyable_v<Recipe>);

struct Header {
    std::array<char, 8> version{'A', 'G', 'T', 'P', 'S', 'O', '0', '1'};
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    bool operator==(const Header&) const = default;
};

Header ForRecipes(std::span<const Recipe> recipes) {
    Header h{};
    CC_SHA256(recipes.data(), static_cast<CC_LONG>(recipes.size_bytes()), h.digest.data());
    return h;
}

struct File {
    int fd;
    ~File() { if (fd >= 0) ::close(fd); }
};
} // namespace

static std::vector<MetalRaceRecipe> ReadCatalog(const std::filesystem::path& directory, bool& malformed) {
    if (directory.empty()) return {};
    File f{::open((directory / kFilename).c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)};
    struct stat st{};
    if (f.fd < 0 || fstat(f.fd, &st) || !S_ISREG(st.st_mode)) return {};
    if (st.st_size <= sizeof(Header) ||
        st.st_size > sizeof(Header) + kMaxEntries * sizeof(Recipe) ||
        (st.st_size - sizeof(Header)) % sizeof(Recipe)) {
        malformed = true;
        return {};
    }
    Header header;
    off_t offset = 0;
    std::vector<Recipe> recipes((st.st_size - sizeof(Header)) / sizeof(Recipe));
    if (!stage_file::ReadStageBytes(f.fd, offset, &header, sizeof(header)) ||
        !stage_file::ReadStageBytes(f.fd, offset, recipes.data(), recipes.size() * sizeof(Recipe))) return {};
    if (header != ForRecipes(recipes)) {
        malformed = true;
        return {};
    }
    return recipes;
}

std::vector<MetalRaceRecipe> Read(const std::filesystem::path& directory) {
    bool malformed = false;
    return ReadCatalog(directory, malformed);
}

bool Merge(const std::filesystem::path& directory, std::span<const MetalRaceRecipe> additions, Commit* committed) {
    if (committed) *committed = {};
    if (directory.empty() || additions.empty()) return false;
    File dir{::open(directory.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)};
    if (dir.fd < 0 || flock(dir.fd, LOCK_EX | LOCK_NB)) return false;
    const auto path = directory / kFilename;
    struct stat st{};
    const bool exists = ::lstat(path.c_str(), &st) == 0;
    if (exists ? !S_ISREG(st.st_mode) : errno != ENOENT) return false;

    // Keep insertion order stable so previously prepared blocks stay reusable
    // when the next session discovers more work at another track.
    bool malformed = false;
    auto recipes = ReadCatalog(directory, malformed);
    // Recover a proven malformed cache as before. An I/O error is different:
    // keep the previous list in place and retry on the next checkpoint.
    if (exists && recipes.empty() && !malformed) return false;
    std::unordered_set<Recipe, Hash> seen(recipes.begin(), recipes.end());
    const auto before = recipes.size();
    for (const auto& recipe : additions) {
        if (recipes.size() == kMaxEntries) break;
        if (seen.insert(recipe).second) recipes.push_back(recipe);
    }
    if (before == recipes.size()) {
        if (committed) committed->total = before;
        return before != 0;
    }
    auto temp = path.string() + ".XXXXXX";
    File out{::mkstemp(temp.data())};
    if (out.fd < 0) return false;
    const auto header = ForRecipes(recipes);
    const auto bytes = static_cast<ssize_t>(recipes.size() * sizeof(Recipe));
    if (::write(out.fd, &header, sizeof(header)) == sizeof(header) &&
        ::write(out.fd, recipes.data(), bytes) == bytes && !::fsync(out.fd) &&
        !::rename(temp.c_str(), path.c_str())) {
        if (committed) *committed = {recipes.size() - before, recipes.size()};
        return true;
    }
    ::unlink(temp.c_str());
    return false;
}
namespace {
namespace fs = std::filesystem;
constexpr std::size_t kBlock = 32;
constexpr std::size_t kBlockBytes = 16u << 20;
constexpr unsigned kPipelineJobs = 4;
// Room for every recipe at the usual 4 MiB per block. Blocks are opened on demand,
// so this bounds disk use and not memory.
constexpr std::size_t kTotalBytes = std::size_t{4096} << 20;
constexpr auto kDirectory = "armgt_pso_v1";

struct Loaded {
    id<MTLBinaryArchive> archive = nil;
    std::uint32_t mask = 0;
};

using Group = std::span<const Recipe>;

std::uint32_t Mask(Group group) {
    return group.size() == kBlock ? ~0u : (1u << group.size()) - 1;
}

// The first eight hex digits say which slots were present. The rest bind
// those slots to the device and OS that compiled them. Appending another
// recipe never invalidates the ones already present in the last block.
std::string Key(id<MTLDevice> device, Group group, std::uint32_t mask) {
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    constexpr std::string_view schema = "armgt-render-archive-1";
    CC_SHA256_Update(&hash, schema.data(), static_cast<CC_LONG>(schema.size()));
    const auto gpu = device.registryID;
    const auto os = NSProcessInfo.processInfo.operatingSystemVersion;
    CC_SHA256_Update(&hash, &gpu, sizeof(gpu));
    CC_SHA256_Update(&hash, &os, sizeof(os));
    CC_SHA256_Update(&hash, &mask, sizeof(mask));
    for (std::size_t i = 0; i < group.size(); ++i)
        if ((mask >> i) & 1u) CC_SHA256_Update(&hash, &group[i], sizeof(Recipe));
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest;
    CC_SHA256_Final(digest.data(), &hash);
    char text[65];
    std::snprintf(text, sizeof(text), "%08x", mask);
    constexpr char digits[] = "0123456789abcdef";
    for (std::size_t i = 0; i < 28; ++i) {
        text[8 + 2*i] = digits[digest[i] >> 4];
        text[9 + 2*i] = digits[digest[i] & 15];
    }
    return {text, 64};
}

fs::path BlockPath(const fs::path& dir, std::size_t block) {
    return dir / ("block-" + std::to_string(block) + ".metalarc");
}

Loaded LoadBlock(id<MTLDevice> device, const MetalRaceArchive& file, Group group) {
    auto key = file.StoredKey();
    if (key.size() != 64) return {};
    std::uint32_t mask{};
    auto [end, ec] = std::from_chars(key.data(), key.data() + 8, mask, 16);
    if (ec != std::errc{} || end != key.data() + 8 || !mask || (mask & ~Mask(group)) ||
        key != Key(device, group, mask)) return {};
    if (auto archive = file.Load(device, key)) return {archive, mask};
    return {};
}

bool IsDirectory(const fs::path& path) {
    struct stat s{};
    return ::lstat(path.c_str(), &s) == 0 && S_ISDIR(s.st_mode);
}
std::size_t BlockBytes(const fs::path& path) {
    struct stat s{};
    return ::lstat(path.c_str(), &s) == 0 && S_ISREG(s.st_mode) && s.st_size > 0
            ? static_cast<std::size_t>(s.st_size) : 0;
}
} // namespace

struct Archives::Impl {
    id<MTLDevice> device;
    fs::path dir;
    Group entries;
    ArchiveBlocks<Loaded, 4> recent;
    // Retain more small demand blocks without exceeding four simultaneous
    // loaders or the existing four x 16 MiB bound on mapped file lengths.
    using Weighted = ArchiveBlocks<Loaded, 24, 4, 4 * kBlockBytes>;
    std::unique_ptr<Weighted> weighted;
    Impl(id<MTLDevice> d, fs::path p, Group g) : device(d), dir(std::move(p)), entries(g) {
        const char* option = std::getenv("ARMGT_ARCHIVE_BUDGETED");
        if (metal::FragmentAliasWorker::Active() && option && std::string_view(option) == "1")
            weighted = std::make_unique<Weighted>();
    }
};

Archives::Archives(id<MTLDevice> device, const fs::path& directory, Group entries) {
    if (!entries.empty() && IsDirectory(directory / kDirectory))
        impl_ = std::make_unique<Impl>(device, directory / kDirectory, entries);
}
Archives::~Archives() = default;

void Archives::Prime(std::string_view encoded, const std::function<bool()>& active) {
    if (!impl_ || !impl_->weighted || !active()) return;
    const auto plan = ArchivePrimePlan::Parse(encoded);
    if (!plan) return;
    auto& p = *impl_;
    const auto start = CompileProfileNowNs();
    const auto stats = plan->Run(p.entries.size(), kBlock, [&](std::size_t i) {
        ArchivePrimePlan::Digest digest{};
        CC_SHA256(&p.entries[i], static_cast<CC_LONG>(sizeof(Recipe)), digest.data());
        return digest;
    }, [&](std::size_t n) {
        const auto bytes = BlockBytes(BlockPath(p.dir, n));
        return bytes <= kBlockBytes ? bytes : std::size_t{};
    }, [&](std::size_t i, std::size_t bytes) {
        return LookupBounded(i, bytes) != nil;
    }, active);
    if (TraceShaderWork())
        std::fprintf(stderr, "[armgt-archive-prime] start=%llu selected=%zu matched=%zu attempts=%zu ready=%zu "
                             "bytes=%zu ns=%llu\n", static_cast<unsigned long long>(start), plan->count, stats.matched, stats.attempts,
                     stats.available, stats.bytes, static_cast<unsigned long long>(CompileProfileNowNs() - start));
}

id<MTLBinaryArchive> Archives::Lookup(std::size_t index) {
    return LookupBounded(index, kBlockBytes);
}

id<MTLBinaryArchive> Archives::LookupBounded(std::size_t index, std::size_t maximum) {
    if (!impl_ || index >= impl_->entries.size()) return nil;
    auto& p = *impl_;
    const auto n = index / kBlock;
    const bool trace = TraceShaderWork();
    const auto begin = trace ? CompileProfileNowNs() : 0;
    std::uint64_t owner_start = 0;
    const auto load = [&](std::size_t limit) {
        if (trace) owner_start = CompileProfileNowNs();
        auto group = p.entries.subspan(n * kBlock, std::min(kBlock, p.entries.size() - n * kBlock));
        return LoadBlock(p.device, MetalRaceArchive(BlockPath(p.dir, n), limit), group);
    };
    const auto block = p.weighted ? p.weighted->GetBudgeted(n, [&] {
        const auto bytes = BlockBytes(BlockPath(p.dir, n));
        // Never exceed a prefetch reservation if a producer replaced
        // the file. GetBudgeted rejects over-budget measurements.
        return bytes > maximum ? std::numeric_limits<std::size_t>::max() : bytes;
    }, load) : p.recent.Get(n, [&] { return load(kBlockBytes); });
    const bool present = (block.mask >> (index % kBlock)) & 1u;
    if (trace) {
        static std::atomic_uint count{};
        if (count.fetch_add(1, std::memory_order_relaxed) < 8192) {
            const auto* flow = metal::PipelineDemandTrace::current;
            const auto end = CompileProfileNowNs();
            std::fprintf(stderr, "[armgt-archive-block] flow=%llu block=%zu start=%llu elapsed_ns=%llu "
                                 "owner_ns=%llu present=%u\n", flow ? flow->start : 0ULL, n,
                         static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin),
                         static_cast<unsigned long long>(owner_start ? end - owner_start : 0), unsigned(present));
        }
    }
    return present ? block.archive : nil;
}

Result Prepare(id<MTLDevice> device, const fs::path& directory, const std::atomic_bool& stop,
               const Notify& progress) {
    auto entries = Read(directory);
    if (entries.empty()) return Result::Complete;
    Progress counts{entries.size()};
    const auto more = [&] { return !stop.load() && progress(counts); };
    if (!more()) return Result::Interrupted;
    const auto dir = directory / kDirectory;
    if (::mkdir(dir.c_str(), 0700) && errno != EEXIST) return Result::Unavailable;
    File handle{::open(dir.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)};
    if (handle.fd < 0 || flock(handle.fd, LOCK_EX | LOCK_NB)) return Result::Unavailable;
    std::size_t used = 0;
    bool full = false;
    for (std::size_t n = 0; n < kMaxEntries / kBlock; ++n)
        used += std::min(kTotalBytes, BlockBytes(BlockPath(dir, n)));

    for (std::size_t i = 0; i < entries.size(); i += kBlock) {
        @autoreleasepool {
            if (!more()) return Result::Interrupted;
            const auto group = Group(entries).subspan(i, std::min(kBlock, entries.size() - i));
            const auto path = BlockPath(dir, i / kBlock);
            MetalRaceArchive file(path, kBlockBytes);
            std::uint32_t eligible = 0;
            for (std::size_t j = 0; j < group.size(); ++j)
                if (RasterStagesOnDisk(group[j].stages)) eligible |= 1u << j;
            auto old = LoadBlock(device, file, group);
            std::uint32_t saved = old.mask & eligible;
            if (saved != eligible) {
                const auto before = std::min(used, BlockBytes(path));
                if (used - before > kTotalBytes - kBlockBytes) {
                    // Later blocks may already be complete. Keep counting them.
                    full = true;
                    counts.ready += std::popcount(saved);
                    counts.skipped += group.size() - std::popcount(saved);
                    continue;
                }
                MetalFunctionCache functions;
                functions.UsePrecompiledLibraries(directory);
                MetalPipelineArchives previous(old.archive);
                std::vector<MTLRenderPipelineDescriptor*> selected;
                std::uint32_t live = 0;
                // Most of this is waiting for the driver. Build a few at once, and
                // keep the archive in recipe order whatever finishes first.
                std::array<MTLRenderPipelineDescriptor*, kBlock> built{};
                std::atomic_size_t next{0};
                std::atomic_uint running{kPipelineJobs};
                std::atomic_bool cancel{false};
                {
                    std::array<std::thread, kPipelineJobs> jobs;
                    for (auto& job : jobs) job = std::thread([&] {
                        for (std::size_t j; !cancel.load() && (j = next.fetch_add(1)) < group.size();) {
                            if (!(eligible & (1u << j))) continue;
                            @autoreleasepool {
                                std::string error;
                                MTLRenderPipelineDescriptor* descriptor = nil;
                                if (group[j].Replay(device, functions, error, old.archive ? &previous : nullptr,
                                                    &descriptor)) built[j] = descriptor;
                            }
                        }
                        running.fetch_sub(1);
                    });
                    // Progress, limits and cancellation stay on this thread.
                    while (running.load()) {
                        if (!cancel.load() && !more()) cancel.store(true);
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    for (auto& job : jobs) job.join();
                }
                if (cancel.load()) return Result::Interrupted;
                for (std::size_t j = 0; j < group.size(); ++j) {
                    if (!built[j]) continue;
                    selected.push_back(built[j]);
                    live |= 1u << j;
                }
                if (!more()) return Result::Interrupted;
                // Do not discard an earlier success on a transient compiler failure.
                if (live != saved && (live & saved) == saved) {
                    if (!file.SaveAll(device, Key(device, group, live), selected, stop))
                        return stop.load() ? Result::Interrupted : Result::Unavailable;
                    saved = live;
                    used = used - before + BlockBytes(path);
                }
            }
            counts.ready += std::popcount(saved);
            counts.skipped += group.size() - std::popcount(saved);
        }
    }
    if (!more()) return Result::Interrupted;
    return full ? Result::Capacity : Result::Complete;
}

} // namespace armgt::pipeline_catalog
