#include "metal_race_archive.h"
#include "metal_pipeline_demand_trace.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/xattr.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>

namespace armgt {
namespace {

// Keep the bytes Metal reads and their integrity tag on the same inode.
// A filesystem or copy operation with no extended attributes simply loses
// this optional acceleration, never the independent race plan.
constexpr char kAttribute[] = "com.armgt.race-archive-v1";
struct Tag {
    std::array<char, 64> key{};
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    bool operator==(const Tag&) const = default;
};

NSURL* Url(const std::filesystem::path& path) {
    return [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:NO relativeToURL:nil];
}

bool CheckFile(const std::filesystem::path& path, std::string_view key, std::size_t limit, bool stamp,
               std::size_t& bytes) {
    if (key.size() != Tag{}.key.size()) return false;
    const int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    const auto check = [&] {
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_size <= 0) return false;
        bytes = static_cast<std::size_t>(st.st_size);
        if (bytes > limit) return false;
        Tag expected{}, actual{};
        std::copy(key.begin(), key.end(), actual.key.begin());
        if (!stamp && (fgetxattr(fd, kAttribute, &expected, sizeof(expected), 0, 0) != sizeof(expected) ||
                       expected.key != actual.key)) return false;
        CC_SHA256_CTX hash;
        if (!CC_SHA256_Init(&hash)) return false;
        std::array<unsigned char, 65536> block;
        for (auto left = bytes; left;) {
            const auto count = read(fd, block.data(), std::min(left, block.size()));
            if (count <= 0 || !CC_SHA256_Update(&hash, block.data(), static_cast<CC_LONG>(count))) return false;
            left -= count;
        }
        if (!CC_SHA256_Final(actual.digest.data(), &hash)) return false;
        if (!stamp) return actual == expected;
        return fchmod(fd, 0600) == 0 && fsetxattr(fd, kAttribute, &actual, sizeof(actual), 0, 0) == 0 &&
               fsync(fd) == 0;
    };
    const bool ok = check();
    return close(fd) == 0 && ok;
}

} // namespace

MetalRaceArchive::MetalRaceArchive(const std::filesystem::path& directory)
    : file_(directory / "armgt-race-v1.metalarc") {
    const auto* setting = std::getenv("ARMGT_RACE_ARCHIVE_MIB");
    if (!setting) return;
    unsigned mib = 0;
    const auto result = std::from_chars(setting, setting + std::char_traits<char>::length(setting), mib);
    if (result.ec == std::errc{} && !*result.ptr && mib <= 64) limit_ = std::size_t(mib) << 20;
}

std::string MetalRaceArchive::StoredKey() const {
    Tag tag{};
    if (!Enabled() || getxattr(file_.c_str(), kAttribute, &tag, sizeof(tag), 0, XATTR_NOFOLLOW) != sizeof(tag))
        return {};
    return {tag.key.begin(), tag.key.end()};
}

id<MTLBinaryArchive> MetalRaceArchive::Load(id<MTLDevice> device, std::string_view key) const {
    if (!Enabled()) return nil;
    const bool trace = TraceShaderWork();
    const auto begin = trace ? CompileProfileNowNs() : 0;
    std::size_t bytes{};
    const bool valid = CheckFile(file_, key, limit_, false, bytes);
    const auto verified = trace ? CompileProfileNowNs() : 0;
    id<MTLBinaryArchive> archive = nil;
    if (valid) {
        MTLBinaryArchiveDescriptor* descriptor = [MTLBinaryArchiveDescriptor new];
        descriptor.url = Url(file_);
        archive = [device newBinaryArchiveWithDescriptor:descriptor error:nullptr];
    }
    if (trace) {
        static std::atomic_uint count{};
        if (count.fetch_add(1, std::memory_order_relaxed) < 4096) {
            const auto* flow = metal::PipelineDemandTrace::current;
            std::fprintf(stderr, "[armgt-archive-open] flow=%llu start=%llu bytes=%zu verify_ns=%llu "
                                 "metal_ns=%llu valid=%u loaded=%u\n",
                         flow ? flow->start : 0ULL, static_cast<unsigned long long>(begin), bytes,
                         static_cast<unsigned long long>(verified - begin),
                         static_cast<unsigned long long>(CompileProfileNowNs() - verified),
                         unsigned(valid), unsigned(archive != nil));
        }
    }
    return archive;
}

void MetalRaceArchive::Save(id<MTLDevice> device, std::string_view key,
                            std::span<MTLRenderPipelineDescriptor* const> selected,
                            const std::atomic_bool& stop) const {
    Write(device, key, selected, stop, false);
}

bool MetalRaceArchive::SaveAll(id<MTLDevice> device, std::string_view key,
                               std::span<MTLRenderPipelineDescriptor* const> selected,
                               const std::atomic_bool& stop) const {
    return Write(device, key, selected, stop, true);
}

bool MetalRaceArchive::Write(id<MTLDevice> device, std::string_view key,
                             std::span<MTLRenderPipelineDescriptor* const> selected,
                             const std::atomic_bool& stop, bool require_all) const {
    if (!Enabled() || selected.empty()) return false;
    // The final byte size is only known at serialization. Limit the first
    // trial on small budgets and shrink the ranked prefix on overshoot.
    // Never evict the previous complete file on a failure or shutdown.
    if (!require_all) selected = selected.first(std::min(selected.size(), limit_ >> 17));
    for (unsigned attempt = 0; attempt < 3 && !stop.load(); ++attempt) {
        @autoreleasepool {
            auto archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:nullptr];
            if (!archive) break;
            unsigned added = 0;
            for (auto descriptor : selected) {
                if (stop.load()) return false;
                @autoreleasepool {
                    if ([archive addRenderPipelineFunctionsWithDescriptor:descriptor error:nullptr]) ++added;
                }
            }
            if (!added || stop.load() || (require_all && added != selected.size())) break;
            const auto tmp = file_.string() + "." + NSUUID.UUID.UUIDString.UTF8String + ".tmp";
            std::size_t bytes{};
            if ([archive serializeToURL:Url(tmp) error:nullptr] && CheckFile(tmp, key, limit_, true, bytes) &&
                !stop.load() && rename(tmp.c_str(), file_.c_str()) == 0) {
                if (!require_all)
                    std::fprintf(stderr, "[armgt-race] archive saved=%u bytes=%zu attempts=%u\n", added, bytes, attempt + 1);
                return true;
            }
            unlink(tmp.c_str());
            if (require_all || bytes <= limit_ || selected.size() == 1) break;
            selected = selected.first(std::max<std::size_t>(1, selected.size() * limit_ / bytes * 4 / 5));
        }
    }
    if (!require_all) std::fprintf(stderr, "[armgt-race] archive saved=0\n");
    return false;
}

} // namespace armgt
