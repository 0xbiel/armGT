#include "metal_fragment_alias.h"
#include "metal_stage_file.h"
#include "metal_warm_record.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <span>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace armgt::metal {
namespace {
using namespace stage_file;
using Digest = std::array<std::uint8_t, CC_SHA256_DIGEST_LENGTH>;
using Bytes = std::vector<std::uint8_t>;
using Text = std::string_view;
using Path = std::filesystem::path;

constexpr char IndexFile[] = "armgt_fragment_alias_31_safe_v1.bin";
constexpr std::array<char, 8> Version{'A','G','T','F','A','3','1','2'};
constexpr std::size_t MaxRows = 16384, MaxSource = 256 << 10, MaxLibrary = 4 << 20;
constexpr std::uint64_t MaxStageFile = 8ull << 30;
static_assert(Text(msl::kLibraryFolder) == "armgt_metallib_31_safe_v1");

bool Enabled() {
    const auto env = [](const char* key) -> Text {
        if (const char* value = std::getenv(key)) return value;
        return {};
    };
    return env("ARMGT_FRAGMENT_ALIAS") == "1" && env("ARMGT_PRECOMPILED_MSL") != "0" &&
           !env("ARMGT_MSL_CONSTANT_BUFFERS").starts_with('1') &&
           env("ARMGT_METAL_MATH_MODE") != "relaxed";
}

struct File {
    int fd = -1;
    File() = default;
    explicit File(int f) : fd(f) {}
    File(File&& f) noexcept : fd(std::exchange(f.fd, -1)) {}
    ~File() { if (fd >= 0) ::close(fd); }
};

constexpr int ReadOnly = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;

// Open components separately. Neither the cache path nor any child may
// redirect a stage reader or publication into a different directory.
File Directory(const Path& path) {
    if (!path.is_absolute() || path.native().find('\0') != Text::npos) return {};
    File root(::open("/", ReadOnly | O_DIRECTORY));
    for (const auto& part : path.relative_path()) {
        if (part.empty() || part == ".") continue;
        if (part == ".." || root.fd < 0) return {};
        const int next = ::openat(root.fd, part.c_str(), ReadOnly | O_DIRECTORY);
        ::close(root.fd);
        root.fd = next;
    }
    return root;
}

std::uint64_t Size(int fd) {
    struct stat st{};
    return ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0
        ? static_cast<std::uint64_t>(st.st_size) : 0;
}

Digest Hash(const void* bytes, std::size_t n) {
    Digest out{};
    CC_SHA256(bytes, static_cast<CC_LONG>(n), out.data());
    return out;
}

std::string Hex(const Digest& digest) {
    constexpr char digits[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (auto v : digest) {
        s += digits[v >> 4];
        s += digits[v & 15];
    }
    return s;
}

Bytes Library(int dir, const std::string& digest) {
    File file(::openat(dir, (digest + ".metallib").c_str(), ReadOnly));
    const auto size = Size(file.fd);
    if (!size || size > MaxLibrary) return {};
    Bytes data(size);
    off_t pos = 0;
    if (!ReadStageBytes(file.fd, pos, data.data(), data.size()) || Size(file.fd) != size) return {};
    return data;
}

struct Header {
    std::array<char, 8> version;
    std::uint32_t magic, count;
    std::uint64_t stage_bytes;
    Digest checksum;
};
struct Row {
    Digest probe, source, library;
    std::uint64_t offset;
    MetalRasterStageId stage;
};
static_assert(sizeof(Header) == 56 && sizeof(Row) == 128);

Digest Checksum(Header h, std::span<const Row> rows) {
    h.checksum = Hash(rows.data(), rows.size_bytes());
    return Hash(&h, sizeof(h));
}

File OpenStage(int root, const Header& h) {
    if ((h.magic != kPackedMslMagic && h.magic != kMslMagic) ||
        h.stage_bytes < sizeof(h.magic) + kStageHeaderBytes || h.stage_bytes > MaxStageFile) return {};
    const auto* name = h.magic == kPackedMslMagic ? "armgt_spirv_msl_v2.bin" : "armgt_spirv_msl_v1.bin";
    File file(::openat(root, name, ReadOnly));
    const auto size = Size(file.fd);
    std::uint32_t magic{};
    off_t pos = 0;
    if (size < h.stage_bytes || size > MaxStageFile ||
        !ReadStageBytes(file.fd, pos, &magic, sizeof(magic)) || magic != h.magic) return {};
    return file;
}

bool Eligible(const StageRecordHeader& h, std::uint32_t magic, std::uint64_t offset) {
    const auto k = h.key.kind_extra;
    const bool raster = k == (kStageKindFragment << 24);
    const bool tess = k == (kStageKindTessFragment << 24) && !h.fragment_outputs && !(h.flags & 2);
    return (raster || tess) && h.key.words && h.ep_len == 5 && h.src_len <= MaxSource &&
           !(h.flags & ~7u) && h.Valid(magic == kPackedMslMagic) &&
           offset >= 4 && offset <= MaxStageFile - kStageHeaderBytes - StagePayloadBytes(h);
}

using Bindings = std::vector<StageDiskBinding>;

Bindings LiveBindings(const MetalTessellationMslStage& stage) {
    Bindings result;
    result.reserve(stage.resources.size());
    for (const auto& b : stage.resources) {
        result.push_back({static_cast<std::uint32_t>(b.kind), b.descriptor_set, b.descriptor_binding,
                          b.metal_index, b.sampler_index.value_or(0u), b.count,
                          static_cast<std::uint8_t>((b.sampler_index ? 1 : 0) |
                              (b.shadgt_aux_data ? 2 : 0) | (b.writable ? 4 : 0) |
                              (b.runtime_array_at_zero ? 8 : 0))});
    }
    return result;
}

constexpr std::size_t BindingBytes = offsetof(StageDiskBinding, flags) + 1;
static_assert(BindingBytes == 25);
bool ReadBindings(int fd, off_t pos, Bindings& bindings) {
    if (!ReadStageBytes(fd, pos, bindings.data(), bindings.size() * sizeof(StageDiskBinding))) return false;
    for (const auto& b : bindings) {
        if ((b.flags & ~15u) || (!(b.flags & 1u) && b.sampler_index) ||
            b.kind > static_cast<unsigned>(MetalTessellationResourceKind::SampledTexture)) return false;
    }
    return true;
}

// An alpha-renaming leaves all non-digit bytes unchanged. The prefix uses
// that invariant and the live ABI to reject most misses before building a
// full comparison key. Neither part can approve a match by itself.
constexpr std::size_t PrefixBytes = 8;
Digest Prefix(Text source, std::uint32_t kind, std::uint32_t outputs, std::uint8_t flags,
              const Bindings& bindings) {
    constexpr std::size_t sample = 512;
    std::string bytes;
    bytes.reserve(32 + 2 * sample + BindingBytes * bindings.size());
    const auto append = [&](const auto& field) {
        bytes.append(reinterpret_cast<const char*>(&field), sizeof(field));
    };
    append(kind);
    append(outputs);
    append(static_cast<std::uint8_t>(flags & 3));
    append(static_cast<std::uint32_t>(bindings.size()));
    for (const auto& b : bindings) bytes.append(reinterpret_cast<const char*>(&b), BindingBytes);
    std::uint32_t count = 0;
    for (const char c : source) count += (c < '0' || c > '9');
    append(count);
    auto take = [&](auto first, auto last) {
        std::size_t n = 0;
        for (; first != last && n < sample; ++first) {
            if (*first < '0' || *first > '9') { bytes += *first; ++n; }
        }
    };
    take(source.begin(), source.end());
    take(source.rbegin(), source.rend());
    Digest key = Hash(bytes.data(), bytes.size());
    std::fill(key.begin() + PrefixBytes, key.end(), 0);
    return key;
}

void Complete(Text source, Digest& key) {
    std::string bytes(source.size(), '\0');
    std::size_t used = 0;
    for (std::size_t i = 0; i < source.size();) {
        const auto c = source[i++];
        bytes[used++] = c;
        if (c == '_') while (i < source.size() && source[i] >= '0' && source[i] <= '9') ++i;
    }
    const auto full = Hash(bytes.data(), used);
    std::copy(full.begin() + PrefixBytes, full.end(), key.begin() + PrefixBytes);
}

bool WriteAll(int fd, const void* p, std::size_t n) {
    const auto* data = static_cast<const char*>(p);
    while (n) {
        const auto written = ::write(fd, data, n);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return false;
        data += written;
        n -= written;
    }
    return true;
}

bool Save(int root, Header header, const std::vector<Row>& rows, const std::function<bool()>& more) {
    struct stat st{};
    if (::fstatat(root, IndexFile, &st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (!S_ISREG(st.st_mode)) return false;
    } else if (errno != ENOENT) return false;
    header.count = static_cast<std::uint32_t>(rows.size());
    const auto bytes = rows.size() * sizeof(Row);
    header.checksum = Checksum(header, rows);
    const auto temp = std::string(IndexFile) + ".tmp." + std::to_string(::arc4random());
    File file(::openat(root, temp.c_str(), O_WRONLY | O_CLOEXEC | O_NOFOLLOW | O_CREAT | O_EXCL, 0600));
    if (file.fd < 0) return false;
    struct Cleanup {
        int root;
        const char* name;
        ~Cleanup() { if (name) ::unlinkat(root, name, 0); }
    } cleanup{root, temp.c_str()};
    if (!WriteAll(file.fd, &header, sizeof(header)) || !WriteAll(file.fd, rows.data(), bytes) ||
        ::fsync(file.fd) || !more() || ::renameat(root, temp.c_str(), root, IndexFile)) return false;
    cleanup.name = nullptr;
    return true;
}
} // namespace

thread_local const FragmentAliasScope* FragmentAliasScope::current_ = nullptr;

FragmentAliasScope::FragmentAliasScope(const MetalTessellationMslStage& stage, std::uint32_t outputs,
                                       bool dual, FragmentAliasKind kind,
                                       const MetalMslSource* moved) noexcept
    : previous_(current_), stage_(stage), program_(moved ? moved : &stage.shader),
      outputs_(outputs), dual_(dual), kind_(kind) {
    current_ = this;
}
FragmentAliasScope::~FragmentAliasScope() { current_ = previous_; }

struct FragmentAliasBuilder::Pending {
    int fd = -1;
    std::uint32_t magic{};
    std::uint64_t observed{};
    std::vector<Row> rows;
};

FragmentAliasBuilder::FragmentAliasBuilder() noexcept {
    if (Enabled()) pending_.reset(new (std::nothrow) Pending);
}
FragmentAliasBuilder::~FragmentAliasBuilder() = default;

void FragmentAliasBuilder::Observe(int fd, std::uint32_t magic, std::uint64_t offset,
                                   const StageRecordHeader& h, const MetalMslSource& program) noexcept try {
    if (!pending_ || !Eligible(h, magic, offset) || program.entry_point != "main0" ||
        program.source.empty() || program.source.size() > MaxSource) return;
    auto& p = *pending_;
    if (p.fd < 0) { p.fd = fd; p.magic = magic; }
    if (fd != p.fd || p.magic != magic || p.rows.size() >= MaxRows ||
        p.observed + program.source.size() > (2ull << 30)) return;
    p.observed += program.source.size();
    Bindings bindings(h.res_count);
    if (!ReadBindings(fd, offset + kStageHeaderBytes + h.ep_len + h.src_len, bindings)) return;
    Row row{};
    row.offset = offset;
    row.stage = h.key;
    row.probe = Prefix(program.source, h.key.kind_extra, h.fragment_outputs, h.flags, bindings);
    Complete(program.source, row.probe);
    row.source = Hash(program.source.data(), program.source.size());
    p.rows.push_back(row);
} catch (...) {
    pending_.reset();
}

std::size_t FragmentAliasBuilder::Publish(const Path& cache,
                                          const std::function<bool(const std::string&)>& ready,
                                          const std::function<bool()>& more) noexcept try {
    auto p = std::move(pending_);
    if (!p || p->rows.empty() || !Enabled() || !more()) return 0;
    File root = Directory(cache);
    File libraries(::openat(root.fd, msl::kLibraryFolder, ReadOnly | O_DIRECTORY));
    Header header{Version, p->magic, 0, Size(p->fd), {}};
    File installed = OpenStage(root.fd, header);
    if (libraries.fd < 0 || installed.fd < 0 || Size(installed.fd) != header.stage_bytes) return 0;
    auto& rows = p->rows;
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return a.probe == b.probe ? a.offset < b.offset : a.probe < b.probe;
    });
    std::size_t n = 0, total = 0;
    for (auto& row : rows) {
        if (!more()) return 0;
        if (n && row.probe == rows[n - 1].probe) continue;
        const auto name = Hex(row.source);
        if (!ready(name)) continue;
        const auto bytes = Library(libraries.fd, name);
        if (bytes.empty()) continue;
        total += bytes.size();
        if (total > (1ull << 30)) break;
        row.library = Hash(bytes.data(), bytes.size());
        rows[n++] = row;
    }
    rows.resize(n);
    return n && more() && Save(root.fd, header, rows, more) ? n : 0;
} catch (...) {
    return 0;
}

struct FragmentAliasIndex::Data {
    Header header{};
    File stage, libraries;
    std::vector<Row> rows;
};

FragmentAliasIndex::FragmentAliasIndex() : data_(std::make_unique<Data>()) {}
FragmentAliasIndex::~FragmentAliasIndex() = default;

std::shared_ptr<const FragmentAliasIndex> FragmentAliasIndex::Open(const Path& cache) noexcept try {
    if (!Enabled()) return {};
    File root = Directory(cache);
    File file(::openat(root.fd, IndexFile, ReadOnly));
    const auto length = Size(file.fd);
    if (length <= sizeof(Header) || length > sizeof(Header) + MaxRows * sizeof(Row)) return {};
    auto index = std::shared_ptr<FragmentAliasIndex>(new FragmentAliasIndex);
    auto& d = *index->data_;
    off_t pos = 0;
    auto& h = d.header;
    if (!ReadStageBytes(file.fd, pos, &h, sizeof(h)) || h.version != Version || !h.count ||
        h.count > MaxRows || length != sizeof(Header) + h.count * sizeof(Row)) return {};
    File stage = OpenStage(root.fd, h);
    d.libraries.fd = ::openat(root.fd, msl::kLibraryFolder, ReadOnly | O_DIRECTORY);
    if (stage.fd < 0 || d.libraries.fd < 0) return {};
    d.stage.fd = std::exchange(stage.fd, -1);
    d.rows.resize(h.count);
    const auto bytes = h.count * sizeof(Row);
    if (!ReadStageBytes(file.fd, pos, d.rows.data(), bytes) || h.checksum != Checksum(h, d.rows))
        return {};
    for (std::size_t i = 0; i < d.rows.size(); ++i) {
        if ((i && d.rows[i - 1].probe >= d.rows[i].probe) ||
            d.rows[i].offset < 4 || d.rows[i].offset > h.stage_bytes - kStageHeaderBytes) return {};
    }
    return index;
} catch (...) {
    return {};
}

Bytes FragmentAliasIndex::Find(const MetalMslSource& program) const noexcept try {
    const auto* live = FragmentAliasScope::current_;
    if (!FragmentAliasWorker::Active() || !live || live->program_ != &program ||
        (&live->stage_.shader != &program && !live->stage_.shader.source.empty()) ||
        program.entry_point != "main0" ||
        program.source.empty() || program.source.size() > MaxSource ||
        live->stage_.resources.size() > 512 || !Enabled() ||
        (live->kind_ != FragmentAliasKind::Raster && live->kind_ != FragmentAliasKind::Tessellation))
        return {};
    const auto& d = *data_;
    const auto kind = static_cast<std::uint32_t>(live->kind_) << 24;
    const std::uint8_t flags = (live->stage_.uses_buffer_sizes ? 1 : 0) | (live->dual_ ? 2 : 0);
    const auto bindings = LiveBindings(live->stage_);
    auto key = Prefix(program.source, kind, live->outputs_, flags, bindings);
    const auto less = [](const Row& r, const Digest& k) { return r.probe < k; };
    auto it = std::lower_bound(d.rows.begin(), d.rows.end(), key, less);
    if (it == d.rows.end() || std::memcmp(it->probe.data(), key.data(), PrefixBytes)) return {};
    Complete(program.source, key);
    it = std::lower_bound(it, d.rows.end(), key, less);
    if (it == d.rows.end() || it->probe != key) return {};
    off_t pos = it->offset;
    StageRecordHeader h{};
    if (!ReadStageBytes(d.stage.fd, pos, &h, kStageHeaderBytes) || h.key != it->stage ||
        !Eligible(h, d.header.magic, it->offset) || h.key.kind_extra != kind ||
        h.res_count != bindings.size() || h.fragment_outputs != live->outputs_ ||
        (h.flags & 3) != flags || pos + StagePayloadBytes(h) > d.header.stage_bytes) return {};
    std::array<char, 5> entry{};
    Bytes block(h.src_len);
    Bindings archived(h.res_count);
    if (!ReadStageBytes(d.stage.fd, pos, entry.data(), entry.size()) ||
        Text(entry.data(), entry.size()) != program.entry_point ||
        !ReadStageBytes(d.stage.fd, pos, block.data(), block.size()) ||
        !ReadBindings(d.stage.fd, pos, archived)) return {};
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        if (std::memcmp(&bindings[i], &archived[i], BindingBytes)) return {};
    }
    std::string original;
    if (h.flags & StageRecordHeader::kPackedSource) {
        if (!stage_payload::UnpackBlock(block, original, MaxSource)) return {};
    } else {
        original.assign(reinterpret_cast<const char*>(block.data()), block.size());
    }
    if (Hash(original.data(), original.size()) != it->source ||
        !EquivalentFragmentLocals(program.source, original, program.entry_point)) return {};
    auto bytes = Library(d.libraries.fd, Hex(it->source));
    if (bytes.empty() || Hash(bytes.data(), bytes.size()) != it->library) return {};
    return bytes;
} catch (...) {
    return {};
}
} // namespace armgt::metal
