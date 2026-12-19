#include "armgt/guest_memory_map.hpp"
#include "armgt/native_memory_backing.hpp"
#include "armgt/uniform_bytes.hpp"

#include <algorithm>
#include <bitset>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace armgt {

bool GuestMemoryMap::PreferTransientRead(std::size_t bytes) noexcept {
    if (bytes < 64u * 1024) return false;
    static const bool low_memory = [] {
        const char* value = std::getenv("ARMGT_LOW_MEMORY");
        return value && std::strcmp(value, "1") == 0;
    }();
    return low_memory;
}

namespace {
constexpr std::uint64_t kArm64DirectArenaLo = 0x00000072'00000000ull;
constexpr std::uint64_t kArm64DirectArenaHi = 0x000000FC'00000000ull;

std::uint64_t EndOfGuestPage(std::uint64_t address) {
    const auto last = address | kPs4PageMask;
    return last == std::numeric_limits<std::uint64_t>::max() ? last : last + 1;
}
} // namespace

void GuestMemoryMap::ReadView::Reset() noexcept {
    if (ptr) ::munmap(ptr, length);
    *this = {};
}

void GuestMemoryMap::DropReadViews(const MappedRegion& region) noexcept {
    if (region.posix_path != kNativeDirectBacking) return;
    for (auto& view : read_views_) {
        if (view.ptr && view.slot == region.slot) view.Reset();
    }
}

// Keep the long-lived mapping for Metal and small reads. Streaming texture
// data through it also faults the whole asset into the renderer's address
// space, even after the texture cache has evicted that asset. Reuse up to
// 12 MiB of shared views for recurring slices without caching their contents.
template <typename Read>
void GuestMemoryMap::WithMappedBytes(const MappedRegion& region, std::uint64_t offset,
                                     std::size_t length, Read read) const noexcept {
    if (GuestMemoryMap::PreferTransientRead(length) && region.posix_path == kNativeDirectBacking) {
        const auto start = region.file_offset + offset;
        const auto delta = static_cast<std::size_t>(start & kPs4PageMask);
        const auto base = start - delta;
        const auto bytes = length + delta;
        const bool reuse = single_thread_owner_ && bytes <= kMaxReadViewBytes;
        if (reuse) {
            for (const auto& view : read_views_) {
                if (view.offset == base && view.slot == region.slot && view.length >= bytes) {
                    read(static_cast<const std::byte*>(view.ptr) + delta);
                    return;
                }
            }
        }
        const int fd = OpenNativeMemoryBacking(kNativeDirectBacking, O_RDONLY);
        if (fd >= 0) {
            void* view = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(base));
            ::close(fd);
            if (view != MAP_FAILED) {
                read(static_cast<const std::byte*>(view) + delta);
                if (reuse) {
                    auto& slot = read_views_[next_read_view_++ % read_views_.size()];
                    slot.Reset();
                    slot = {static_cast<std::byte*>(view), base, bytes, region.slot};
                } else {
                    ::munmap(view, bytes);
                }
                return;
            }
        }
    }
    read(static_cast<const std::byte*>(region.host_ptr) + offset);
}

void GuestMemoryMap::CopyMappedBytes(void* output, const MappedRegion& region, std::uint64_t offset,
                                     std::size_t length) const {
    WithMappedBytes(region, offset, length,
                    [&](const std::byte* ptr) noexcept { std::memcpy(output, ptr, length); });
}

namespace {
// Hardware release packets support dword-aligned qwords. Preserve atomic publication
// for naturally aligned words and the byte layout when a qword crosses a mapping.
void StoreFenceBytes(std::byte* destination, std::span<const std::byte> bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(destination);
    if (bytes.size() == sizeof(std::uint32_t) && address % alignof(std::uint32_t) == 0) {
        std::uint32_t value;
        std::memcpy(&value, bytes.data(), sizeof(value));
        std::atomic_ref{*reinterpret_cast<std::uint32_t*>(destination)}.store(value, std::memory_order_release);
    } else if (bytes.size() == sizeof(std::uint64_t) && address % alignof(std::uint64_t) == 0) {
        std::uint64_t value;
        std::memcpy(&value, bytes.data(), sizeof(value));
        std::atomic_ref{*reinterpret_cast<std::uint64_t*>(destination)}.store(value, std::memory_order_release);
    } else {
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(destination, bytes.data(), bytes.size());
    }
}
} // namespace

GuestMemoryMap::~GuestMemoryMap() {
    UnmapAll();
}

std::vector<MappedRegion>::iterator GuestMemoryMap::FindSlotLocked(std::uint32_t slot) {
    if (slot >= kMaxBackingRegions) return std::ranges::find(regions_, slot, &MappedRegion::slot);
    if (slot >= slot_addresses_.size() || slot_addresses_[slot] == UINT64_MAX) return regions_.end();
    const auto address = slot_addresses_[slot];
    auto it = std::ranges::lower_bound(regions_, address, {}, &MappedRegion::guest_vaddr);
    while (it != regions_.end() && it->guest_vaddr == address) {
        if (it->slot == slot) return it;
        ++it;
    }
    return regions_.end();
}

namespace {
// An address hint may fail without displacing any native mapping. The fallback
// keeps its own host pointer and remains independently translatable.
struct RegionFile {
    const char* posix_path;
    int fd;
    int mmap_prot = PROT_READ | PROT_WRITE;
    struct stat st{};

    explicit RegionFile(const char* path) : posix_path(path), fd(OpenNativeMemoryBacking(path, O_RDWR)) {
        if (fd < 0) {
            fd = OpenNativeMemoryBacking(path, O_RDONLY);
            mmap_prot = PROT_READ;
        }
        if (fd >= 0 && ::fstat(fd, &st) != 0) {
            ::close(fd);
            fd = -1;
        }
    }
    RegionFile(const RegionFile&) = delete;
    RegionFile& operator=(const RegionFile&) = delete;
    ~RegionFile() { if (fd >= 0) ::close(fd); }

    Status Map(const RegionOpPayload& request, bool try_fixed_1to1, MappedRegion& region) const;
};

Status RegionFile::Map(const RegionOpPayload& request, bool try_fixed_1to1, MappedRegion& region) const {
    const auto& [region_slot, prot_flags, guest_vaddr, size_bytes, file_offset] = request;
    if (fd < 0 || static_cast<std::uint64_t>(st.st_size) < file_offset + size_bytes) return Status::IoError;
    void* ptr = MAP_FAILED;
    bool is_fixed_1to1 = false;
    const bool in_direct_arena =
        try_fixed_1to1 &&
        (guest_vaddr & 0x3FFFull) == 0 &&
        guest_vaddr >= kArm64DirectArenaLo &&
        guest_vaddr + size_bytes <= kArm64DirectArenaHi &&
        guest_vaddr + size_bytes > guest_vaddr;

    if (in_direct_arena) {
        // Use a non-clobbering address hint (never MAP_FIXED) so we never overwrite
        // an existing macOS xzone_malloc or system VM region that ASLR placed at 0x72...
        ptr = ::mmap(reinterpret_cast<void*>(guest_vaddr),
                     static_cast<std::size_t>(size_bytes),
                     mmap_prot,
                     MAP_SHARED,
                     fd,
                     static_cast<off_t>(file_offset));
        if (ptr == reinterpret_cast<void*>(guest_vaddr)) {
            is_fixed_1to1 = true;
        } else {
            if (ptr != MAP_FAILED) {
                ::munmap(ptr, static_cast<std::size_t>(size_bytes));
            }
            ptr = MAP_FAILED;
        }
    }

    if (ptr == MAP_FAILED) {
        ptr = ::mmap(nullptr, static_cast<std::size_t>(size_bytes), mmap_prot, MAP_SHARED, fd,
                     static_cast<off_t>(file_offset));
    }
    if (ptr == MAP_FAILED) {
        return Status::IoError;
    }

    region.slot = region_slot;
    region.guest_vaddr = guest_vaddr;
    region.size_bytes = size_bytes;
    region.file_offset = file_offset;
    // Darwin shared-memory objects report zero for both dev and ino. Every direct
    // view in this daemon comes from the same inherited object. Give it a device
    // outside the range of Darwin's 32-bit dev_t for physical alias comparisons.
    const bool direct = std::string_view(posix_path) == kNativeDirectBacking;
    region.file_device = direct ? (1ull << 32) : static_cast<std::uint64_t>(st.st_dev);
    region.file_inode = direct ? 1 : static_cast<std::uint64_t>(st.st_ino);
    region.prot_flags = prot_flags;
    region.host_ptr = ptr;
    region.fixed_1to1 = is_fixed_1to1;
    region.host_writable = (mmap_prot & PROT_WRITE) != 0;
    region.is_flexible = std::strstr(posix_path, "armgt-flex-") != nullptr;
    region.posix_path = posix_path;
    return Status::Ok;
}
} // namespace

Status GuestMemoryMap::MapRegion(std::uint32_t slot,
                                 std::uint64_t guest_vaddr,
                                 std::uint64_t size_bytes,
                                 std::uint64_t file_offset,
                                 std::uint32_t prot_flags,
                                 const char* posix_path,
                                 bool try_fixed_1to1) {
    if (size_bytes == 0 || size_bytes > UINT64_MAX - guest_vaddr || size_bytes > UINT64_MAX - file_offset || !posix_path || posix_path[0] == '\0') {
        return Status::InvalidArg;
    }

    MappedRegion region{};
    const auto status = RegionFile(posix_path).Map({slot, prot_flags, guest_vaddr, size_bytes, file_offset},
                                                   try_fixed_1to1, region);
    if (status != Status::Ok) return status;

    FastUniqueLock lock(mutex_, single_thread_owner_);
    bool replacing = false;
    if (const auto it = FindSlotLocked(slot); it != regions_.end()) {
        replacing = true;
        LogRendererWrite(it->guest_vaddr, it->size_bytes);
        DropReadViews(*it);
        if (it->host_ptr && it->host_ptr != region.host_ptr) {
            ::munmap(it->host_ptr, static_cast<std::size_t>(it->size_bytes));
        }
        const FileRegionKey old_key{it->file_inode, it->file_device, it->file_offset,
                                    it->size_bytes, it->guest_vaddr, it->slot};
        if (auto fit = std::lower_bound(file_order_.begin(), file_order_.end(), old_key);
            fit != file_order_.end() && fit->slot == old_key.slot &&
            fit->guest_vaddr == old_key.guest_vaddr && fit->file_offset == old_key.file_offset &&
            fit->file_inode == old_key.file_inode && fit->file_device == old_key.file_device) {
            file_order_.erase(fit);
        }
        regions_.erase(it);
    }

    region.mapping_id = mapping_generation_.load(std::memory_order_relaxed) + 1;
    const FileRegionKey new_key{region.file_inode, region.file_device, region.file_offset,
                                region.size_bytes, region.guest_vaddr, region.slot};
    auto file = file_order_.insert(std::lower_bound(file_order_.begin(), file_order_.end(), new_key), new_key);
    auto rpos = std::lower_bound(regions_.begin(), regions_.end(), region.guest_vaddr,
                                 [](const MappedRegion& r, std::uint64_t addr) {
                                     return r.guest_vaddr < addr;
                                 });
    const auto added = regions_.insert(rpos, std::move(region));
    if (slot < kMaxBackingRegions) {
        if (slot >= slot_addresses_.size()) slot_addresses_.resize(slot + 1, UINT64_MAX);
        slot_addresses_[slot] = guest_vaddr;
    }
    if (!replacing && IsolatedFileRegionLocked(file - file_order_.begin())) {
        file->prefix_file_end = file->file_offset + file->size_bytes;
        RefreshRegionEndsLocked(added - regions_.begin(), true);
        alias_seq_.fetch_add(1, std::memory_order_release);
        RememberUniqueRegionLocked({guest_vaddr, size_bytes});
        alias_seq_.fetch_add(1, std::memory_order_release);
    } else {
        RebuildAliasWindowsLocked();
    }
    mapping_generation_.fetch_add(1, std::memory_order_release);
    LogRendererWrite(guest_vaddr, size_bytes);
    return Status::Ok;
}

Status GuestMemoryMap::MapNewRegions(std::span<const RegionOpPayload> requests,
                                     const char* path, std::size_t& installed) {
    installed = 0;
    if (!path || !*path || requests.empty() || requests.size() > kMaxRegionBatch) return Status::InvalidArg;
    FastUniqueLock lock(mutex_, single_thread_owner_);
    const auto base = requests.front().guest_vaddr;
    auto next = base;
    std::bitset<kMaxBackingRegions> seen;
    for (const auto& r : requests) {
        if (r.region_slot >= kMaxBackingRegions || seen[r.region_slot] ||
            (r.region_slot < slot_addresses_.size() && slot_addresses_[r.region_slot] != UINT64_MAX) ||
            r.guest_vaddr != next || !r.size_bytes || r.size_bytes > UINT64_MAX - next ||
            r.size_bytes > UINT64_MAX - r.file_offset) return Status::InvalidArg;
        seen.set(r.region_slot);
        next += r.size_bytes;
    }
    const auto position = std::ranges::lower_bound(regions_, base, {}, &MappedRegion::guest_vaddr);
    if ((position != regions_.end() && position->guest_vaddr < next) ||
        (position != regions_.begin() && position[-1].prefix_max_end > base)) return Status::InvalidArg;

    RegionFile file(path);
    std::vector<MappedRegion> added;
    added.reserve(requests.size());
    const auto generation = mapping_generation_.load(std::memory_order_relaxed);
    Status status = Status::Ok;
    for (const auto& r : requests) {
        MappedRegion region{};
        status = file.Map(r, true, region);
        if (status != Status::Ok) break;
        region.mapping_id = generation + added.size() + 1;
        added.push_back(std::move(region));
    }
    if (added.empty()) return status;
    installed = added.size();
    const auto end = added.back().guest_vaddr + added.back().size_bytes;
    const auto previous = file_order_.size();
    for (const auto& r : added) {
        if (r.slot >= slot_addresses_.size()) slot_addresses_.resize(r.slot + 1, UINT64_MAX);
        slot_addresses_[r.slot] = r.guest_vaddr;
        file_order_.push_back({r.file_inode, r.file_device, r.file_offset, r.size_bytes, r.guest_vaddr, r.slot});
    }
    const auto middle = file_order_.begin() + previous;
    std::sort(middle, file_order_.end());
    std::inplace_merge(file_order_.begin(), middle, file_order_.end());
    regions_.insert(position, std::make_move_iterator(added.begin()), std::make_move_iterator(added.end()));
    RebuildAliasWindowsLocked();
    mapping_generation_.fetch_add(installed, std::memory_order_release);
    LogRendererWrite(base, end - base);
    return status;
}

void GuestMemoryMap::RememberUniqueRegionLocked(GuestMemoryRange range) {
    if (unique_fast_count_ == kMaxFastUniqueRegions &&
        range.size <= unique_fast_regions_[kMaxFastUniqueRegions - 1].size) {
        return;
    }
    std::size_t pos = unique_fast_count_;
    if (pos < kMaxFastUniqueRegions) {
        ++unique_fast_count_;
    } else {
        pos = kMaxFastUniqueRegions - 1;
    }
    while (pos > 0 && range.size > unique_fast_regions_[pos - 1].size) {
        unique_fast_regions_[pos] = unique_fast_regions_[pos - 1];
        --pos;
    }
    unique_fast_regions_[pos] = range;
}

void GuestMemoryMap::ForgetUniqueRegionLocked(GuestMemoryRange range) {
    for (std::size_t i = 0; i < unique_fast_count_; ++i) {
        if (unique_fast_regions_[i].address != range.address || unique_fast_regions_[i].size != range.size) continue;
        alias_seq_.fetch_add(1, std::memory_order_release);
        --unique_fast_count_;
        for (; i < unique_fast_count_; ++i) unique_fast_regions_[i] = unique_fast_regions_[i + 1];
        alias_seq_.fetch_add(1, std::memory_order_release);
        break;
    }
}

// For an isolated entry, inserting or erasing it leaves every other
// prefix and every file alias window unchanged. A nested earlier mapping
// can extend past the immediate predecessor, so use its prefix maximum.
bool GuestMemoryMap::IsolatedFileRegionLocked(std::size_t index) const {
    if (!file_order_.front().file_inode) return false;
    const auto& file = file_order_[index];
    const auto same_file = [&](const FileRegionKey& other) {
        return file.file_inode == other.file_inode && file.file_device == other.file_device;
    };
    if (index && same_file(file_order_[index - 1]) &&
        file_order_[index - 1].prefix_file_end > file.file_offset) return false;
    return index + 1 == file_order_.size() || !same_file(file_order_[index + 1]) ||
           file.file_offset + file.size_bytes <= file_order_[index + 1].file_offset;
}

void GuestMemoryMap::RefreshRegionEndsLocked(std::size_t changed, bool inserted) {
    // Prefix maxima depend on the previous entry. Contiguous coverage
    // depends on the next entry. Stop each walk at the first unchanged value.
    auto running = changed ? regions_[changed - 1].prefix_max_end : 0;
    for (std::size_t i = changed; i < regions_.size(); ++i) {
        auto& r = regions_[i];
        running = std::max(running, r.guest_vaddr + r.size_bytes);
        if (running == r.prefix_max_end) break;
        r.prefix_max_end = running;
    }
    for (std::size_t i = changed + inserted; i-- > 0;) {
        auto& r = regions_[i];
        auto end = r.guest_vaddr + r.size_bytes;
        if (i + 1 < regions_.size() && regions_[i + 1].guest_vaddr <= end) {
            end = std::max(end, regions_[i + 1].contiguous_end);
        }
        if (end == r.contiguous_end) break;
        r.contiguous_end = end;
    }
}

void GuestMemoryMap::RebuildAliasWindowsLocked() {
    const FileRegionKey* prev = nullptr;
    for (auto& file : file_order_) {
        file.prefix_file_end = file.file_offset + file.size_bytes;
        if (prev && prev->file_inode == file.file_inode && prev->file_device == file.file_device) {
            file.prefix_file_end = std::max(file.prefix_file_end, prev->prefix_file_end);
        }
        prev = &file;
    }
    std::uint64_t running_max_end = 0;
    for (auto& r : regions_) {
        running_max_end = std::max(running_max_end, r.guest_vaddr + r.size_bytes);
        r.prefix_max_end = running_max_end;
    }
    for (std::size_t i = regions_.size(); i-- > 0;) {
        auto& r = regions_[i];
        std::uint64_t cur_end = r.guest_vaddr + r.size_bytes;
        if (i + 1 < regions_.size() && regions_[i + 1].guest_vaddr <= cur_end) {
            cur_end = std::max(cur_end, regions_[i + 1].contiguous_end);
        }
        r.contiguous_end = cur_end;
    }
    alias_windows_.clear();
    const bool unknown = !file_order_.empty() && file_order_.front().file_inode == 0;
    scratch_has_alias_.assign(file_order_.size(), 0);
    if (unknown) {
        for (std::size_t i = 0; i < regions_.size(); ++i) {
            const auto& a = regions_[i];
            for (std::size_t j = i + 1; j < regions_.size(); ++j) {
                const auto& b = regions_[j];
                const bool exact = a.file_inode && b.file_inode;
                GuestMemoryRange first{a.guest_vaddr, a.size_bytes}, second{b.guest_vaddr, b.size_bytes};
                if (exact) {
                    if (a.file_device != b.file_device || a.file_inode != b.file_inode) continue;
                    const auto start = std::max(a.file_offset, b.file_offset);
                    const auto end = std::min(a.file_offset + a.size_bytes, b.file_offset + b.size_bytes);
                    if (start >= end) continue;
                    first = {a.guest_vaddr + (start - a.file_offset), end - start};
                    second = {b.guest_vaddr + (start - b.file_offset), end - start};
                }
                alias_windows_.push_back({first, second, exact});
                alias_windows_.push_back({second, first, exact});
            }
        }
    } else if (file_order_.size() > 1) {
        // Sweep-line over already-sorted file_order_: O(N + K) with zero sorting or heap allocs.
        scratch_active_.clear();
        std::uint64_t cur_dev = 0;
        std::uint64_t cur_ino = 0;
        for (std::size_t idx = 0; idx < file_order_.size(); ++idx) {
            const auto& cur = file_order_[idx];
            if (!cur.size_bytes) continue;
            if (cur.file_inode != cur_ino || cur.file_device != cur_dev) {
                scratch_active_.clear();
                cur_dev = cur.file_device;
                cur_ino = cur.file_inode;
            }
            const auto cur_start = cur.file_offset;
            const auto cur_end = cur.file_offset + cur.size_bytes;
            std::size_t write = 0;
            for (std::size_t k = 0; k < scratch_active_.size(); ++k) {
                const std::size_t prev_idx = scratch_active_[k];
                const auto& prev = file_order_[prev_idx];
                const auto prev_end = prev.file_offset + prev.size_bytes;
                if (prev_end <= cur_start) continue;
                scratch_active_[write++] = prev_idx;
                const auto start = std::max(prev.file_offset, cur_start);
                const auto end = std::min(prev_end, cur_end);
                if (start < end) {
                    const GuestMemoryRange first{prev.guest_vaddr + (start - prev.file_offset), end - start};
                    const GuestMemoryRange second{cur.guest_vaddr + (start - cur_start), end - start};
                    alias_windows_.push_back({first, second, true});
                    alias_windows_.push_back({second, first, true});
                    scratch_has_alias_[prev_idx] = 1;
                    scratch_has_alias_[idx] = 1;
                }
            }
            scratch_active_.resize(write);
            scratch_active_.push_back(idx);
        }
    }
    alias_seq_.fetch_add(1, std::memory_order_release);
    alias_fast_unknown_ = unknown;
    alias_fast_min_ = UINT64_MAX;
    alias_fast_max_ = 0;
    if (unknown || alias_windows_.size() > kMaxFastAliasWindows) {
        alias_fast_overflow_ = true;
        alias_fast_count_ = 0;
    } else {
        alias_fast_overflow_ = false;
        alias_fast_count_ = alias_windows_.size();
        for (std::size_t i = 0; i < alias_fast_count_; ++i) {
            const auto src = alias_windows_[i].source;
            alias_fast_sources_[i] = src;
            alias_fast_min_ = std::min(alias_fast_min_, src.address);
            alias_fast_max_ = std::max(alias_fast_max_, src.address + src.size);
        }
    }
    unique_fast_count_ = 0;
    if (!unknown) {
        for (std::size_t i = 0; i < file_order_.size(); ++i) {
            const auto& r = file_order_[i];
            if (!r.file_inode || !r.size_bytes || scratch_has_alias_[i]) continue;
            RememberUniqueRegionLocked({r.guest_vaddr, r.size_bytes});
        }
    }
    alias_seq_.fetch_add(1, std::memory_order_release);
    has_file_aliases_.store(unknown || !alias_windows_.empty(), std::memory_order_release);
}

bool GuestMemoryMap::RangeMayFileAlias(std::uint64_t address, std::uint64_t size) const noexcept {
    if (!size || !has_file_aliases_.load(std::memory_order_acquire)) return false;
    if (size > UINT64_MAX - address) return true;
    const auto end = address + size;
    for (int attempt = 0; attempt < 2; ++attempt) {
        const auto s1 = alias_seq_.load(std::memory_order_acquire);
        if (s1 & 1u) continue;
        const bool overflow = alias_fast_overflow_;
        const std::size_t n = alias_fast_count_;
        const std::size_t un = unique_fast_count_;
        const std::uint64_t amin = alias_fast_min_;
        const std::uint64_t amax = alias_fast_max_;
        bool in_unique = false;
        for (std::size_t i = 0; i < un; ++i) {
            const auto& u = unique_fast_regions_[i];
            if (address >= u.address && address - u.address <= u.size && size <= u.size - (address - u.address)) {
                in_unique = true;
                break;
            }
        }
        bool hit = false;
        if (!in_unique) {
            hit = overflow;
            if (!overflow && n > 0 && address < amax && end > amin) {
                for (std::size_t i = 0; i < n; ++i) {
                    const auto& r = alias_fast_sources_[i];
                    if (address < r.address ? (r.address - address < size)
                                            : (address - r.address < r.size)) {
                        hit = true;
                        break;
                    }
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (alias_seq_.load(std::memory_order_relaxed) == s1) {
            if (in_unique) return false;
            if (!overflow) return hit;
            break;
        }
    }
    FastSharedLock lock(mutex_, single_thread_owner_);
    for (const auto& w : alias_windows_) {
        if (w.Project({address, size}).has_value()) return true;
    }
    for (const auto& r : regions_) {
        if (!r.file_inode) return true;
    }
    return false;
}

Status GuestMemoryMap::UnmapRegion(std::uint32_t slot) {
    FastUniqueLock lock(mutex_, single_thread_owner_);
    if (const auto it = FindSlotLocked(slot); it != regions_.end()) {
        LogRendererWrite(it->guest_vaddr, it->size_bytes);
        DropReadViews(*it);
        if (it->host_ptr) {
            ::munmap(it->host_ptr, static_cast<std::size_t>(it->size_bytes));
        }
        const FileRegionKey old_key{it->file_inode, it->file_device, it->file_offset,
                                    it->size_bytes, it->guest_vaddr, it->slot};
        bool isolated = false;
        if (auto fit = std::lower_bound(file_order_.begin(), file_order_.end(), old_key);
            fit != file_order_.end() && fit->slot == old_key.slot &&
            fit->guest_vaddr == old_key.guest_vaddr && fit->file_offset == old_key.file_offset &&
            fit->file_inode == old_key.file_inode && fit->file_device == old_key.file_device) {
            isolated = IsolatedFileRegionLocked(fit - file_order_.begin());
            file_order_.erase(fit);
        }
        const auto next = regions_.erase(it);
        if (isolated) {
            RefreshRegionEndsLocked(next - regions_.begin(), false);
            ForgetUniqueRegionLocked({old_key.guest_vaddr, old_key.size_bytes});
        } else {
            RebuildAliasWindowsLocked();
        }
        mapping_generation_.fetch_add(1, std::memory_order_release);
        if (slot < slot_addresses_.size()) slot_addresses_[slot] = UINT64_MAX;
        return Status::Ok;
    }
    return Status::NotMapped;
}

bool GuestMemoryMap::UnmapContiguousRegions(std::span<const std::uint16_t> slots) {
    if (slots.empty() || slots.size() > kMaxRegionBatch) return false;
    FastUniqueLock lock(mutex_, single_thread_owner_);
    const auto first = FindSlotLocked(slots.front());
    if (slots.size() > static_cast<std::size_t>(regions_.end() - first)) return false;
    std::bitset<kMaxBackingRegions> remove;
    auto end = first->guest_vaddr;
    auto last = first;
    for (const auto slot : slots) {
        if (slot >= kMaxBackingRegions || last->slot != slot || last->guest_vaddr != end) return false;
        remove.set(slot);
        end += last->size_bytes;
        ++last;
    }
    // Project the invalidation through the old physical aliases before removing
    // any slots. Guest contiguity does not guarantee contiguous host pointers.
    LogRendererWrite(first->guest_vaddr, end - first->guest_vaddr);
    for (auto it = first; it != last;) {
        const auto host = reinterpret_cast<std::uintptr_t>(it->host_ptr);
        std::size_t bytes = 0;
        do {
            DropReadViews(*it);
            slot_addresses_[it->slot] = UINT64_MAX;
            bytes += it->size_bytes;
            ++it;
        } while (it != last && reinterpret_cast<std::uintptr_t>(it->host_ptr) == host + bytes);
        if (host) ::munmap(reinterpret_cast<void*>(host), bytes);
    }
    regions_.erase(first, last);
    std::erase_if(file_order_, [&](const auto& file) {
        return file.slot < kMaxBackingRegions && remove[file.slot];
    });
    RebuildAliasWindowsLocked();
    mapping_generation_.fetch_add(slots.size(), std::memory_order_release);
    return true;
}

void GuestMemoryMap::UnmapAll() {
    FastUniqueLock lock(mutex_, single_thread_owner_);
    for (auto& view : read_views_) view.Reset();
    next_read_view_ = 0;
    for (auto& r : regions_) {
        if (r.host_ptr) {
            ::munmap(r.host_ptr, static_cast<std::size_t>(r.size_bytes));
        }
    }
    if (!regions_.empty()) {
        FastMutexLock log_lock(write_log_mutex_, single_thread_owner_);
        write_log_.clear();
        write_log_floor_ = write_log_end_.load(std::memory_order_relaxed) + 1;
        write_log_end_.store(write_log_floor_, std::memory_order_release);
    }
    regions_.clear();
    slot_addresses_.clear();
    file_order_.clear();
    alias_windows_.clear();
    alias_seq_.fetch_add(1, std::memory_order_release);
    alias_fast_overflow_ = false;
    alias_fast_unknown_ = false;
    alias_fast_count_ = 0;
    alias_fast_min_ = UINT64_MAX;
    alias_fast_max_ = 0;
    unique_fast_count_ = 0;
    alias_seq_.fetch_add(1, std::memory_order_release);
    has_file_aliases_.store(false, std::memory_order_release);
    mapping_generation_.fetch_add(1, std::memory_order_release);
    gpu_dirty_ranges_.clear();
    gpu_dirty_mask_.Clear();
    gpu_mask_clears_ = 0;
    has_gpu_writes_.store(false, std::memory_order_release);
}

std::uint8_t* GuestMemoryMap::Translate(std::uint64_t guest_vaddr, std::size_t size_bytes) const {
    FastSharedLock lock(mutex_, single_thread_owner_);
    return TranslateLocked(guest_vaddr, size_bytes);
}

std::optional<GuestUmaRegion> GuestMemoryMap::FindUmaRegion(std::uint64_t guest_vaddr,
                                                            std::size_t size_bytes) const {
    if (size_bytes == 0 || guest_vaddr + size_bytes < guest_vaddr) {
        return std::nullopt;
    }
    FastSharedLock lock(mutex_, single_thread_owner_);
    if (regions_.empty()) return std::nullopt;
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), guest_vaddr,
        [](std::uint64_t addr, const MappedRegion& r) { return addr < r.guest_vaddr; });
    if (it == regions_.begin()) return std::nullopt;
    --it;
    const std::uint64_t offset = guest_vaddr - it->guest_vaddr;
    if (!it->host_ptr || offset > it->size_bytes || size_bytes > (it->size_bytes - offset)) {
        return std::nullopt;
    }
    return GuestUmaRegion{it->slot, it->guest_vaddr, it->size_bytes, it->host_ptr, it->host_writable,
                          it->file_offset, it->posix_path, it->mapping_id};
}

bool GuestMemoryMap::HasUmaMapping(std::uint64_t mapping_id, std::uint64_t address, std::size_t size) const {
    if (!mapping_id || !size || address + size < address) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    // Look up the last byte. A new overlay anywhere inside a view therefore
    // invalidates it even if the mapping at the start stayed the same.
    const auto end = address + size;
    auto it = std::lower_bound(regions_.begin(), regions_.end(), end,
        [](const MappedRegion& region, std::uint64_t limit) { return region.guest_vaddr < limit; });
    if (it == regions_.begin()) return false;
    --it;
    return it->mapping_id == mapping_id && it->host_ptr && it->guest_vaddr <= address &&
           end - it->guest_vaddr <= it->size_bytes;
}

std::uint8_t* GuestMemoryMap::TranslateLocked(std::uint64_t guest_vaddr, std::size_t size_bytes) const {
    if (regions_.empty() || guest_vaddr + size_bytes < guest_vaddr) {
        return nullptr;
    }
    auto& hint_slot = region_hints_[RegionHintSlot(guest_vaddr)];
    const auto hint = hint_slot.load(std::memory_order_relaxed);
    if (hint < regions_.size()) {
        const auto& r = regions_[hint];
        if (guest_vaddr >= r.guest_vaddr) {
            const std::uint64_t offset = guest_vaddr - r.guest_vaddr;
            if (offset <= r.size_bytes && size_bytes <= (r.size_bytes - offset)) {
                return static_cast<std::uint8_t*>(r.host_ptr) + offset;
            }
        }
    }
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), guest_vaddr,
        [](std::uint64_t addr, const MappedRegion& r) { return addr < r.guest_vaddr; });
    if (it == regions_.begin()) {
        return nullptr;
    }
    --it;
    const std::uint64_t offset = guest_vaddr - it->guest_vaddr;
    if (offset > it->size_bytes || size_bytes > (it->size_bytes - offset)) {
        return nullptr;
    }
    hint_slot.store(static_cast<std::size_t>(it - regions_.begin()), std::memory_order_relaxed);
    return static_cast<std::uint8_t*>(it->host_ptr) + offset;
}

const std::uint8_t* GuestMemoryMap::TranslateConst(std::uint64_t guest_vaddr,
                                                   std::size_t size_bytes) const {
    return Translate(guest_vaddr, size_bytes);
}

bool GuestMemoryMap::IsValidMapping(std::uint64_t guest_vaddr, std::size_t size_bytes) const {
    if (size_bytes == 0) return true;
    const std::uint64_t end = guest_vaddr + size_bytes;
    if (end < guest_vaddr) return false;
    return MappedAreaEnd(guest_vaddr, end) >= end;
}

bool GuestMemoryMap::IsFlexibleMemory(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const {
    if (size_bytes == 0 || guest_vaddr > UINT64_MAX - size_bytes) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    if (regions_.empty()) return false;
    const auto end = guest_vaddr + size_bytes;
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), guest_vaddr,
        [](std::uint64_t addr, const MappedRegion& r) { return addr < r.guest_vaddr; });
    if (it != regions_.begin()) --it;
    for (; it != regions_.end() && it->guest_vaddr < end; ++it) {
        if (it->guest_vaddr + it->size_bytes <= guest_vaddr) continue;
        if (it->is_flexible) return true;
    }
    return false;
}

bool GuestMemoryMap::MayAlias(GuestMemoryRange first, GuestMemoryRange second) const {
    if (!first.size || !second.size) return false;
    if (first.size > UINT64_MAX - first.address || second.size > UINT64_MAX - second.address) return true;
    if (first.address < second.address + second.size && second.address < first.address + first.size) return true;
    // Fast lock-free path: two disjoint ranges both residing inside unique (non-aliased)
    // file-backed regions can never alias in physical backing.
    for (int attempt = 0; attempt < 2; ++attempt) {
        const auto s1 = alias_seq_.load(std::memory_order_acquire);
        if (s1 & 1u) continue;
        const std::size_t un = unique_fast_count_;
        bool a_unique = false;
        bool b_unique = false;
        for (std::size_t i = 0; i < un; ++i) {
            const auto& u = unique_fast_regions_[i];
            if (!a_unique && first.address >= u.address &&
                first.address - u.address <= u.size && first.size <= u.size - (first.address - u.address)) {
                a_unique = true;
            }
            if (!b_unique && second.address >= u.address &&
                second.address - u.address <= u.size && second.size <= u.size - (second.address - u.address)) {
                b_unique = true;
            }
            if (a_unique && b_unique) break;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (alias_seq_.load(std::memory_order_relaxed) == s1) {
            if (a_unique && b_unique) return false;
            break;
        }
    }
    FastSharedLock lock(mutex_, single_thread_owner_);
    const auto locate = [&](GuestMemoryRange range) -> const MappedRegion* {
        const auto hint = region_hints_[RegionHintSlot(range.address)].load(std::memory_order_relaxed);
        if (hint < regions_.size()) {
            const auto& r = regions_[hint];
            if (range.address >= r.guest_vaddr) {
                const auto offset = range.address - r.guest_vaddr;
                if (offset < r.size_bytes && range.size <= r.size_bytes - offset) {
                    return r.file_inode ? &r : nullptr;
                }
            }
        }
        const auto after = std::ranges::upper_bound(regions_, range.address, {}, &MappedRegion::guest_vaddr);
        if (after == regions_.begin()) return nullptr;
        const auto& region = *std::prev(after);
        const auto offset = range.address - region.guest_vaddr;
        if (!region.file_inode || offset >= region.size_bytes || range.size > region.size_bytes - offset) {
            return nullptr;
        }
        return &region;
    };
    const auto* a = locate(first);
    const auto* b = locate(second);
    if (!a || !b) return true;
    if (!HasFileAliases()) return false;
    if (a->file_device != b->file_device || a->file_inode != b->file_inode) return false;
    const auto start_a = a->file_offset + (first.address - a->guest_vaddr);
    const auto start_b = b->file_offset + (second.address - b->guest_vaddr);
    return start_a < start_b ? start_b - start_a < first.size : start_a - start_b < second.size;
}

bool GuestMemoryMap::HasUniqueBacking(GuestMemoryRange range) const {
    if (!range.size || range.size > UINT64_MAX - range.address) return false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        const auto s1 = alias_seq_.load(std::memory_order_acquire);
        if (s1 & 1u) continue;
        const std::size_t un = unique_fast_count_;
        bool found = false;
        for (std::size_t i = 0; i < un; ++i) {
            const auto& u = unique_fast_regions_[i];
            if (range.address >= u.address &&
                range.address - u.address <= u.size &&
                range.size <= u.size - (range.address - u.address)) {
                found = true;
                break;
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (alias_seq_.load(std::memory_order_relaxed) == s1) {
            if (found) return true;
            break;
        }
    }
    FastSharedLock lock(mutex_, single_thread_owner_);
    const MappedRegion* source = nullptr;
    const auto hint = region_hints_[RegionHintSlot(range.address)].load(std::memory_order_relaxed);
    if (hint < regions_.size()) {
        const auto& r = regions_[hint];
        if (range.address >= r.guest_vaddr) {
            const auto offset = range.address - r.guest_vaddr;
            if (offset < r.size_bytes && range.size <= r.size_bytes - offset) {
                source = &r;
            }
        }
    }
    if (!source) {
        const auto after = std::ranges::upper_bound(regions_, range.address, {}, &MappedRegion::guest_vaddr);
        if (after == regions_.begin()) return false;
        const auto& r = *std::prev(after);
        const auto offset = range.address - r.guest_vaddr;
        if (offset >= r.size_bytes || range.size > r.size_bytes - offset) return false;
        source = &r;
    }
    if (!source->file_inode) return false;
    if (!HasFileAliases()) return true;
    return std::ranges::none_of(alias_windows_, [&](const AliasWindow& window) {
        return window.Project(range).has_value();
    });
}

bool GuestMemoryMap::HasUniqueMappedCoverage(GuestMemoryRange range) const {
    if (!range.size || range.size > UINT64_MAX - range.address) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    // Begin with the earliest overlapping mapping, including one that
    // starts before an overlaid subrange. Check every byte exactly once.
    const auto end = range.address + range.size;
    auto it = std::upper_bound(regions_.begin(), regions_.end(), range.address,
        [](std::uint64_t a, const MappedRegion& r) { return a < r.prefix_max_end; });
    for (auto cursor = range.address; cursor < end;) {
        if (it == regions_.end() || !it->file_inode || !it->mapping_id || !it->host_ptr ||
            it->guest_vaddr > cursor || cursor - it->guest_vaddr >= it->size_bytes) return false;
        cursor = std::min(end, it->guest_vaddr + it->size_bytes);
        ++it;
        if (it != regions_.end() && it->guest_vaddr < cursor) return false;
    }
    return !HasFileAliases() || std::ranges::none_of(alias_windows_, [&](const AliasWindow& window) {
        return window.Project(range).has_value();
    });
}

std::uint64_t GuestMemoryMap::MappedAreaEnd(std::uint64_t guest_vaddr, std::uint64_t limit) const {
    struct CachedArea {
        const GuestMemoryMap* map = nullptr;
        std::uint64_t gen = 0;
        std::uint64_t lo = 0;
        std::uint64_t size = 0;
        std::uint64_t contiguous_end = 0;
    };
    struct ThreadAreaCache {
        std::array<CachedArea, 16> slots{};
        std::size_t next = 0;
    };
    static thread_local ThreadAreaCache tls_cache;
    const std::uint64_t gen = mapping_generation_.load(std::memory_order_acquire);
    for (std::size_t i = 0; i < tls_cache.slots.size(); ++i) {
        const auto& s = tls_cache.slots[i];
        if (guest_vaddr - s.lo < s.size && s.map == this && s.gen == gen) {
            const std::uint64_t res = s.contiguous_end < limit ? s.contiguous_end : limit;
            if (i != 0) std::swap(tls_cache.slots[0], tls_cache.slots[i]);
            return res;
        }
    }
    FastSharedLock lock(mutex_, single_thread_owner_);
    if (regions_.empty()) return 0;
    const auto record_and_return = [&](const MappedRegion& r) noexcept {
        const CachedArea entry{this, gen, r.guest_vaddr, r.size_bytes, r.contiguous_end};
        const std::size_t victim = tls_cache.next;
        tls_cache.next = (victim + 1u) & (tls_cache.slots.size() - 1u);
        tls_cache.slots[victim] = tls_cache.slots[0];
        tls_cache.slots[0] = entry;
        return r.contiguous_end < limit ? r.contiguous_end : limit;
    };
    auto& hint_slot = region_hints_[RegionHintSlot(guest_vaddr)];
    const std::size_t hint = hint_slot.load(std::memory_order_relaxed);
    if (hint < regions_.size()) {
        const auto& r = regions_[hint];
        if (guest_vaddr >= r.guest_vaddr && guest_vaddr < r.guest_vaddr + r.size_bytes) {
            return record_and_return(r);
        }
    }
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), guest_vaddr,
        [](std::uint64_t addr, const MappedRegion& r) { return addr < r.guest_vaddr; });
    if (it == regions_.begin()) return 0;
    --it;
    if (guest_vaddr >= it->guest_vaddr + it->size_bytes) return 0;
    hint_slot.store(static_cast<std::size_t>(it - regions_.begin()), std::memory_order_relaxed);
    return record_and_return(*it);
}

std::vector<GuestMemoryRange> GuestMemoryMap::MappedRanges(std::uint64_t address, std::uint64_t bytes) const {
    FastSharedLock lock(mutex_, single_thread_owner_);
    return MappedRangesLocked(address, bytes);
}

std::vector<GuestMemoryRange> GuestMemoryMap::MappedRangesLocked(std::uint64_t address, std::uint64_t bytes) const {
    std::vector<GuestMemoryRange> ranges;
    if (!bytes || bytes > UINT64_MAX - address || regions_.empty()) return ranges;
    const auto end = address + bytes;
    // prefix_max_end is monotonically non-decreasing; first entry with prefix_max_end > address
    // is guaranteed <= every region overlapping [address, end).
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), address,
        [](std::uint64_t a, const MappedRegion& r) { return a < r.prefix_max_end; });
    for (; it != regions_.end(); ++it) {
        if (it->guest_vaddr >= end) break;
        const auto start = std::max(address, it->guest_vaddr);
        const auto stop = std::min(end, it->guest_vaddr + it->size_bytes);
        if (start >= stop) continue;
        if (!ranges.empty() && start <= ranges.back().address + ranges.back().size) {
            ranges.back().size = std::max(ranges.back().size, stop - ranges.back().address);
        } else {
            ranges.push_back({start, stop - start});
        }
    }
    return ranges;
}

bool GuestMemoryMap::ReadSparseCpuBuffer(std::uint64_t address, std::span<std::byte> destination,
                                         std::vector<GuestMemoryRange>& resident_ranges) const {
    if (destination.empty() || destination.size() > UINT64_MAX - address) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    resident_ranges = MappedRangesLocked(address, destination.size());
    std::size_t offset = 0;
    for (const auto& range : resident_ranges) {
        const auto start = range.address - address;
        std::fill_n(destination.data() + offset, start - offset, std::byte{});
        if (HasGpuWriteLocked(range.address, range.address + range.size) ||
            !ReadLocked(range.address, destination.data() + start, range.size, nullptr, true)) return false;
        offset = start + range.size;
    }
    std::fill(destination.begin() + offset, destination.end(), std::byte{});
    return true;
}

std::optional<std::uint8_t> GuestMemoryMap::ReadCpuUniformByte(
    std::uint64_t address, std::size_t bytes) const {
    if (!bytes || bytes > UINT64_MAX - address) return std::nullopt;
    FastSharedLock lock(mutex_, single_thread_owner_);
    if (HasGpuWriteLocked(address, address + bytes) || alias_fast_unknown_) return std::nullopt;
    for (const auto& window : alias_windows_) {
        if (window.Project({address, bytes})) return std::nullopt;
    }

    // Use the same backing and range selection as CopySparse. A hole must
    // take the sparse path, where its zero semantics and residency are known.
    std::optional<std::uint8_t> fill;
    while (bytes) {
        const auto next = std::upper_bound(
            regions_.begin(), regions_.end(), address,
            [](std::uint64_t a, const MappedRegion& r) { return a < r.guest_vaddr; });
        if (next == regions_.begin()) return std::nullopt;
        const auto& region = *std::prev(next);
        const auto offset = address - region.guest_vaddr;
        if (!region.host_ptr || offset >= region.size_bytes) return std::nullopt;
        const auto count = std::min<std::size_t>(bytes, region.size_bytes - offset);
        const auto* data = static_cast<const std::uint8_t*>(region.host_ptr) + offset;
        std::uint8_t value = 0;
        if (!IsUniformByte(data, count, value) || (fill && *fill != value)) return std::nullopt;
        fill = value;
        address += count;
        bytes -= count;
    }
    return fill;
}

void GuestMemoryMap::CopySparse(std::uint64_t guest_vaddr,
                                std::uint8_t* dst,
                                std::size_t size_bytes) const {
    if (!dst || size_bytes == 0) return;
    FastSharedLock lock(mutex_, single_thread_owner_);
    std::uint64_t addr = guest_vaddr;
    std::size_t remaining = size_bytes;
    while (remaining > 0) {
        auto it = std::upper_bound(
            regions_.begin(), regions_.end(), addr,
            [](std::uint64_t a, const MappedRegion& r) { return a < r.guest_vaddr; });
        if (it != regions_.begin()) {
            auto prev = std::prev(it);
            if (addr < prev->guest_vaddr + prev->size_bytes) {
                const std::uint64_t off = addr - prev->guest_vaddr;
                const std::size_t chunk =
                    static_cast<std::size_t>(std::min<std::uint64_t>(remaining, prev->size_bytes - off));
                std::memcpy(dst, static_cast<const std::uint8_t*>(prev->host_ptr) + off, chunk);
                addr += chunk;
                dst += chunk;
                remaining -= chunk;
                continue;
            }
        }
        std::size_t hole = remaining;
        if (it != regions_.end() && it->guest_vaddr > addr) {
            hole = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, it->guest_vaddr - addr));
        }
        std::memset(dst, 0, hole);
        addr += hole;
        dst += hole;
        remaining -= hole;
    }
}

bool GuestMemoryMap::WriteDirect(std::uint64_t guest_vaddr,
                                 const void* src,
                                 std::size_t size_bytes) const {
    if (!src || size_bytes == 0) return true;
    if (size_bytes > UINT64_MAX - guest_vaddr) return false;
    NotifyBeforeWrite({guest_vaddr, size_bytes});
    FastUniqueLock lock(mutex_, single_thread_owner_);
    LogRendererWrite(guest_vaddr, size_bytes);
    std::uint64_t addr = guest_vaddr;
    const auto* in = static_cast<const std::uint8_t*>(src);
    std::size_t remaining = size_bytes;
    while (remaining > 0) {
        auto it = std::upper_bound(
            regions_.begin(), regions_.end(), addr,
            [](std::uint64_t a, const MappedRegion& r) { return a < r.guest_vaddr; });
        if (it == regions_.begin()) return false;
        --it;
        if (addr >= it->guest_vaddr + it->size_bytes) return false;
        const std::uint64_t off = addr - it->guest_vaddr;
        const std::size_t chunk =
            static_cast<std::size_t>(std::min<std::uint64_t>(remaining, it->size_bytes - off));
        std::memcpy(static_cast<std::uint8_t*>(it->host_ptr) + off, in, chunk);
        addr += chunk;
        in += chunk;
        remaining -= chunk;
    }
    return true;
}

bool GuestMemoryMap::WriteCpuOwned(std::span<const GuestMemoryWrite> writes) const {
    if (before_write_) for (const auto& write : writes) NotifyBeforeWrite({write.address, write.bytes.size()});
    FastUniqueLock lock(mutex_, single_thread_owner_);
    return WriteBatchLocked(writes, WriteSource::Cpu);
}

bool GuestMemoryMap::PublishGpuPages(std::span<const GuestMemoryWrite> writes) {
    return PublishWrites(writes, WriteSource::GpuReadback);
}

bool GuestMemoryMap::PublishGpuSubresources(std::span<const GuestMemoryWrite> writes) {
    return PublishWrites(writes, WriteSource::GpuSubresource);
}

bool GuestMemoryMap::PublishFence(std::uint64_t address, std::uint64_t value, std::size_t width) {
    if ((width != sizeof(std::uint32_t) && width != sizeof(value)) || (address & 3u)) return false;
    const GuestMemoryWrite write{address, std::as_bytes(std::span{&value, 1}).first(width)};
    return PublishWrites({&write, 1}, WriteSource::Fence);
}

bool GuestMemoryMap::PublishDmaWrite(const GuestMemoryWrite& write) {
    return PublishWrites({&write, 1}, WriteSource::Dma);
}

bool GuestMemoryMap::PublishComputeWrites(std::span<const GuestMemoryWrite> writes) {
    return PublishWrites(writes, WriteSource::Compute);
}

bool GuestMemoryMap::TryPublishGpuSlice(GuestMemoryRange slice,
                                        const std::function<bool(std::span<std::byte>)>& write) {
    if (!slice.size || slice.size > UINT64_MAX - slice.address) return false;
    NotifyBeforeWrite(slice);
    FastUniqueLock lock(mutex_, single_thread_owner_);
    const auto end = slice.address + slice.size;
    if (!FullyGpuWrittenLocked(slice.address, end)) return false;
    const auto after = std::upper_bound(regions_.begin(), regions_.end(), slice.address,
        [](auto address, const auto& region) { return address < region.guest_vaddr; });
    if (after == regions_.begin()) return false;
    const auto& region = *std::prev(after);
    const auto offset = slice.address - region.guest_vaddr;
    if (!region.host_writable || offset >= region.size_bytes || slice.size > region.size_bytes - offset)
        return false;
    if (!write({static_cast<std::byte*>(region.host_ptr) + offset, slice.size})) return false;
    LogRendererWrite(slice.address, slice.size);
    ClearGpuRangeLocked(slice.address, end);
    return true;
}

bool GuestMemoryMap::PublishWrites(std::span<const GuestMemoryWrite> writes, WriteSource source) {
    if (before_write_) for (const auto& write : writes) NotifyBeforeWrite({write.address, write.bytes.size()});
    FastUniqueLock lock(mutex_, single_thread_owner_);
    if (!WriteBatchLocked(writes, source)) return false;
    for (const auto& write : writes) {
        if (source == WriteSource::GpuReadback || source == WriteSource::GpuSubresource || source == WriteSource::Dma || source == WriteSource::Fence || write.full_overwrite) {
            ClearGpuRangeLocked(write.address, write.address + write.bytes.size());
            if (source == WriteSource::Fence && !gpu_dirty_ranges_.empty()) {
                for (const auto& alias : alias_windows_) {
                    if (!alias.exact) continue;
                    if (const auto mirror = alias.Project({write.address, write.bytes.size()}))
                        ClearGpuRangeLocked(mirror->address, mirror->address + mirror->size);
                }
            }
        }
    }
    return true;
}

bool GuestMemoryMap::WriteBatchLocked(std::span<const GuestMemoryWrite> writes, WriteSource source) const {
    const auto walk = [&](const GuestMemoryWrite& write, auto&& visit) {
        auto address = write.address;
        auto bytes = write.bytes;
        while (!bytes.empty()) {
            auto it = std::upper_bound(regions_.begin(), regions_.end(), address,
                [](std::uint64_t addr, const MappedRegion& region) { return addr < region.guest_vaddr; });
            if (it == regions_.begin()) return false;
            --it;
            const auto offset = address - it->guest_vaddr;
            if (!it->host_writable || offset >= it->size_bytes) return false;
            const auto count = std::min<std::uint64_t>(bytes.size(), it->size_bytes - offset);
            visit(static_cast<std::byte*>(it->host_ptr) + offset, bytes.first(count));
            address += count;
            bytes = bytes.subspan(count);
        }
        return true;
    };
    for (const auto& write : writes) {
        if (write.bytes.empty()) continue;
        if (write.address + write.bytes.size() < write.address) return false;
        const bool replace = source == WriteSource::Compute && write.full_overwrite;
        const bool whole_pages = source == WriteSource::GpuReadback || (replace && !write.exact_ownership);
        if (whole_pages && ((write.address | write.bytes.size()) & kPs4PageMask)) return false;
        const auto end = write.address + write.bytes.size();
        if (source == WriteSource::GpuSubresource || source == WriteSource::GpuReadback) {
            // Adjacent dirty ranges are coalesced. A hole represents bytes that the CPU can modify.
            if (!FullyGpuWrittenLocked(write.address, end)) return false;
        } else if (source != WriteSource::Dma && source != WriteSource::Fence && !replace) {
            const auto begin = write.exact_ownership ? write.address : write.address & ~kPs4PageMask;
            const auto stop = write.exact_ownership ? end : EndOfGuestPage(end - 1);
            if (HasGpuWriteLocked(begin, stop)) return false;
        }
        if (!walk(write, [](auto*, auto) {})) return false;
    }
    for (const auto& write : writes) {
        LogRendererWrite(write.address, write.bytes.size());
        if (source == WriteSource::Fence) {
            walk(write, StoreFenceBytes);
        } else {
            walk(write, [](std::byte* destination, std::span<const std::byte> bytes) {
                std::memcpy(destination, bytes.data(), bytes.size());
            });
        }
    }
    return true;
}

std::optional<GuestMemoryRange> GuestMemoryMap::AliasWindow::Project(GuestMemoryRange write) const {
    const auto start = std::max(source.address, write.address);
    const auto end = std::min(source.address + source.size,
                              write.address + std::min(write.size, UINT64_MAX - write.address));
    if (start >= end) return std::nullopt;
    if (!exact) return target;
    return GuestMemoryRange{target.address + (start - source.address), end - start};
}

void GuestMemoryMap::AppendAliasedRanges(GuestMemoryRange range, std::vector<GuestMemoryRange>& out) const {
    if (!range.size || !HasFileAliases()) return;
    FastSharedLock lock(mutex_, single_thread_owner_);
    for (const auto& window : alias_windows_) {
        if (auto mirror = window.Project(range)) out.push_back(*mirror);
    }
}

void GuestMemoryMap::NotifyBeforeWrite(GuestMemoryRange range) const {
    if (!before_write_) return;
    before_write_(range);
    if (!HasFileAliases()) return;
    std::vector<GuestMemoryRange> mirrors;
    AppendAliasedRanges(range, mirrors);
    // The hook may submit GPU work and consult the memory map.
    for (auto mirror : mirrors) before_write_(mirror);
}

void GuestMemoryMap::LogRendererWrite(std::uint64_t address, std::uint64_t size) const {
    if (!size) return;
    FastMutexLock lock(write_log_mutex_, single_thread_owner_);
    auto sequence = write_log_end_.load(std::memory_order_relaxed);
    const auto append = [&](GuestMemoryRange range) {
        if (!write_log_.empty() && write_log_.back().range.address == range.address &&
            write_log_.back().range.size == range.size) {
            write_log_.back().sequence = sequence++;
            return;
        }
        if (write_log_.size() >= kMaxRendererWriteLog) {
            write_log_floor_ = write_log_.front().sequence + 1;
            write_log_.pop_front();
        }
        write_log_.push_back({range, sequence++});
    };
    const GuestMemoryRange write{address, size};
    append(write);
    for (const auto& window : alias_windows_) {
        if (auto mirror = window.Project(write)) append(*mirror);
    }
    write_log_end_.store(sequence, std::memory_order_release);
}

bool GuestMemoryMap::WrittenSince(std::uint64_t sequence, GuestMemoryRange range) const {
    const auto end_seq = write_log_end_.load(std::memory_order_acquire);
    if (sequence == end_seq) return false;
    FastMutexLock lock(write_log_mutex_, single_thread_owner_);
    if (sequence < write_log_floor_) return true;
    const auto range_end = range.address + range.size;
    if (end_seq > sequence && end_seq - sequence <= 32) {
        for (auto it = write_log_.rbegin(); it != write_log_.rend() && it->sequence >= sequence; ++it) {
            const auto& write = it->range;
            if (write.address < range_end && range.address < write.address + write.size) return true;
        }
        return false;
    }
    auto first = std::partition_point(write_log_.begin(), write_log_.end(),
                                      [&](const LoggedWrite& write) { return write.sequence < sequence; });
    for (; first != write_log_.end(); ++first) {
        const auto& write = first->range;
        if (write.address < range_end && range.address < write.address + write.size) return true;
    }
    return false;
}

bool GuestMemoryMap::RendererWritesSince(std::uint64_t& cursor, std::vector<GuestMemoryRange>& out) const {
    out.clear();
    if (cursor == write_log_end_.load(std::memory_order_acquire)) return true;
    FastMutexLock lock(write_log_mutex_, single_thread_owner_);
    const auto end = write_log_end_.load(std::memory_order_relaxed);
    const bool complete = cursor >= write_log_floor_ && cursor <= end;
    if (complete) {
        auto first = std::partition_point(write_log_.begin(), write_log_.end(),
                                          [&](const LoggedWrite& write) { return write.sequence < cursor; });
        for (; first != write_log_.end(); ++first) out.push_back(first->range);
    }
    cursor = end;
    return complete;
}

bool GuestMemoryMap::ReadNonFaulting(std::uint64_t guest_vaddr,
                                     void* dst,
                                     std::size_t size_bytes,
                                     bool* out_has_gpu_write) const {
    FastSharedLock lock(mutex_, single_thread_owner_);
    return ReadLocked(guest_vaddr, dst, size_bytes, out_has_gpu_write, false);
}

bool GuestMemoryMap::VisitCpuSubresource(std::uint64_t address, std::size_t bytes,
                                         CpuReadVisitor visit, void* context) const {
    if (!bytes || bytes > UINT64_MAX - address || !visit) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    if (HasGpuWriteLocked(address, address + bytes)) return false;
    if (!PreferTransientRead(bytes)) {
        const auto* data = TranslateLocked(address, bytes);
        if (!data) return false;
        visit(context, {reinterpret_cast<const std::byte*>(data), bytes});
        return true;
    }
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), address,
        [](std::uint64_t addr, const MappedRegion& r) { return addr < r.guest_vaddr; });
    if (it == regions_.begin()) return false;
    --it;
    const auto offset = address - it->guest_vaddr;
    if (!it->host_ptr || offset > it->size_bytes || bytes > it->size_bytes - offset) return false;
    WithMappedBytes(*it, offset, bytes,
                    [&](const std::byte* data) noexcept { visit(context, {data, bytes}); });
    return true;
}

bool GuestMemoryMap::MatchesCpuSnapshot(std::uint64_t address, std::span<const std::byte> snapshot,
                                        bool exact_ownership, std::size_t trailing_zero_bytes,
                                        bool allow_sparse) const {
    if (snapshot.size() > UINT64_MAX - address ||
        trailing_zero_bytes > UINT64_MAX - address - snapshot.size()) return false;
    const auto size = snapshot.size() + trailing_zero_bytes;
    if (!size) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    const auto end = address + size;
    if (HasGpuWriteLocked(exact_ownership ? address : address & ~kPs4PageMask,
                          exact_ownership ? end : EndOfGuestPage(end - 1))) return false;
    const auto all_zero = [](const std::uint8_t* ptr, std::size_t len) noexcept -> bool {
        std::size_t i = 0;
        for (; i + 32 <= len; i += 32) {
            std::uint64_t a, b, c, d;
            std::memcpy(&a, ptr + i, 8);
            std::memcpy(&b, ptr + i + 8, 8);
            std::memcpy(&c, ptr + i + 16, 8);
            std::memcpy(&d, ptr + i + 24, 8);
            if ((a | b | c | d) != 0) return false;
        }
        for (; i + 8 <= len; i += 8) {
            std::uint64_t w;
            std::memcpy(&w, ptr + i, 8);
            if (w != 0) return false;
        }
        std::uint8_t bits = 0;
        for (; i < len; ++i) bits |= ptr[i];
        return bits == 0;
    };
    const auto snapshot_all_zero = [&](std::size_t off, std::size_t len) noexcept {
        if (off >= snapshot.size()) return true;
        const std::size_t n = std::min(len, snapshot.size() - off);
        return all_zero(reinterpret_cast<const std::uint8_t*>(snapshot.data() + off), n);
    };
    const auto compare_mapped = [&](const std::uint8_t* data, std::size_t off, std::size_t len) noexcept {
        if (off < snapshot.size()) {
            const std::size_t snap_n = std::min(len, snapshot.size() - off);
            if (std::memcmp(data, snapshot.data() + off, snap_n) != 0) return false;
            data += snap_n;
            len -= snap_n;
        }
        return len == 0 || all_zero(data, len);
    };
    if (const auto* data = TranslateLocked(address, size)) {
        return compare_mapped(data, 0, size);
    }
    // Multi-region (and optional sparse PRT) fallback: compare chunk by chunk across regions.
    if (regions_.empty()) return false;
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), address,
        [](std::uint64_t a, const MappedRegion& r) { return a < r.prefix_max_end; });
    std::uint64_t cur = address;
    for (; it != regions_.end() && cur < end; ++it) {
        if (it->guest_vaddr >= end) break;
        const std::uint64_t r_end = it->guest_vaddr + it->size_bytes;
        if (r_end <= cur) continue;
        if (it->guest_vaddr > cur) {
            if (!allow_sparse) return false;
            const std::size_t gap = static_cast<std::size_t>(std::min(it->guest_vaddr, end) - cur);
            if (!snapshot_all_zero(static_cast<std::size_t>(cur - address), gap)) return false;
            cur += gap;
            if (cur >= end) break;
        }
        const std::uint64_t chunk_end = std::min(r_end, end);
        const std::size_t chunk_len = static_cast<std::size_t>(chunk_end - cur);
        const auto* data = static_cast<const std::uint8_t*>(it->host_ptr) + (cur - it->guest_vaddr);
        if (!compare_mapped(data, static_cast<std::size_t>(cur - address), chunk_len)) return false;
        cur = chunk_end;
    }
    if (cur < end) {
        if (!allow_sparse) return false;
        return snapshot_all_zero(static_cast<std::size_t>(cur - address), static_cast<std::size_t>(end - cur));
    }
    return true;
}

bool GuestMemoryMap::ReadSubresource(std::uint64_t guest_vaddr, void* dst, std::size_t size_bytes,
                                   bool* out_has_gpu_write) const {
    FastSharedLock lock(mutex_, single_thread_owner_);
    return ReadLocked(guest_vaddr, dst, size_bytes, out_has_gpu_write, true);
}

bool GuestMemoryMap::ReadSubresource(std::uint64_t address, std::span<std::byte> bytes,
                                     std::vector<GuestMemoryRange>& gpu_ranges) const {
    FastSharedLock lock(mutex_, single_thread_owner_);
    if (!ReadLocked(address, bytes.data(), bytes.size(), nullptr, true)) return false;
    gpu_ranges = GpuWrittenRangesLocked(address, address + bytes.size());
    return true;
}

bool GuestMemoryMap::ReadLocked(std::uint64_t guest_vaddr, void* dst, std::size_t size_bytes,
                                bool* out_has_gpu_write, bool exact_ownership) const {
    if (!dst || size_bytes == 0 || regions_.empty() || guest_vaddr + size_bytes < guest_vaddr) {
        return false;
    }
    const std::uint64_t end = guest_vaddr + size_bytes;
    auto& hint_slot = region_hints_[RegionHintSlot(guest_vaddr)];
    const std::size_t hint = hint_slot.load(std::memory_order_relaxed);
    if (hint < regions_.size()) {
        const auto& r = regions_[hint];
        if (guest_vaddr >= r.guest_vaddr) {
            const std::uint64_t off = guest_vaddr - r.guest_vaddr;
            if (off <= r.size_bytes && size_bytes <= (r.size_bytes - off)) {
                if (out_has_gpu_write) {
                    const auto begin = exact_ownership ? guest_vaddr : guest_vaddr & ~kPs4PageMask;
                    const auto stop = exact_ownership ? end : EndOfGuestPage(end - 1);
                    *out_has_gpu_write = HasGpuWriteLocked(begin, stop);
                }
                CopyMappedBytes(dst, r, off, size_bytes);
                return true;
            }
        }
    }
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), guest_vaddr,
        [](std::uint64_t addr, const MappedRegion& r) { return addr < r.guest_vaddr; });
    if (it == regions_.begin()) {
        return false;
    }
    --it;
    std::uint64_t covered = it->guest_vaddr + it->size_bytes;
    if (guest_vaddr >= covered) {
        return false;
    }
    if (covered >= end) {
        hint_slot.store(static_cast<std::size_t>(it - regions_.begin()), std::memory_order_relaxed);
        if (out_has_gpu_write) {
            const auto begin = exact_ownership ? guest_vaddr : guest_vaddr & ~kPs4PageMask;
            const auto stop = exact_ownership ? end : EndOfGuestPage(end - 1);
            *out_has_gpu_write = HasGpuWriteLocked(begin, stop);
        }
        CopyMappedBytes(dst, *it, guest_vaddr - it->guest_vaddr, size_bytes);
        return true;
    }
    // Validate the full range before writing any part of the destination.
    for (auto next = std::next(it); covered < end; ++next) {
        if (next == regions_.end() || next->guest_vaddr > covered) return false;
        covered = std::max(covered, next->guest_vaddr + next->size_bytes);
    }

    if (out_has_gpu_write) {
        const auto begin = exact_ownership ? guest_vaddr : guest_vaddr & ~kPs4PageMask;
        const auto stop = exact_ownership ? end : EndOfGuestPage(end - 1);
        *out_has_gpu_write = HasGpuWriteLocked(begin, stop);
    }

    auto* output = static_cast<std::uint8_t*>(dst);
    for (auto cursor = guest_vaddr; cursor < end; ++it) {
        const auto region_end = it->guest_vaddr + it->size_bytes;
        if (cursor >= region_end) continue;
        const auto length = static_cast<std::size_t>(std::min(end, region_end) - cursor);
        CopyMappedBytes(output, *it, cursor - it->guest_vaddr, length);
        output += length;
        cursor += length;
    }
    return true;
}

void GuestMemoryMap::MarkGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) {
    if (!size_bytes || guest_vaddr + size_bytes < guest_vaddr) return;
    FastUniqueLock lock(mutex_, single_thread_owner_);
    LogRendererWrite(guest_vaddr, size_bytes);
    auto end = guest_vaddr + size_bytes;
    // Adjacent ranges already have their bits set. Mark just the new bytes.
    gpu_dirty_mask_.Add(guest_vaddr, end);
    auto it = std::lower_bound(
        gpu_dirty_ranges_.begin(), gpu_dirty_ranges_.end(), guest_vaddr,
        [](const auto& range, std::uint64_t addr) { return range.first < addr; });
    if (it != gpu_dirty_ranges_.begin() && std::prev(it)->second >= guest_vaddr) --it;
    auto merge_end = it;
    while (merge_end != gpu_dirty_ranges_.end() && merge_end->first <= end) {
        guest_vaddr = std::min(guest_vaddr, merge_end->first);
        end = std::max(end, merge_end->second);
        ++merge_end;
    }
    if (it == merge_end) {
        gpu_dirty_ranges_.insert(it, {guest_vaddr, end});
    } else {
        it->first = guest_vaddr;
        it->second = end;
        gpu_dirty_ranges_.erase(std::next(it), merge_end);
    }
    has_gpu_writes_.store(true, std::memory_order_release);
}

void GuestMemoryMap::ClearGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) {
    if (!size_bytes || guest_vaddr + size_bytes < guest_vaddr) return;
    if (!has_gpu_writes_.load(std::memory_order_acquire)) return;
    FastUniqueLock lock(mutex_, single_thread_owner_);
    LogRendererWrite(guest_vaddr, size_bytes);
    ClearGpuRangeLocked(guest_vaddr & ~kPs4PageMask, EndOfGuestPage(guest_vaddr + size_bytes - 1));
}

void GuestMemoryMap::ClearSubresourceGpuWritten(std::uint64_t address, std::uint64_t bytes) {
    if (!bytes || bytes > UINT64_MAX - address) return;
    if (!has_gpu_writes_.load(std::memory_order_acquire)) return;
    FastUniqueLock lock(mutex_, single_thread_owner_);
    LogRendererWrite(address, bytes);
    ClearGpuRangeLocked(address, address + bytes);
}

bool GuestMemoryMap::IsRangeGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const {
    if (!size_bytes || guest_vaddr + size_bytes < guest_vaddr) return false;
    if (!has_gpu_writes_.load(std::memory_order_acquire)) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    return HasGpuWriteLocked(guest_vaddr & ~kPs4PageMask, EndOfGuestPage(guest_vaddr + size_bytes - 1));
}

bool GuestMemoryMap::IsSubresourceGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const {
    if (!size_bytes || guest_vaddr + size_bytes < guest_vaddr) return false;
    if (!has_gpu_writes_.load(std::memory_order_acquire)) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    return HasGpuWriteLocked(guest_vaddr, guest_vaddr + size_bytes);
}

bool GuestMemoryMap::IsRangeFullyGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const {
    if (!size_bytes || guest_vaddr + size_bytes < guest_vaddr) return false;
    if (!has_gpu_writes_.load(std::memory_order_acquire)) return false;
    FastSharedLock lock(mutex_, single_thread_owner_);
    return FullyGpuWrittenLocked(guest_vaddr, guest_vaddr + size_bytes);
}

bool GuestMemoryMap::FullyGpuWrittenLocked(std::uint64_t guest_vaddr, std::uint64_t end) const {
    const auto after = std::upper_bound(
        gpu_dirty_ranges_.begin(), gpu_dirty_ranges_.end(), guest_vaddr,
        [](std::uint64_t addr, const auto& range) { return addr < range.first; });
    return after != gpu_dirty_ranges_.begin() && std::prev(after)->second >= end;
}

std::vector<GuestMemoryRange> GuestMemoryMap::GpuWrittenRanges(std::uint64_t guest_vaddr,
                                                               std::uint64_t size_bytes) const {
    if (!size_bytes || guest_vaddr + size_bytes < guest_vaddr ||
        !has_gpu_writes_.load(std::memory_order_acquire)) return {};
    FastSharedLock lock(mutex_, single_thread_owner_);
    return GpuWrittenRangesLocked(guest_vaddr, guest_vaddr + size_bytes);
}

std::vector<GuestMemoryRange> GuestMemoryMap::GpuWrittenRangesLocked(std::uint64_t guest_vaddr,
                                                                    std::uint64_t end) const {
    std::vector<GuestMemoryRange> ranges;
    auto it = std::lower_bound(
        gpu_dirty_ranges_.begin(), gpu_dirty_ranges_.end(), guest_vaddr,
        [](const auto& range, std::uint64_t addr) { return range.first < addr; });
    if (it != gpu_dirty_ranges_.begin() && std::prev(it)->second > guest_vaddr) --it;
    for (; it != gpu_dirty_ranges_.end() && it->first < end; ++it) {
        const auto start = std::max(guest_vaddr, it->first);
        ranges.push_back({start, std::min(end, it->second) - start});
    }
    return ranges;
}

bool GuestMemoryMap::HasGpuWriteLocked(std::uint64_t begin, std::uint64_t end) const {
    if (gpu_dirty_ranges_.empty() ||
        end <= gpu_dirty_ranges_.front().first ||
        begin >= gpu_dirty_ranges_.back().second) {
        return false;
    }
    if (!gpu_dirty_mask_.MayOverlap(begin, end)) {
        return false;
    }
    const auto after = std::lower_bound(
        gpu_dirty_ranges_.begin(), gpu_dirty_ranges_.end(), end,
        [](const auto& range, std::uint64_t addr) { return range.first < addr; });
    return after != gpu_dirty_ranges_.begin() && std::prev(after)->second > begin;
}

void GuestMemoryMap::ClearGpuRangeLocked(std::uint64_t begin, std::uint64_t end) {
    if (begin >= end || gpu_dirty_ranges_.empty() ||
        end <= gpu_dirty_ranges_.front().first ||
        begin >= gpu_dirty_ranges_.back().second) {
        return;
    }
    auto it = std::lower_bound(
        gpu_dirty_ranges_.begin(), gpu_dirty_ranges_.end(), begin,
        [](const auto& range, std::uint64_t addr) { return range.first < addr; });
    if (it != gpu_dirty_ranges_.begin() && std::prev(it)->second > begin) --it;
    bool changed = false;
    while (it != gpu_dirty_ranges_.end() && it->first < end) {
        changed = true;
        const auto [start, stop] = *it;
        if (start < begin && stop > end) {
            it->second = begin;
            it = gpu_dirty_ranges_.insert(std::next(it), {end, stop});
            break;
        }
        if (start < begin) {
            it->second = begin;
            ++it;
        } else if (stop > end) {
            it->first = end;
            break;
        } else {
            it = gpu_dirty_ranges_.erase(it);
        }
    }
    if (changed) {
        // Two shader readers may hold shared locks at the same time. Rebuild
        // here under the writer lock and amortize it across partial clears.
        constexpr unsigned kRebuildAfterClears = 64;
        if (gpu_dirty_ranges_.empty() || ++gpu_mask_clears_ >= kRebuildAfterClears) {
            gpu_dirty_mask_.Clear();
            for (const auto& [start, stop] : gpu_dirty_ranges_) gpu_dirty_mask_.Add(start, stop);
            gpu_mask_clears_ = 0;
        }
        has_gpu_writes_.store(!gpu_dirty_ranges_.empty(), std::memory_order_release);
    }
}

std::size_t GuestMemoryMap::ActiveRegionCount() const {
    FastSharedLock lock(mutex_, single_thread_owner_);
    return regions_.size();
}

std::uint64_t GuestMemoryMap::SlotGuestBase(std::uint32_t slot) const {
    FastSharedLock lock(mutex_, single_thread_owner_);
    for (const auto& r : regions_) {
        if (r.slot == slot) {
            return r.guest_vaddr;
        }
    }
    return 0;
}

} // namespace armgt
