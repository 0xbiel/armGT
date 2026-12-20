#include "native_direct_memory.hpp"
#include "aot_memory_access.hpp"
#include "armgt/native_memory_backing.hpp"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace armgt::aot {
using Address = DirectMemory::Address;
namespace {
constexpr unsigned fixed = 0x10, no_overwrite = 0x80, no_coalesce = 0x400000;
bool span_ok(Address start, Address length) {
    return length && !(length % DirectMemory::page) && !(start % DirectMemory::page) && length <= UINT64_MAX - start;
}
bool overlaps(Address a, Address end_a, Address b, Address end_b) {
    return a < end_b && b < end_a;
}
bool in_host_guard(Address address, Address length) {
    mach_vm_address_t base = address;
    mach_vm_size_t size = 0;
    natural_t depth = UINT32_MAX;
    vm_region_submap_info_data_64_t info{};
    mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
    return mach_vm_region_recurse(mach_task_self(), &base, &size, &depth,
                                  reinterpret_cast<vm_region_recurse_info_t>(&info), &count) == KERN_SUCCESS &&
           info.user_tag == VM_MEMORY_GUARD && info.max_protection == VM_PROT_NONE &&
           base <= address && address - base < size && length <= size - (address - base);
}
void* ptr(Address value) { return reinterpret_cast<void*>(value); }
}

DirectMemory::~DirectMemory() {
    for (auto r : virtual_) if (!r.gpu_only_view) munmap(ptr(r.start), r.end-r.start);
    if (fd_ != -1) close(fd_);
    if (!path_.empty() && path_ != kNativeDirectBacking) unlink(path_.c_str());
    if (flex_fd_ != -1) close(flex_fd_);
    if (!flex_path_.empty()) unlink(flex_path_.c_str());
}

int DirectMemory::ensure_flex_backing(Address needed_end) {
    if (flex_fd_ == -1) {
        const char* tmp = std::getenv("TMPDIR");
        auto path = (std::filesystem::path(tmp ? tmp : "/tmp") / "armgt-flex-XXXXXX").string();
        int fd = mkstemp(path.data());
        if (fd == -1) return ENOMEM;
        flex_path_ = std::move(path);
        flex_fd_ = fd;
        flex_size_ = 0;
    }
    if (needed_end > flex_size_) {
        Address grow = std::max<Address>(needed_end, flex_size_ + (64ull << 20));
        if (ftruncate(flex_fd_, static_cast<off_t>(grow)) != 0) return ENOMEM;
        flex_size_ = grow;
    }
    return 0;
}

int DirectMemory::backing() {
    if (fd_ != -1) return 0;
    if (std::getenv(kNativeDirectFdEnv)) {
        int fd = OpenNativeMemoryBacking(kNativeDirectBacking, O_RDWR);
        if (fd < 0) return errno;
        if (ftruncate(fd, size_) != 0) {
            const int error = errno;
            close(fd);
            return error;
        }
        path_ = kNativeDirectBacking;
        fd_ = fd;
        return 0;
    }
    const char* tmp = std::getenv("TMPDIR");
    auto path = (std::filesystem::path(tmp ? tmp : "/tmp") / "armgt-dmem-XXXXXX").string();
    int fd = mkstemp(path.data());
    if (fd == -1) return ENOMEM;
    if (ftruncate(fd, size_) != 0) {
        close(fd);
        unlink(path.c_str());
        return ENOMEM;
    }
    path_ = std::move(path);
    fd_ = fd;
    return 0;
}

bool DirectMemory::covers(const std::vector<Range>& ranges, Address start, Address end) {
    auto it = std::ranges::upper_bound(ranges, start, {}, &Range::end);
    for (; it != ranges.end() && it->start <= start; ++it) {
        start = it->end;
        if (start >= end) return true;
    }
    return false;
}

std::vector<DirectMemory::Range>::iterator DirectMemory::carve(
    std::vector<Range>& ranges, Address start, Address end) {
    auto first = std::ranges::upper_bound(ranges, start, {}, &Range::end);
    if (first == ranges.end() || first->start >= end) return first;
    auto last = first + 1;
    while (last != ranges.end() && last->start < end) ++last;
    // Copy before trimming the left edge. Both edges can share one mapping.
    auto tail = last[-1];
    if (first->start < start) {
        first->end = start;
        ++first;
    }
    if (tail.end > end) {
        tail.offset += end - tail.start;
        tail.start = end;
        if (first == last) return ranges.insert(first, tail);
        *--last = tail;
    }
    return ranges.erase(first, last);
}

void DirectMemory::replace_mapping(Range mapping) {
    auto it = std::ranges::lower_bound(virtual_, mapping.start, {}, &Range::start);
    if (it != virtual_.end() && it->start == mapping.start && it->end == mapping.end) {
        *it = mapping;
        return;
    }
    if ((it != virtual_.begin() && it[-1].end > mapping.start) ||
        (it != virtual_.end() && it->start < mapping.end)) {
        it = carve(virtual_, mapping.start, mapping.end);
    }
    virtual_.insert(it, mapping);
}

// Called with the pool locked. An application may immediately retry the
// same request on several threads. Keep diagnostics logarithmic and omit
// addresses and guest contents.
int DirectMemory::pool_failure(const char* operation, int error, Address start, Address end,
                               Address length, Address alignment) const {
    static const bool trace = [] {
        const char* v = std::getenv("ARMGT_DMEM_STATS");
        return v && v[0] == '1' && !v[1];
    }();
    static std::atomic_uint64_t failures[5]{};
    const unsigned slot = error == EFAULT ? (operation[0] == 'a' ? 0 : 1) :
                          error == EAGAIN ? 2 : error == ENOMEM ? 3 : 4;
    const auto count = failures[slot].fetch_add(1, std::memory_order_relaxed) + 1;
    if ((!trace && count < 256) || (count > 4 && !std::has_single_bit(count))) return error;
    end = std::min(end, size_);
    alignment = alignment ? alignment : page;
    Address available = 0, largest = 0, cursor = start;
    const auto gap = [&](Address hi) {
        if (hi <= cursor) return;
        const auto bytes = hi - cursor;
        available += bytes;
        const auto pad = (alignment - cursor % alignment) % alignment;
        if (pad < bytes) largest = std::max(largest, (bytes - pad) & ~(page - 1));
    };
    for (const auto& range : physical_) {
        if (range.end <= cursor) continue;
        if (range.start >= end) break;
        gap(range.start);
        cursor = range.end;
    }
    gap(end);
    std::fprintf(stderr, "[armgt-dmem] op=%s errno=%d n=%llu request=%llu align=%llu free=%llu "
                         "largest=%llu allocations=%zu mappings=%zu\n", operation, error,
                 static_cast<unsigned long long>(count), length, alignment, available, largest,
                 physical_.size(), virtual_.size());
    return error;
}

int DirectMemory::allocate(Address start, Address end, Address length, Address alignment, int type, Address* out) {
    if (!out || start > INT64_MAX || end > INT64_MAX || !span_ok(0, length) || alignment % page ||
        type < 0 || type > 10) return EINVAL;
    std::lock_guard lock(mutex_);
    if (!accessible(out,sizeof(*out),VM_PROT_WRITE))
        return pool_failure("allocate", EFAULT, start, end, length, alignment);
    end = std::min(size_, end);
    if (!alignment) alignment = page;
    auto candidate = [&](Address pos) {
        Address pad = (alignment - pos % alignment) % alignment;
        return pos <= end && pad <= end - pos ? pos + pad : end;
    };
    Address pos = candidate(start);
    for (auto r : physical_) {
        if (r.end <= pos) continue;
        if (r.start >= pos && length <= r.start - pos) break;
        pos = candidate(r.end);
    }
    if (length > end - pos) return pool_failure("allocate", EAGAIN, start, end, length, alignment);
    physical_.insert(std::ranges::lower_bound(physical_, pos, {}, &Range::start),
                     Range{pos, pos + length, 0, type});
    *out = pos;
    return 0;
}

int DirectMemory::query_available(Address search_start, Address search_end, Address alignment,
                                  Address* phys_addr_out, Address* size_out) {
    if (!phys_addr_out || !size_out || search_start > INT64_MAX || search_end > INT64_MAX ||
        alignment % page) {
        return EINVAL;
    }
    std::lock_guard lock(mutex_);
    if (!accessible(phys_addr_out, sizeof(*phys_addr_out), VM_PROT_WRITE) ||
        !accessible(size_out, sizeof(*size_out), VM_PROT_WRITE)) {
        return pool_failure("query", EFAULT, search_start, search_end, 0, alignment);
    }
    const Address end = std::min(size_, search_end);
    if (search_start >= end) return ENOMEM;
    const Address align = alignment ? alignment : page;
    auto align_up = [&](Address pos) -> Address {
        Address pad = (align - pos % align) % align;
        return pos <= end && pad <= end - pos ? pos + pad : end;
    };
    Address best_addr = 0;
    Address best_size = 0;
    Address cursor = search_start;
    auto consider_gap = [&](Address gap_start, Address gap_end) {
        if (gap_end <= gap_start) return;
        const Address aligned = align_up(gap_start);
        if (aligned >= gap_end) return;
        const Address avail = (gap_end - aligned) & ~(page - 1);
        if (avail > best_size) {
            best_addr = aligned;
            best_size = avail;
        }
    };
    for (const auto& r : physical_) {
        if (r.end <= cursor) continue;
        if (r.start >= end) break;
        if (r.start > cursor) {
            consider_gap(cursor, std::min(r.start, end));
        }
        cursor = std::max(cursor, r.end);
        if (cursor >= end) break;
    }
    if (cursor < end) {
        consider_gap(cursor, end);
    }
    if (best_size == 0) return pool_failure("query", ENOMEM, search_start, end, 0, alignment);
    *phys_addr_out = best_addr;
    *size_out = best_size;
    return 0;
}

int DirectMemory::placement(Address& address, Address length, unsigned flags, Address alignment, bool& fresh) {
    fresh = false;
    if (flags & ~(fixed | no_overwrite | no_coalesce)) return EINVAL;
    if (flags & fixed) {
        if (!address || !span_ok(address, length) || address % alignment) return EINVAL;
        auto it = std::ranges::upper_bound(virtual_, address, {}, &Range::end);
        for (; it != virtual_.end() && it->start < address + length; ++it) {
            if (it->gpu_only_view) return ENOMEM;
        }
        if (covers(virtual_, address, address + length))
            return flags & no_overwrite ? ENOMEM : 0;
    }
    // When flags lacks MAP_FIXED but the caller passed a non-zero hint address (e.g. PS4
    // tessellation ring at 0x7f0000000), try placing at that hint first before falling back.
    if (!(flags & fixed) && address && span_ok(address, length) && !(address % alignment) &&
        !covers(virtual_, address, address + length)) {
        mach_vm_address_t hint = address;
        if (mach_vm_map(mach_task_self(), &hint, length, alignment - 1, VM_FLAGS_FIXED,
                        MEMORY_OBJECT_NULL, 0, false, VM_PROT_NONE, VM_PROT_READ | VM_PROT_WRITE,
                        VM_INHERIT_NONE) == KERN_SUCCESS) {
            address = hint;
            fresh = true;
            return 0;
        }
    }
    // VM_FLAGS_FIXED alone never replaces memory belonging to the Mach-O host.
    mach_vm_address_t vm = address;
    auto result = mach_vm_map(mach_task_self(), &vm, length, alignment - 1,
                              flags & fixed ? VM_FLAGS_FIXED : VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL,
                              0, false, VM_PROT_NONE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
    if (result != KERN_SUCCESS) {
        if (std::getenv("ARMGT_TRACE_DMEM")) {
            std::fprintf(stderr, "[dmem] mach_vm_map failed kr=%d addr=%#llx len=%#llx align=%#llx flags=%#x\n",
                         result, static_cast<unsigned long long>(address),
                         static_cast<unsigned long long>(length),
                         static_cast<unsigned long long>(alignment), flags);
        }
        return ENOMEM;
    }
    address = vm;
    fresh = true;
    return 0;
}

int DirectMemory::reserve(Address* out, Address length, unsigned flags, Address alignment) {
    if (!out || !span_ok(0, length) || (alignment && (!std::has_single_bit(alignment) ||
        alignment < page || alignment > 0x80000000))) return EINVAL;
    std::lock_guard lock(mutex_);
    if (!accessible(out,sizeof(*out),VM_PROT_READ | VM_PROT_WRITE)) return EFAULT;
    Address addr = *out;
    bool fresh;
    if (auto err = placement(addr, length, flags, alignment ? alignment : page, fresh)) return err;
    if (!fresh) {
        if (mmap(ptr(addr), length, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0) == MAP_FAILED)
            return ENOMEM;
    }
    replace_mapping({addr, addr + length, 0, reservation});
    *out = addr;
    return 0;
}

int DirectMemory::map(Address* out, Address length, unsigned prot, unsigned flags, Address offset, Address alignment) {
    std::lock_guard lock(mutex_);
    return map_locked(out, length, prot, flags, offset, alignment, false);
}

int DirectMemory::map_fixed_pages(Address start, Address stride, unsigned prot,
                                  std::span<const Address> offsets, std::size_t& mapped) {
    mapped = 0;
    if (!start || !span_ok(start, stride) || offsets.size() > (UINT64_MAX - start) / stride) return EINVAL;
    std::lock_guard lock(mutex_);
    int err = 0;
    for (; mapped < offsets.size(); ++mapped) {
        Address addr = start + mapped * stride;
        err = map_locked(&addr, stride, prot, fixed, offsets[mapped], page, true);
        if (err) break;
        if (!on_pages_ && on_map_ && !path_.empty()) on_map_(addr, stride, offsets[mapped], prot, path_);
    }
    // Publish the successful prefix before releasing the VM lock, including
    // when the next physical page is missing or the host mapping failed.
    if (mapped && on_pages_ && !path_.empty()) {
        on_pages_(start, stride, prot, offsets.first(mapped), path_);
    }
    return err;
}

int DirectMemory::map_locked(Address* out, Address length, unsigned prot, unsigned flags,
                             Address offset, Address alignment, bool local_output) {
    if (!out || !span_ok(offset, length) || (alignment && !std::has_single_bit(alignment)) ||
        (prot & ~0x37u)) return EINVAL;
    if (prot & 4) return EACCES;
    if (!covers(physical_, offset, offset+length)) return ENOMEM;
    if (!aliases_) {
        for (auto r : virtual_)
            if (r.type != reservation && !r.flexible && overlaps(offset, offset+length, r.offset, r.offset+(r.end-r.start)))
                return EBUSY;
    }
    if (auto err = backing()) return err;
    if (!local_output && !accessible(out,sizeof(*out),VM_PROT_READ | VM_PROT_WRITE)) return EFAULT;
    Address addr = *out;
    if (flags & ~(fixed | no_overwrite | no_coalesce)) return EINVAL;
    const bool gpu_only_view = (flags & fixed) && (prot & 0x30) && !(prot & 7) &&
                               span_ok(addr, length) && !(addr % std::max(alignment, page)) &&
                               in_host_guard(addr, length);
    if (gpu_only_view) {
        if (flags & no_overwrite) {
            const auto next = std::ranges::upper_bound(virtual_, addr, {}, &Range::end);
            if (next != virtual_.end() && next->start < addr + length) return ENOMEM;
        }
    } else {
        bool fresh;
        if (auto err = placement(addr, length, flags, std::max(alignment,page), fresh)) return err;
        int host_prot = (prot & 2) ? PROT_READ | PROT_WRITE : (prot & 1);
        if (mmap(ptr(addr), length, host_prot, MAP_FIXED | MAP_SHARED, fd_, offset) == MAP_FAILED) {
            if (fresh) munmap(ptr(addr),length);
            return ENOMEM;
        }
    }
    // A single map may span several adjacent physical allocations.
    auto phys = std::ranges::upper_bound(physical_, offset, {}, &Range::end);
    for (; phys != physical_.end() && phys->start < offset + length; ++phys)
        phys->ever_mapped = true;
    replace_mapping({addr, addr+length, offset, static_cast<int>(prot), false, gpu_only_view});
    *out = addr;
    if (!local_output && on_map_ && !path_.empty()) on_map_(addr, length, offset, prot, path_);
    return 0;
}

int DirectMemory::map_flexible(Address* out, Address length, unsigned prot, unsigned flags) {
    if (!out || !span_ok(0, length) || (prot & ~0x37u)) return EINVAL;
    if (prot & 4) return EACCES;
    std::lock_guard lock(mutex_);
    if (!accessible(out, sizeof(*out), VM_PROT_READ | VM_PROT_WRITE)) return EFAULT;
    Address addr = *out;
    bool fresh = false;
    if (auto err = placement(addr, length, flags, page, fresh)) return err;
    const Address flex_offset = flex_cursor_;
    if (auto err = ensure_flex_backing(flex_offset + length)) {
        if (fresh) munmap(ptr(addr), length);
        return err;
    }
    int host_prot = (prot & 2) ? (PROT_READ | PROT_WRITE) : (prot & 1);
    if (mmap(ptr(addr), length, host_prot, MAP_FIXED | MAP_SHARED, flex_fd_, flex_offset) == MAP_FAILED) {
        if (fresh) munmap(ptr(addr), length);
        return ENOMEM;
    }
    flex_cursor_ += length;
    replace_mapping({addr, addr + length, flex_offset, static_cast<int>(prot), true});
    *out = addr;
    if (on_map_ && !flex_path_.empty()) {
        on_map_(addr, length, flex_offset, prot, flex_path_);
    }
    return 0;
}

int DirectMemory::protect(Address start, Address length, unsigned prot) {
    if (!span_ok(start, length) || (prot & ~0x37u)) return EINVAL;
    std::lock_guard lock(mutex_);
    int host_prot = (prot & 2) ? (PROT_READ | PROT_WRITE) : (prot & 1);
    const Address end = start + length;
    if (!covers(virtual_, start, end)) return EINVAL;
    std::vector<Range> changed;
    auto it = std::ranges::upper_bound(virtual_, start, {}, &Range::end);
    for (; it != virtual_.end() && it->start < end; ++it) {
        const auto& r = *it;
        if (r.gpu_only_view && host_prot != PROT_NONE) return EACCES;
        const Address first = std::max(start, r.start);
        changed.push_back({first, std::min(end, r.end), r.offset + first - r.start,
                           r.type == reservation ? reservation : static_cast<int>(prot), r.flexible, r.gpu_only_view});
    }
    for (const auto& r : changed) {
        if (!r.gpu_only_view && mprotect(ptr(r.start), r.end - r.start, host_prot)) return EINVAL;
    }
    const auto gap = carve(virtual_, start, end);
    virtual_.insert(gap, changed.begin(), changed.end());
    return 0;
}

void DirectMemory::enable_aliases() {
    std::lock_guard lock(mutex_);
    aliases_ = true;
}

bool DirectMemory::query_virtual(Address addr, bool find_next, VirtualQueryInfo& out) {
    std::lock_guard lock(mutex_);
    auto lookup_phys_type = [&](Address offset) -> int {
        const auto it = std::ranges::upper_bound(physical_, offset, {}, &Range::end);
        if (it != physical_.end() && it->start <= offset) return it->type;
        return 0;  // SCE_KERNEL_WB_ONION
    };
    auto it = std::ranges::upper_bound(virtual_, addr, {}, &Range::end);
    for (; it != virtual_.end(); ++it) {
        const auto& r = *it;
        if (!find_next && (r.start > addr || r.type == reservation)) return false;
        if (r.type == reservation) continue;
        out.start = r.start;
        out.end = r.end;
        out.offset = r.offset;
        out.protection = r.type;
        out.memory_type = r.flexible ? 0 : lookup_phys_type(r.offset);
        out.is_flexible = r.flexible;
        out.is_direct = !r.flexible;
        out.is_committed = true;
        return true;
    }
    return false;
}

void DirectMemory::set_observers(MapObserver on_map, UnmapObserver on_unmap, PageMapObserver on_pages) {
    std::vector<Range> existing;
    std::string dmem_path, flex_path;
    {
        std::lock_guard lock(mutex_);
        on_map_ = std::move(on_map);
        on_pages_ = std::move(on_pages);
        on_unmap_ = std::move(on_unmap);
        dmem_path = path_;
        flex_path = flex_path_;
        for (const auto& r : virtual_) {
            if (r.type != reservation) existing.push_back(r);
        }
    }
    if (on_map_) {
        for (const auto& r : existing) {
            const auto& p = r.flexible ? flex_path : dmem_path;
            if (!p.empty()) {
                on_map_(r.start, r.end - r.start, r.offset, static_cast<unsigned>(r.type), p);
            }
        }
    }
}

// A prior physical release can leave holes in a streamed page batch.
// Skip free guest pages, never passing a hole (possibly reused by the host)
// to munmap or to the renderer. Standalone unmap remains strict.
int DirectMemory::unmap_batch(Address start, Address length) {
    if (!start || !span_ok(start, length) || start + length > (1ull << 40)) return EINVAL;
    std::lock_guard lock(mutex_);
    const Address end = start + length;
    auto it = std::ranges::upper_bound(virtual_, start, {}, &Range::end);
    while (it != virtual_.end() && it->start < end) {
        const Address first = std::max(start, it->start);
        const bool gpu_only = it->gpu_only_view;
        Address last;
        do {
            last = std::min(end, it->end);
            ++it;
        } while (last < end && it != virtual_.end() && it->start == last &&
                 it->gpu_only_view == gpu_only);
        if (!gpu_only && munmap(ptr(first), last - first)) return EINVAL;
        it = carve(virtual_, first, last);
        if (on_unmap_) on_unmap_(first, last - first);
    }
    return 0;
}

int DirectMemory::unmap(Address start, Address length) {
    if (!span_ok(start,length)) return EINVAL;
    std::lock_guard lock(mutex_);
    const Address end = start + length;
    if (!covers(virtual_, start, end)) return EINVAL;
    // A batch can release many consecutive mappings. Unmap each contiguous
    // host span once, leaving immutable Mach guard regions in place.
    auto it = std::ranges::upper_bound(virtual_, start, {}, &Range::end);
    while (it != virtual_.end() && it->start < end) {
        if (it->gpu_only_view) {
            ++it;
            continue;
        }
        const Address first = std::max(start, it->start);
        do {
            ++it;
        } while (it != virtual_.end() && it->start < end && !it->gpu_only_view);
        if (munmap(ptr(first), std::min(end, it[-1].end) - first)) return EINVAL;
    }
    carve(virtual_, start, end);
    if (on_unmap_) on_unmap_(start, length);
    return 0;
}

int DirectMemory::release(Address offset, Address length, bool checked) {
    if ((offset % page) || (length % page)) return EINVAL;
    if (!length) return 0;
    std::lock_guard lock(mutex_);
    if (offset >= size_ || length > size_ - offset) {
        if (checked) return ENOENT;
        if (offset >= size_) return 0;
        length = size_ - offset;
    }
    if (checked && !covers(physical_,offset,offset+length))
        return pool_failure("release", ENOENT, 0, size_, length, page);
    // Failed allocation probes release backing that never acquired a view.
    // Only skip alias processing if every intersecting allocation proves it.
    auto phys = std::ranges::upper_bound(physical_, offset, {}, &Range::end);
    while (phys != physical_.end() && phys->start < offset + length && !phys->ever_mapped) ++phys;
    if (phys == physical_.end() || phys->start >= offset + length) {
        carve(physical_, offset, offset + length);
        return 0;
    }
    // Aliases can occur anywhere in virtual address order. Resume at the
    // gap after each edit because splitting a range can relocate the vector.
    auto it = virtual_.begin();
    while (it != virtual_.end()) {
        const auto r = *it++;
        if (r.type == reservation || r.flexible) continue;
        Address first = std::max(offset, r.offset);
        Address last = std::min(offset+length, r.offset + (r.end-r.start));
        if (first >= last) continue;
        Address addr = r.start + (first-r.offset);
        if (!r.gpu_only_view && munmap(ptr(addr),last-first)) return EINVAL;
        it = carve(virtual_,addr,addr+last-first);
        if (on_unmap_) on_unmap_(addr, last - first);
    }
    carve(physical_,offset,offset+length);
    return 0;
}
}
