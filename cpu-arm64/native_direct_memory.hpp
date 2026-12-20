// PS4 physical offsets backed by a shared file. Virtual addresses returned to
// AOT code are real macOS mappings of that file.
#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace armgt::aot {
class DirectMemory {
public:
    using Address = std::uint64_t;
    using MapObserver = std::function<void(Address addr, Address length, Address file_offset,
                                           unsigned prot, const std::string& path)>;
    using UnmapObserver = std::function<void(Address addr, Address length)>;
    using PageMapObserver = std::function<void(Address start, Address stride, unsigned prot,
                                               std::span<const Address> offsets, const std::string& path)>;
    static constexpr Address page = 0x4000;
    explicit DirectMemory(Address size) : size_(size) {}
    ~DirectMemory();
    int allocate(Address start, Address end, Address length, Address alignment, int type, Address* out);
    int query_available(Address search_start, Address search_end, Address alignment,
                        Address* phys_addr_out, Address* size_out);
    int reserve(Address* inout, Address length, unsigned flags, Address alignment);
    int map(Address* inout, Address length, unsigned protection, unsigned flags, Address offset, Address alignment);
    int map_fixed_pages(Address start, Address stride, unsigned protection,
                        std::span<const Address> offsets, std::size_t& mapped);
    int map_flexible(Address* inout, Address length, unsigned protection, unsigned flags);
    int protect(Address start, Address length, unsigned protection);
    int unmap(Address start, Address length);
    int unmap_batch(Address start, Address length);
    int release(Address offset, Address length, bool checked);
    struct VirtualQueryInfo {
        Address start = 0;
        Address end = 0;
        Address offset = 0;
        int protection = 0;
        int memory_type = 0;
        bool is_flexible = false;
        bool is_direct = false;
        bool is_committed = false;
    };
    bool query_virtual(Address addr, bool find_next, VirtualQueryInfo& out);
    void enable_aliases();
    void set_observers(MapObserver on_map, UnmapObserver on_unmap, PageMapObserver on_pages = {});
    const std::string& backing_path() const { return path_; }

private:
    struct Range {
        Address start, end, offset;
        int type;
        bool flexible = false;
        // A GPU-only guest mapping inside an immutable Mach guard has no CPU view.
        bool gpu_only_view = false;
        // Physical ranges only. Splits inherit this conservative alias flag.
        bool ever_mapped = false;
    };
    static constexpr int reservation = -1;
    int pool_failure(const char* operation, int error, Address start, Address end,
                     Address length, Address alignment) const;
    int backing();
    int ensure_flex_backing(Address needed_end);
    static bool covers(const std::vector<Range>& ranges, Address start, Address end);
    // Both maps are sorted and disjoint. Return the gap's insertion point.
    static std::vector<Range>::iterator carve(std::vector<Range>& ranges, Address start, Address end);
    void replace_mapping(Range mapping);
    int map_locked(Address* out, Address length, unsigned prot, unsigned flags, Address offset,
                   Address alignment, bool local_output);
    // Obtain an unused host mapping, or verify a fixed replacement is wholly owned.
    int placement(Address& address, Address length, unsigned flags, Address alignment, bool& fresh);
    const Address size_;
    std::mutex mutex_;
    std::vector<Range> physical_, virtual_;
    std::string path_;
    int fd_ = -1;
    std::string flex_path_;
    int flex_fd_ = -1;
    Address flex_cursor_ = 0;
    Address flex_size_ = 0;
    bool aliases_ = false;
    MapObserver on_map_;
    PageMapObserver on_pages_;
    UnmapObserver on_unmap_;
};
}
