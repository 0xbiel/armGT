#pragma once

#include "armgt/srt_walker_arm64.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <vector>

namespace Shader::IR { class Inst; }

namespace armgt {

class GcnCompileMemoryScope {
public:
    using TessellationWords = std::array<std::uint32_t, 9>;
    using WorkgroupIds = std::array<std::optional<std::uint32_t>, 3>;
    static constexpr std::uint64_t kGuestAddressLimit = 1ULL << 48;
    static constexpr std::size_t kMaxFetchBytes = 4096;

    // Both compilation and reuse must reject malformed LDS layouts. Take the
    // descriptor as a template so the memory reader stays independent of GCN headers.
    static constexpr bool ValidTessellationConstants(const auto& c) noexcept {
        constexpr std::uint32_t lds_size = 64 * 1024;
        return c.ls_stride && c.ls_stride <= lds_size &&
               c.hs_cp_stride && c.hs_cp_stride <= lds_size &&
               c.num_patches && c.num_patches <= lds_size &&
               c.hs_output_base <= lds_size && c.patch_const_size <= lds_size &&
               c.patch_const_base <= lds_size && c.patch_output_size <= lds_size;
    }

    struct FetchProgram {
        std::uint32_t pointer_register;
        std::vector<std::byte> bytes;
    };

    struct FlatDependency {
        std::uint32_t offset;
        std::uint32_t mask;
    };

    struct ImageTable {
        std::uint32_t image, buffer, stride, offset;
        const Shader::IR::Inst* row;
        std::uint32_t broadcast_id = 0;
    };

    void RecordImageTable(ImageTable table) { image_tables_.push_back(table); }
    // The IR nodes belong to the translation pools. Resolve their emitted
    // ids while the pools are alive, then discard the transient pointers.
    std::span<ImageTable> ImageTables() noexcept { return image_tables_; }
    std::span<const ImageTable> ImageTables() const noexcept { return image_tables_; }

    explicit GcnCompileMemoryScope(SrtReadContext reader, WorkgroupIds workgroup_ids = {}) noexcept
        : reader_{reader}, previous_{active_}, workgroup_ids_{workgroup_ids} {
        active_ = this;
    }

    ~GcnCompileMemoryScope() { active_ = previous_; }

    GcnCompileMemoryScope(const GcnCompileMemoryScope&) = delete;
    GcnCompileMemoryScope& operator=(const GcnCompileMemoryScope&) = delete;

    static GcnCompileMemoryScope* Current() noexcept { return active_; }
    SrtReadContext Reader() const noexcept { return reader_; }
    std::optional<std::uint64_t> FailedAddress() const noexcept { return failed_address_; }
    std::size_t FailedReadBytes() const noexcept { return failed_read_bytes_; }
    std::optional<std::uint32_t> WorkgroupId(std::size_t axis) const noexcept {
        return workgroup_ids_[axis];
    }
    const std::optional<TessellationWords>& TessellationConstants() const noexcept {
        return tessellation_constants_;
    }
    const std::vector<FetchProgram>& FetchPrograms() const noexcept { return fetch_programs_; }
    const std::vector<FlatDependency>& FlatDependencies() const noexcept { return flat_dependencies_; }

    template <typename Fetch>
    void RecordSharpWord(const Fetch& fetch, std::size_t word, std::uint32_t mask) {
        using Summary = typename Fetch::Summary;
        if (fetch.summary == Summary::Invalid ||
            (fetch.summary == Summary::MultiLoad && !(fetch.load_mask & (1u << word)))) {
            return;
        }
        const auto offset = fetch.summary == Summary::SingleLoad ? fetch.offsets[0] + word : fetch.offsets[word];
        const auto found = std::ranges::find(flat_dependencies_, offset, &FlatDependency::offset);
        if (found == flat_dependencies_.end()) {
            flat_dependencies_.push_back({static_cast<std::uint32_t>(offset), mask});
        } else {
            found->mask |= mask;
        }
    }

    bool RecordFetch(std::uint32_t pointer_register, std::size_t offset,
                     std::span<const std::byte> bytes) {
        auto found = std::ranges::find(fetch_programs_, pointer_register, &FetchProgram::pointer_register);
        if (found == fetch_programs_.end()) {
            fetch_programs_.push_back({pointer_register, {}});
            found = std::prev(fetch_programs_.end());
        }
        auto& previous = found->bytes;
        if (offset > previous.size()) return false;
        const auto overlap = std::min(bytes.size(), previous.size() - offset);
        if (!std::ranges::equal(bytes.first(overlap), std::span{previous}.subspan(offset, overlap))) {
            return false;
        }
        previous.insert(previous.end(), bytes.begin() + overlap, bytes.end());
        return true;
    }

    bool RecordTessellationConstants(const TessellationWords& words) noexcept {
        if (tessellation_constants_) {
            return *tessellation_constants_ == words;
        }
        tessellation_constants_ = words;
        return true;
    }

    void RecordFailure(std::uint64_t address, std::size_t bytes = 0) noexcept {
        if (!failed_address_) {
            failed_address_ = address;
            failed_read_bytes_ = bytes;
        }
    }

    bool Copy(std::uint64_t address, std::span<std::byte> destination) noexcept {
        if (destination.empty()) {
            return true;
        }
        if (reader_.read && destination.size() <= kGuestAddressLimit &&
            address <= kGuestAddressLimit - destination.size() &&
            reader_.read(reader_.context, address, destination) == SrtReadStatus::Ok) {
            return true;
        }
        RecordFailure(address, destination.size());
        std::ranges::fill(destination, std::byte{});
        return false;
    }

private:
    inline static thread_local GcnCompileMemoryScope* active_{};

    SrtReadContext reader_;
    GcnCompileMemoryScope* previous_;
    WorkgroupIds workgroup_ids_;
    std::optional<std::uint64_t> failed_address_;
    std::size_t failed_read_bytes_ = 0;
    std::optional<TessellationWords> tessellation_constants_;
    std::vector<FetchProgram> fetch_programs_;
    std::vector<FlatDependency> flat_dependencies_;
    std::vector<ImageTable> image_tables_;
};

} // namespace armgt
