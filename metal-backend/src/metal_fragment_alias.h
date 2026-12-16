#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace armgt {
struct MetalMslSource;
struct MetalTessellationMslStage;
namespace stage_file {
struct StageRecordHeader;
}

namespace metal {

// Only for trusted translator output with fixed Metal 3.1 safe options and no
// custom macros. Empty means reject. This comparison key contains source bytes,
// not compilable MSL. Never persist it or change the program's real identity.
[[nodiscard]] std::string NormalizeFragmentLocals(std::string_view source,
                                                  std::string_view entry);
[[nodiscard]] bool EquivalentFragmentLocals(std::string_view a, std::string_view b,
                                            std::string_view entry);

enum class FragmentAliasKind : std::uint32_t { Raster = 2, Tessellation = 8 };

// Pipeline creation also runs synchronously. Only opt in from worker loops.
class FragmentAliasWorker {
public:
    FragmentAliasWorker() noexcept : prior_(active_) { active_ = true; }
    FragmentAliasWorker(const FragmentAliasWorker&) = delete;
    FragmentAliasWorker& operator=(const FragmentAliasWorker&) = delete;
    ~FragmentAliasWorker() { active_ = prior_; }
    static bool Active() noexcept { return active_; }

private:
    inline static thread_local bool active_{};
    bool prior_;
};

// A lookup needs the identical live shader object, not just a stage label or
// hash. Raster Build moves the source into a local while retaining its stage.
class FragmentAliasScope {
public:
    FragmentAliasScope(const MetalTessellationMslStage& stage, std::uint32_t outputs, bool dual,
                       FragmentAliasKind kind = FragmentAliasKind::Raster,
                       const MetalMslSource* moved = nullptr) noexcept;
    FragmentAliasScope(const FragmentAliasScope&) = delete;
    FragmentAliasScope& operator=(const FragmentAliasScope&) = delete;
    ~FragmentAliasScope();

private:
    friend class FragmentAliasIndex;
    static thread_local const FragmentAliasScope* current_;
    const FragmentAliasScope* previous_;
    const MetalTessellationMslStage& stage_;
    const MetalMslSource* program_;
    std::uint32_t outputs_;
    bool dual_;
    FragmentAliasKind kind_;
};

// Piggybacks the off-line preparation pass. Stage descriptors remain owned by
// that pass through Publish. Only records in the first stage store are used.
class FragmentAliasBuilder {
public:
    FragmentAliasBuilder() noexcept;
    ~FragmentAliasBuilder();
    void Observe(int fd, std::uint32_t magic, std::uint64_t header_offset,
                 const stage_file::StageRecordHeader& header, const MetalMslSource& program) noexcept;
    // Under the existing preparation lock. Ready must confirm a library was
    // validated or freshly installed during this pass. Returns rows published.
    std::size_t Publish(const std::filesystem::path& cache,
                        const std::function<bool(const std::string&)>& ready,
                        const std::function<bool()>& more) noexcept;

private:
    struct Pending;
    std::unique_ptr<Pending> pending_;
};

// Immutable session index. Open once when enabling prepared libraries, outside
// the cache mutex. Only call Find on an exact prepared-library miss. Empty
// means continue the normal compiler path. Use the returned bytes directly,
// then validate the exact entry and MTLFunctionTypeFragment.
class FragmentAliasIndex {
public:
    [[nodiscard]] static std::shared_ptr<const FragmentAliasIndex>
    Open(const std::filesystem::path& cache) noexcept;
    [[nodiscard]] std::vector<std::uint8_t> Find(const MetalMslSource& program) const noexcept;
    ~FragmentAliasIndex();

private:
    FragmentAliasIndex();
    struct Data;
    std::unique_ptr<Data> data_;
};

} // namespace metal
} // namespace armgt
