#pragma once

#import <Metal/Metal.h>

#include <atomic>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace armgt {

// One replaceable, separately budgeted slot. Only the loading workers read it.
// A plain recipe remains useful if any part of the archive is unavailable.
class MetalRaceArchive {
public:
    explicit MetalRaceArchive(const std::filesystem::path& directory);
    MetalRaceArchive(const std::filesystem::path& file, std::size_t limit) : file_(file), limit_(limit) {}
    bool Enabled() const { return limit_ != 0; }
    // A hint only. Load verifies the caller's key, length and SHA-256 before
    // passing the file to Metal.
    std::string StoredKey() const;
    id<MTLBinaryArchive> Load(id<MTLDevice> device, std::string_view key) const;
    void Save(id<MTLDevice> device, std::string_view key,
              std::span<MTLRenderPipelineDescriptor* const> selected, const std::atomic_bool& stop) const;
    // Installation blocks are resumable only when every requested entry was
    // archived. Never mark a subset as covering the full block.
    bool SaveAll(id<MTLDevice> device, std::string_view key,
                 std::span<MTLRenderPipelineDescriptor* const> selected, const std::atomic_bool& stop) const;

private:
    bool Write(id<MTLDevice> device, std::string_view key,
               std::span<MTLRenderPipelineDescriptor* const> selected, const std::atomic_bool& stop,
               bool require_all) const;
    std::filesystem::path file_;
    std::size_t limit_ = 0;
};

} // namespace armgt
