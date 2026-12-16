#pragma once

#include "metal_race_warmup.h"

#include <filesystem>
#include <functional>
#include <span>
#include <vector>

namespace armgt::pipeline_catalog {

// This catalog contains only translated stage IDs and render state. A race
// profile additionally associates exact guest guards with a particular event.
// Never infer that two races are identical from a catalog match.
inline constexpr char kFilename[] = "armgt_raster_recipes_v1.bin";
inline constexpr std::size_t kMaxEntries = 32768;

struct Hash {
    std::size_t operator()(const MetalRaceRecipe& recipe) const {
        return recipe.stages.vertex.h1 ^ recipe.stages.fragment.h2 ^ (std::size_t(recipe.depth) << 16) ^
               recipe.colors[0].format ^ (std::size_t(recipe.colors[0].blend) << 32);
    }
};

std::vector<MetalRaceRecipe> Read(const std::filesystem::path& directory);
struct Commit {
    std::size_t added = 0, total = 0;
};
bool Merge(const std::filesystem::path& directory, std::span<const MetalRaceRecipe> additions,
           Commit* committed = nullptr);

struct Progress {
    std::size_t total = 0, ready = 0, skipped = 0;
};
enum class Result { Complete, Interrupted, Capacity, Unavailable };
using Notify = std::function<bool(const Progress&)>;

// Called only by the standalone preparation process. A cancelled pass keeps
// all previously published blocks intact, including partial last blocks.
Result Prepare(id<MTLDevice> device, const std::filesystem::path& directory,
               const std::atomic_bool& stop, const Notify& progress);

// Only background workers ever open or verify a block. Release older
// archives between track segments instead of mapping the full collection.
class Archives {
public:
    Archives(id<MTLDevice> device, const std::filesystem::path& directory,
             std::span<const MetalRaceRecipe> entries);
    ~Archives();
    id<MTLBinaryArchive> Lookup(std::size_t index);
    void Prime(std::string_view encoded, const std::function<bool()>& active);
private:
    id<MTLBinaryArchive> LookupBounded(std::size_t index, std::size_t limit);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace armgt::pipeline_catalog
