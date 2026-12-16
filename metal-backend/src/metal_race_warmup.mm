#include "metal_race_warmup.h"
#include "metal_compile_profile.h"
#include "metal_compute_image_lod.h"
#include "metal_msl_library.h"
#include "metal_pipeline_archives.h"
#include "metal_pipeline_catalog.h"
#include "metal_live_catalog.h"
#include "metal_pipeline_schedule.h"
#include "metal_race_archive.h"
#include "metal_raster_selectors.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <pthread/qos.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace armgt {

// Keep the immutable backing storage alive with its verified stage IDs.
// The first live draw can then prove identity without hashing several MB
// of translated code when a new track section becomes visible all at once.
struct MetalPreparedRasterStages {
    MetalRasterStagePair stages;
    MetalShaderWords vertex, fragment;

    bool Matches(const MetalRasterPrograms& programs) const {
        const auto same = [](const MetalShaderWords& saved, std::span<const std::uint32_t> live) {
            return saved.size() == live.size() && (live.empty() || saved.data() == live.data());
        };
        return programs.guest_bindings && bool(stages.vertex.kind_extra & 1u) == programs.flip_vertex_y &&
               same(vertex, programs.vertex) && same(fragment, programs.fragment);
    }
};

static MetalRaceRecipe MakeRecipe(const MetalRasterStagePair& stages, const MetalRasterColorLayout& layout,
                                  MTLPixelFormat depth, MTLPrimitiveTopologyClass topology,
                                  bool stencil, NSUInteger samples) {
    MetalRaceRecipe result{stages, {}, std::uint32_t(depth), std::uint32_t(topology),
                           std::uint32_t(stencil), std::uint32_t(samples)};
    for (std::size_t i = 0; i < layout.size(); ++i) {
        const auto& [format, state] = layout[i];
        result.colors[i] = {std::uint32_t(format), state.blend, state.info, state.write_mask};
    }
    return result;
}

MetalRaceRecipe MetalRaceRecipe::From(const MetalRasterPrograms& programs, const MetalRasterColorLayout& layout,
                                      MTLPixelFormat depth, MTLPrimitiveTopologyClass topology,
                                      bool stencil, NSUInteger samples, const MetalVerifiedRasterPrograms* verified) {
    const auto* prepared = verified ? verified->prepared_stages.get() : nullptr;
    const auto stages = prepared && prepared->Matches(programs) ? prepared->stages : IdentifyRasterStages(programs);
    return MakeRecipe(stages, layout, depth, topology, stencil, samples);
}

const MetalRasterStagePair* MetalRasterReplayCache::Peek(std::size_t canonical, bool flip) const {
    if (slots_.empty()) return nullptr;
    const auto& slot = slots_[(canonical * 2 + unsigned(flip)) % kSlots];
    return slot.canonical == canonical ? &slot.recipe.stages : nullptr;
}

const MetalRaceRecipe* MetalRasterReplayCache::Lookup(
    std::size_t canonical, std::uint64_t publication, const MetalRasterPrograms& programs,
    const MetalRasterColorLayout& layout, MTLPixelFormat depth, MTLPrimitiveTopologyClass topology,
    bool stencil, NSUInteger samples, const MetalVerifiedRasterPrograms* verified) {
    if (!programs.guest_bindings || programs.vertex.empty()) return nullptr;
    if (slots_.empty()) slots_.resize(kSlots);
    // The flip is part of the persisted vertex ID. Never reuse that ID for
    // the opposite orientation. A collision simply repopulates the slot.
    auto& slot = slots_[(canonical * 2 + unsigned(programs.flip_vertex_y)) % kSlots];
    if (slot.canonical != canonical) {
        slot.recipe = MetalRaceRecipe::From(programs, layout, depth, topology, stencil, samples, verified);
        slot.canonical = canonical;
    } else {
        const auto recipe = MakeRecipe(slot.recipe.stages, layout, depth, topology, stencil, samples);
        if (slot.publication == publication && slot.recipe == recipe) return nullptr;
        slot.recipe = recipe;
    }
    slot.publication = publication;
    return &slot.recipe;
}

std::optional<MetalRasterPipeline> MetalRaceRecipe::Replay(id<MTLDevice> device, MetalFunctionCache& functions,
                                                           std::string& error, MetalPipelineArchives* archives,
                                                           MTLRenderPipelineDescriptor* __strong* captured) const {
    if (stencil > 1) return std::nullopt;
    MetalRasterColorLayout layout{};
    for (std::size_t i = 0; i < colors.size(); ++i) {
        const auto& [format, blend, info, mask] = colors[i];
        layout[i] = {MTLPixelFormat(format), {blend, info, mask}};
    }
    return MetalRasterPipeline::Replay(device, stages, layout, error, MTLPixelFormat(depth),
                                       MTLPrimitiveTopologyClass(topology), stencil, functions, samples, archives, captured);
}

namespace {

using namespace std::chrono_literals;
using Recipe = MetalRaceRecipe;
bool ContinuousRequested() {
    const auto* value = std::getenv("ARMGT_CONTINUOUS_PREWARM");
    return value && std::string_view(value) == "1";
}

bool LearnRequested() {
    const auto* value = std::getenv("ARMGT_LEARN_PIPELINES");
    return value && std::string_view(value) == "1";
}

static_assert(std::is_trivially_copyable_v<Recipe> && sizeof(Recipe) == 192);

struct PlanEntry {
    Recipe recipe;
    MetalRecordedRasterProgram program;
    std::uint32_t demand = 0;
    std::uint32_t reserved = 0;
};
static_assert(std::is_trivially_copyable_v<PlanEntry> && sizeof(PlanEntry) == 552);

std::optional<MetalRecordedRasterProgram> RecordProgram(const MetalVerifiedRasterPrograms& verified,
                                                       const MetalGraphicsState& state) {
    MetalRecordedRasterProgram out;
    const auto record = [](const MetalVerifiedShaderProgram& in, MetalRecordedRasterProgram::Stage& stage) {
        if (!in.orb_hash || in.disk_specialization == decltype(in.disk_specialization){}) return false;
        stage = {*in.orb_hash, in.resources1, in.resources2, in.disk_specialization};
        return true;
    };
    if (!record(verified.vertex.program, out.vertex) ||
        (verified.fragment && !record(verified.fragment->program, out.fragment))) return std::nullopt;
    out.context = state.shaders;
    // The shader compiler uses target presence, never the address.
    for (auto& base : out.context.color_base) base = base != 0;
    out.color_target_mask = state.color_target_mask;
    out.color_export = state.color_export;
    return out;
}

MetalRasterStagePair RestoredStages(const MetalVerifiedRasterPrograms& verified, const MetalRasterStagePair& expected) {
    if (!verified.vertex.srt) return {};
    std::span<const std::uint32_t> ps;
    if (verified.fragment) ps = verified.fragment->program.spirv.Get();
    return IdentifyRasterStages({verified.vertex.program.spirv.Get(), ps, true,
                                 bool(expected.vertex.kind_extra & 1u)});
}

using RecipeHash = pipeline_catalog::Hash;

// Native-endian, local to this exact renderer, game, OS, output and race configuration.
// No resource pointers, guest binaries or shader sources are stored in the profile.
struct Header {
    std::array<char, 8> version{'A','G','T','R','P','S','O','2'};
    std::array<char, 64> key{};
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
};
static_assert(sizeof(Header) == 104);

std::vector<PlanEntry> ReadPlan(const std::filesystem::path& path, const std::string& key) {
    std::vector<PlanEntry> plan;
    int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return plan;
    struct stat status{};
    Header header;
    if (fstat(fd, &status) == 0 && S_ISREG(status.st_mode) && status.st_uid == geteuid() &&
        status.st_size > sizeof(Header) && status.st_size <= sizeof(Header) + MetalRaceWarmup::kMaxPlan * sizeof(PlanEntry) &&
        (status.st_size - sizeof(Header)) % sizeof(PlanEntry) == 0 &&
        read(fd, &header, sizeof(header)) == sizeof(header) && header.version == Header{}.version &&
        std::equal(key.begin(), key.end(), header.key.begin())) {
        const auto bytes = status.st_size - sizeof(Header);
        plan.resize(bytes / sizeof(PlanEntry));
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest;
        if (read(fd, plan.data(), bytes) != bytes ||
            !CC_SHA256(plan.data(), static_cast<CC_LONG>(bytes), digest.data()) || digest != header.digest) {
            plan.clear();
        }
    }
    close(fd);
    return plan;
}

bool WritePlan(const std::filesystem::path& path, const std::string& key, const std::vector<PlanEntry>& plan) {
    if (plan.empty() || plan.size() > MetalRaceWarmup::kMaxPlan) return false;
    auto tmp = path.string() + ".XXXXXX";
    const int fd = mkstemp(tmp.data());
    if (fd < 0) return false;
    Header header;
    std::copy(key.begin(), key.end(), header.key.begin());
    const auto bytes = plan.size() * sizeof(PlanEntry);
    CC_SHA256(plan.data(), static_cast<CC_LONG>(bytes), header.digest.data());
    const bool success = write(fd, &header, sizeof(header)) == sizeof(header) &&
                         write(fd, plan.data(), bytes) == bytes && fsync(fd) == 0;
    if (close(fd) == 0 && success && rename(tmp.c_str(), path.c_str()) == 0) return true;
    unlink(tmp.c_str());
    return false;
}

enum Phase : unsigned { Menu, LoadingRace, Grid, Countdown, Racing, Complete };
constexpr std::array<std::string_view, 6> kPhases{"menu", "loading", "grid", "countdown", "racing", "complete"};
enum Section : unsigned { BeforeStart, Opening, Middle, Late, Unused };

Phase ReadMarker(const std::filesystem::path& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return Menu;
    struct stat status{};
    char buf[32];
    const auto n = fstat(fd, &status) == 0 && S_ISREG(status.st_mode) && status.st_uid == geteuid()
                       ? read(fd, buf, sizeof(buf)) : -1;
    close(fd);
    if (n <= 0) return Menu;
    const std::string_view text(buf, n - (buf[n - 1] == '\n'));
    for (unsigned i = LoadingRace; i <= Complete; ++i) {
        if (text == kPhases[i]) return static_cast<Phase>(i);
    }
    return Menu;
}

} // namespace

struct MetalRaceObservation {
    Recipe recipe;
    MTLRenderPipelineDescriptor* descriptor = nil;
    std::shared_ptr<RasterSelectorProofs> prepared_proofs;
    std::atomic_uint first{Unused};
    std::atomic_uint64_t draws{0};
    std::uint64_t build_ns = 0;
    Phase built = Menu;
    std::atomic_bool from_plan{false};
    // Only the render thread updates these, with the lock on first use
    // and when a more frequently deferred specialization is encountered.
    std::unique_ptr<MetalRecordedRasterProgram> program;
    std::uint32_t demand = 0;
    std::uint32_t transition_demand = 0;
    std::uint32_t catalog_order = 0;
    bool recorded = false;
    std::atomic_bool proposed{false};
    std::atomic_bool used_restored{false};
    bool from_current = false;
    bool from_catalog = false;
};

RasterSelectorProofs& MetalRasterPipeline::SelectorProofs(RasterSelectorProofs& fallback) const {
    return race_prepared_ && race_use_ && race_use_->prepared_proofs ? *race_use_->prepared_proofs : fallback;
}

struct MetalRaceWarmup::Impl {
    id<MTLDevice> device;
    const std::atomic_uint& active_compiles;
    const MetalRasterProgramRestore restore;
    const MetalFragmentTransition transition;
    const std::filesystem::path directory, marker;
    const std::string mode, key;
    const std::filesystem::path profile = directory / ("armgt-race-" + key + ".bin");
    const bool replay = mode == "replay" || mode == "auto";
    const bool learning = mode == "record" || mode == "auto";
    const bool current_load = mode != "record" && mode != "learn" && restore && transition;
    const bool continuous = current_load && ContinuousRequested();
    const bool collect = continuous || learning || mode == "learn";
    // Encoded is the single producer. Publish immutable values, never the
    // live observation table, to the checkpoint thread.
    static constexpr unsigned kTracked = 8192;
    const std::unique_ptr<Recipe[]> encoded = collect ? std::make_unique<Recipe[]>(kTracked) : nullptr;
    std::atomic_uint catalog_count{0};
    std::condition_variable checkpoint;
    unsigned committed_prefix = 0;
    std::size_t added = 0, total = 0;
    const std::vector<Recipe> catalog = continuous ? pipeline_catalog::Read(directory) : std::vector<Recipe>{};
    std::unordered_map<Recipe, std::size_t, RecipeHash> catalog_index;
    metal::LiveCatalog<Recipe, RecipeHash, pipeline_catalog::Archives> live_archives{
        std::getenv("ARMGT_LIVE_CATALOG_ARCHIVE"), mode, catalog, catalog_index};
    std::unique_ptr<metal::ArchiveShapes> archive_shapes;
    std::atomic<const metal::ArchiveShapes*> published_shapes{};
    std::vector<bool> requested;
    std::deque<std::size_t> upcoming;
    std::deque<std::size_t> forecast_order;
    unsigned forecast_resident = 0, forecast_retired = 0;
    std::atomic_uint catalog_taken{0};
    static constexpr std::size_t kAhead = 96;
    // Demand workers can fetch exact matches. Keep speculative neighbors
    // close when those workers already have visible work to finish.
    const bool short_forecast = [] {
        const auto* priority = std::getenv("ARMGT_RASTER_SHORT_JOBS");
        const auto* catalog = std::getenv("ARMGT_LIVE_CATALOG_ARCHIVE");
        return priority && std::string_view(priority) == "3" && catalog && std::string_view(catalog) == "1";
    }();
    static constexpr std::size_t kAheadReady = kMaxReady - kMaxPlan - 128;
    const MetalRaceArchive archive{directory};
    const bool capture = learning && archive.Enabled();
    std::atomic_uint archive_hits{0};
    unsigned descriptors = 0;
    std::atomic<Phase> phase{Menu};
    std::atomic<unsigned> section{BeforeStart};
    std::atomic_bool stopping{false};
    std::atomic_uint available{0};
    std::atomic_uint64_t publication{0};
    MetalRasterReplayCache live_lookups;
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<PlanEntry> proposals;
    unsigned offered = 0;
    bool accepting = true;
    std::unordered_map<Recipe, std::shared_ptr<MetalRaceObservation>, RecipeHash> uses;
    std::unordered_map<Recipe, MetalRasterPipeline, RecipeHash> ready;
    std::vector<MetalVerifiedRasterPrograms> restored;
    std::atomic_bool has_restored{false};
    std::atomic_uint merged{0};
    unsigned builds[Complete + 1]{}, taken = 0, dropped = 0;
    std::thread watcher, worker;

    Impl(id<MTLDevice> dev, const std::atomic_uint& active, std::filesystem::path dir,
         const char* file, const char* option, const char* fingerprint, MetalRasterProgramRestore lookup,
         MetalFragmentTransition predict)
        : device(dev), active_compiles(active), restore(lookup), transition(predict), directory(std::move(dir)), marker(file),
          mode(option), key(fingerprint) {
        requested.resize(catalog.size());
        for (std::size_t i = 0; i < catalog.size(); ++i) catalog_index.try_emplace(catalog[i], i);
        // An ordinary interactive launch starts with the same menus. A
        // marked race instead takes its first hints from the track loading.
        if (marker.empty()) EnqueueAhead(0);
    }

    // Called once per first actual use, never for a speculative build.
    // A hit predicts order, not identity. Take still requires the complete
    // current recipe, and ordinary guest validation remains authoritative.
    void EnqueueAhead(std::size_t start) {
        const bool busy = short_forecast && start && active_compiles.load(std::memory_order_relaxed);
        const auto limit = std::min(start + (busy ? 8u : kAhead), catalog.size());
        bool queued = false;
        for (auto i = start; i < limit && upcoming.size() < 1024; ++i) {
            if (requested[i]) continue;
            requested[i] = true;
            upcoming.push_back(i);
            queued = true;
        }
        if (queued) wake.notify_all();
    }

    void Follow(const Recipe& recipe) {
        if (catalog.empty() || !CanPrepare()) return;
        auto it = catalog_index.find(recipe);
        if (it == catalog_index.end()) return;
        std::lock_guard lock(mutex);
        EnqueueAhead(it->second + 1);
    }

    // Keep room for a later section or another circuit in the same game
    // session. Only unused, order-based predictions may be retired. Never
    // evict the event plan, a live transition or a pipeline already taken.
    decltype(ready)::node_type RetireForecast() {
        while (!forecast_order.empty()) {
            const auto idx = forecast_order.front();
            forecast_order.pop_front();
            auto it = ready.find(catalog[idx]);
            if (it == ready.end() || !it->second.race_use_->from_catalog) continue;
            --forecast_resident;
            ++forecast_retired;
            return ready.extract(it);
        }
        return {};
    }

    ~Impl() {
        {
            std::lock_guard lock(mutex);
            stopping.store(true);
        }
        wake.notify_all();
        checkpoint.notify_one();
        if (watcher.joinable()) watcher.join();
        if (worker.joinable()) worker.join();
        if (collect && (marker.empty() || catalog_count.load())) SaveCatalog(true);
    }

    void CheckpointLoop() {
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        std::unique_lock lock(mutex);
        // Separate from the prediction worker's condition variable. A
        // periodic save must not consume a notification for a new hint.
        while (!checkpoint.wait_for(lock, 3s, [this] { return stopping.load(); })) {
            lock.unlock();
            SaveCatalog(false);
            lock.lock();
        }
    }

    void SaveCatalog(bool final) noexcept {
        const auto count = catalog_count.load(std::memory_order_acquire);
        if (!final && committed_prefix == count) return;
        std::size_t eligible = committed_prefix;
        bool saved = false;
        try {
            // Retry a stage that was not on disk at the last checkpoint.
            // A successful merge of duplicates also confirms the prefix.
            std::vector<Recipe> recipes;
            recipes.reserve(count - committed_prefix);
            for (unsigned i = committed_prefix; i < count; ++i)
                if (RasterStagesOnDisk(encoded[i].stages)) recipes.push_back(encoded[i]);
            eligible += recipes.size();
            if (recipes.empty()) {
                if (!committed_prefix) total = pipeline_catalog::Read(directory).size();
                saved = eligible == count;
            } else {
                pipeline_catalog::Commit commit;
                if ((saved = pipeline_catalog::Merge(directory, recipes, &commit))) {
                    total = commit.total;
                    added += commit.added;
                    if (eligible == count) committed_prefix = count;
                }
            }
        } catch (...) {
            saved = false;
        }
        std::fprintf(stderr, "[armgt-catalog] encoded=%u eligible=%zu saved=%d added=%zu total=%zu final=%d full=%d\n",
                     count, eligible, int(saved), added, total, int(final), int(total == pipeline_catalog::kMaxEntries));
    }

    bool IsLoading() const {
        const auto p = phase.load(std::memory_order_relaxed);
        return (p == LoadingRace || p == Grid) && !stopping.load(std::memory_order_relaxed);
    }

    bool CanPrepare() const {
        if (!continuous) return IsLoading();
        const auto p = phase.load(std::memory_order_relaxed);
        return p >= LoadingRace && p < Complete && !stopping.load(std::memory_order_relaxed);
    }

    // Only the watcher starts this thread. Independent functions avoid waiting on
    // a speculative compiler from a live miss. Never hold the ready lock over Metal.
    void Prepare() {
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        const auto started = std::chrono::steady_clock::now();
        // The large batch of grid shaders often arrives more than 25 s
        // after loading starts. The countdown marker is authoritative.
        const auto deadline = continuous ? std::chrono::steady_clock::time_point::max() : started + 45s;
        const auto plan = replay ? ReadPlan(profile, key) : std::vector<PlanEntry>{};
        auto source = plan.empty() ? nil : archive.Load(device, key);
        MetalPipelineArchives archives(source);
        pipeline_catalog::Archives blocks(device, directory, catalog);
        std::atomic_uint block_hits{}, block_misses{};
        MetalFunctionCache isolated;
        isolated.UsePrecompiledLibraries(directory);
        const auto proofs = std::make_shared<RasterSelectorProofs>();
        struct Stats {
            std::atomic_uint checked{}, built{}, stale{}, existing{}, late{};
        } history, current, ahead;
        std::atomic_uint total{};
        std::size_t next = 0, restored_bytes = 0;
        unsigned recovered = 0, missed = 0, over_budget = 0;
        constexpr std::size_t max_program_bytes = 128u * 1024 * 1024;
        // MetalShaderWords interns equal modules. Keep each allocation alive
        // until both workers finish, and charge shared storage only once.
        std::unordered_map<const std::uint32_t*, MetalShaderWords> charged;
        std::unordered_set<Recipe, RecipeHash> scheduled;
        std::vector<MetalRecordedRasterProgram> seen;
        const auto active = [&] {
            return CanPrepare() && (continuous || total.load(std::memory_order_relaxed) < kMaxReady) &&
                   std::chrono::steady_clock::now() < deadline;
        };
        // Claim recipes and publish complete results under the lock. Never
        // hold it over stage I/O, PSO creation or shader analysis.
        const auto prepare = [&](PlanEntry entry, bool predict, Stats& stats) {
            auto& recipe = entry.recipe;
            auto& program = entry.program;
            std::optional<MetalVerifiedRasterPrograms> candidate;
            if (predict) {
                const auto alternate = transition(program.fragment);
                if (!alternate) return;
                program.fragment = *alternate;
                candidate = restore(program);
                if (!candidate) {
                    std::lock_guard lock(mutex);
                    ++missed;
                    return;
                }
                // The live vertex stage and layout stay fixed. Only the exact
                // independently compiled fragment variant can supply this key.
                const auto stages = RestoredStages(*candidate, recipe.stages);
                if (stages.vertex != recipe.stages.vertex || stages.fragment == recipe.stages.fragment ||
                    !stages.fragment.words) return;
                recipe.stages = stages;
            }
            const auto bytes = (std::size_t(recipe.stages.vertex.words) + recipe.stages.fragment.words) * 4;
            const auto needs_program = [&] {
                return restore && program.vertex != MetalRecordedRasterProgram::Stage{} &&
                       bytes <= max_program_bytes &&
                       std::find(seen.begin(), seen.end(), program) == seen.end();
            };
            const bool forecast = &stats == &ahead;
            bool retrieve;
            std::optional<MetalRasterPipeline> cached;
            {
                std::lock_guard lock(mutex);
                // A stage-only forecast has no guest guards. It must not
                // suppress a later opportunity to restore a live program.
                // requested[] already deduplicates all order-based hints.
                if (uses.contains(recipe) ||
                    (forecast ? scheduled.contains(recipe) : !scheduled.insert(recipe).second)) {
                    ++stats.existing;
                    return;
                }
                retrieve = needs_program();
                if (auto it = ready.find(recipe); it != ready.end()) {
                    if (!retrieve || !it->second.race_use_->from_catalog) {
                        ++stats.existing;
                        return;
                    }
                    cached = it->second;
                }
            }
            if (!active()) return;
            std::string error;
            const auto begin = CompileProfileNowNs();
            MTLRenderPipelineDescriptor* descriptor = nil;
            // An event-specific archive gets first choice for its own plan.
            // The general catalog also serves new tracks and manual launches.
            id<MTLBinaryArchive> block = nil;
            if (!cached && !catalog.empty() && (!source || predict || forecast)) {
                if (auto it = catalog_index.find(recipe); it != catalog_index.end())
                    block = blocks.Lookup(it->second);
            }
            std::optional<MetalPipelineArchives> local;
            if (block) local.emplace(block);
            if (cached) descriptor = cached->race_use_->descriptor;
            auto result = cached ? std::move(cached) : recipe.Replay(
                device, isolated, error, local ? &*local : source ? &archives : nullptr,
                capture ? &descriptor : nullptr);
            if (local) {
                block_hits += static_cast<unsigned>(local->Hits());
                block_misses += static_cast<unsigned>(local->Misses());
            }
            if (!result) {
                ++stats.stale;
                return;
            }
            // A pipeline alone cannot make a late specialization selectable.
            // Verify its translated words separately from its cached guards.
            if (!retrieve) {
                candidate.reset();
            } else if (!predict && active()) {
                candidate = restore(program);
                if (candidate && RestoredStages(*candidate, recipe.stages) != recipe.stages) candidate.reset();
                if (!candidate) {
                    std::lock_guard lock(mutex);
                    ++missed;
                }
            }
            auto observation = std::make_shared<MetalRaceObservation>();
            if (candidate) {
                if (!active()) return;
                // Replaying the PSO skips the normal async worker. Do its CPU
                // analysis before publishing the stages too. The live draw
                // still checks bindings and looks up proofs by exact code.
                (void)GraphicsImageSampleUsage(candidate->vertex);
                if (candidate->fragment) (void)GraphicsImageSampleUsage(*candidate->fragment);
                (void)ProveRasterCubeSelectors(*candidate, *result, *proofs);
                candidate->prepared_stages = std::make_shared<MetalPreparedRasterStages>(
                    recipe.stages, candidate->vertex.program.spirv,
                    candidate->fragment ? candidate->fragment->program.spirv : MetalShaderWords{});
            }
            observation->prepared_proofs = proofs;
            observation->descriptor = descriptor;
            observation->recipe = recipe;
            observation->transition_demand = entry.demand;
            observation->build_ns = CompileProfileNowNs() - begin;
            observation->built = continuous ? phase.load() : LoadingRace;
            observation->from_current = predict;
            observation->from_catalog = forecast;
            result->race_use_ = std::move(observation);
            result->race_prepared_ = true;
            // Destroy any retired Metal resources after dropping the lock.
            decltype(ready)::node_type retired;
            std::lock_guard lock(mutex);
            if (!active() || uses.contains(recipe) || (forecast && scheduled.contains(recipe))) {
                ++stats.late;
                return;
            }
            const auto prior = ready.find(recipe);
            if (prior != ready.end() && (forecast || !prior->second.race_use_->from_catalog)) {
                ++stats.existing;
                return;
            }
            const bool replace_oldest = prior == ready.end() && (ready.size() >= kMaxReady ||
                (forecast && (forecast_resident >= kAheadReady || ready.size() >= kMaxReady - kAhead)));
            if (replace_oldest && !forecast_resident) {
                ++stats.late;
                return;
            }
            // Concurrent layouts may finish with the same stages. Publish
            // only one copy and recheck the byte budget at the commit point.
            if (candidate && needs_program()) {
                const auto& vs = candidate->prepared_stages->vertex;
                const auto& ps = candidate->prepared_stages->fragment;
                const auto extra = [&](const MetalShaderWords& words) {
                    if (words.empty() || charged.contains(words.data())) return std::size_t{};
                    return words.size() * sizeof(std::uint32_t);
                };
                const auto added = extra(vs) + (ps.data() == vs.data() ? 0 : extra(ps));
                if (added > max_program_bytes - restored_bytes) {
                    // A partial prediction would move shader analysis back
                    // onto the render thread at first use. Fall back normally.
                    ++over_budget;
                    return;
                }
                charged.try_emplace(vs.data(), vs);
                if (!ps.empty()) charged.try_emplace(ps.data(), ps);
                seen.push_back(program);
                restored_bytes += added;
                candidate->restored_from_load = true;
                restored.push_back(std::move(*candidate));
                if (restored.size() >= 16 || phase.load() >= Grid)
                    has_restored.store(true, std::memory_order_release);
                ++recovered;
            }
            if (prior != ready.end()) {
                --forecast_resident;
                retired = ready.extract(prior);
            } else if (replace_oldest) {
                retired = RetireForecast();
                if (!retired) {
                    ++stats.late;
                    return;
                }
            }
            ready.emplace(recipe, std::move(*result));
            publication.fetch_add(1, std::memory_order_release);
            if (forecast) {
                ++forecast_resident;
                forecast_order.push_back(catalog_index.at(recipe));
            }
            available.store(static_cast<unsigned>(ready.size()), std::memory_order_release);
            ++stats.built;
            if (++total == kMaxReady) wake.notify_all();
        };
        std::atomic<std::int64_t> history_ms{};
        const auto run = [&] {
            pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            bool prefer_current = false;
            while (active()) {
                PlanEntry entry{};
                bool predict = false, forecast = false;
                {
                    std::unique_lock lock(mutex);
                    if (continuous && ready.size() >= kMaxReady && !forecast_resident) {
                        wake.wait(lock, [&] { return ready.size() < kMaxReady || forecast_resident || !active(); });
                        if (!active()) break;
                    }
                    const auto can_follow = [&] {
                        return !upcoming.empty() && (forecast_resident || ready.size() < kMaxReady - kAhead);
                    };
                    if (next == plan.size() && proposals.empty() && !can_follow()) {
                        if (!restored.empty()) has_restored.store(true, std::memory_order_release);
                        if (!current_load) break;
                        const auto changed = [&] { return !proposals.empty() || can_follow() || !active(); };
                        if (continuous) wake.wait(lock, changed);
                        else wake.wait_until(lock, deadline, changed);
                        if (!active() || (proposals.empty() && !can_follow())) break;
                    }
                    forecast = next == plan.size() && proposals.empty();
                    predict = !forecast && (next == plan.size() || (prefer_current && !proposals.empty()));
                    if (forecast) {
                        entry.recipe = catalog[upcoming.front()];
                        upcoming.pop_front();
                    } else if (predict) {
                        entry = proposals.front();
                        proposals.pop_front();
                    } else {
                        entry = plan[next++];
                    }
                    prefer_current = !predict;
                }
                // Let live work start first without starving prewarm when
                // new materials arrive continuously during loading.
                if ((phase.load(std::memory_order_relaxed) == LoadingRace || continuous) &&
                    active_compiles.load(std::memory_order_relaxed)) std::this_thread::sleep_for(2ms);
                if (!active()) break;
                auto& stats = forecast ? ahead : predict ? current : history;
                ++stats.checked;
                @autoreleasepool {
                    try {
                        prepare(entry, predict, stats);
                    } catch (...) {
                        ++stats.stale;
                    }
                }
                if (!predict && !forecast) {
                    const auto elapsed = std::chrono::steady_clock::now() - started;
                    history_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count());
                }
            }
        };
        // Both workers share the isolated function cache. A long fragment
        // translation must not hold up the whole grid queue.
        std::jthread helper;
        if (current_load || plan.size() > 1) helper = std::jthread([&] {
            @autoreleasepool {
                // A recorded event plan owns both workers. A marked cold
                // load can briefly use one for previously costly blocks.
                if (continuous && !marker.empty() && plan.empty()) {
                    const auto* hints = std::getenv("ARMGT_ARCHIVE_PRIME");
                    auto* cache = live_archives.PublishedBlocks();
                    if (hints && *hints && cache) {
                        try {
                            cache->Prime(hints, [&] {
                                return phase.load(std::memory_order_relaxed) == LoadingRace && active() &&
                                       std::chrono::steady_clock::now() < started + 4s;
                            });
                        } catch (...) {
                            // Optional hints must never suppress ordinary prewarm.
                        }
                    }
                }
                run();
            }
        });
        run();
        if (helper.joinable()) helper.join();
        if (!catalog.empty())
            std::fprintf(stderr, "[armgt-race] catalog entries=%zu checked=%u prepared=%u taken=%u stale=%u "
                         "existing=%u late=%u archive_hits=%u archive_misses=%u retired=%u\n",
                         catalog.size(), ahead.checked.load(), ahead.built.load(), catalog_taken.load(),
                         ahead.stale.load(), ahead.existing.load(), ahead.late.load(),
                         block_hits.load(), block_misses.load(), forecast_retired);
        if (archive.Enabled()) {
            archive_hits.store(static_cast<unsigned>(archives.Hits()));
            std::fprintf(stderr, "[armgt-race] archive loaded=%d hits=%zu misses=%zu\n",
                         int(source != nil), archives.Hits(), archives.Misses());
        }
        {
            std::lock_guard lock(mutex);
            accepting = false;
            if (!restored.empty()) has_restored.store(true, std::memory_order_release);
        }
        std::fprintf(stderr, "[armgt-race] replay selected=%zu prepared=%u stale=%u existing=%u late=%u ms=%lld checked=%u\n",
                     plan.size(), history.built.load(), history.stale.load(), history.existing.load(), history.late.load(),
                     static_cast<long long>(history_ms.load()), history.checked.load());
        std::fprintf(stderr, "[armgt-race] current offered=%u checked=%u prepared=%u stale=%u late=%u existing=%u\n",
                     offered, current.checked.load(), current.built.load(), current.stale.load(), current.late.load(),
                     current.existing.load());
        std::fprintf(stderr, "[armgt-race] programs restored=%u missing=%u bytes=%zu over_budget=%u\n",
                     recovered, missed, restored_bytes, over_budget);
    }

    void Finish() {
        struct Entry {
            std::uint64_t score;
            Recipe recipe;
            const MetalRaceObservation* use;
            unsigned part;
            std::uint64_t draws;
            bool prioritized = false;
        };
        std::array<std::vector<Entry>, Unused> buckets;
        std::array<unsigned, Unused> used{}, hits{}, selected{};
        unsigned during_load = 0, after_go = 0, restored_hits = 0, current_hits = 0;
        // The Complete marker stops new observations. Copy first so storage I/O
        // and sorting cannot block any late live pipeline creation.
        decltype(uses) snapshot;
        {
            std::lock_guard lock(mutex);
            snapshot = uses;
            std::fprintf(stderr,
                         "[armgt-race] live-builds menu=%u loading=%u grid=%u countdown=%u racing=%u "
                         "taken=%u unused=%zu dropped=%u\n",
                         builds[Menu], builds[LoadingRace], builds[Grid], builds[Countdown], builds[Racing],
                         taken, ready.size(), dropped);
        }
        for (const auto& [recipe, use] : snapshot) {
            const auto part = use->first.load(std::memory_order_relaxed);
            if (part >= Unused) continue;
            ++used[part];
            if (use->from_plan) ++hits[part];
            if (use->from_current && use->from_plan) ++current_hits;
            if (use->used_restored) ++restored_hits;
            if (use->built == LoadingRace || use->built == Grid) ++during_load;
            if (use->built == Racing) ++after_go;
            if (!RasterStagesOnDisk(recipe.stages)) continue;
            const auto draws = use->draws.load();
            const auto cost = std::min<std::uint64_t>(use->build_ns / 1000, 1000000);
            const auto score = (cost + 1000) * (std::min<std::uint64_t>(draws, 4096) + 16);
            buckets[part].push_back({score, recipe, use.get(), part, draws});
        }
        std::vector<Entry*> transitions, frequent;
        for (auto& bucket : buckets) {
            std::sort(bucket.begin(), bucket.end(), [](const auto& a, const auto& b) {
                if (a.score != b.score) return a.score > b.score;
                return std::memcmp(&a.recipe, &b.recipe, sizeof(Recipe)) < 0;
            });
            for (auto& entry : bucket) {
                if (entry.use->transition_demand >= 4) transitions.push_back(&entry);
                if (entry.part != BeforeStart) frequent.push_back(&entry);
            }
        }
        // A material may have incurred few misses on a warm machine. Keep
        // its full draw count so a whole road surface can outrank a short
        // sequence of expensive variants when the driver cache is cold.
        std::sort(frequent.begin(), frequent.end(), [](const auto* a, const auto* b) {
            if (a->draws != b->draws) return a->draws > b->draws;
            if (a->use->transition_demand != b->use->transition_demand)
                return a->use->transition_demand > b->use->transition_demand;
            return std::memcmp(&a->recipe, &b->recipe, sizeof(Recipe)) < 0;
        });
        // A brief transition can lose most of the scene and still have few
        // successful draws. Rank these by actual repeated misses, not compile
        // time. Keep a separate quota for the rest of the race.
        std::sort(transitions.begin(), transitions.end(), [](const auto* a, const auto* b) {
            if (a->use->transition_demand != b->use->transition_demand)
                return a->use->transition_demand > b->use->transition_demand;
            if (a->score != b->score) return a->score > b->score;
            return std::memcmp(&a->recipe, &b->recipe, sizeof(Recipe)) < 0;
        });
        std::vector<PlanEntry> plan;
        unsigned with_program = 0;
        const auto append = [&](const Entry& entry) {
            PlanEntry item{entry.recipe, {}, entry.use->transition_demand};
            if (entry.use->program) {
                item.program = *entry.use->program;
                ++with_program;
            }
            plan.push_back(item);
            ++selected[entry.part];
        };
        // Loading can end before the workers reach the second half of a
        // plan. Alternate high use and repeated misses from the first two
        // entries. Reserve at least a quarter of the section budget for
        // the round robin across prestart, opening, middle and late.
        const auto take = [&](const auto& ranked, std::size_t& cursor) {
            while (cursor < ranked.size()) {
                auto& entry = *ranked[cursor++];
                if (entry.prioritized) continue;
                entry.prioritized = true;
                append(entry);
                return true;
            }
            return false;
        };
        constexpr auto use_budget = kSectionBudget * 3 / 4;
        std::size_t usage = 0, debt = 0, by_usage = 0, prioritized = 0;
        for (std::size_t i = 0; i < std::max(use_budget, kTransitionBudget); ++i) {
            if (i < use_budget && take(frequent, usage)) ++by_usage;
            if (i < kTransitionBudget && take(transitions, debt)) ++prioritized;
        }
        std::array<std::size_t, Unused> next{};
        while (plan.size() < kMaxPlan) {
            const auto before = plan.size();
            for (unsigned i = 0; i < Unused && plan.size() < kMaxPlan; ++i) {
                auto& n = next[i];
                while (n < buckets[i].size() && buckets[i][n].prioritized) ++n;
                if (n < buckets[i].size()) append(buckets[i][n++]);
            }
            if (before == plan.size()) break;
        }
        constexpr const char* labels[] = {"prestart", "opening", "middle", "late"};
        for (unsigned i = 0; i < Unused; ++i) {
            std::fprintf(stderr, "[armgt-race] first=%s encoded=%u hits=%u persisted=%zu selected=%u\n",
                         labels[i], used[i], hits[i], buckets[i].size(), selected[i]);
        }
        std::fprintf(stderr, "[armgt-race] transitions=%zu candidates=%zu records=%u merged=%u "
                     "restored-used=%u current-used=%u frequent=%zu\n",
                     prioritized, transitions.size(), with_program, merged.load(), restored_hits, current_hits, by_usage);
        const bool saved = learning && WritePlan(profile, key, plan);
        if (saved && capture) {
            std::vector<MTLRenderPipelineDescriptor*> selected;
            selected.reserve(plan.size());
            for (const auto& entry : plan) {
                if (auto descriptor = snapshot.at(entry.recipe)->descriptor) selected.push_back(descriptor);
            }
            // Only observations admitted to the completed plan are serialized.
            // The archive stores Metal's native functions, never our live state.
            for (auto& [recipe, use] : snapshot) use->descriptor = nil;
            archive.Save(device, key, selected, stopping);
        }
        std::fprintf(stderr, "[armgt-race] complete load-built-used=%u race-built-used=%u plan=%zu saved=%d\n",
                     during_load, after_go, plan.size(), int(saved));
    }

    void Watch() {
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        std::chrono::steady_clock::time_point start;
        while (!stopping.load()) {
            const auto current = phase.load();
            auto next = ReadMarker(marker);
            if (current == Racing) {
                const auto elapsed = std::chrono::steady_clock::now() - start;
                section.store(elapsed < 35s ? Opening : (elapsed < 100s ? Middle : Late), std::memory_order_relaxed);
            }
            if (next == current + 1 || (current == LoadingRace && next == Countdown)) {
                if (next == Racing) {
                    start = std::chrono::steady_clock::now();
                    section.store(Opening);
                }
                {
                    // A continuous worker can be asleep with no timeout.
                    // Publish under its wait lock to avoid a lost stop wakeup.
                    std::lock_guard lock(mutex);
                    phase.store(next);
                }
                std::fprintf(stderr, "[armgt-race] phase=%s ns=%llu mode=%s ready=%u\n",
                             kPhases[next].data(), CompileProfileNowNs(), mode.c_str(), available.load());
                if (next == LoadingRace && (replay || current_load)) {
                    worker = std::thread([this] { @autoreleasepool { Prepare(); } });
                }
                if (next == Countdown || next == Complete) wake.notify_all();
                if (next == Complete) {
                    if (continuous && worker.joinable()) worker.join();
                    Finish();
                    return;
                }
            }
            std::this_thread::sleep_for(current == Racing ? 80ms : 10ms);
        }
    }
};

MetalRaceWarmup::MetalRaceWarmup(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalRaceWarmup::~MetalRaceWarmup() = default;

std::unique_ptr<MetalRaceWarmup> MetalRaceWarmup::Open(id<MTLDevice> device, const std::filesystem::path& directory,
                                                       const std::atomic_uint& active_compiles,
                                                       MetalRasterProgramRestore restore, MetalFragmentTransition transition) {
    const auto* mode = std::getenv("ARMGT_RACE_PREWARM");
    const auto* key = std::getenv("ARMGT_RACE_KEY");
    const auto* marker = std::getenv("ARMGT_RACE_PHASE_FILE");
    // Interactive launches have no external race clock or track ID. Learn
    // no synthetic race profile. Only predict guard-checked variants of
    // actual programs encountered in this session.
    const bool predict = restore && transition && ContinuousRequested();
    if (device && !directory.empty() && !mode && !key && !marker && (predict || LearnRequested())) {
        auto impl = std::make_unique<Impl>(device, active_compiles, directory, "", predict ? "current" : "learn",
                                           "", restore, transition);
        impl->phase.store(Racing);
        impl->section.store(Opening);
        if (predict) impl->worker = std::thread([self = impl.get()] { @autoreleasepool { self->Prepare(); } });
        impl->watcher = std::thread([self = impl.get()] { self->CheckpointLoop(); });
        return std::unique_ptr<MetalRaceWarmup>(new MetalRaceWarmup(std::move(impl)));
    }
    if (!device || directory.empty() || !mode || !key || !marker || !*marker || std::strlen(key) != 64 ||
        std::strspn(key, "0123456789abcdef") != 64) return nullptr;
    const std::string_view option(mode);
    if (option != "record" && option != "replay" && option != "auto" && option != "current") return nullptr;
    auto impl = std::make_unique<Impl>(device, active_compiles, directory, marker, mode, key, restore, transition);
    impl->watcher = std::thread([self = impl.get()] { @autoreleasepool { self->Watch(); } });
    return std::unique_ptr<MetalRaceWarmup>(new MetalRaceWarmup(std::move(impl)));
}

bool MetalRaceWarmup::Loading() const {
    return impl_->mode != "record" && impl_->IsLoading();
}

bool MetalRaceWarmup::CanReplay() const {
    return ReadyCount() != 0;
}

std::string_view MetalRaceWarmup::PhaseName() const {
    return kPhases[impl_->phase.load()];
}

unsigned MetalRaceWarmup::ReadyCount() const {
    return impl_->available.load(std::memory_order_acquire);
}

unsigned MetalRaceWarmup::ArchiveHits() const {
    return impl_->archive_hits.load();
}

id<MTLBinaryArchive> MetalRaceWarmup::WorkerArchive(id<MTLDevice> device, const Recipe& recipe,
                                                       const MetalPipelineArchives* archives) {
    auto& s = *impl_;
    if (!s.live_archives.Active() || !device || device != s.device ||
        s.stopping.load(std::memory_order_relaxed) || s.phase.load(std::memory_order_relaxed) == Complete ||
        (archives && !archives->Inactive())) return nil;
    // No renderer, ready-set or general archive lock is held during I/O.
    return s.live_archives.Find(recipe,
        [&] { return pipeline_catalog::Read(s.directory); },
        [&](const auto& records) {
            auto blocks = std::make_unique<pipeline_catalog::Archives>(device, s.directory, records);
            // LiveCatalog calls this once on a compiler worker for both
            // continuous and learning-only sessions. Publish after filling.
            const auto* mode = std::getenv("ARMGT_RASTER_SHORT_JOBS");
            if (mode && (std::string_view(mode) == "2" || std::string_view(mode) == "3")) {
                s.archive_shapes.reset(new (std::nothrow) metal::ArchiveShapes);
                if (s.archive_shapes) {
                    for (const auto& r : records)
                        s.archive_shapes->Add(r.stages.vertex.words, r.stages.fragment.words,
                                              bool(r.stages.vertex.kind_extra & 1u));
                    s.published_shapes.store(s.archive_shapes.get(), std::memory_order_release);
                }
            }
            return blocks;
        });
}

const metal::ArchiveShapes* MetalRaceWarmup::ArchiveHints() const noexcept {
    return impl_->published_shapes.load(std::memory_order_acquire);
}

bool MetalRaceWarmup::CatalogCandidate(std::size_t canonical, const MetalVerifiedRasterPrograms& verified,
                                      const MetalRasterPrograms& programs, const MetalRasterColorLayout& layout,
                                      MTLPixelFormat depth, MTLPrimitiveTopologyClass topology, bool stencil,
                                      NSUInteger samples) const {
    const auto* shapes = ArchiveHints();
    if (!shapes || !programs.guest_bindings || !impl_->live_archives.Published() ||
        !shapes->Matches(programs.vertex.size(), programs.fragment.size(), programs.flip_vertex_y))
        return false;
    // Only called for new admissions, outside the queue mutex. Prefer the
    // live draw's lookup. The worker still validates the archive and PSO.
    const auto* stages = impl_->live_lookups.Peek(canonical, programs.flip_vertex_y);
    return impl_->live_archives.Contains(stages
        ? MakeRecipe(*stages, layout, depth, topology, stencil, samples)
        : MetalRaceRecipe::From(programs, layout, depth, topology, stencil, samples, &verified));
}

bool MetalRaceWarmup::CaptureDescriptors() const {
    return impl_->capture && impl_->phase.load(std::memory_order_relaxed) != Complete;
}

std::optional<MetalRasterPipeline> MetalRaceWarmup::TakeLive(
    std::size_t canonical, const MetalVerifiedRasterPrograms& verified, const MetalRasterPrograms& programs,
    const MetalRasterColorLayout& layout, MTLPixelFormat depth, MTLPrimitiveTopologyClass topology,
    bool stencil, NSUInteger samples) {
    if (!CanReplay()) return std::nullopt;
    const auto* recipe = impl_->live_lookups.Lookup(canonical, impl_->publication.load(std::memory_order_acquire),
                                                    programs, layout, depth, topology, stencil, samples, &verified);
    return recipe ? Take(*recipe) : std::nullopt;
}

std::optional<MetalRasterPipeline> MetalRaceWarmup::Take(const Recipe& recipe) {
    if (!CanReplay()) return std::nullopt;
    std::lock_guard lock(impl_->mutex);
    const auto it = impl_->ready.find(recipe);
    if (it == impl_->ready.end()) return std::nullopt;
    auto result = std::move(it->second);
    impl_->ready.erase(it);
    if (impl_->continuous) impl_->wake.notify_one();
    impl_->available.store(static_cast<unsigned>(impl_->ready.size()), std::memory_order_release);
    ++impl_->taken;
    if (result.race_use_->from_catalog) {
        ++impl_->catalog_taken;
        --impl_->forecast_resident;
    }
    const auto [use, inserted] = impl_->uses.try_emplace(recipe, result.race_use_);
    if (!inserted) result.race_use_ = use->second;
    return result;
}

void MetalRaceWarmup::Track(const Recipe& recipe, MetalRasterPipeline& pipeline, std::uint64_t build_ns,
                            MTLRenderPipelineDescriptor* descriptor) {
    std::lock_guard lock(impl_->mutex);
    const auto phase = impl_->phase.load();
    if (phase == Complete) return;
    ++impl_->builds[phase];
    if (impl_->uses.size() >= Impl::kTracked && !impl_->uses.contains(recipe)) {
        ++impl_->dropped;
        return;
    }
    auto& observation = impl_->uses[recipe];
    if (!observation) {
        observation = std::make_shared<MetalRaceObservation>();
        observation->recipe = recipe;
        observation->built = phase;
        observation->build_ns = build_ns;
        // Bound live captures separately from the already bounded ready pool.
        if (impl_->capture && descriptor && impl_->descriptors < 4096) {
            observation->descriptor = descriptor;
            ++impl_->descriptors;
        }
    }
    pipeline.race_use_ = observation;
}

void MetalRaceWarmup::MergePrograms(std::vector<MetalVerifiedRasterPrograms>& programs) {
    if (!impl_->has_restored.load(std::memory_order_acquire)) return;
    std::vector<MetalVerifiedRasterPrograms> batch;
    {
        std::unique_lock lock(impl_->mutex, std::try_to_lock);
        if (!lock) return;
        batch.swap(impl_->restored);
        impl_->has_restored.store(false, std::memory_order_release);
    }
    // The last grid batch may finish between two submissions. It was
    // prepared before countdown, so still deliver it on the next frame.
    if (impl_->phase.load() >= (impl_->continuous ? Complete : Racing)) return;
    programs.insert(programs.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
    impl_->merged.fetch_add(static_cast<unsigned>(batch.size()), std::memory_order_relaxed);
}

void MetalRaceWarmup::Consider(const MetalRasterPipeline& pipeline, const MetalVerifiedRasterPrograms& verified,
                               const MetalGraphicsState& state) const {
    if (!impl_->current_load || !impl_->CanPrepare() || !verified.fragment || !pipeline.race_use_) return;
    auto& use = *pipeline.race_use_;
    if (use.from_current || use.proposed.load(std::memory_order_relaxed)) return;
    const auto record = RecordProgram(verified, state);
    if (!record) return;
    std::lock_guard lock(impl_->mutex);
    if (!impl_->CanPrepare() || !impl_->accepting || (!impl_->continuous && impl_->offered >= 1024) ||
        impl_->proposals.size() >= (impl_->continuous ? 2048 : 512) ||
        use.proposed.exchange(true, std::memory_order_relaxed)) return;
    impl_->proposals.push_back({use.recipe, *record});
    ++impl_->offered;
    impl_->wake.notify_one();
}

void MetalRaceWarmup::Encoded(const MetalRasterPipeline& pipeline, std::size_t draws,
                              const MetalVerifiedRasterPrograms* verified, const MetalGraphicsState* state) const {
    const auto phase = impl_->phase.load(std::memory_order_relaxed);
    if (phase == Complete || !pipeline.race_use_ || !draws) return;
    auto& use = *pipeline.race_use_;
    if (impl_->collect && !use.catalog_order) {
        const auto index = impl_->catalog_count.load(std::memory_order_relaxed);
        use.catalog_order = index + 1;
        if (index < Impl::kTracked) {
            impl_->encoded[index] = use.recipe;
            impl_->catalog_count.store(index + 1, std::memory_order_release);
        }
        impl_->Follow(use.recipe);
    }
    if (phase == Menu || (!impl_->current_load && !impl_->learning && !impl_->replay)) return;
    if (pipeline.race_prepared_ && !use.from_plan.load(std::memory_order_relaxed)) {
        use.from_plan.store(true, std::memory_order_relaxed);
    }
    if (use.first.load(std::memory_order_relaxed) == Unused) {
        use.first.store(impl_->section.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
    if (verified && verified->restored_from_load && !use.used_restored.load(std::memory_order_relaxed))
        use.used_restored.store(true, std::memory_order_relaxed);
    // A previous race may have prepared the grid material but missed its
    // later image type. Let the live grid draw supply that prediction too.
    if ((phase <= Grid || impl_->continuous) && verified && state) Consider(pipeline, *verified, *state);
    const bool learn = impl_->learning && verified && (!use.recorded || verified->deferred_draws > use.demand);
    if (state && learn) {
        const auto record = RecordProgram(*verified, *state);
        std::lock_guard lock(impl_->mutex);
        if (impl_->phase.load() == Complete) return;
        use.recorded = true;
        use.demand = verified->deferred_draws;
        if (phase == Racing) use.transition_demand = std::max(use.transition_demand, use.demand);
        if (record) use.program = std::make_unique<MetalRecordedRasterProgram>(*record);
    }
    use.draws.fetch_add(draws, std::memory_order_relaxed);
}

} // namespace armgt
