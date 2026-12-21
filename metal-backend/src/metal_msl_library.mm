#include "metal_msl_library.h"
#include "metal_raster_shader.h"
#include "metal_compile_profile.h"
#include "metal_pipeline_demand_trace.h"
#include "metal_cache_limits.h"
#include "metal_fragment_batch.h"
#include "metal_fragment_hints.h"
#include "metal_slim_textures.h"
#include "armgt/metal_stage_budget.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <string>
#include <string_view>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <pthread.h>
#include <vector>

namespace armgt {
using msl::kWarmListMagic;
using msl::LibraryDigest;

void SetMetalError(std::string& error, std::string_view operation, NSError* metal_error) {
    error = operation;
    if (const char* detail = metal_error.localizedDescription.UTF8String) {
        error += ": ";
        error += detail;
    }
}

namespace {

// ARMGT_MSL_CONSTANT_BUFFERS=1 (experiment): read-only guest buffers become `constant` pointers so
// Apple GPUs can use the constant read path (GCN reads these via scalar loads).
bool ConstantBuffersEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ARMGT_MSL_CONSTANT_BUFFERS");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool RelaxedMathEnabled() {
    static const bool relaxed = [] {
        const char* mode = std::getenv("ARMGT_METAL_MATH_MODE");
        return mode && std::strcmp(mode, "relaxed") == 0;
    }();
    return relaxed;
}

// scripts/precompile_metal_libraries.py uses identical source bytes and math options.
// The digest names a library, not an entry point. Missing or incompatible libraries
// are ordinary misses and always go through the normal source compiler.
id<MTLFunction> LoadPrecompiled(id<MTLDevice> device, const MetalMslSource& program,
                                const std::filesystem::path& directory, const std::string& name) {
    if (name.empty()) return nil;
    const auto path = directory / (name + ".metallib");
    // Metal keeps a URL's descriptor open for the lifetime of the library.
    // Map the immutable cache entry and release the descriptor immediately
    // so thousands of live functions leave input and cache files usable.
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return nil;
    struct stat info{};
    const bool valid = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0;
    const std::size_t length = valid ? static_cast<std::size_t>(info.st_size) : 0;
    void* bytes = valid ? mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (bytes == MAP_FAILED) return nil;
    dispatch_data_t data = dispatch_data_create(bytes, length, nullptr, DISPATCH_DATA_DESTRUCTOR_MUNMAP);
    if (!data) {
        munmap(bytes, length);
        return nil;
    }
    id<MTLLibrary> library = [device newLibraryWithData:data error:nullptr];
    if (!library) return nil;
    NSString* entry = [NSString stringWithUTF8String:program.entry_point.c_str()];
    return entry ? [library newFunctionWithName:entry] : nil;
}

bool IsIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

// Rewrites `const device S& v [[buffer(N)]]`, where S is `struct S { T data[1]; };`, into
// `constant T* v [[buffer(N)]]` and every `v.data[` into `v[`. A pointer (not the struct's
// one-element array) keeps dynamic indexing defined in the constant address space.
bool RewriteReadOnlyBuffersToConstant(std::string& src) {
    static constexpr std::string_view kConstDevice = "const device ";
    std::size_t device_tokens = 0;
    for (std::size_t pos = src.find("device"); pos != std::string::npos; pos = src.find("device", pos + 6)) {
        if ((pos == 0 || !IsIdentChar(src[pos - 1])) && (pos + 6 >= src.size() || !IsIdentChar(src[pos + 6]))) {
            ++device_tokens;
        }
    }
    if (!device_tokens) return false;
    struct Site {
        std::size_t begin, end;  // [begin, end) covers `const device S& v`
        std::string elem, var;
    };
    std::vector<Site> sites;
    for (std::size_t pos = src.find(kConstDevice); pos != std::string::npos; pos = src.find(kConstDevice, pos + 1)) {
        const auto type_begin = pos + kConstDevice.size();
        const auto amp = src.find('&', type_begin);
        const auto attr = src.find("[[buffer(", type_begin);
        const auto stop = src.find_first_of(",)\n;{", type_begin);
        if (amp == std::string::npos || attr == std::string::npos || stop == std::string::npos || amp > attr ||
            attr > stop) {
            return false;
        }
        const std::string type = src.substr(type_begin, amp - type_begin);
        auto var_begin = amp + 1;
        while (var_begin < attr && src[var_begin] == ' ') ++var_begin;
        auto var_end = var_begin;
        while (var_end < attr && IsIdentChar(src[var_end])) ++var_end;
        if (var_end == var_begin || type.empty()) return false;
        // struct S\n{\n    T data[1];\n};
        const std::string head = "struct " + type + "\n{\n    ";
        const auto sdef = src.find(head);
        if (sdef == std::string::npos) return false;
        const auto elem_begin = sdef + head.size();
        const auto tail = src.find(" data[1];\n};", elem_begin);
        const auto line_end = src.find('\n', elem_begin);
        if (tail == std::string::npos || line_end == std::string::npos || tail > line_end) return false;
        const std::string elem = src.substr(elem_begin, tail - elem_begin);
        if (elem.empty() || elem.find(' ') != std::string::npos) return false;
        sites.push_back({pos, var_end, elem, src.substr(var_begin, var_end - var_begin)});
    }
    if (sites.size() != device_tokens) return false;
    // Every member access must be `v.data[`.
    for (const auto& site : sites) {
        const std::string dot = site.var + ".";
        for (std::size_t pos = src.find(dot); pos != std::string::npos; pos = src.find(dot, pos + 1)) {
            if (pos > 0 && IsIdentChar(src[pos - 1])) continue;
            if (src.compare(pos + dot.size(), 5, "data[") != 0) return false;
        }
    }
    for (const auto& site : sites) {
        const std::string from = site.var + ".data[";
        std::string out;
        out.reserve(src.size());
        std::size_t last = 0;
        for (std::size_t pos = src.find(from); pos != std::string::npos; pos = src.find(from, pos + 1)) {
            if (pos > 0 && IsIdentChar(src[pos - 1])) continue;
            out.append(src, last, pos - last);
            out += site.var;
            out += '[';
            last = pos + from.size();
        }
        out.append(src, last, std::string::npos);
        src = std::move(out);
    }
    // Parameter declarations (positions shift after the member rewrite; find them again).
    for (const auto& site : sites) {
        const auto pos = src.find(kConstDevice);
        if (pos == std::string::npos) return false;
        const auto amp = src.find('&', pos);
        src.replace(pos, amp + 1 - pos, "constant " + site.elem + "*");
    }
    return true;
}


// Compile with small texture declarations first. They produce the same code, but a
// different OS toolchain may not accept them. Stop trying once it has refused a few
// sources that build in their original form.
class SlimCompiler {
public:
    static id<MTLLibrary> Build(id<MTLDevice> device, NSString* source, MTLCompileOptions* options, NSError** error) {
        static const bool enabled = [] {
            const char* value = std::getenv("ARMGT_SLIM_TEXTURES");
            return !value || std::strcmp(value, "0") != 0;
        }();
        bool refused = false;
        if (enabled && refusals_.load(std::memory_order_relaxed) < 3) {
            if (const auto slim = metal::SlimTextures::Rewrite(source.UTF8String)) {
                NSString* text = [NSString stringWithUTF8String:slim->c_str()];
                NSError* ignored = nil;
                if (id<MTLLibrary> library = text ? [device newLibraryWithSource:text options:options error:&ignored] : nil) {
                    return library;
                }
                refused = true;
            }
        }
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:error];
        if (library && refused && refusals_.fetch_add(1, std::memory_order_relaxed) == 2) {
            std::fprintf(stderr, "[armgt-msl] this Metal toolchain needs full texture declarations\n");
        }
        return library;
    }

private:
    inline static std::atomic_uint refusals_{0};
};

} // namespace

id<MTLFunction> CompileMetalFunction(id<MTLDevice> device, const MetalMslSource& program,
                                    const char* stage, std::string& error) {
    NSString* function_name = [NSString stringWithUTF8String:program.entry_point.c_str()];
    NSString* source = nil;
    if (ConstantBuffersEnabled()) {
        std::string patched = program.source;
        if (RewriteReadOnlyBuffersToConstant(patched)) source = [NSString stringWithUTF8String:patched.c_str()];
    }
    if (!source) source = [NSString stringWithUTF8String:program.source.c_str()];
    if (!source || !function_name) {
        error = std::string(stage) + " produced invalid MSL source or entry point";
        return nil;
    }

    MTLCompileOptions* compile_options = [[MTLCompileOptions alloc] init];
    compile_options.languageVersion = MTLLanguageVersion3_1;
    // Guest unordered comparisons and NaN tests affect control flow.
    if (@available(macOS 15.0, *)) {
        // Relaxed keeps infinities and NaNs (and so unordered compares and NaN tests) while
        // allowing reassociation; Safe disables those optimizations entirely.
        compile_options.mathMode = RelaxedMathEnabled() ? MTLMathModeRelaxed : MTLMathModeSafe;
    } else {
        compile_options.fastMathEnabled = NO;
    }
    NSError* metal_error = nil;
    id<MTLLibrary> library = SlimCompiler::Build(device, source, compile_options, &metal_error);
    if (!library) {
        SetMetalError(error, std::string(stage) + " MSL compilation failed", metal_error);
        return nil;
    }
    id<MTLFunction> function = [library newFunctionWithName:function_name];
    if (!function) {
        error = std::string(stage) + " MSL library could not load entry point " + program.entry_point;
    }
    return function;
}

MetalCompileProfile& CompileProfile() noexcept {
    static MetalCompileProfile profile;
    return profile;
}

MetalFunctionCache::Key MetalFunctionCache::MakeKey(const MetalMslSource& program) {
    return msl::SourceKey(program);
}

MetalFunctionCache::~MetalFunctionCache() {
    StopWarmers();
    if (warm_file_) std::fclose(warm_file_);
}

void MetalFunctionCache::StopWarmers() {
    warm_stop_.store(true, std::memory_order_relaxed);
    if (compute_warm_thread_.joinable()) compute_warm_thread_.join();
    for (auto& t : warm_threads_) {
        if (t.joinable()) t.join();
    }
    warm_threads_.clear();
    warm_stop_.store(false, std::memory_order_relaxed);
}

void MetalFunctionCache::UsePrecompiledLibraries(const std::filesystem::path& directory) {
    std::error_code ec;
    if (@available(macOS 15.0, *)) {
        const auto offline = directory / msl::kLibraryFolder;
        const char* enabled = std::getenv("ARMGT_PRECOMPILED_MSL");
        if ((!enabled || std::strcmp(enabled, "0") != 0) && !ConstantBuffersEnabled() &&
            !RelaxedMathEnabled() && std::filesystem::is_directory(offline, ec)) {
            auto aliases = metal::FragmentAliasIndex::Open(directory);
            std::lock_guard cache_lock(cache_mutex_);
            precompiled_directory_ = offline;
            fragment_aliases_ = std::move(aliases);
        }
    }
}

void MetalFunctionCache::OpenWarmList(const std::filesystem::path& directory) {
    std::lock_guard lock(warm_mutex_);
    if (warm_file_ || directory.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    UsePrecompiledLibraries(directory);
    if (StageFileLimit()) return;
    warm_path_ = directory / "armgt_msl_warm_v1.bin";
    constexpr std::size_t kMaxWarmFileBytes = 256ull << 20;
    constexpr std::size_t kCompactTargetBytes = 128ull << 20;
    constexpr std::size_t kCompactBootPrefix = 384;
    struct IndexRec {
        long payload_off = 0;
        Key key{};
    };
    std::vector<IndexRec> indexed;
    if (std::FILE* in = std::fopen(warm_path_.c_str(), "rb")) {
        std::uint32_t magic = 0;
        if (std::fread(&magic, sizeof(magic), 1, in) == 1 && magic == kWarmListMagic) {
            Key key;
            while (std::fread(&key, sizeof(key), 1, in) == 1 && key.entry_bytes <= 1024 &&
                   key.source_bytes <= 8u * 1024u * 1024u) {
                const long payload_off = std::ftell(in);
                if (std::fseek(in, static_cast<long>(key.entry_bytes) + static_cast<long>(key.source_bytes), SEEK_CUR) != 0) {
                    break;
                }
                if (warm_known_.insert(key).second) {
                    indexed.push_back({payload_off, key});
                }
            }
        }
        const auto file_size = std::filesystem::file_size(warm_path_, ec);
        if (!ec && file_size > kMaxWarmFileBytes && !indexed.empty()) {
            const auto tmp_path = std::filesystem::path(warm_path_.string() + ".compact");
            if (std::FILE* out = std::fopen(tmp_path.c_str(), "wb")) {
                std::fwrite(&kWarmListMagic, sizeof(kWarmListMagic), 1, out);
                const std::size_t prefix = std::min(kCompactBootPrefix, indexed.size());
                std::vector<std::size_t> keep;
                keep.reserve(std::min<std::size_t>(indexed.size(), 2048));
                std::size_t kept_bytes = 0;
                for (std::size_t i = 0; i < prefix; ++i) {
                    keep.push_back(i);
                    kept_bytes += sizeof(Key) + indexed[i].key.entry_bytes + indexed[i].key.source_bytes;
                }
                std::vector<std::size_t> tail;
                for (std::size_t i = indexed.size(); i > prefix; --i) {
                    const auto& rec = indexed[i - 1];
                    const std::size_t rbytes = sizeof(Key) + rec.key.entry_bytes + rec.key.source_bytes;
                    if (kept_bytes + rbytes > kCompactTargetBytes) break;
                    tail.push_back(i - 1);
                    kept_bytes += rbytes;
                }
                for (auto it = tail.rbegin(); it != tail.rend(); ++it) keep.push_back(*it);
                std::vector<char> buf;
                bool ok = true;
                warm_known_.clear();
                for (std::size_t idx : keep) {
                    const auto& rec = indexed[idx];
                    const std::size_t plen = static_cast<std::size_t>(rec.key.entry_bytes) + rec.key.source_bytes;
                    buf.resize(plen);
                    if (std::fseek(in, rec.payload_off, SEEK_SET) != 0 ||
                        std::fread(buf.data(), 1, plen, in) != plen ||
                        std::fwrite(&rec.key, sizeof(rec.key), 1, out) != 1 ||
                        std::fwrite(buf.data(), 1, plen, out) != plen) {
                        ok = false;
                        break;
                    }
                    warm_known_.insert(rec.key);
                }
                std::fclose(out);
                std::fclose(in);
                in = nullptr;
                if (ok) {
                    std::filesystem::rename(tmp_path, warm_path_, ec);
                    std::fprintf(stderr, "[armgt-msl-warm] compacted %zu -> %zu records (%.1fMB -> %.1fMB)\n",
                                 indexed.size(), keep.size(),
                                 static_cast<double>(file_size) / (1024.0 * 1024.0),
                                 static_cast<double>(kept_bytes) / (1024.0 * 1024.0));
                }
                std::filesystem::remove(tmp_path, ec);
            }
        }
        if (in) std::fclose(in);
    }
    warm_file_ = std::fopen(warm_path_.c_str(), "ab");
    if (warm_file_ && std::ftell(warm_file_) == 0) std::fwrite(&kWarmListMagic, sizeof(kWarmListMagic), 1, warm_file_);
}

void MetalFunctionCache::AppendWarmList(const Key& key, const MetalMslSource& program) {
    std::lock_guard lock(warm_mutex_);
    if (!warm_file_ || !warm_known_.insert(key).second) return;
    std::fwrite(&key, sizeof(key), 1, warm_file_);
    std::fwrite(program.entry_point.data(), 1, program.entry_point.size(), warm_file_);
    std::fwrite(program.source.data(), 1, program.source.size(), warm_file_);
    std::fflush(warm_file_);
}

void MetalFunctionCache::WarmFromListAsync(id<MTLDevice> device, unsigned threads,
                                           std::atomic_uint* yield_when_active) {
    std::filesystem::path path;
    {
        std::lock_guard lock(warm_mutex_);
        if (!device || warm_path_.empty() || !warm_threads_.empty()) return;
        path = warm_path_;
    }
    struct WarmRecord {
        long offset = 0;
        Key key{};
    };
    struct Feed {
        std::mutex mutex;
        std::FILE* file = nullptr;
        std::vector<WarmRecord> records;
        std::size_t cursor = 0;
        std::size_t done = 0;
        std::size_t skipped = 0;
    };
    auto feed = std::make_shared<Feed>();
    feed->file = std::fopen(path.c_str(), "rb");
    std::uint32_t magic = 0;
    if (!feed->file || std::fread(&magic, sizeof(magic), 1, feed->file) != 1 || magic != kWarmListMagic) {
        if (feed->file) std::fclose(feed->file);
        return;
    }
    // Index record offsets so we warm startup shaders first, then most-recently-seen track shaders
    // (reverse order) instead of making recent tracks wait behind every older track in the cache.
    std::vector<WarmRecord> raw_records;
    raw_records.reserve(16384);
    for (;;) {
        const long rec_off = std::ftell(feed->file);
        Key key{};
        if (std::fread(&key, sizeof(key), 1, feed->file) != 1 || key.entry_bytes > 1024 ||
            key.source_bytes > 8u * 1024u * 1024u) {
            break;
        }
        const long payload_off = rec_off + static_cast<long>(sizeof(key));
        if (std::fseek(feed->file, static_cast<long>(key.entry_bytes) + static_cast<long>(key.source_bytes), SEEK_CUR) != 0) {
            break;
        }
        raw_records.push_back({payload_off, key});
    }
    if (raw_records.empty()) {
        std::fclose(feed->file);
        return;
    }
    const std::size_t warm_cap = []() -> std::size_t {
        if (const char* env = std::getenv("ARMGT_MSL_WARM_MAX")) {
            return static_cast<std::size_t>(std::strtoull(env, nullptr, 10));
        }
        return 1024;
    }();
    if (warm_cap == 0) {
        std::fclose(feed->file);
        return;
    }
    constexpr std::size_t kBootPrefix = 384;
    const std::size_t prefix = std::min({kBootPrefix, raw_records.size(), warm_cap});
    const std::size_t tail_budget = warm_cap - prefix;
    feed->records.reserve(std::min(raw_records.size(), warm_cap));
    for (std::size_t i = 0; i < prefix; ++i) feed->records.push_back(raw_records[i]);
    for (std::size_t i = raw_records.size(); i > prefix && feed->records.size() < prefix + tail_budget; --i) {
        feed->records.push_back(raw_records[i - 1]);
    }

    const auto started = std::chrono::steady_clock::now();
    auto remaining = std::make_shared<std::atomic<unsigned>>(threads ? threads : 1u);
    for (unsigned t = 0; t < (threads ? threads : 1u); ++t) {
        warm_threads_.emplace_back([this, device, feed, remaining, started, yield_when_active] {
            pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            MetalMslSource program;
            for (;;) {
                if (warm_stop_.load(std::memory_order_relaxed)) break;
                // Yield MTLCompilerScheduler immediately whenever foreground or urgent async
                // shader compilation is active so background warming never stalls gameplay.
                while (yield_when_active && yield_when_active->load(std::memory_order_relaxed) != 0) {
                    if (warm_stop_.load(std::memory_order_relaxed)) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                if (warm_stop_.load(std::memory_order_relaxed)) break;
                WarmRecord rec{};
                bool have_record = false;
                {
                    std::lock_guard lock(feed->mutex);
                    while (feed->cursor < feed->records.size()) {
                        const auto cand = feed->records[feed->cursor++];
                        bool already_cached = false;
                        {
                            std::lock_guard cache_lock(cache_mutex_);
                            already_cached = (device_ == device && index_.contains(cand.key));
                        }
                        if (already_cached) {
                            ++feed->skipped;
                            continue;
                        }
                        if (std::fseek(feed->file, cand.offset, SEEK_SET) != 0) continue;
                        program.entry_point.resize(cand.key.entry_bytes);
                        program.source.resize(cand.key.source_bytes);
                        if (std::fread(program.entry_point.data(), 1, cand.key.entry_bytes, feed->file) != cand.key.entry_bytes ||
                            std::fread(program.source.data(), 1, cand.key.source_bytes, feed->file) != cand.key.source_bytes) {
                            continue;
                        }
                        rec = cand;
                        have_record = true;
                        ++feed->done;
                        break;
                    }
                }
                if (!have_record) break;
                std::string ignored;
                @autoreleasepool {
                    (void)Get(device, program, "WarmList", ignored);
                }
            }
            if (remaining->fetch_sub(1) == 1) {
                std::lock_guard lock(feed->mutex);
                std::fprintf(stderr, "[armgt-msl-warm] warmed %zu functions (%zu already cached) in %.1fs\n",
                             feed->done, feed->skipped,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
                std::fclose(feed->file);
                feed->file = nullptr;
            }
        });
    }
}

void MetalFunctionCache::WarmComputePipelinesAsync(id<MTLDevice> device, std::atomic_uint* yield_when_active) {
    std::lock_guard lock(cache_mutex_);
    if (!device || precompiled_directory_.empty() || compute_warm_thread_.joinable()) return;
    compute_warm_thread_ = std::thread([this, device, directory = precompiled_directory_, yield_when_active] {
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        const auto started = std::chrono::steady_clock::now();
        std::size_t built = 0;
        const auto can_work = [&] {
            while (yield_when_active && yield_when_active->load(std::memory_order_relaxed)) {
                if (warm_stop_.load(std::memory_order_relaxed)) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            return !warm_stop_.load(std::memory_order_relaxed);
        };
        const auto prepare = [&](const MetalMslSource& program, id<MTLFunction> function) {
            if (!function || function.functionType != MTLFunctionTypeKernel) return;
            const auto key = MakeKey(program);
            {
                std::lock_guard cache_lock(cache_mutex_);
                if (compute_pipelines_.contains(key)) return;
            }
            auto* descriptor = [MTLComputePipelineDescriptor new];
            descriptor.computeFunction = function;
            MTLComputePipelineReflection* reflection = nil;
            auto state = [device newComputePipelineStateWithDescriptor:descriptor
                              options:kComputeOptions reflection:&reflection error:nullptr];
            if (state && reflection) {
                std::lock_guard cache_lock(cache_mutex_);
                if (compute_pipelines_.emplace(key, ComputePipeline{state, reflection}).second) ++built;
            }
        };

        // Load all offline kernels first. Retain at most 1 MiB of recent
        // compute source for variants encountered since the last offline build.
        constexpr std::size_t kMaxSources = 8;
        constexpr std::size_t kMaxSourceBytes = 128 * 1024;
        std::deque<MetalMslSource> recent;
        VisitCachedMetalComputeShaders([&](const MetalMslSource& program) {
            if (!can_work()) return false;
            @autoreleasepool {
                auto function = LoadPrecompiled(device, program, directory, LibraryDigest(program));
                if (function) {
                    prepare(program, function);
                } else if (program.source.size() <= kMaxSourceBytes) {
                    if (recent.size() == kMaxSources) recent.pop_front();
                    recent.push_back(program);
                }
            }
            return true;
        });
        const auto offline = built;
        for (const auto& program : recent) {
            if (!can_work()) break;
            @autoreleasepool {
                const auto key = MakeKey(program);
                {
                    std::lock_guard cache_lock(cache_mutex_);
                    if (compute_pipelines_.contains(key) || in_flight_.contains(key) || index_.contains(key)) continue;
                }
                // Keep speculative compilation out of Get's wait list. A live
                // dispatch may use the result only once reflection is complete.
                std::string ignored;
                prepare(program, CompileMetalFunction(device, program, "Compute warmup", ignored));
            }
        }
        if (built) {
            std::fprintf(stderr, "[armgt-msl-warm] prepared %zu compute pipelines in %.2fs (%zu from source)\n",
                         built, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                         built - offline);
        }
    });
}

MetalFunctionCache::ComputePipeline MetalFunctionCache::FindWarmComputePipeline(
    id<MTLDevice> device, const MetalMslSource& program) {
    const auto key = MakeKey(program);
    std::lock_guard lock(cache_mutex_);
    const auto it = compute_pipelines_.find(key);
    if (it == compute_pipelines_.end() || it->second.state.device != device) return {};
    return it->second;
}

void MetalFunctionCache::Warm(id<MTLDevice> device, const MetalMslSource& program) {
    if (!device || program.entry_point.empty() || program.source.empty()) return;
    std::string ignored;
    Get(device, program, "WorkerWarm", ignored);
}

id<MTLFunction> MetalFunctionCache::CompileFragmentBatch(
    id<MTLDevice> device, const MetalMslSource& owner, const Key& owner_key,
    const std::shared_ptr<InFlight>& owner_flight, const std::filesystem::path& precompiled,
    std::uint64_t& prep_ns, bool trace) {
    using Batch = metal::FragmentBatch;
    if (ConstantBuffersEnabled() || RelaxedMathEnabled()) return nil;
    const auto primary = Batch::Parse(owner);
    if (!primary) return nil;
    const auto* hints = metal::FragmentHintScope::Consume();
    const auto limit = metal::FragmentHints::Limit();
    const auto max_entries = metal::CacheLimits().functions;
    if (!limit || !hints || !hints->Active() || max_entries < limit) return nil;

    struct Candidate {
        MetalMslSource source;
        Key key{};
        std::shared_ptr<InFlight> ticket;
        id<MTLFunction> function = nil;
    };
    constexpr auto capacity = metal::FragmentHints::Capacity;
    std::array<Candidate, capacity - 1> slots{};
    std::array<Batch::Unit, capacity> parts{};
    parts[0] = *primary;
    std::size_t count = 0, bytes = owner.source.size();

    // Tickets suppress redundant speculation. A normal consumer can replace
    // them without waiting, even after Metal has begun its synchronous call.
    const auto owns = [&](const Key& key, const std::shared_ptr<InFlight>& ticket) {
        const auto it = in_flight_.find(key);
        return it != in_flight_.end() && it->second == ticket;
    };
    const auto current = [&] {
        return device_ == device && precompiled_directory_ == precompiled && owns(owner_key, owner_flight);
    };
    auto unlink = [&]() noexcept {
        std::lock_guard lock(cache_mutex_);
        owner_flight->speculative = false;
        for (const auto& member : slots) {
            if (member.ticket && owns(member.key, member.ticket)) in_flight_.erase(member.key);
        }
    };
    struct Cleanup {
        decltype(unlink)& release;
        ~Cleanup() { release(); }
    } guard{unlink};

    @autoreleasepool {
        for (unsigned i = 0; i < hints->count && i < hints->stages.size() && count + 1 < limit; ++i) {
            if (!hints->Active()) return nil;
            std::string ignored;
            std::optional<MetalMslSource> extra;
            const auto start = CompileProfileNowNs();
            {
                CompileProfileScope scope{CompileProfile().msl_ns, CompileProfile().msl_n};
                extra = PrepareGuestFragmentHint(hints->stages[i].Get(), ignored);
            }
            prep_ns += CompileProfileNowNs() - start;
            if (!extra || bytes + extra->source.size() > Batch::TotalMax) continue;
            auto& member = slots[count];
            member.source = std::move(*extra);
            auto part = Batch::Parse(member.source);
            if (!part || part->prefix != primary->prefix) continue;
            member.key = MakeKey(member.source);
            if (member.key == owner_key) continue;
            if (!precompiled.empty()) {
                std::error_code ec;
                if (std::filesystem::exists(precompiled / (part->digest + ".metallib"), ec) || ec) continue;
            }
            auto ticket = std::make_shared<InFlight>();
            ticket->speculative = true;
            {
                std::lock_guard lock(cache_mutex_);
                if (!current() || owner_flight->has_waiter) return nil;
                if (index_.contains(member.key) || !in_flight_.emplace(member.key, ticket).second) continue;
                member.ticket = std::move(ticket);
            }
            bytes += member.source.source.size();
            parts[++count] = std::move(*part);
        }
        if (!count) return nil;
        const auto combined = Batch::Assemble(std::span(parts).first(count + 1));
        if (combined.empty()) return nil;
        NSString* source = [NSString stringWithUTF8String:combined.c_str()];
        if (!source) return nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else return nil;

        if (!hints->Active()) return nil;
        {
            std::lock_guard lock(cache_mutex_);
            if (!current() || owner_flight->has_waiter) return nil;
            // Do not start a batch after a real request took a member.
            for (std::size_t i = 0; i < count; ++i) {
                if (!owns(slots[i].key, slots[i].ticket)) return nil;
            }
            owner_flight->speculative = true;
        }

        NSError* error = nil;
        const auto start = CompileProfileNowNs();
        struct Attempt {
            bool success = false;
            ~Attempt() {
                if (!success) CompileProfile().lib_n.fetch_add(1, std::memory_order_relaxed);
            }
        } attempt;
        id<MTLLibrary> library = SlimCompiler::Build(device, source, options, &error);
        if (!library || error || library.functionNames.count != count + 1) return nil;
        id<MTLFunction> first = nil;
        for (std::size_t i = 0; i <= count; ++i) {
            NSString* name = [NSString stringWithUTF8String:parts[i].HostName().c_str()];
            id<MTLFunction> function = [library newFunctionWithName:name];
            if (!function || function.functionType != MTLFunctionTypeFragment || function.device != device ||
                function.functionConstantsDictionary.count || ![function.name isEqualToString:name]) return nil;
            if (!i) first = function;
            else slots[i - 1].function = function;
        }
        attempt.success = true;
        const auto elapsed = CompileProfileNowNs() - start;
        unsigned inserted = 0;
        // A completed batch can still serve the original caller after the
        // countdown or cancellation. No speculative state is published then.
        if (hints->Active()) {
            std::lock_guard lock(cache_mutex_);
            if (current()) {
                // The low-memory cache commonly fills before loading starts.
                // Keep at most twelve unclaimed hints inside the existing cap.
                constexpr std::ptrdiff_t max_hints = 12;
                const auto unused = [](const Entry& entry) { return entry.prefetched; };
                auto prefetched = std::count_if(entries_.begin(), entries_.end(), unused);
                for (std::size_t i = 0; i < count; ++i) {
                    const auto& member = slots[i];
                    if (!owns(member.key, member.ticket) || index_.contains(member.key)) continue;
                    if (prefetched >= max_hints || entries_.size() >= max_entries) {
                        auto victim = std::prev(entries_.end());
                        if (prefetched >= max_hints) {
                            const auto oldest = std::find_if(entries_.rbegin(), entries_.rend(), unused);
                            if (oldest == entries_.rend()) break;
                            victim = std::prev(oldest.base());
                        }
                        if (victim->prefetched) --prefetched;
                        index_.erase(victim->key);
                        entries_.erase(victim);
                    }
                    entries_.push_front({member.key, member.function, true});
                    try {
                        index_.emplace(member.key, entries_.begin());
                    } catch (...) {
                        entries_.pop_front();
                        break;
                    }
                    ++prefetched;
                    in_flight_.erase(member.key);
                    ++inserted;
                }
            }
        }
        if (trace) {
            static std::atomic_uint records{};
            if (records.fetch_add(1, std::memory_order_relaxed) < 2048) {
                std::fprintf(stderr,
                    "[armgt-fragment-batch] members=%zu cached_extra=%u bytes=%zu ns=%llu prep_ns=%llu\n",
                    count + 1, inserted, bytes, static_cast<unsigned long long>(elapsed),
                    static_cast<unsigned long long>(prep_ns));
            }
        }
        return first;
    }
}

bool MetalFunctionCache::NeedsSource(id<MTLDevice> device, const MetalMslSource& program) {
    if (!metal::FragmentAliasWorker::Active() || !device || ConstantBuffersEnabled() ||
        RelaxedMathEnabled()) return false;
    const auto key = MakeKey(program);
    std::filesystem::path directory;
    {
        std::lock_guard lock(cache_mutex_);
        if (device_ && device_ != device) return false;
        if (index_.contains(key) || in_flight_.contains(key)) return false;
        directory = precompiled_directory_;
    }
    if (directory.empty()) return true;
    std::error_code ec;
    const auto path = directory / (LibraryDigest(program) + ".metallib");
    return !std::filesystem::exists(path, ec) && !ec;
}

id<MTLFunction> MetalFunctionCache::Get(id<MTLDevice> device, const MetalMslSource& program,
                                        const char* stage, std::string& error) {
    const auto max_entries = metal::CacheLimits().functions;
    const auto key = MakeKey(program);
    std::shared_ptr<InFlight> flight;
    std::filesystem::path precompiled;
    std::shared_ptr<const metal::FragmentAliasIndex> aliases;
    {
        std::unique_lock<std::mutex> lock(cache_mutex_);
        if (device_ != device) {
            index_.clear();
            entries_.clear();
            in_flight_.clear();
            device_ = device;
        }
        if (const auto it = index_.find(key); it != index_.end()) {
            entries_.splice(entries_.begin(), entries_, it->second);
            CompileProfile().lib_hits.fetch_add(1, std::memory_order_relaxed);
            if (it->second->prefetched) {
                it->second->prefetched = false;
                id<MTLFunction> function = it->second->function;
                lock.unlock();
                // Only real lookups extend the durable list, using the original
                // source and entry. Never write a speculative namespace or alias.
                AppendWarmList(key, program);
                return function;
            }
            return it->second->function;
        }
        if (const auto fit = in_flight_.find(key); fit != in_flight_.end()) {
            if (fit->second->speculative) {
                // A draw or ordinary warm request outranks a lookahead.
                in_flight_.erase(fit);
            } else {
                flight = fit->second;
                flight->has_waiter = true;
                auto* trace = metal::PipelineDemandTrace::current;
                const auto before = trace ? CompileProfileNowNs() : 0;
                flight->cv.wait(lock, [&] { return flight->done; });
                if (trace) trace->blocked_ns += CompileProfileNowNs() - before;
                if (flight->function) return flight->function;
                error = flight->error;
                return nil;
            }
        }
        flight = std::make_shared<InFlight>();
        in_flight_.emplace(key, flight);
        precompiled = precompiled_directory_;
        if (fragment_aliases_ && metal::FragmentAliasWorker::Active()) aliases = fragment_aliases_;
    }

    std::string local_error;
    id<MTLFunction> function = nil;
    {
        CompileProfileScope prof{CompileProfile().lib_ns, CompileProfile().lib_n};
        const auto trace_start = prof.t0;
        const bool trace = TraceShaderWork();
        const auto digest = trace || !precompiled.empty() ? LibraryDigest(program) : std::string{};
        if (!precompiled.empty()) function = LoadPrecompiled(device, program, precompiled, digest);
        if (!function && aliases && !precompiled.empty()) {
            const auto bytes = aliases->Find(program);
            if (!bytes.empty()) {
                // A null destructor copies these verified bytes before the vector dies.
                dispatch_data_t data = dispatch_data_create(bytes.data(), bytes.size(), nullptr, nullptr);
                id<MTLLibrary> library = data ? [device newLibraryWithData:data error:nullptr] : nil;
                id<MTLFunction> hit = [library newFunctionWithName:@"main0"];
                if (hit && hit.functionType == MTLFunctionTypeFragment) {
                    function = hit;
                    if (trace) std::fprintf(stderr, "[armgt-fragment-alias] hit=1 ns=%llu\n",
                                            CompileProfileNowNs() - trace_start);
                }
            }
        }
        const bool offline = function != nil;
        if (function) {
            CompileProfile().precompiled.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (metal::FragmentHintScope::Available() &&
                (!std::strcmp(stage, "Fragment shader") || !std::strcmp(stage, "WorkerWarm"))) {
                std::uint64_t prep_ns = 0;
                try {
                    function = CompileFragmentBatch(device, program, key, flight, precompiled, prep_ns, trace);
                } catch (...) {
                    function = nil;
                }
                // Translation already has its own profile scope.
                prof.t0 += prep_ns;
            }
            if (!function) function = CompileMetalFunction(device, program, stage, local_error);
        }
        metal::PipelineDemandTrace::Library(trace_start, offline);
        // Only the owner of a function-cache miss emits a record. No source
        // text or entry points leave the local shader cache.
        if (trace && function && !digest.empty()) {
            static std::atomic_uint records{0};
            if (records.fetch_add(1, std::memory_order_relaxed) < 8192) {
                std::fprintf(stderr, "[armgt-race-library] start=%llu ns=%llu offline=%u sha256=%s\n",
                             trace_start, CompileProfileNowNs() - trace_start, unsigned(offline), digest.c_str());
            }
        }
    }
    bool remember = false;
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        flight->function = function;
        flight->error = local_error;
        flight->done = true;
        // Clear followed by immediate device reuse can leave an older
        // compilation finishing after a replacement has taken ownership.
        const auto fit = in_flight_.find(key);
        if (device_ == device && fit != in_flight_.end() && fit->second == flight) {
            in_flight_.erase(fit);
            remember = function && precompiled_directory_ == precompiled;
            if (remember && !index_.contains(key)) {
                while (!entries_.empty() && entries_.size() >= max_entries) {
                    index_.erase(entries_.back().key);
                    entries_.pop_back();
                }
                entries_.push_front({key, function});
                index_.emplace(key, entries_.begin());
            } else if (remember) {
                function = index_[key]->function;
            }
        }
    }
    flight->cv.notify_all();
    if (remember) AppendWarmList(key, program);
    if (!function) error = std::move(local_error);
    return function;
}

void MetalFunctionCache::Clear() {
    StopWarmers();
    std::lock_guard<std::mutex> lock(cache_mutex_);
    compute_pipelines_.clear();
    index_.clear();
    entries_.clear();
    in_flight_.clear();
    device_ = nil;
}

} // namespace armgt
