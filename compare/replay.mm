#import <Foundation/Foundation.h>

#include "replay_options.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#if !ARMGT_COMPARE_DIRECT_ONLY
#include "armgt/shadgt_metal_graphics.hpp"
#endif

#include <cmath>
#include <ctime>
#include <memory>

namespace armgt::compare {

static MetalBackendConfig Configuration(const std::string& mode) {
    MetalBackendConfig config;
    config.create_window = false;
    config.enable_capture_readback = false;
    config.async_compute_execution = true;
    config.concurrent_ace_dispatches = true;
    // Let SynchronizeGuestMemory resume PM4 waits satisfied by CPU writes
    // or another queue, just as the live daemon does.
    config.defer_private_ace_releases = true;
    config.uma_small_buffers = true;
    config.gpu_color_reinterpret = true;
    config.async_shader_compilation = mode != "legacy";
    auto& programs = config.compile_graphics_programs;
    if (mode != "legacy") {
        Require(MetalDirectAvailable(), "Direct AIR tools unavailable");
        programs.direct_only = mode == "direct";
        programs.direct_fragment = &CompileMetalDirectFragment;
    }
#if !ARMGT_COMPARE_DIRECT_ONLY
    if (mode != "direct") {
        config.compile_compute_program = &CompileMetalComputeProgram;
        programs.raster = &CompileMetalRasterPrograms;
        programs.patch = &CompileMetalPatchPrograms;
        programs.geometry = &CompileMetalGeometryPrograms;
    }
#endif
    return config;
}

static void MapWorkload(const fs::path& directory, const Workload& workload, GuestMemoryMap& memory) {
    // Use disjoint file ranges, unique to this process. No fixed addresses,
    // inherited game backing, or dependency on the user's arena or saves.
    auto name = (directory / ".memory.XXXXXX").string();
    struct Backing {
        const char* path;
        int fd;
        ~Backing() { if (fd >= 0) { ::unlink(path); ::close(fd); } }
    } backing{name.c_str(), ::mkstemp(name.data())};
    Require(backing.fd >= 0, "Cannot create private guest memory");
    U64 bytes = workload.scratchBytes;
    for (auto range : workload.regions) bytes += range.size;
    Require(!::ftruncate(backing.fd, bytes), "Cannot size private guest memory");
    U64 offset = 0;
    Word slot = 0;
    auto map = [&](Range range) {
        Require(memory.MapRegion(slot++, range.address, range.size, offset, 3, name.c_str(), false) == Status::Ok,
                "Cannot map private guest memory");
        offset += range.size;
    };
    for (auto range : workload.regions) map(range);
    if (workload.scratchBytes) map({workload.scratchAddress, workload.scratchBytes});
    Require(!memory.HasFileAliases(), "Invalid guest memory aliases");
}

static void PrepareSample(const Workload& workload, GuestMemoryMap& memory, DirectMetalBackend& backend,
                          bool first) {
    if (!first) {
        static constexpr std::array<std::byte, 65536> zeros{};
        for (auto region : workload.regions) {
            backend.NotifyGuestWrite(region.address, region.size);
            for (U64 offset = 0; offset < region.size; offset += zeros.size()) {
                const auto length = std::min<U64>(zeros.size(), region.size - offset);
                Require(memory.WriteDirect(region.address + offset, zeros.data(), length), "Guest reset failed");
            }
        }
    }
    const auto ring = workload.scratchAddress + MaxQueues * sizeof(Word);
    for (Word i = 0; i < MaxQueues; ++i) {
        if (!workload.ringWords[i]) continue;
        if (!first) backend.UnmapComputeQueue(i + 1);
        const auto read = workload.scratchAddress + i * sizeof(Word);
        Word check = UINT32_MAX;
        Require(memory.WriteDirect(read, &check, sizeof(check)), "Cannot initialize ASC read pointer");
        backend.MapComputeQueue(i / 8, i, ring, read, workload.ringWords[i]);
        Require(memory.ReadNonFaulting(read, &check, sizeof(check)) && !check, "ASC queue registration failed");
    }
    backend.BeginCompareSample();
}

struct Sample {
    struct Submission {
        std::size_t step;
        U64 cpuNs, wallNs;
    };
    U64 cpuNs{}, submitNs{};
    double wallMs{};
    bool unsupported{}, incomplete{}, blocked{};
    MetalCompareTelemetry telemetry;
    std::vector<Submission> submissions;
    std::vector<Bytes> outputs;
};

static id Milliseconds(double value) {
    if (value >= 0 && std::isfinite(value)) return @(value);
    return NSNull.null;
}

static void Issue(NSMutableArray* issues, NSString* issue) {
    if (issue && ![issues containsObject:issue]) [issues addObject:issue];
}

static Sample Replay(const Workload& workload, GuestMemoryMap& memory, DirectMetalBackend& backend,
                     NSMutableArray* issues) {
    Sample sample;
    const auto before = backend.GetTelemetry();
    // Blob offsets can follow an odd number of data bytes. Submit only
    // naturally aligned command words and keep any host copies out of CPU timing.
    std::vector<Word> root, constants;
    auto words = [&](auto& buffer, U64 offset, U64 bytes) -> const Word* {
        if (!bytes) return nullptr;
        buffer.resize(bytes / sizeof(Word));
        std::memcpy(buffer.data(), workload.data.data() + offset, bytes);
        return buffer.data();
    };
    sample.submissions.reserve(workload.steps.size());
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t index = 0; index < workload.steps.size(); ++index) {
        @autoreleasepool {
            const auto& step = workload.steps[index];
            if (step.kind == Step::Kind::Write) {
                backend.NotifyGuestWrite(step.address, step.size);
                Require(memory.WriteDirect(step.address, workload.data.data() + step.offset, step.size),
                        "Guest write failed");
                continue;
            }
            if (step.kind == Step::Kind::Sync) {
                backend.SynchronizeGuestMemory();
                continue;
            }
            const auto* commands = words(root, step.offset, step.size);
            const auto* ccb = words(constants, step.ccbOffset, step.ccbSize);
            backend.SetCompareSubmission(sample.submissions.size());
            const auto submit = ::clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            const auto cpu = ::clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            if (step.kind == Step::Kind::Gfx) {
                backend.SubmitGfx(commands, Word(root.size()), ccb, Word(step.ccbSize / sizeof(Word)), step.address);
            } else if (step.kind == Step::Kind::Asc) {
                backend.SubmitAsc(step.queue, commands, Word(root.size()), step.address);
            } else {
                backend.SubmitDone();
            }
            const auto cpuNs = ::clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu;
            const auto elapsed = ::clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - submit;
            sample.cpuNs += cpuNs;
            sample.submitNs += elapsed;
            sample.submissions.push_back({index, cpuNs, elapsed});
        }
    }
    backend.SynchronizeGuestMemory();
    for (const auto& output : workload.outputs) {
        auto& bytes = sample.outputs.emplace_back(output.size);
        bool gpuOwned = false;
        if (!backend.ResolveCompareOutput(output.address, output.size) ||
            !memory.ReadSubresource(output.address, bytes.data(), bytes.size(), &gpuOwned) || gpuOwned) {
            bytes.clear();
            sample.incomplete = true;
            Issue(issues, [@"Cannot resolve output " stringByAppendingString:@(output.name.c_str())]);
        }
    }
    sample.telemetry = backend.GetCompareTelemetry();
    sample.wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto after = backend.GetTelemetry();
    if (after.graphics_submissions_rejected != before.graphics_submissions_rejected ||
        after.ace_queues_failed != before.ace_queues_failed) {
        sample.unsupported = true;
        Issue(issues, @"Renderer rejected a graphics submission or ACE queue");
    }
    const auto& t = sample.telemetry;
    if (!backend.SubmissionIdle()) {
        sample.blocked = true;
        sample.incomplete = true;
        Issue(issues, @"PM4 work remained pending at the end of replay");
    }
    if (!t.complete) {
        sample.incomplete = true;
        Issue(issues, @"Incomplete Metal measurements");
    }
    if (t.draws_skipped || t.compute_skipped || t.draws_submitted != t.draws_encoded) {
        sample.unsupported = true;
        Issue(issues, @"Renderer skipped or failed to encode guest work");
    }
    if (const auto error = backend.LastError(); !error.empty()) {
        sample.unsupported = true;
        Issue(issues, @(error.c_str()));
    }
    return sample;
}

static NSDictionary* Metrics(const Sample& sample) {
    const auto& t = sample.telemetry;
    return @{@"draws_submitted": @(t.draws_submitted), @"draws_encoded": @(t.draws_encoded),
             @"draws_skipped": @(t.draws_skipped), @"compute_encoded": @(t.compute_encoded),
             @"compute_skipped": @(t.compute_skipped), @"compile_ms": Milliseconds(t.compile_ms),
             @"gpu_ms": Milliseconds(t.gpu_ms), @"cpu_submit_ms": @(sample.cpuNs / 1e6),
             @"submit_wall_ms": @(sample.submitNs / 1e6), @"wall_ms": @(sample.wallMs),
             @"peak_bytes": PeakFootprint(), @"iterations": @1};
}

static void RecordPasses(NSMutableDictionary* result, const Sample& sample, const Workload& workload, bool cold) {
    auto* submissions = [NSMutableArray arrayWithCapacity:sample.submissions.size()];
    for (const auto& entry : sample.submissions) {
        const auto& step = workload.steps[entry.step];
        NSString* op = step.kind == Step::Kind::Gfx ? @"gfx" : step.kind == Step::Kind::Asc ? @"asc" : @"done";
        NSString* category = step.category.empty() ? @"unclassified" : @(step.category.c_str());
        [submissions addObject:@{@"step": @(entry.step), @"submission": @(submissions.count), @"op": op,
            @"category": category, @"queue": @(step.queue), @"cpu_submit_ms": @(entry.cpuNs / 1e6),
            @"submit_wall_ms": @(entry.wallNs / 1e6)}];
    }
    const auto& t = sample.telemetry;
    auto* passes = [NSMutableArray array];
    for (id item in Array(ParseJSON(t.passes_json.data(), t.passes_json.size()), 65536)) {
        NSMutableDictionary* row = [Object(item) mutableCopy];
        if (row[@"submission"]) {
            const auto index = Number(row[@"submission"]);
            Require(index < submissions.count, "Unknown submission in pass telemetry");
            row[@"category"] = submissions[index][@"category"];
        }
        [passes addObject:row];
    }
    result[cold ? @"cold_passes" : @"passes"] = passes;
    result[cold ? @"cold_details" : @"details"] = Object(ParseJSON(t.details_json.data(), t.details_json.size()));
    result[cold ? @"cold_submissions" : @"submissions"] = submissions;
}

static NSDictionary* Average(NSArray<NSDictionary*>* samples, NSMutableArray* issues, bool& incomplete) {
    if (!samples.count) return @{@"iterations": @0};
    NSMutableDictionary* metrics = [samples.lastObject mutableCopy];
    metrics[@"iterations"] = @(samples.count);
    for (NSString* key in @[@"draws_submitted", @"draws_encoded", @"draws_skipped", @"compute_encoded",
                            @"compute_skipped", @"compile_ms", @"gpu_ms", @"cpu_submit_ms", @"submit_wall_ms",
                            @"wall_ms"]) {
        double sum = 0;
        const bool time = [key hasSuffix:@"_ms"];
        for (NSDictionary* sample in samples) {
            if (sample[key] == NSNull.null) {
                metrics[key] = NSNull.null;
                break;
            }
            if (!time && ![sample[key] isEqual:metrics[key]]) {
                Issue(issues, @"Inconsistent work counts across measured iterations");
                incomplete = true;
                metrics[key] = NSNull.null;
                break;
            }
            sum += [sample[key] doubleValue];
        }
        if (time && metrics[key] != NSNull.null) metrics[key] = @(sum / samples.count);
    }
    return metrics;
}

static void WriteFile(const fs::path& path, const void* src, std::size_t size) {
    NSData* data = [NSData dataWithBytesNoCopy:const_cast<void*>(src) length:size freeWhenDone:NO];
    Require([data writeToFile:@(path.c_str()) options:NSDataWritingWithoutOverwriting error:nil],
            "Cannot write private replay output");
}

static bool CaptureResult(const Options& options, NSMutableDictionary* result, NSMutableArray* issues) {
    const auto manifest = options.capture / "workload.json";
    const bool saved = fs::is_regular_file(manifest) && fs::is_regular_file(options.capture / "data.bin");
    bool complete = false;
    NSArray* reasons = @[@"Capture did not produce a workload"];
    if (saved) {
        const auto bytes = ReadFile(manifest, 16 * MiB);
        auto* object = Object(ParseJSON(bytes.data(), bytes.size()));
        reasons = Array(object[@"issues"], 65536);
        auto* provenance = Object(object[@"capture"]);
        if (![provenance[@"stage"] isEqual:@(options.captureStage.c_str())])
            reasons = [reasons arrayByAddingObject:@"Capture stage differs from the request"];
        if (![provenance[@"backend"] isEqual:@"legacy"])
            reasons = [reasons arrayByAddingObject:@"Capture backend differs from the request"];
        complete = [object[@"complete"] isEqual:@YES] && !reasons.count;
        if (!complete && !reasons.count) reasons = @[@"Incomplete capture"];
    }
    for (id reason in reasons) Issue(issues, String(reason));
    result[@"capture"] = @{@"stage": @(options.captureStage.c_str()), @"draw": @(options.captureDraw),
                          @"count": @(options.captureCount),
                          @"saved": @(saved), @"complete": @(complete), @"issues": reasons};
    return complete;
}

static int Run(const Options& options, const Workload& workload, NSMutableDictionary* result) {
    NSMutableArray* issues = [workload.issues mutableCopy];
    result[@"issues"] = issues;
    bool incomplete = !workload.complete || issues.count, unsupported = false;
    if (!workload.complete && !issues.count) Issue(issues, @"Incomplete workload");
    auto memory = std::make_unique<GuestMemoryMap>();
    MapWorkload(options.output, workload, *memory);
    DirectMetalBackend backend;
    if (!backend.Initialize(Configuration(options.mode), memory.get()))
        throw std::runtime_error("Metal initialization failed. " + backend.LastError());
    const auto device = backend.GetTelemetry().device_name;
    result[@"device"] = @(device.c_str());
    result[@"scope"] = @{
        @"cold": @"First replay in this process. System Metal caches may be warm.",
        @"warmups": @"Excluded from averages. Compiled pipelines persist across iterations.",
        @"samples": @"Per iteration with zeroed memory and reset guest state.",
        @"outputs": @"Final measured iteration. Any change across warmup or measured iterations is reported.",
        @"passes": @"Final measured iteration. Categories identify the submission processing each pass.",
        @"cpu_submit_ms": @"Submitting thread CPU time inside SubmitGfx, SubmitAsc and SubmitDone.",
        @"submit_wall_ms": @"Elapsed time inside the same submission calls.",
        @"wall_ms": @"Workload steps, synchronization, output readback and measurement collection.",
        @"peak_bytes": @"Process lifetime maximum physical footprint. Excludes compiler services."};
    NSMutableArray* warmups = [NSMutableArray array];
    NSMutableArray* samples = [NSMutableArray array];
    std::vector<Bytes> observed;
    const auto count = options.warmup + options.iterations;
    for (unsigned i = 0; i < count; ++i) {
        @autoreleasepool {
            PrepareSample(workload, *memory, backend, i == 0);
            auto sample = Replay(workload, *memory, backend, issues);
            const bool last = i + 1 == count || sample.blocked;
            unsupported |= sample.unsupported;
            incomplete |= sample.incomplete;
            NSDictionary* metrics = Metrics(sample);
            if (!i) result[@"cold"] = metrics;
            if (i < options.warmup) [warmups addObject:metrics];
            else [samples addObject:metrics];
            if (i && observed != sample.outputs) {
                Issue(issues, @"Outputs changed across repeated replays");
                incomplete = true;
            }
            if (last || i == 0) {
                observed = std::move(sample.outputs);
                RecordPasses(result, sample, workload, !last);
            }
            // A wait on missing state must never resume against the next iteration's bytes.
            if (sample.blocked) break;
        }
    }
    backend.Shutdown();
    Budget::Check();
    if (!options.capture.empty() && !CaptureResult(options, result, issues)) incomplete = true;
    for (std::size_t i = 0; i < workload.outputs.size(); ++i) {
        if (!observed[i].empty()) WriteFile(options.output / (workload.outputs[i].name + ".bin"),
                                           observed[i].data(), observed[i].size());
    }
    result[@"samples"] = samples;
    result[@"warmups"] = warmups;
    result[@"metrics"] = Average(samples, issues, incomplete);
    result[@"status"] = incomplete ? @"incomplete" : unsupported ? @"unsupported" : @"ok";
    return (incomplete || unsupported) ? 3 : 0;
}

static int Main(int argc, char** argv) {
    ::umask(0077);
    Options options;
    NSMutableDictionary* result = [@{@"version": @1, @"status": @"error", @"metrics": @{}, @"issues": @[]} mutableCopy];
    bool opened = false;
    int code = 2;
    try {
        options.Parse(argc, argv);
        result[@"mode"] = @(options.mode.c_str());
        fs::create_directories(options.output);
        Require(fs::is_directory(fs::symlink_status(options.output)) && fs::is_empty(options.output),
                "Replay requires an empty output directory");
        opened = true;
        code = 4;
        result[@"backend_flags"] = options.ConfigureEnvironment();
        Budget budget;
        code = 2;
        const Workload workload(options.workload);
        if (!options.capture.empty()) {
            Require(workload.complete && !workload.issues.count, "Cannot capture an incomplete workload");
            Require(!::setenv("ARMGT_COMPARE_CAPTURE_SOURCE_ORIGIN", workload.origin.c_str(), 1),
                    "Cannot set capture source origin");
        }
        code = 4;
        code = Run(options, workload, result);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "armGT Compare failed. %s\n", e.what());
        result[@"issues"] = @[@(e.what())];
    }
    if (opened) {
        try {
            NSData* json = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nil];
            Require(json != nil, "Cannot serialize replay result");
            WriteFile(options.output / "result.json", json.bytes, json.length);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "armGT Compare failed. %s\n", e.what());
            return 4;
        }
    }
    return code;
}

} // namespace armgt::compare

int main(int argc, char** argv) {
    @autoreleasepool {
        return armgt::compare::Main(argc, argv);
    }
}
