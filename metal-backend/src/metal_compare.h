#pragma once

// Included by metal_backend.mm for the offline replay tool only. Selection
// and encoding share the backend mutex. Capture does not run on the workers.
struct CompareRecorder {
    static constexpr std::size_t kMaxPasses = 16384, kMaxCommands = 8192, kMaxBindings = 65536;
    static std::string Digest(std::span<const std::uint32_t> words) {
        if (words.empty() || words.size_bytes() > UINT32_MAX) return {};
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> bytes{};
        CC_SHA256(words.data(), static_cast<CC_LONG>(words.size_bytes()), bytes.data());
        static constexpr char hex[] = "0123456789abcdef";
        std::string hash;
        hash.reserve(2 * bytes.size());
        for (auto byte : bytes) {
            hash += hex[byte >> 4];
            hash += hex[byte & 15u];
        }
        return hash;
    }
    struct Build {
        std::string stage, reason;
        std::uint64_t translate{}, pipeline{}, compute{};
        unsigned attempts{};
        void Reject(std::string_view where, std::string_view why = {}) {
            stage = where;
            reason = why.empty() ? stage : std::string(why.substr(0, 256));
        }
    };
    // Only the calling thread, while inside the synchronous capture function.
    static inline thread_local Build* capturing{};
    struct Binding {
        const char* stage;
        MetalTessellationBinding layout;
        std::size_t draw;
        NSUInteger width{}, height{}, layers{}, levels{}, format{}, bytes{};
        std::uint64_t texture_id{};
        bool bound{};
        void Texture(id<MTLTexture> tex) {
            if (!tex) return;
            bound = true;
            if (@available(macOS 13.0, *)) texture_id = tex.gpuResourceID._impl;
            width = tex.width;
            height = tex.height;
            layers = tex.arrayLength;
            levels = tex.mipmapLevelCount;
            format = tex.pixelFormat;
        }
        void Describe(const MetalFastResource& r) {
            using Tag = MetalFastResource::Tag;
            if (r.tag == Tag::Texture || r.tag == Tag::SampledTexture) Texture(r.texture);
            else if (r.tag == Tag::Sampler) bound = r.sampler != nil;
            else if (r.tag == Tag::Buffer) { bound = r.buffer != nil; bytes = r.length; }
        }
        void Describe(const MetalTessellationResource& r) {
            if (const auto* t = std::get_if<id<MTLTexture>>(&r)) Texture(*t);
            else if (const auto* t = std::get_if<MetalTessellationSampledTexture>(&r)) Texture(t->texture);
            else if (const auto* b = std::get_if<MetalTessellationBuffer>(&r)) {
                bound = b->buffer != nil;
                bytes = b->length;
            } else if (const auto* s = std::get_if<id<MTLSamplerState>>(&r)) bound = *s != nil;
        }
    };
    struct MissingCode {
        std::uint64_t vs, ps, generation, sequence;
    };
    struct Pass : Build {
        MetalShaderWords vs, ps;
        std::shared_ptr<const MetalGuestShader> cs;
        std::optional<MissingCode> missing;
        std::optional<std::size_t> submission;
        const char* kind{};
        const char* route{};
        std::size_t ordinal{}, submitted{}, encoded{};
        std::uint32_t color_mask{}, color_info{}, z_info{}, primitive{};
        std::optional<std::uint64_t> selection;
        std::uint64_t prepare_ns{}, depth_ns{}, vertex_ns{}, image_ns{}, texture_ns{}, binding_ns{}, encode_ns{}, sync_ns{};
        std::vector<Binding> bindings;
        std::vector<std::size_t> commands;
        unsigned site{};
        std::optional<unsigned> failed_slot;
        bool dispatch{}, skipped{};
    };
    struct Interval {
        metal::GpuCommandTimes times{};
        id<MTLCommandBuffer> pending = nil;
        Pass* owner{};
    };
    bool active{}, complete{true};
    MetalTelemetry before;
    const GuestMemoryMap* diagnostic_memory{};
    std::uint64_t selection_generation{}, selection_sequence{};
    std::optional<std::size_t> submission;
    std::deque<Pass> passes;
    std::vector<Interval> commands;
    std::unordered_map<const void*, std::size_t> outstanding;
    std::size_t binding_count{}, draws{}, dispatches{}, raster_encoded{}, specials{}, compute_skipped{};
    std::uint64_t selection_ns{}, sync_ns{}, readback_ns{}, batch_selection_ns{};
    Pass* current{};
    const MetalGuestDraw* base{};
    std::vector<Build> builds;
    MetalDirectRasterCapture capture;

    struct Timer {
        std::uint64_t* value;
        std::uint64_t begin;
        explicit Timer(std::uint64_t* p) : value(p), begin(p ? FastPerfNowNs() : 0) {}
        void Stop() {
            if (value) *value += FastPerfNowNs() - begin;
            value = nullptr;
        }
        ~Timer() { Stop(); }
        Timer(const Timer&) = delete;
        Timer& operator=(const Timer&) = delete;
    };
    template<class T>
    Timer Time(T field) { return Timer{current ? &(current->*field) : nullptr}; }

    Pass* New() {
        if (!active) return nullptr;
        if (passes.size() >= kMaxPasses) { complete = false; return nullptr; }
        auto& row = passes.emplace_back();
        row.submission = submission;
        return &row;
    }
    template<class Resources>
    void Bind(const char* stage, std::span<const MetalTessellationBinding> bindings,
              const Resources& resources, std::size_t draw = 0) {
        if (!current) return;
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (binding_count >= kMaxBindings) { complete = false; return; }
            ++binding_count;
            auto& reflected = current->bindings.emplace_back(Binding{stage, bindings[i], draw});
            if (i < resources.size()) reflected.Describe(resources[i]);
        }
    }
    void BindRaster(const MetalRasterPipeline& pipeline, std::span<const MetalRasterDraw> batch) {
        if (!current) return;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            Bind("vs", pipeline.VertexBindings(), batch[i].fast_resources[0], current->encoded + i);
            Bind("ps", pipeline.FragmentBindings(), batch[i].fast_resources[1], current->encoded + i);
        }
    }
    void Reap(bool wait) {
        for (auto it = outstanding.begin(); it != outstanding.end();) {
            auto& record = commands[it->second];
            auto command = record.pending;
            auto status = command.status;
            if (status < MTLCommandBufferStatusCompleted) {
                if (!wait) { ++it; continue; }
                if (status >= MTLCommandBufferStatusCommitted) {
                    [command waitUntilCompleted];
                    status = command.status;
                }
            }
            if (status == MTLCommandBufferStatusCompleted) {
                record.times.start = command.GPUStartTime;
                record.times.end = command.GPUEndTime;
            } else {
                complete = false;
            }
            record.pending = nil;
            it = outstanding.erase(it);
        }
    }
    void Command(id<MTLCommandBuffer> command, metal::GpuWork work) {
        if (!active || !command) return;
        auto key = (__bridge const void*)command;
        if (!outstanding.contains(key)) {
            if (commands.size() >= kMaxCommands) { complete = false; return; }
            if (outstanding.size() >= 16) Reap(false);
            outstanding.emplace(key, commands.size());
            commands.push_back({{0, 0, work}, command, current});
        }
        const auto i = outstanding.at(key);
        if (commands[i].owner != current) commands[i].owner = nullptr;
        if (current && (current->commands.empty() || current->commands.back() != i))
            current->commands.push_back(i);
    }

    // One row per selected guest batch, per unselected draw, or per compute
    // dispatch. Metal may fuse multiple rows into a single command buffer.
    struct Scope {
        CompareRecorder& sample;
        Pass* previous;
        const PerfTelemetry& perf;
        std::uint64_t start{}, geometry{}, snapshots{}, wait{};
        Scope(CompareRecorder& recorder, const PerfTelemetry& counters, Pass* pass)
            : sample(recorder), previous(recorder.current), perf(counters) {
            sample.current = pass;
            if (!pass) return;
            start = FastPerfNowNs();
            geometry = perf.raster_geom_ns;
            snapshots = perf.raster_snap_ns;
            wait = perf.compute_wait_ns;
        }
        ~Scope() {
            if (auto* p = sample.current) {
                p->prepare_ns += FastPerfNowNs() - start;
                p->vertex_ns += perf.raster_geom_ns - geometry;
                p->binding_ns += perf.raster_snap_ns - snapshots;
                p->sync_ns += perf.compute_wait_ns - wait;
            }
            sample.current = previous;
        }
    };
    void BeginGraphics(std::span<const MetalGuestDraw> input) {
        if (!active) return;
        base = input.data();
        builds.clear();
        builds.resize(input.size());
    }
    void Legacy(const MetalGuestDraw& draw, std::uint64_t ns, std::string_view error) {
        if (!active) return;
        auto& b = builds.at(&draw - base);
        b.translate += ns;
        ++b.attempts;
        if (!error.empty()) b.Reject("legacy", error);
    }
    // A cold strict run must not count compilation latency as an unsupported
    // draw. Only real native captures can enter the strict cache. Selection is
    // repeated with normal live-memory checks after the immutable build.
    std::optional<std::vector<MetalGraphicsBatch>> Select(
        const MetalShaderInputMemory& memory, std::span<const MetalGuestDraw> input, MetalBackendConfig& config,
        const MetalGraphicsProgramCompilers& compilers, std::string& error, MetalGraphicsProgramIndex& index,
        std::uint64_t epoch, const MetalDepthStrideTable& depth) {
        diagnostic_memory = &memory.map;
        selection_generation = memory.map.MappingGeneration();
        selection_sequence = memory.map.RendererWriteSequence();
        MetalGraphicsProgramCompilers native;
        native.direct_only = true;
        native.direct_fragment = config.compile_graphics_programs.direct_fragment;
        const auto select = [&](auto draws, const auto& routes) {
            return ResolveMetalGraphicsBatches(memory, draws, config.verified_raster_programs,
                config.verified_tessellation_programs, routes, error, &config.verified_geometry_programs,
                &index, epoch, depth);
        };
        auto warm = select(input, native);
        if (!warm) return std::nullopt;
        // An EQAA initializer is a side effect of a missing program. It
        // does not satisfy the original draw, which still needs a pipeline.
        const auto ready = [](const MetalGraphicsBatch& batch, const MetalGuestDraw& draw) {
            return batch.kind != MetalGraphicsProgramKind::EliminateFastClear ||
                ((draw.state.shaders.color_control >> 4) & 7u) == 2;
        };
        bool added = false;
        auto batch = warm->begin();
        for (std::size_t i = 0; i < input.size();) {
            if (batch != warm->end() && batch->first_draw == i) {
                const auto& hit = *batch++;
                if (ready(hit, input[i])) {
                    i += hit.draw_count;
                    continue;
                }
            }
            const auto draw = i++;
            if (added) {
                // A previous draw may have compiled the same specialization.
                auto hit = select(input.subspan(draw, 1), native);
                if (!hit) return std::nullopt;
                if (!hit->empty() && ready(hit->front(), input[draw])) continue;
            }
            auto& b = builds[draw];
            std::size_t bytes{};
            ++b.attempts;
            const auto start = FastPerfNowNs();
            auto build = [&] {
                struct CaptureScope {
                    Build* saved;
                    ~CaptureScope() { capturing = saved; }
                } scope{std::exchange(capturing, &b)};
                return capture(memory, input[draw], bytes);
            }();
            const auto ready = FastPerfNowNs();
            b.translate += ready - start;
            if (!build) continue;
            auto profile = build();
            b.pipeline += FastPerfNowNs() - ready;
            if (profile && profile->direct) {
                config.verified_raster_programs.push_back(std::move(*profile));
                added = true;
            } else {
                b.Reject("pipeline", "Direct pipeline creation failed");
            }
        }
        if (!added && compilers.direct_only) return warm;
        return select(input, compilers);
    }
    Pass* Graphics(std::span<const MetalGuestDraw> input, std::size_t first, std::size_t count,
                   const char* kind) {
        auto* p = New();
        if (!p) return nullptr;
        const auto& state = input[first].state;
        p->ordinal = draws + first;
        p->submitted = count;
        if (input.size() == count) p->selection = batch_selection_ns;
        p->kind = kind;
        p->color_mask = state.color_target_mask;
        p->color_info = state.color.info;
        p->z_info = state.depth.z_info;
        p->primitive = state.primitive;
        for (std::size_t i = first; i < first + count; ++i) {
            auto& b = builds[i];
            p->translate += b.translate;
            p->pipeline += b.pipeline;
            p->attempts += b.attempts;
            if (!b.stage.empty()) p->Reject(b.stage, b.reason);
        }
        return p;
    }
    void Omitted(std::span<const MetalGuestDraw> input, std::size_t first, std::size_t end,
                 bool direct, const std::string& error) {
        if (!active) return;
        for (auto i = first; i < end; ++i) {
            auto* p = Graphics(input, i, 1, "unselected");
            if (!p) return;
            p->route = direct ? "direct" : "legacy";
            if (direct && diagnostic_memory) {
                const auto& state = input[i].state;
                p->missing = MissingCode{state.Program(MetalGuestGraphicsStage::Vs).Address(),
                    state.Program(MetalGuestGraphicsStage::Ps).Address(), selection_generation, selection_sequence};
            }
            if (p->stage.empty()) p->Reject("selection", error.empty() ? "No verified program" : error);
        }
    }
    Pass* Batch(std::span<const MetalGuestDraw> input, const MetalGraphicsBatch& batch) {
        using Kind = MetalGraphicsProgramKind;
        const char* label = "unknown";
        switch (batch.kind) {
            case Kind::Raster: label = "raster"; break;
            case Kind::DepthOnly: label = "depth"; break;
            case Kind::Tessellation: label = "tessellation"; break;
            case Kind::Geometry: label = "geometry"; break;
            case Kind::EliminateFastClear: label = "eliminate_fast_clear"; break;
            case Kind::ColorResolve: label = "color_resolve"; break;
            case Kind::InitializeTargets: label = "initialize_targets"; break;
        }
        auto* p = Graphics(input, batch.first_draw, batch.draw_count, label);
        if (p) p->route = batch.kind == Kind::EliminateFastClear || batch.kind == Kind::ColorResolve
            ? "attachment" : "legacy";
        return p;
    }
    Pass* Compute(bool direct) {
        auto* p = New();
        if (p) {
            p->dispatch = true;
            p->ordinal = dispatches++;
            p->kind = "compute";
            p->route = direct ? "direct" : "legacy";
        }
        return p;
    }
    void Block(unsigned site, const metal::DirectProducerProbe::Failure* failure) {
        if (!current) return;
        current->site = site;
        if (failure && failure->slot != UINT32_MAX) current->failed_slot = failure->slot;
        if (failure && !failure->request.reason.empty()) current->Reject("image", failure->request.reason);
        if (current->reason.empty()) current->Reject("binding", "Direct live input rejected");
    }
    MetalCompareTelemetry Finish(const MetalTelemetry& after);
};

MetalCompareTelemetry CompareRecorder::Finish(const MetalTelemetry& after) {
    MetalCompareTelemetry out;
    if (!active) return out;
    active = false;
    {
        Timer t{&sync_ns};
        Reap(true);
    }
    out.draws_submitted = after.graphics_draws_decoded - before.graphics_draws_decoded;
    out.draws_encoded = raster_encoded + specials +
        (after.tessellation_draws_encoded - before.tessellation_draws_encoded) +
        (after.geometry_draws_encoded - before.geometry_draws_encoded);
    out.draws_skipped = out.draws_submitted - std::min(out.draws_submitted, out.draws_encoded);
    out.compute_encoded = after.compute_dispatches_encoded - before.compute_dispatches_encoded;
    out.compute_skipped = compute_skipped;
    if (out.draws_encoded > out.draws_submitted || draws != out.draws_submitted) complete = false;
    std::vector<metal::GpuCommandTimes> all;
    for (const auto& cmd : commands) all.push_back(cmd.times);
    const auto gpu = metal::SummarizeGpuTimings(all);
    if (!gpu.missing && !all.empty() && complete) out.gpu_ms = gpu.wall * 1000;
    @autoreleasepool {
        const auto text = [](const std::string& value) -> id {
            if (value.empty()) return NSNull.null;
            return [NSString stringWithUTF8String:value.c_str()] ?: @"invalid diagnostic";
        };
        const auto json = [&](id value) -> std::string {
            auto* data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingSortedKeys error:nil];
            if (!data) { complete = false; return {}; }
            return std::string(static_cast<const char*>(data.bytes), data.length);
        };
        // An early decline may precede shader decoding. Do not trigger GPU
        // readback or identify a draw using a later version of those bytes.
        const auto rejected = [&](std::uint64_t address, const MissingCode& src) -> std::string {
            const auto* memory = diagnostic_memory;
            if (!memory || !address || memory->MappingGeneration() != src.generation) return {};
            auto shader = ReadMetalGuestShader(*memory, address, kMaxMetalGraphicsShaderWords);
            if (!shader) return {};
            const auto size = std::max<std::uint64_t>(shader->code.size() * sizeof(std::uint32_t),
                                                       shader->record_offset + shader->record.size());
            if (memory->WrittenSince(src.sequence, {address, size})) return {};
            return Digest(shader->code);
        };
        const auto ms = [](std::uint64_t ns) { return @(ns * 1.0e-6); };
        auto* rows = [NSMutableArray arrayWithCapacity:passes.size()];
        // Keep only sample-local view ordinals in the report. Different
        // translators can legitimately allocate unrelated Metal resources.
        std::unordered_map<std::uint64_t, std::size_t> views;
        std::uint64_t compile{}, translate{}, pipeline{}, compute{}, vertex{}, image{}, texture{}, depth{}, binding{}, encode{}, wait{};
        for (const auto& p : passes) {
            const auto compile_ns = p.translate + p.pipeline + p.compute;
            compile += compile_ns;
            translate += p.translate;
            pipeline += p.pipeline;
            compute += p.compute;
            vertex += p.vertex_ns;
            image += p.image_ns;
            texture += p.image_ns + p.texture_ns;
            depth += p.depth_ns;
            binding += p.binding_ns;
            encode += p.encode_ns;
            wait += p.sync_ns;
            auto* refs = [NSMutableArray arrayWithCapacity:p.commands.size()];
            std::vector<metal::GpuCommandTimes> own;
            for (auto index : p.commands) {
                [refs addObject:@(index)];
                if (commands[index].owner == &p) own.push_back(commands[index].times);
            }
            const auto timing = metal::SummarizeGpuTimings(own);
            id gpu_ms = !own.empty() && !timing.missing && own.size() == p.commands.size()
                ? @(timing.wall * 1000) : (id)NSNull.null;
            auto* bindings = [NSMutableArray arrayWithCapacity:p.bindings.size()];
            for (const auto& resource : p.bindings) {
                const auto& b = resource.layout;
                static constexpr const char* names[] = {"uniform", "storage", "push", "texture",
                                                       "storage_texture", "sampler", "sampled_texture"};
                const auto kind = static_cast<unsigned>(b.kind);
                NSMutableDictionary* info = [@{@"stage": @(resource.stage),
                    @"kind": @(kind < std::size(names) ? names[kind] : "unknown"), @"set": @(b.descriptor_set),
                    @"binding": @(b.descriptor_binding), @"slot": @(b.metal_index), @"count": @(b.count),
                    @"writable": @(b.writable), @"bound": @(resource.bound)} mutableCopy];
                if (!p.dispatch) info[@"draw"] = @(p.ordinal + resource.draw);
                if (resource.bytes) info[@"bytes"] = @(resource.bytes);
                if (resource.width) {
                    if (resource.texture_id) {
                        const auto it = views.try_emplace(resource.texture_id, views.size()).first;
                        info[@"texture_view"] = @(it->second);
                    }
                    info[@"width"] = @(resource.width);
                    info[@"height"] = @(resource.height);
                    info[@"layers"] = @(resource.layers);
                    info[@"levels"] = @(resource.levels);
                    info[@"metal_format"] = @(resource.format);
                }
                [bindings addObject:info];
            }
            auto vs = p.missing ? rejected(p.missing->vs, *p.missing) : Digest(p.vs.Get());
            auto ps = p.missing ? rejected(p.missing->ps, *p.missing) : Digest(p.ps.Get());
            auto cs = p.cs ? Digest(p.cs->code) : std::string{};
            NSMutableDictionary* row = [@{@"kind": @(p.kind), @"route": @(p.route), @"stage": text(p.stage),
                @"reason": text(p.reason), @"vs": text(vs), @"ps": text(ps), @"cs": text(cs),
                @"bindings": bindings, @"command_buffers": refs,
                @"metrics": @{@"selection_ms": p.selection ? ms(*p.selection) : (id)NSNull.null,
                    @"compile_ms": ms(compile_ns), @"compile_attempts": @(p.attempts),
                    @"translate_ms": ms(p.translate), @"pipeline_ms": ms(p.pipeline), @"compute_compile_ms": ms(p.compute),
                    @"cpu_pass_ms": p.prepare_ns ? ms(p.prepare_ns) : (id)NSNull.null, @"vertex_ms": ms(p.vertex_ns),
                    @"direct_images_ms": ms(p.image_ns), @"depth_ms": ms(p.depth_ns),
                    @"texture_ms": ms(p.image_ns + p.texture_ns),
                    @"bindings_ms": ms(p.binding_ns), @"raster_encode_ms": ms(p.encode_ns),
                    @"compute_wait_ms": ms(p.sync_ns), @"gpu_ms": gpu_ms}} mutableCopy];
            if (p.submission) row[@"submission"] = @(*p.submission);
            if (p.site) row[@"site"] = @(p.site);
            if (p.failed_slot) row[@"failed_slot"] = @(*p.failed_slot);
            if (p.dispatch) {
                row[@"dispatch"] = @(p.ordinal);
                row[@"compute_encoded"] = @(p.encoded);
                row[@"compute_skipped"] = @(p.skipped ? 1 : 0);
            } else {
                row[@"first_draw"] = @(p.ordinal);
                row[@"draws_submitted"] = @(p.submitted);
                row[@"draws_encoded"] = @(p.encoded);
                row[@"draws_skipped"] = @(p.submitted - std::min(p.submitted, p.encoded));
                row[@"primitive"] = @(p.primitive);
                row[@"color_mask"] = @(p.color_mask);
                row[@"color_info"] = @(p.color_info);
                row[@"z_info"] = @(p.z_info);
            }
            [rows addObject:row];
        }
        auto* buffers = [NSMutableArray arrayWithCapacity:commands.size()];
        for (const auto& cmd : commands) {
            const auto& t = cmd.times;
            [buffers addObject:@{@"queue": t.work == metal::GpuWork::Ace ? @"ace" : @"gfx",
                @"gpu_ms": t.start > 0 && t.end > t.start && std::isfinite(t.end)
                    ? @((t.end - t.start) * 1000) : (id)NSNull.null}];
        }
        out.passes_json = json(rows);
        out.details_json = json(@{@"selection_ms": ms(selection_ns), @"translate_ms": ms(translate),
            @"pipeline_ms": ms(pipeline), @"compute_compile_ms": ms(compute),
            @"sync_ms": ms(sync_ns), @"readback_ms": ms(readback_ns), @"vertex_ms": ms(vertex),
            @"direct_images_ms": ms(image), @"depth_ms": ms(depth), @"bindings_ms": ms(binding),
            @"texture_ms": ms(texture),
            @"raster_encode_ms": ms(encode), @"compute_wait_ms": ms(wait), @"attachment_ops": @(specials),
            @"command_buffers": buffers, @"gpu_missing": @(gpu.missing),
            @"gfx_ace_overlap_ms": !gpu.missing && !all.empty() ? @(gpu.graphics_ace_overlap * 1000) : (id)NSNull.null});
        if (complete) out.compile_ms = compile * 1e-6;
    }
    out.complete = complete;
    return out;
}
