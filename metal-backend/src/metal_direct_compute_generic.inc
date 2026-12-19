// Generic wave-accurate GCN (Sea Islands) compute translator.
//
// Included inside metal_direct_compute.cpp's anonymous namespace. It
// reuses Buffer, Inputs and the snapshot/refresh machinery there.
//
// Model: one guest wave64 is one Metal simdgroup of 32 threads. Each
// Metal thread runs two guest lanes: half 0 is lane L, half 1 is lane
// L + 32. SGPRs, SCC, VCC and EXEC are ordinary per-thread variables.
// They stay uniform across the simdgroup because each of their inputs is
// uniform: constants, table words, simd ballots and shuffles. All guest
// control flow is scalar, so every Metal branch is simdgroup-uniform.
// VGPRs hold two values per thread. Vector instructions are evaluated
// for each half under its EXEC bit and keep inactive lanes unchanged.
// Comparisons ballot both halves into the exact 64-bit guest lane mask.
// Basic blocks become cases of a switch inside a loop, which admits any
// reducible or irreducible guest control flow, including loops.

class Generic {
public:
    Generic(const MetalGuestComputeDispatch& d, bool liverpool_raw_buffers)
        : dispatch(d), liverpool(liverpool_raw_buffers) {}

    bool Translate(std::span<const U> code, const MetalShaderInputReader& read, Text& error) {
        if (!Setup(error) || !DecodeProgram(code, error) || !Analyze(error)) return false;
        if (!ReadSnapshot(read)) {
            error = "Direct generic compute cannot read the guest descriptor table (" +
                    std::to_string(layout.base.count) + " words, " + std::to_string(defs.size()) + " tables)";
            return false;
        }
        for (U b = 0; b < blocks.size(); ++b) {
            if (!EmitBlock(b, error)) return false;
        }
        if (!Finish(error)) return false;
        return true;
    }

    // A masked XY store after a scalar sampling loop. Prove the six-block
    // control-flow shape, not a particular filter or a shader identifier.
    std::optional<MetalDirectComputeOverwrite> Overwrite() const {
        // Keep this opt-in until raster consumers can resolve the older
        // color allocations preserved for padding without a readback.
        static const bool enabled = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_GENERIC_OVERWRITE");
            return v && std::string_view(v) == "1";
        }();
        if (!enabled || dispatch.workgroup_size != std::array<U, 3>{8, 8, 1} || tid < 1 ||
            users != 2 || tgid_reg[0] != 2 || tgid_reg[1] != 3 || blocks.size() != 6 ||
            layout.base.tables.size() != 2 || layout.images.empty()) return {};
        const auto& table = layout.base.tables[1];
        if (table.kind != 1 || table.parent || table.first || table.start != kUserWords ||
            table.offset != kInvalid || table.length < 10) return {};
        // s[2:3] initially identify the group. Shift by 3, add local IDs
        // (SAD(gy,0,y) on Y), then NOR the two out-of-range ballots.
        constexpr U prefix[] = {
            0xbeeb03ff, 0x8f6a8302, 0x8f048303, 0xc0410108, 0x4a00006a,
            0xd2ba0001, 0xbf8c007f, 0xd1860004, 0x7d860002, 0x8dea046a, 0xbeea246a,
        };
        const auto branches = [&](U b, U op, U target) {
            const auto& last = ins[blocks[b].end - 1];
            return last.format == Format::Sopp && last.opcode == op &&
                   blocks[b].successors.size() == (op == 2 ? 1u : 2u) &&
                   blocks[b].successors.front() == target;
        };
        if (blocks[0].end != std::size(prefix) + 1 || !branches(0, 8, 5) ||
            !branches(2, 4, 4) || !branches(3, 2, 2) || blocks[5].first + 1 != ins.size() ||
            ins.back().lo != 0xbf810000u) return {};
        for (U j = 0; j < std::size(prefix); ++j) if (ins[j].lo != prefix[j]) return {};
        if (ins[5].hi != 0x04050004 || ins[7].hi != 0x00020203) return {};
        // All active lanes reach the store. s106 starts at zero and the
        // sole backedge increments it exactly once. Bound the trip count
        // at use: two blocks per iteration, well below the 2^22 guard.
        bool zero = false, inc = false, store = false;
        std::optional<U> bound;
        for (U b = 1; b <= 4; ++b) {
            const auto& block = blocks[b];
            if (block.first == block.end || (b == 1 && block.successors.empty()) ||
                (b == 4 && block.successors.empty())) return {};
            for (U j = block.first; j < block.end; ++j) {
                const auto& x = ins[j];
                if (j + 1 == block.end && (b == 2 || b == 3)) continue;
                switch (x.format) {
                case Format::Sop1:
                    if (b != 1 || zero || x.lo != 0xbeea0380u) return {};
                    zero = true;
                    break;
                case Format::Sop2:
                    if (b != 3 || inc || x.lo != 0x816a816au) return {};
                    inc = true;
                    break;
                case Format::Sopc:
                    if (b != 2 || j + 2 != block.end || x.lo != 0xbf04186au) return {};
                    break;
                case Format::Sopp:
                    if (x.opcode != 12) return {};
                    break;
                case Format::Smrd: {
                    const U dst = (x.lo >> 15) & 127u;
                    if (x.opcode > 4 || (x.lo & 0x7f00u) != 0x100u) return {};
                    if (dst == 24 && x.opcode == 0 && b == 1 && !bound) {
                        bound = table.start + (x.lo & 255u);
                    } else if (dst + (1u << x.opcode) > (dst > 24 ? 104u : 24u)) return {};
                    break;
                }
                // Only single-result arithmetic and samples above v[0:1].
                case Format::Vop1:
                    if (x.opcode != 1 && x.opcode != 5 && x.opcode != 6 && x.opcode != 37 && x.opcode != 42) return {};
                    if (((x.lo >> 17) & 255u) < 2) return {};
                    break;
                case Format::Vop2:
                    if (x.opcode != 3 && x.opcode != 4 && x.opcode != 5 && x.opcode != 8 &&
                        x.opcode != 15 && x.opcode != 16 && x.opcode != 31) return {};
                    if (((x.lo >> 17) & 255u) < 2) return {};
                    break;
                case Format::Vop3:
                    if (x.opcode != 264 && x.opcode != 287 && x.opcode != 321 && x.opcode != 426) return {};
                    if ((x.lo & 255u) < 2) return {};
                    break;
                case Format::Mimg:
                    if (x.lo == 0xf09c0100u && ((x.hi >> 8) & 255u) >= 2) break;
                    if (b != 4 || store || x.lo != 0xf0200100u || x.hi != 0x00000200u) return {};
                    store = true;
                    break;
                default: return {};
                }
            }
        }
        if (!zero || !inc || !bound || !store || blocks[2].end < blocks[2].first + 2 ||
            ins[blocks[2].end - 2].lo != 0xbf04186au) return {};
        for (U j = 0; j < layout.images.size(); ++j) {
            const auto& img = layout.images[j];
            if (!img.writable) continue;
            if (img.null || img.read || img.sampled || img.offset != table.start ||
                img.type != MetalGuestTextureType::Texture2D || img.format != TextureFormat::R8Unorm) return {};
            const auto binding = kImageBinding + j;
            return MetalDirectComputeOverwrite{
                .lod = {0, binding, 0, false, true, {}},
                .coverage = {.descriptor_set = 0, .descriptor_binding = binding,
                    .group_size = dispatch.workgroup_size,
                    .exclusive_bounds = std::array<U, 3>{table.start + 8, table.start + 9, 0},
                    .bounded_loop_word = bound}};
        }
        return {};
    }

    std::array<U, 3> HostThreads() const { return {waves * 32u, 1u, 1u}; }

    void Build(MetalVerifiedComputeProgram& program, MetalTessellationMslStage& msl) {
        auto& stage = program.stage;
        auto& src = msl.shader.source;
        msl.shader.entry_point = "armgt_direct_compute";
        msl.uses_buffer_sizes = true;
        src = "#include <metal_stdlib>\nusing namespace metal;\n";
        src += direct::VectorHelpers();
        src += kGenericHelpers;
        if (uses_f64) src += kF64Helpers;
        src += helpers;
        src += "kernel void " + msl.shader.entry_point +
               "(\n    uint3 group [[threadgroup_position_in_grid]],"
               "\n    uint lane [[thread_index_in_simdgroup]],"
               "\n    uint wave [[simdgroup_index_in_threadgroup]],"
               "\n    constant uint* bytes [[buffer(" + std::to_string(MetalTessellationBufferSlots::sizes) + ")]]";
        MetalVerifiedShaderSrt srt{};
        src += ",\n    const device uint* u [[buffer(0)]]";
        msl.resources.push_back({Kind::StorageBuffer, 0, 0, 0, {}, 1});
        srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0, 0, {}};
        const bool any_writable_buf = std::ranges::any_of(layout.base.buffers, [](const Buffer& x) {
            return !x.null && x.writable;
        });
        for (U i = 0; i < layout.base.buffers.size(); ++i) {
            const auto& b = layout.base.buffers[i];
            if (b.null) continue;
            const U slot = i + 1;
            const auto name = std::to_string(slot);
            src += ",\n    ";
            if (!b.writable && !any_writable_buf) src += "const ";
            src += "device uint* b" + name + " [[buffer(" + name + ")]]";
            msl.resources.push_back({Kind::StorageBuffer, 0, slot, slot, {}, 1, false, b.writable, true});
            auto& binding = stage.buffers.emplace_back(MetalVerifiedShaderBuffer{
                0, slot, b.offset, b.stride, b.control, {}, {}, b.writable});
            if (!b.vector_access || b.liverpool || b.unbound) {
                binding.relaxed_bounds = !b.vector_access || b.unbound;
                binding.resolve = [b](const auto&, auto words, const GuestMemoryMap* map) {
                    return b.Resolve(words, map);
                };
            }
        }
        for (U w = 0; w < layout.windows.size(); ++w) {
            const U slot = WindowSlot(w);
            const U lo = layout.windows[w];
            src += ",\n    const device uint* w" + std::to_string(w) + " [[buffer(" + std::to_string(slot) + ")]]";
            msl.resources.push_back({Kind::StorageBuffer, 0, slot, slot, {}, 1, false, false, true});
            auto& binding = stage.buffers.emplace_back(MetalVerifiedShaderBuffer{0, slot, lo, 0, 0, {}, {}, false});
            binding.relaxed_bounds = true;
            binding.resolve = [lo](const auto&, auto words, const GuestMemoryMap* map)
                -> std::optional<MetalGuestShaderBuffer> {
                if (lo + 1 >= words.size()) return std::nullopt;
                const std::uint64_t address = words[lo] | (std::uint64_t{words[lo + 1]} << 32);
                if (!address || (address & 3u)) return std::nullopt;
                std::uint64_t size = 64u << 10;
                if (map) {
                    const auto region = map->FindUmaRegion(address, 4);
                    if (!region) return std::nullopt;
                    size = std::min<std::uint64_t>(region->guest_vaddr + region->size_bytes - address, kWindowBytes);
                }
                return MetalGuestShaderBuffer{address, size & ~std::uint64_t{3}, 0, 0};
            };
        }
        if (uses_lds && lds_device) {
            const auto name = std::to_string(kLdsSlot);
            src += ",\n    uint3 groups [[threadgroups_per_grid]], device uint* ldsd [[buffer(" + name + ")]]";
            msl.resources.push_back({Kind::StorageBuffer, 0, kLdsSlot, kLdsSlot, {}, 1, false, true, true});
            auto& binding = stage.buffers.emplace_back(MetalVerifiedShaderBuffer{0, kLdsSlot, 0, 0, 0, {}, {}, true});
            binding.kind = MetalVerifiedShaderBuffer::Kind::SharedMemory;
        }
        if (uses_gds) {
            const auto name = std::to_string(kGdsSlot);
            src += ",\n    device uint* gds [[buffer(" + name + ")]]";
            msl.resources.push_back({Kind::StorageBuffer, 0, kGdsSlot, kGdsSlot, {}, 1, false, true, true});
            auto& binding = stage.buffers.emplace_back(MetalVerifiedShaderBuffer{0, kGdsSlot, 0, 0, 0, {}, {}, true});
            binding.kind = MetalVerifiedShaderBuffer::Kind::GdsBuffer;
        }
        for (U j = 0; j < layout.images.size(); ++j) {
            const auto& img = layout.images[j];
            if (img.null) continue;
            const auto name = std::to_string(j);
            src += ",\n    " + img.MslType() + " t" + name + " [[texture(" + name + ")]]";
            msl.resources.push_back({img.writable ? Kind::StorageTexture : Kind::Texture, 0,
                                     kImageBinding + j, j, {}, 1, false, img.writable});
            stage.images.push_back({0, kImageBinding + j, img.offset, img.format, img.type, {}, false,
                                    img.writable});
        }
        src += ") {\n";
        src += Prologue();
        src += body;
        src += "        default: return;\n        }\n    }\n}\n";
        srt.dword_count = layout.base.FlatCount();
        srt.refresh = [l = layout](const auto& memory, auto regs, auto out, auto& error) {
            if (l.Refresh(memory, regs, out)) return true;
            error = "Direct generic compute descriptor or table changed";
            return false;
        };
        stage.program.matches_specialization = [l = layout, address = uses_getpc ? dispatch.shader_address : 0](
                                                    const auto& memory, const auto& program) {
            // S_GETPC_B64 results are compiled in.
            if (address && program.Address() != address) return false;
            std::vector<U> table(l.base.FlatCount());
            return l.Refresh(memory, program.UserData(), std::span{table});
        };
        stage.srt = std::move(srt);
        program.host_threads = HostThreads();
    }

private:
    // ---- Static resources -------------------------------------------------

    struct GImage {
        U offset = kInvalid;
        TextureFormat format{};
        MetalGuestTextureType type = MetalGuestTextureType::Texture2D;
        char kind = 'f'; // f, u or i
        U dims = 2;      // coordinate count without array layer
        bool array = false;
        bool writable = false;
        bool read = false;    // integer reads or size queries
        bool sampled = false; // filtered sampling
        bool null = false;    // inactive T# (TYPE bit 3 clear): reads 0, drops writes
        U type_word = 0;      // T# bits 28..31 at compile time
        U format_word = 0;    // T# word 1 format fields

        Text MslType() const {
            const Text scalar = kind == 'u' ? "uint" : kind == 'i' ? "int" : "float";
            const Text access = writable ? (read || sampled ? "access::read_write" : "access::write")
                                         : "access::sample";
            const Text base = type == MetalGuestTextureType::Texture3D ? "texture3d" :
                              array ? "texture2d_array" : "texture2d";
            return base + "<" + scalar + ", " + access + ">";
        }
    };

    // Scalar ALU evaluation for derived descriptor words. Codes 0..44 are
    // SOP2 opcodes (4, 5 and 10 take z as carry or condition), 64..68 are
    // SCC results, 100 + n are SOP1 opcodes and 200 + n are SOPC opcodes.
    static U Alu(U code, U x, U y, U z) {
        using I = std::int32_t;
        using L = std::uint64_t;
        switch (code) {
        case 0: case 2: return x + y;
        case 1: case 3: return x - y;
        case 4: return x + y + z;
        case 5: return x - y - z;
        case 6: return I(x) < I(y) ? x : y;
        case 7: return x < y ? x : y;
        case 8: return I(x) > I(y) ? x : y;
        case 9: return x > y ? x : y;
        case 10: return z ? x : y;
        case 14: return x & y;
        case 16: return x | y;
        case 18: return x ^ y;
        case 20: return x & ~y;
        case 22: return x | ~y;
        case 24: return ~(x & y);
        case 26: return ~(x | y);
        case 28: return ~(x ^ y);
        case 30: return x << (y & 31u);
        case 32: return x >> (y & 31u);
        case 34: return U(I(x) >> (y & 31u));
        case 36: return ((1u << (x & 31u)) - 1u) << (y & 31u);
        case 38: return x * y;
        case 39:
        case 40: {
            const U off = y & 31u, width = (y >> 16) & 127u;
            if (!width) return 0u;
            if (width >= 32u) return code == 40 ? U(I(x) >> off) : x >> off;
            U v = (x >> off) & ((1u << width) - 1u);
            if (code == 40 && ((v >> (width - 1u)) & 1u)) v |= ~((1u << width) - 1u);
            return v;
        }
        case 44: {
            const auto d = std::int64_t(I(x)) - I(y);
            return U(d < 0 ? -d : d);
        }
        case 64: return x + y < x;
        case 65: return U((L{x} + y + z) >> 32);
        case 66: return y > x;
        case 67: return L{y} + z > x;
        case 68: return x != 0u;
        case 107: return ~x;
        case 111: {
            U r = 0;
            for (U b = 0; b < 32; ++b) r |= ((x >> b) & 1u) << (31u - b);
            return r;
        }
        case 115: return U(std::popcount(x));
        case 125: return U(I(std::int8_t(x)));
        case 126: return U(I(std::int16_t(x)));
        case 200: return x == y;
        case 201: return x != y;
        case 202: return I(x) > I(y);
        case 203: return I(x) >= I(y);
        case 204: return I(x) < I(y);
        case 205: return I(x) <= I(y);
        case 206: return x == y;
        case 207: return x != y;
        case 208: return x > y;
        case 209: return x >= y;
        case 210: return x < y;
        case 211: return x <= y;
        case 212: return ((x >> (y & 31u)) & 1u) == 0u;
        case 213: return ((x >> (y & 31u)) & 1u) != 0u;
        default: return 0u;
        }
    }

    // User data words followed by every table the analysis proved. A
    // pointer table's address is a 64-bit pointer in earlier flat words.
    // A V# table holds words that S_BUFFER_LOAD reads at constant offsets.
    // A derived table holds words the scalar program computes from
    // constants and earlier words. Snapshot fills tables in creation
    // order, so every source precedes its table.
    struct GenericInputs {
        static constexpr U kLoad = 1000, kConst = 1001;
        struct Op {
            U code = 0, x = 0, y = 0, z = 0; // kLoad: flat word x; kConst: value x; else Alu
        };
        struct Table {
            U kind = 0;   // 1 pointer, 2 V#, 3 derived
            U parent = 0; // flat index of the pointer's low word or V# word 0
            U start = 0;  // flat index of word `first`
            U first = 0;  // first snapshot word of a pointer or V# table
            U length = 0;
            std::vector<Op> ops;
            std::vector<U> outputs; // op index of each derived word
            U offset = kInvalid;    // op index of a byte offset computed at snapshot time
        };
        std::vector<Table> tables; // index 0 is the user data
        U count = kUserWords;
        std::vector<Buffer> buffers;

        U FlatCount() const { return count; }

        template<class Read>
        bool Snapshot(std::span<const U, kUserWords> regs, std::span<U> words, Read read) const {
            if (words.size() != count) return false;
            std::ranges::copy(regs, words.begin());
            std::vector<U> t;
            for (std::size_t n = 1; n < tables.size(); ++n) {
                const auto& tb = tables[n];
                if (!tb.length) continue;
                auto out = words.subspan(tb.start, tb.length);
                if (!tb.ops.empty()) {
                    t.resize(tb.ops.size());
                    for (std::size_t k = 0; k < tb.ops.size(); ++k) {
                        const auto& op = tb.ops[k];
                        if (op.code == kLoad) {
                            if (op.x >= tb.start) return false;
                            t[k] = words[op.x];
                        } else if (op.code == kConst) {
                            t[k] = op.x;
                        } else {
                            t[k] = Alu(op.code, t[op.x], t[op.y], t[op.z]);
                        }
                    }
                }
                if (tb.kind == 3) {
                    for (U j = 0; j < tb.length; ++j) out[j] = t[tb.outputs[j]];
                    continue;
                }
                const U dynamic = tb.offset == kInvalid ? 0u : t[tb.offset];
                if (tb.parent + (tb.kind == 1 ? 1u : 2u) >= tb.start) return false;
                std::uint64_t address = 0;
                U readable = tb.length;
                if (tb.kind == 1) {
                    address = (words[tb.parent] | (std::uint64_t{words[tb.parent + 1]} << 32)) + dynamic +
                              std::uint64_t{tb.first} * 4u;
                } else {
                    // S_BUFFER_LOAD returns zero beyond the V# range.
                    address = words[tb.parent] | (std::uint64_t{words[tb.parent + 1] & 0xffffu} << 32);
                    const U stride = (words[tb.parent + 1] >> 16) & 0x3fffu;
                    const std::uint64_t range = std::uint64_t{words[tb.parent + 2]} * (stride ? stride : 1u);
                    const std::uint64_t first = (dynamic & ~3u) + std::uint64_t{tb.first} * 4u;
                    address += first;
                    readable = static_cast<U>(std::min<std::uint64_t>(tb.length, range > first ? (range - first) / 4u : 0u));
                    std::fill(out.begin() + readable, out.end(), 0u);
                }
                if (!readable) continue;
                if (!address || (address & 3u)) return false;
                if (!TestMode() && address > (1ull << 40) - std::uint64_t{readable} * 4u) return false;
                if (!read(address, std::as_writable_bytes(out.first(readable)))) return false;
            }
            return true;
        }

        bool Validate(std::span<const U> words, const GuestMemoryMap* map, Text* why = nullptr) const {
            std::vector<GuestMemoryRange> ranges(buffers.size());
            const auto overlap = [map](GuestMemoryRange a, GuestMemoryRange b) {
                if (a.address < b.address + b.size && b.address < a.address + a.size) return true;
                return map && map->RangeMayFileAlias(a.address, a.size) && map->MayAlias(a, b);
            };
            for (U i = 0; i < buffers.size(); ++i) {
                if (buffers[i].null) {
                    const U o = buffers[i].offset;
                    if (o + 4 > words.size() || words[o] || words[o+1] || words[o+2] || words[o+3]) {
                        if (why) *why = "buf_nonnull=" + std::to_string(i);
                        return false;
                    }
                    continue;
                }
                const auto desc = buffers[i].Resolve(words, map);
                if (!desc) {
                    if (why) {
                        const U o = buffers[i].offset;
                        char buf[128];
                        if (o + 4 <= words.size())
                            std::snprintf(buf, sizeof(buf), "buf=%u o=%u w=%d d=%x/%x/%x/%x", i, o, int(buffers[i].writable),
                                          words[o], words[o+1], words[o+2], words[o+3]);
                        else
                            std::snprintf(buf, sizeof(buf), "buf=%u oob=%u/%zu", i, o, words.size());
                        *why = buf;
                    }
                    return false;
                }
                ranges[i] = {desc->address, desc->byte_size};
                for (U j = 0; j < i; ++j) {
                    if (buffers[j].null) continue;
                    if ((buffers[i].writable || buffers[j].writable) && overlap(ranges[i], ranges[j])) {
                        // Overlapping read/write views within the same non-file-aliased
                        // UMA region share the same physical Metal buffer directly.
                        const bool uma_alias =
                            !buffers[i].covered && !buffers[j].covered &&
                            (!map || (!map->RangeMayFileAlias(ranges[i].address, ranges[i].size) &&
                                      !map->RangeMayFileAlias(ranges[j].address, ranges[j].size) &&
                                      map->FindUmaRegion(ranges[i].address, ranges[i].size) &&
                                      map->FindUmaRegion(ranges[j].address, ranges[j].size)));
                        if (!uma_alias) {
                            if (why) *why = "ov=" + std::to_string(j) + "," + std::to_string(i);
                            return false;
                        }
                    }
                }
            }
            return true;
        }
    };

    struct Layout {
        GenericInputs base;
        std::vector<U> windows; // flat index of each window pointer's low word
        std::vector<GImage> images;
        std::vector<std::pair<U, std::array<U, 4>>> samplers;

        bool Check(std::span<const U> words, const GuestMemoryMap* map, Text* why = nullptr) const {
            if (!base.Validate(words, map, why)) return false;
            for (std::size_t ii = 0; ii < images.size(); ++ii) {
                const auto& img = images[ii];
                if (img.offset + 8 > words.size()) { if (why) *why = "img_oob=" + std::to_string(ii); return false; }
                const auto d = words.subspan(img.offset, 8).first<8>();
                if (img.null) {
                    if (((d[3] >> 28) & 8u) != 0u) { if (why) *why = "img_nonnull=" + std::to_string(ii); return false; }
                    continue;
                }
                if ((d[3] >> 28) != img.type_word || (d[1] & 0x3ff00000u) != img.format_word) {
                    if (why) *why = "img_fmt=" + std::to_string(ii);
                    return false;
                }
                const auto* t = DecodeMetalGuestTextureCached(d, img.format, img.type);
                if (!t || !t->address || IsSparsePrtLayout(t->layout)) {
                    if (why) {
                        char buf[96];
                        std::snprintf(buf, sizeof(buf), "img_dec=%zu t=%x/%x/%x", ii, d[0], d[1], d[3]);
                        *why = buf;
                    }
                    return false;
                }
            }
            for (std::size_t si = 0; si < samplers.size(); ++si) {
                const auto& [offset, expected] = samplers[si];
                if (offset + 4 > words.size() || !std::ranges::equal(expected, words.subspan(offset, 4))) {
                    if (why) *why = "samp=" + std::to_string(si);
                    return false;
                }
            }
            return true;
        }

        bool Refresh(const MetalShaderInputMemory& memory, std::span<const U, kUserWords> regs,
                     std::span<U> words) const {
            if (words.size() != base.FlatCount()) return false;
            if (!base.Snapshot(regs, words, [&](auto a, auto bytes) { return memory.Read(a, bytes); }))
                return false;
            return Check(words, &memory.map);
        }
    };

    // ---- Program structure ------------------------------------------------

    struct Block {
        U first = 0, end = 0; // instruction indices [first, end)
        std::vector<U> successors;
    };
    // What the analysis knows about a scalar register's value.
    //   1: the constant o
    //   2: flat word sym
    //   3: expression node sym, evaluated when the snapshot is taken
    struct Val {
        U kind = 0, sym = 0, o = 0;
        bool operator==(const Val&) const = default;
    };
    struct Node {
        U code = 0;
        std::array<Val, 3> args{};
    };
    static constexpr U kScc = 128;
    static constexpr U kMaxNodes = 8192;
    using Provenance = std::array<Val, 129>;
    struct TableDef {
        U kind = 0, parent = 0, length = 0, first = kInvalid; // words [first, length)
        std::vector<Val> recipe;
        Val offset{1, 0, 0}; // byte offset added to the address
    };

    const MetalGuestComputeDispatch& dispatch;
    const bool liverpool;
    std::vector<Instruction> ins;
    std::vector<U> index_of; // pc -> instruction index, kInvalid inside an instruction
    std::vector<Block> blocks;
    std::vector<U> block_of;
    std::vector<std::optional<Provenance>> entry_state;
    Provenance prov{};
    Layout layout;
    std::vector<U> snapshot;
    U snapshot_count = 0;
    // Symbolic provenance during analysis: table << kTableShift | word.
    static constexpr U kTableShift = 12;
    static constexpr U kMaxFlat = 4096;
    static constexpr U kMaxTables = 64;
    bool frozen = false;
    bool uses_getpc = false;
    std::vector<TableDef> defs{TableDef{0, 0, kUserWords, 0, {}}};
    std::vector<Node> nodes;
    std::map<std::array<U, 10>, U> node_index;
    U Flat(U v) const {
        const U t = v >> kTableShift, o = v & ((1u << kTableShift) - 1u);
        return t ? layout.base.tables[t].start + o - layout.base.tables[t].first : o;
    }
    U users = 0, tid = 0, waves = 1, total = 1, lds_bytes = 0;
    U next_sgpr_after_users = 0;
    std::array<U, 3> tgid_reg{kInvalid, kInvalid, kInvalid};
    U max_vgpr = 0;
    bool uses_lds = false;
    bool uses_gds = false;
    bool lds_device = false;
    bool uses_f64 = false;
    bool image_writes = false;
    Text body, helpers;
    Text why; // detail for the next decline
    U temp = 0;

    static constexpr U kM0 = 124;
    // Buffer slots 1..18 hold V# bindings, 19 holds device LDS and 20 GDS.
    static constexpr U kGenericMaxBuffers = 18;
    static constexpr U kLdsSlot = 19;
    static constexpr U kGdsSlot = 20;
    // Scalar pointer windows take slots down from 18.
    static constexpr U WindowSlot(U w) { return kGenericMaxBuffers - w; }
    static constexpr std::uint64_t kWindowBytes = 256u << 10;

    // Offline translation checks use synthetic tables. Admit unknown
    // formats there so every instruction path can be compiled.
    static bool TestMode() {
        static const bool test = std::getenv("ARMGT_DIRECT_GENERIC_TEST") != nullptr;
        return test;
    }

    // ---- Setup ------------------------------------------------------------

    bool Setup(Text& error) {
        users = (dispatch.pgm_rsrc2 >> 1) & 31u;
        tid = (dispatch.pgm_rsrc2 >> 11) & 3u;
        const auto& wg = dispatch.workgroup_size;
        if (users > kUserWords || tid > 2 || (dispatch.pgm_rsrc2 & 1u) || (dispatch.pgm_rsrc2 & 0x400u) ||
            !wg[0] || !wg[1] || !wg[2] || wg[0] > 1024 || wg[1] > 1024 || wg[2] > 1024 ||
            wg[0] * wg[1] * wg[2] > 1024 || dispatch.group_start != std::array<U, 3>{} ||
            dispatch.partial_workgroup_size != std::array<U, 3>{}) {
            error = "Direct generic compute requires full workgroups, no scratch and a supported register layout";
            return false;
        }
        total = wg[0] * wg[1] * wg[2];
        waves = (total + 63u) / 64u;
        lds_bytes = ((dispatch.pgm_rsrc2 >> 15) & 0x1ffu) * 512u;
        // Some kernels execute DS operations with no LDS_SIZE. Give them the
        // full Metal allocation rather than reading zero.
        if (!lds_bytes) lds_bytes = 32768u;
        // Metal threadgroup memory ends at 32 KiB. Larger LDS lives in a
        // device buffer with one slice per workgroup.
        if (lds_bytes > 65536u) {
            error = "Direct generic compute LDS exceeds 64 KiB";
            return false;
        }
        lds_device = lds_bytes > 32768u;
        U next = users;
        for (U axis = 0; axis < 3; ++axis)
            if (dispatch.pgm_rsrc2 & (128u << axis)) tgid_reg[axis] = next++;
        next_sgpr_after_users = next;
        return true;
    }

    static bool BranchOp(const Instruction& i) {
        return i.format == Format::Sopp && ((i.opcode >= 2 && i.opcode <= 9 && i.opcode != 3) ||
                                            (i.opcode >= 23 && i.opcode <= 26));
    }

    bool DecodeProgram(std::span<const U> code, Text& error) {
        // Decode only what control flow reaches. Constant data commonly
        // follows S_ENDPGM and must never be interpreted as code.
        std::vector<std::optional<Instruction>> at(code.size());
        std::vector<U> work{0};
        while (!work.empty()) {
            U pc = work.back();
            work.pop_back();
            while (pc < code.size() && !at[pc]) {
                const auto op = direct::Decode(code, pc);
                if (!op || !op->words) {
                    error = "Direct generic compute cannot decode dword " + std::to_string(pc);
                    return false;
                }
                at[pc] = *op;
                const auto& x = *op;
                if (x.format == Format::Sop1 && (x.opcode == 32 || x.opcode == 33 || x.opcode == 50)) {
                    error = "Direct generic compute does not support indirect branches";
                    return false;
                }
                if ((x.format == Format::Sop2 && x.opcode == 43) || (x.format == Format::Sopk && x.opcode == 17)) {
                    error = "Direct generic compute does not support branch forks";
                    return false;
                }
                if (BranchOp(x)) {
                    const auto target = std::int64_t(x.pc) + 1 + std::int16_t(x.lo & 0xffffu);
                    if (target < 0 || target >= std::int64_t(code.size())) {
                        error = "Direct generic compute branch target is outside the program";
                        return false;
                    }
                    work.push_back(U(target));
                    if (x.opcode == 2) break;
                }
                if (x.format == Format::Sopp && x.opcode == 1) break;
                pc += x.words;
            }
            if (pc >= code.size()) {
                error = "Direct generic compute runs past the end of the program";
                return false;
            }
        }
        index_of.assign(code.size() + 1, kInvalid);
        for (U pc = 0; pc < code.size(); ++pc) {
            if (!at[pc]) continue;
            index_of[pc] = static_cast<U>(ins.size());
            ins.push_back(*at[pc]);
        }
        if (ins.empty()) {
            error = "Direct generic compute has no instructions";
            return false;
        }
        // A branch target inside another instruction is invalid.
        for (const auto& x : ins) {
            if (!BranchOp(x)) continue;
            const auto target = U(std::int64_t(x.pc) + 1 + std::int16_t(x.lo & 0xffffu));
            if (index_of[target] == kInvalid) {
                error = "Direct generic compute branch target splits an instruction";
                return false;
            }
        }
        std::vector<bool> leader(ins.size() + 1);
        leader[0] = true;
        for (U i = 0; i < ins.size(); ++i) {
            const auto& x = ins[i];
            if (BranchOp(x)) {
                leader[index_of[U(std::int64_t(x.pc) + 1 + std::int16_t(x.lo & 0xffffu))]] = true;
                leader[i + 1] = true;
            }
            if (x.format == Format::Sopp && x.opcode == 1) leader[i + 1] = true;
            // A gap in the decoded stream always starts a new block.
            if (i + 1 < ins.size() && ins[i + 1].pc != x.pc + x.words) leader[i + 1] = true;
        }
        block_of.assign(ins.size(), 0);
        for (U i = 0; i < ins.size(); ++i) {
            if (leader[i]) blocks.push_back({i, i + 1, {}});
            blocks.back().end = i + 1;
            block_of[i] = static_cast<U>(blocks.size() - 1);
        }
        for (U b = 0; b < blocks.size(); ++b) {
            const auto& last = ins[blocks[b].end - 1];
            auto& succ = blocks[b].successors;
            const bool end = last.format == Format::Sopp && last.opcode == 1;
            const bool adjacent = b + 1 < blocks.size() && ins[blocks[b + 1].first].pc == last.pc + last.words;
            if (BranchOp(last)) {
                const auto target = U(std::int64_t(last.pc) + 1 + std::int16_t(last.lo & 0xffffu));
                succ.push_back(block_of[index_of[target]]);
                if (last.opcode != 2 && adjacent) succ.push_back(b + 1);
            } else if (!end && adjacent) {
                succ.push_back(b + 1);
            }
        }
        return true;
    }

    // ---- Provenance analysis ---------------------------------------------

    static bool ScalarReg(U r) { return r < 104 || (r >= 106 && r <= 124) || r == 126 || r == 127; }

    static Val Bad() { return {}; }
    static Val Const(U v) { return {1, 0, v}; }
    static Val Word(U sym) { return {2, sym, 0}; }
    static bool Plain(const Val& v) { return v.kind == 2; }
    static bool Known(const Val& v) { return v.kind >= 1 && v.kind <= 3; }

    // Interns an expression so equal computations compare equal at joins.
    Val Make(U code, Val x, Val y = Const(0), Val z = Const(0)) {
        if (!Known(x) || !Known(y) || !Known(z)) return Bad();
        if (x.kind == 1 && y.kind == 1 && z.kind == 1) return Const(Alu(code, x.o, y.o, z.o));
        const std::array<U, 10> key{code, x.kind, x.sym, x.o, y.kind, y.sym, y.o, z.kind, z.sym, z.o};
        if (const auto it = node_index.find(key); it != node_index.end()) return {3, it->second, 0};
        if (nodes.size() >= kMaxNodes) return Bad();
        nodes.push_back({code, {x, y, z}});
        node_index.emplace(key, static_cast<U>(nodes.size() - 1));
        return {3, static_cast<U>(nodes.size() - 1), 0};
    }
    Text Show(const Val& v, U depth = 0) const {
        switch (v.kind) {
        case 1: return "#" + Hex(v.o);
        case 2: return std::to_string(v.sym);
        case 3: {
            if (depth > 2) return "n";
            const auto& n = nodes[v.sym];
            return "op" + std::to_string(n.code) + "(" + Show(n.args[0], depth + 1) + "," +
                   Show(n.args[1], depth + 1) + ")";
        }
        default: return "-";
        }
    }

    static Val Src(U s, const Instruction& i, const Provenance& p) {
        if (ScalarReg(s)) return p[s];
        if (s >= 128 && s <= 192) return Const(s - 128);
        if (s >= 193 && s <= 208) return Const(U(-std::int32_t(s - 192)));
        switch (s) {
        case 240: return Const(0x3f000000u);
        case 241: return Const(0xbf000000u);
        case 242: return Const(0x3f800000u);
        case 243: return Const(0xbf800000u);
        case 244: return Const(0x40000000u);
        case 245: return Const(0xc0000000u);
        case 246: return Const(0x40800000u);
        case 247: return Const(0xc0800000u);
        case 255: return Const(i.hi);
        default: return Bad();
        }
    }
    static std::pair<Val, Val> Src64(U s, const Instruction& i, const Provenance& p) {
        if (ScalarReg(s)) return {p[s], s + 1 < 128 ? p[s + 1] : Bad()};
        if (s >= 128 && s <= 192) return {Const(s - 128), Const(0)};
        if (s >= 193 && s <= 208) return {Const(U(-std::int32_t(s - 192))), Const(~0u)};
        if (s == 255) return {Const(i.hi), Const(0)};
        return {Bad(), Bad()};
    }

    void KillRange(Provenance& p, U first, U count) const {
        for (U j = 0; j < count && first + j < 128; ++j) p[first + j] = Bad();
    }

    // Finds or, before the analysis freezes, creates a table.
    std::optional<U> Table(U kind, U parent, const std::vector<Val>& recipe = {}, Val offset = Const(0)) {
        Need(offset);
        for (U t = 1; t < defs.size(); ++t) {
            const auto& d = defs[t];
            if (d.kind == kind && d.parent == parent && d.recipe == recipe && d.offset == offset) return t;
        }
        if (frozen || defs.size() >= kMaxTables) return {};
        defs.push_back({kind, parent, 0, kInvalid, recipe, offset});
        return static_cast<U>(defs.size() - 1);
    }

    // Records that a word must be in the snapshot. Pointer tables hold
    // every loaded word already. V# tables hold only words used as
    // descriptors or pointers, because their data is read at run time.
    void Need(U sym) {
        const U t = sym >> kTableShift, w = sym & ((1u << kTableShift) - 1u);
        if (!frozen && t && t < defs.size() && defs[t].kind == 2) {
            defs[t].length = std::max(defs[t].length, w + 1);
            defs[t].first = std::min(defs[t].first, w);
        }
    }
    void Need(const Val& v, U depth = 0) {
        if (v.kind == 2) Need(v.sym);
        if (v.kind == 3 && depth < 64)
            for (const auto& a : nodes[v.sym].args) Need(a, depth + 1);
    }

    // Returns the symbol of word 0 of n snapshot words equal to s[base..].
    std::optional<U> Run(const Provenance& p, U base, U n) {
        if (base + n > 128) return {};
        bool plain = Plain(p[base]);
        for (U j = 1; plain && j < n; ++j) plain = Plain(p[base + j]) && p[base + j].sym == p[base].sym + j;
        if (plain) {
            for (U j = 0; j < n; ++j) Need(p[base + j]);
            return p[base].sym;
        }
        std::vector<Val> recipe(p.begin() + base, p.begin() + base + n);
        for (const auto& v : recipe) if (!Known(v)) return {};
        const auto t = Table(3, 0, recipe);
        if (!t) return {};
        if (!frozen) {
            defs[*t].length = n;
            defs[*t].first = 0;
            for (const auto& v : recipe) Need(v);
        }
        return *t << kTableShift;
    }

    void Transfer(const Instruction& i, Provenance& p) {
        switch (i.format) {
        case Format::Smrd: {
            const U dst = (i.lo >> 15) & 127u, base = ((i.lo >> 9) & 63u) * 2u;
            if (i.opcode >= 29) {
                if (i.opcode == 30) KillRange(p, dst, 2);
                return;
            }
            const U count = 1u << std::min<U>(i.opcode & 7u, 4u);
            const bool constant = (i.lo & 0x100u) || (i.lo & 255u) == 255u;
            // A known SGPR byte offset becomes part of the table address.
            const Val bytes = constant ? Const(0) : Src(i.lo & 255u, i, p);
            const U offset = (i.lo & 0x100u) ? (i.lo & 255u) : constant ? i.hi : 0u;
            const bool buffer = i.opcode >= 8;
            std::optional<U> t;
            if (!Known(bytes) || offset + count >= (1u << kTableShift)) {
            } else if (buffer) {
                const auto r = Run(p, base, 4);
                if (r) t = Table(2, *r, {}, bytes);
            } else if (base + 1 < 104) {
                const Val lo = p[base], hi = p[base + 1];
                if (Plain(lo) && Plain(hi) && hi.sym == lo.sym + 1) {
                    Need(lo); Need(hi);
                    t = Table(1, lo.sym, {}, bytes);
                } else if (const auto r = Run(p, base, 2)) {
                    t = Table(1, *r, {}, bytes);
                }
                if (t && !frozen) {
                    defs[*t].length = std::max(defs[*t].length, offset + count);
                    defs[*t].first = std::min(defs[*t].first, offset);
                }
            }
            if (buffer && !Known(bytes)) Run(p, base, 4);
            if (!buffer && !Known(bytes) && base + 1 < 104) Run(p, base, 2);
            if (!t) { KillRange(p, dst, count); return; }
            for (U j = 0; j < count; ++j)
                if (dst + j < 128) p[dst + j] = Word((*t << kTableShift) | (offset + j));
            return;
        }
        case Format::Mubuf:
        case Format::Mtbuf:
            Run(p, ((i.hi >> 16) & 31u) * 4u, 4);
            return;
        case Format::Mimg:
            Run(p, ((i.hi >> 16) & 31u) * 4u, 8);
            if (i.opcode >= 32) Run(p, ((i.hi >> 21) & 31u) * 4u, 4);
            return;
        case Format::Sopc: {
            const Val x = Src(i.lo & 255u, i, p), y = Src((i.lo >> 8) & 255u, i, p);
            p[kScc] = i.opcode <= 13 ? Make(200 + i.opcode, x, y) : Bad();
            return;
        }
        case Format::Sop1: {
            const U dst = (i.lo >> 16) & 127u, x = i.lo & 255u, op = i.opcode;
            const Val scc = p[kScc];
            const auto pair = [&](Val lo, Val hi) {
                p[dst] = lo;
                if (dst + 1 < 128) p[dst + 1] = hi;
            };
            switch (op) {
            case 3: p[dst] = Src(x, i, p); return;
            case 4: { const auto [lo, hi] = Src64(x, i, p); pair(lo, hi); return; }
            case 5: p[dst] = Make(10, Src(x, i, p), p[dst], scc); return;
            case 6: {
                const auto [lo, hi] = Src64(x, i, p);
                pair(Make(10, lo, p[dst], scc), dst + 1 < 128 ? Make(10, hi, p[dst + 1], scc) : Bad());
                return;
            }
            case 7: case 15: {
                const Val v = Make(100 + op, Src(x, i, p));
                p[dst] = v;
                p[kScc] = Make(68, v);
                return;
            }
            case 11: case 25: case 26: p[dst] = Make(100 + op, Src(x, i, p)); return;
            case 31: {
                const std::uint64_t pc = dispatch.shader_address + (std::uint64_t{i.pc} + 1u) * 4u;
                uses_getpc = true;
                pair(Const(U(pc)), Const(U(pc >> 32)));
                return;
            }
            default: break;
            }
            p[kScc] = Bad();
            if (op >= 36 && op <= 43) { KillRange(p, dst, 2); KillRange(p, 126, 2); return; }
            const bool wide = (op >= 4 && op <= 12 && !(op & 1u)) || op == 28 ||
                              op == 30 || op == 31 || op == 45 || op == 47 || op == 49;
            KillRange(p, dst, wide ? 2 : 1);
            return;
        }
        case Format::Sop2: {
            const U dst = (i.lo >> 16) & 127u, op = i.opcode;
            const U xs = i.lo & 255u, ys = (i.lo >> 8) & 255u;
            const bool wide = (op >= 14 && op <= 29 && (op & 1u)) || op == 11 || op == 31 || op == 33 ||
                              op == 35 || op == 37 || op == 41 || op == 42;
            const Val scc = p[kScc];
            if (wide) {
                const auto [xl, xh] = Src64(xs, i, p);
                const auto [yl, yh] = Src64(ys, i, p);
                Val lo = Bad(), hi = Bad(), c = Bad();
                if (op == 11) {
                    lo = Make(10, xl, yl, scc);
                    hi = Make(10, xh, yh, scc);
                    c = scc;
                } else if (op >= 15 && op <= 29) {
                    lo = Make(op - 1, xl, yl);
                    hi = Make(op - 1, xh, yh);
                    c = Make(68, Make(16, lo, hi));
                } else if (op == 37) {
                    c = scc;
                }
                p[dst] = lo;
                if (dst + 1 < 128) p[dst + 1] = hi;
                p[kScc] = c;
                return;
            }
            const Val x = Src(xs, i, p), y = Src(ys, i, p);
            Val r = Bad(), c = Bad();
            switch (op) {
            case 0: r = Make(0, x, y); c = Make(64, x, y); break;
            case 1: r = Make(1, x, y); c = Make(66, x, y); break;
            case 2: case 3: r = Make(op, x, y); break;
            case 4: r = Make(4, x, y, scc); c = Make(65, x, y, scc); break;
            case 5: r = Make(5, x, y, scc); c = Make(67, x, y, scc); break;
            case 6: r = Make(6, x, y); c = Make(204, x, y); break;
            case 7: r = Make(7, x, y); c = Make(210, x, y); break;
            case 8: r = Make(8, x, y); c = Make(202, x, y); break;
            case 9: r = Make(9, x, y); c = Make(208, x, y); break;
            case 10: r = Make(10, x, y, scc); c = scc; break;
            case 14: case 16: case 18: case 20: case 22: case 24: case 26: case 28:
            case 30: case 32: case 34: case 39: case 40: case 44:
                r = Make(op, x, y);
                c = Make(68, r);
                break;
            case 36: case 38: r = Make(op, x, y); c = scc; break;
            default: break;
            }
            p[dst] = r;
            p[kScc] = c;
            return;
        }
        case Format::Sopk: {
            const U dst = (i.lo >> 16) & 127u;
            const U simm = U(std::int32_t(std::int16_t(i.lo & 0xffffu)));
            const U zimm = i.lo & 0xffffu;
            switch (i.opcode) {
            case 0: p[dst] = Const(simm); return;
            case 2: p[dst] = Make(10, Const(simm), p[dst], p[kScc]); return;
            case 15: p[dst] = Make(0, p[dst], Const(simm)); p[kScc] = Bad(); return;
            case 16: p[dst] = Make(38, p[dst], Const(simm)); return;
            case 19: case 21: return; // S_SETREG reads its SGPR
            default: break;
            }
            if (i.opcode >= 3 && i.opcode <= 14) {
                p[kScc] = Make(200 + i.opcode - 3, p[dst], Const(i.opcode <= 8 ? simm : zimm));
                return;
            }
            KillRange(p, dst, 1);
            return;
        }
        case Format::Vop1:
            if (i.opcode == 2) KillRange(p, (i.lo >> 17) & 255u, 1);
            return;
        case Format::Vop2:
            if (i.opcode == 1) KillRange(p, (i.lo >> 17) & 255u, 1);
            if ((i.opcode >= 37 && i.opcode <= 42)) KillRange(p, kVcc, 2);
            return;
        case Format::Vopc:
            KillRange(p, kVcc, 2);
            if (i.opcode & 16u) KillRange(p, 126, 2);
            return;
        case Format::Vop3: {
            const U op = i.opcode;
            if (op < 256) {
                KillRange(p, i.lo & 255u, 2);
                if (op & 16u) KillRange(p, 126, 2);
            } else if ((op >= 293 && op <= 298) || op == 365 || op == 366 || op == 374 || op == 375) {
                KillRange(p, (i.lo >> 8) & 127u, 2);
            } else if (op == 257 || op == 386) {
                KillRange(p, i.lo & 255u, 1);
            }
            return;
        }
        default: return;
        }
    }

    bool Analyze(Text& error) {
        Provenance initial;
        initial.fill(Bad());
        for (U r = 0; r < users; ++r) initial[r] = Word(r);
        // A workgroup id on an axis with one workgroup is a constant. The
        // pipeline cache keys every program on these known ids.
        const auto known = dispatch.KnownWorkgroupIds();
        for (U axis = 0; axis < 3; ++axis)
            if (tgid_reg[axis] != kInvalid && known[axis]) initial[tgid_reg[axis]] = Const(*known[axis]);
        entry_state.assign(blocks.size(), std::nullopt);
        entry_state[0] = initial;
        std::vector<U> work{0};
        std::vector<bool> queued(blocks.size());
        queued[0] = true;
        U iterations = 0;
        while (!work.empty()) {
            if (++iterations > 100000) {
                error = "Direct generic compute provenance did not converge";
                return false;
            }
            const U b = work.back();
            work.pop_back();
            queued[b] = false;
            Provenance p = *entry_state[b];
            for (U i = blocks[b].first; i < blocks[b].end; ++i) Transfer(ins[i], p);
            for (const U s : blocks[b].successors) {
                auto& in = entry_state[s];
                bool changed = false;
                if (!in) {
                    in = p;
                    changed = true;
                } else {
                    for (U r = 0; r < p.size(); ++r) {
                        if ((*in)[r] != p[r] && (*in)[r] != Bad()) {
                            (*in)[r] = Bad();
                            changed = true;
                        }
                    }
                }
                if (changed && !queued[s]) {
                    queued[s] = true;
                    work.push_back(s);
                }
            }
        }
        // Size tables only from the converged states. A pointer that loses
        // its provenance at a join must not leave a table to snapshot.
        for (U t = 1; t < defs.size(); ++t) {
            defs[t].length = 0;
            defs[t].first = kInvalid;
        }
        for (U b = 0; b < blocks.size(); ++b) {
            if (!entry_state[b]) continue;
            Provenance p = *entry_state[b];
            for (U i = blocks[b].first; i < blocks[b].end; ++i) Transfer(ins[i], p);
        }
        frozen = true;
        return true;
    }

    U Compile(const Val& v, GenericInputs::Table& tb, std::map<std::array<U, 3>, U>& memo) {
        const std::array<U, 3> key{v.kind, v.sym, v.o};
        if (const auto it = memo.find(key); it != memo.end()) return it->second;
        GenericInputs::Op op;
        if (v.kind == 1) {
            op = {GenericInputs::kConst, v.o};
        } else if (v.kind == 2) {
            op = {GenericInputs::kLoad, Flat(v.sym)};
        } else {
            const auto n = nodes[v.sym];
            op = {n.code, Compile(n.args[0], tb, memo), Compile(n.args[1], tb, memo), Compile(n.args[2], tb, memo)};
        }
        tb.ops.push_back(op);
        const auto index = static_cast<U>(tb.ops.size() - 1);
        memo.emplace(key, index);
        return index;
    }

    bool ReadSnapshot(const MetalShaderInputReader& read) {
        auto& base = layout.base;
        base.tables.assign(defs.size(), {});
        base.count = kUserWords;
        for (U t = 1; t < defs.size(); ++t) {
            // Sources are user data or earlier tables, already placed.
            const auto& d = defs[t];
            auto& tb = base.tables[t];
            tb.kind = d.kind;
            tb.start = base.count;
            tb.first = d.length ? d.first : 0u;
            tb.length = d.length - tb.first;
            if (d.length && d.kind != 3) {
                tb.parent = Flat(d.parent);
                if (d.offset != Const(0)) {
                    std::map<std::array<U, 3>, U> memo;
                    tb.offset = Compile(d.offset, tb, memo);
                }
            }
            if (d.length && d.kind == 3) {
                std::map<std::array<U, 3>, U> memo;
                for (const auto& v : d.recipe) tb.outputs.push_back(Compile(v, tb, memo));
            }
            base.count += tb.length;
        }
        if (base.count > kMaxFlat) return false;
        snapshot.assign(base.count, 0u);
        const auto flat = std::span{snapshot};
        if (!base.Snapshot(dispatch.user_data, flat, [&](auto a, auto b) { return read && read(a, b); }))
            return false;
        snapshot_count = base.count;
        return true;
    }

    // ---- Text helpers -----------------------------------------------------

    void Line(const Text& s) { body += "            " + s + "\n"; }
    Text Temp() { return "g" + std::to_string(temp++); }

    static Text Hex(U v) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "0x%xu", v);
        return buf;
    }
    static Text SReg(U r) { return "s" + std::to_string(r); }
    Text VReg(U v, U h) {
        max_vgpr = std::max(max_vgpr, v + 1);
        return "v" + std::to_string(v) + "_" + std::to_string(h);
    }
    static Text Act(U h) { return h ? "act1" : "act0"; }

    // 32-bit scalar operand. Empty if unsupported.
    static Text SSrc(U r, U literal) {
        if (ScalarReg(r)) return SReg(r);
        if (r >= 128 && r <= 192) return Number(r - 128);
        if (r >= 193 && r <= 208) return Hex(U(192 - int(r)));
        if (r >= 240 && r <= 247) {
            constexpr std::array<U, 4> magnitude{0x3f000000u, 0x3f800000u, 0x40000000u, 0x40800000u};
            return Hex(magnitude[(r - 240) / 2] | ((r & 1u) << 31));
        }
        if (r == 251) return "uint((s106|s107)==0u)";
        if (r == 252) return "uint((s126|s127)==0u)";
        if (r == 253) return "uint(scc)";
        if (r == 255) return Hex(literal);
        return {};
    }
    // High word of a 64-bit scalar operand.
    static Text SSrcHi(U r) {
        if (ScalarReg(r) && r + 1 < 128 && ScalarReg(r + 1)) return SReg(r + 1);
        if (r >= 128 && r <= 192) return "0u";
        if (r >= 193 && r <= 208) return "0xffffffffu";
        if (r == 255) return "0u";
        return {};
    }
    Text VSrc(U r, U literal, U h) {
        if (r >= 256 && r < 512) return VReg(r - 256, h);
        return SSrc(r, literal);
    }
    static Text LaneBit(const Text& word) { return "(((" + word + ")>>lane)&1u)!=0u"; }
    Text MaskBit(U pair, U h) { return LaneBit(SReg(pair + h)); }

    // Assigns a 64-bit lane mask from per-half lane predicates.
    void Ballot(U pair, const Text& p0, const Text& p1) {
        const auto lo = Temp(), hi = Temp();
        Line("const uint " + lo + " = gBallot(act0 && (" + p0 + "));");
        Line("const uint " + hi + " = gBallot(act1 && (" + p1 + "));");
        if (pair < 128) {
            Line(SReg(pair) + " = " + lo + ";");
            if (pair + 1 < 128) Line(SReg(pair + 1) + " = " + hi + ";");
        }
        if (pair == 126) RefreshExec();
    }
    void RefreshExec() { Line("act0 = " + LaneBit("s126") + "; act1 = " + LaneBit("s127") + ";"); }

    // ---- Emission ---------------------------------------------------------

    bool EmitBlock(U b, Text& error) {
        if (!entry_state[b]) {
            // Unreachable code: emit a label which returns.
            body += "        case " + Number(b) + ": return;\n";
            return true;
        }
        prov = *entry_state[b];
        body += "        case " + Number(b) + ": {\n";
        bool terminated = false;
        for (U i = blocks[b].first; i < blocks[b].end; ++i) {
            const auto& x = ins[i];
            bool ok = true;
            if (BranchOp(x) || (x.format == Format::Sopp && x.opcode == 1)) {
                ok = Branch(x, terminated);
            } else {
                Line("{");
                ok = Emit(x);
                Line("}");
            }
            if (!ok) {
                error = "Direct generic compute declined " + Describe(x) + " at dword " + std::to_string(x.pc);
                if (!why.empty()) error += " (" + why + ")";
                return false;
            }
            Transfer(x, prov);
        }
        if (!terminated && b + 1 >= blocks.size()) Line("return;");
        body += "        }\n";
        return true;
    }

    static Text Describe(const Instruction& x) {
        static constexpr const char* names[] = {"sop1", "sop2", "sopk", "sopp", "sopc", "smrd", "vop1", "vop2",
                                                "vop3", "vopc", "vintrp", "ds", "mubuf", "mtbuf", "mimg", "exp"};
        return Text(names[static_cast<unsigned>(x.format)]) + "_" + std::to_string(x.opcode);
    }

    bool Branch(const Instruction& x, bool& terminated) {
        if (x.opcode == 1) {
            Line("return;");
            terminated = true;
            return true;
        }
        const auto target = std::int64_t(x.pc) + 1 + std::int16_t(x.lo & 0xffffu);
        const Text jump = "{ pc = " + Number(block_of[index_of[target]]) + "; continue; }";
        Text cond;
        switch (x.opcode) {
        case 2: Line(jump); terminated = true; return true;
        case 4: cond = "!scc"; break;
        case 5: cond = "scc"; break;
        case 6: cond = "(s106|s107)==0u"; break;
        case 7: cond = "(s106|s107)!=0u"; break;
        case 8: cond = "(s126|s127)==0u"; break;
        case 9: cond = "(s126|s127)!=0u"; break;
        default: return false; // debugger branches
        }
        Line("if (" + cond + ") " + jump);
        return true;
    }

    bool Emit(const Instruction& x) {
        switch (x.format) {
        case Format::Sopp: return Sopp(x);
        case Format::Sopc: return Sopc(x);
        case Format::Sopk: return Sopk(x);
        case Format::Sop1: return Sop1(x);
        case Format::Sop2: return Sop2(x);
        case Format::Smrd: return Smrd(x);
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc: return Vector(x);
        case Format::Ds: return Ds(x);
        case Format::Mubuf: case Format::Mtbuf: return BufferOp(x);
        case Format::Mimg: return ImageOp(x);
        default: return false;
        }
    }

    bool Sopp(const Instruction& x) {
        switch (x.opcode) {
        case 0: case 12: case 13: case 14: case 15: case 16: case 17: case 19: case 20: case 21: case 22:
            return true; // nop, waitcnt, sethalt, sleep, setprio, sendmsg, cache and trace hints
        case 10:
            Line(image_writes ? "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device | "
                                "mem_flags::mem_texture);"
                              : "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);");
            return true;
        default: return false;
        }
    }

    static Text SignedLess(const Text& a, const Text& b) { return "(as_type<int>(" + a + ")<as_type<int>(" + b + "))"; }

    bool Sopc(const Instruction& x) {
        const U ra = x.lo & 255u, rb = (x.lo >> 8) & 255u;
        const auto a = SSrc(ra, x.hi), b = SSrc(rb, x.hi);
        if (a.empty() || b.empty()) return false;
        Text e;
        const auto si = [&](const char* op) {
            return "(as_type<int>(" + a + ")" + op + "as_type<int>(" + b + "))";
        };
        const auto ui = [&](const char* op) { return "((" + a + ")" + op + "(" + b + "))"; };
        switch (x.opcode) {
        case 0: e = si("=="); break;
        case 1: e = si("!="); break;
        case 2: e = si(">"); break;
        case 3: e = si(">="); break;
        case 4: e = si("<"); break;
        case 5: e = si("<="); break;
        case 6: e = ui("=="); break;
        case 7: e = ui("!="); break;
        case 8: e = ui(">"); break;
        case 9: e = ui(">="); break;
        case 10: e = ui("<"); break;
        case 11: e = ui("<="); break;
        case 12: e = "(((" + a + ">>(" + b + "&31u))&1u)==0u)"; break;
        case 13: e = "(((" + a + ">>(" + b + "&31u))&1u)!=0u)"; break;
        case 14: case 15: {
            const auto ah = SSrcHi(ra);
            if (ah.empty()) return false;
            e = "(((gPair(" + a + "," + ah + ")>>(" + b + "&63u))&1ul)" + (x.opcode == 14 ? "==0ul)" : "!=0ul)");
            break;
        }
        case 16: return true; // S_SETVSKIP
        default: return false;
        }
        Line("scc = " + e + ";");
        return true;
    }

    bool Sopk(const Instruction& x) {
        const U d = (x.lo >> 16) & 127u;
        const U simm = U(std::int32_t(std::int16_t(x.lo & 0xffffu)));
        const U zimm = x.lo & 0xffffu;
        if (!ScalarReg(d)) return false;
        const auto sd = SReg(d);
        const auto si = [&](const char* op) { return "(as_type<int>(" + sd + ")" + op + "as_type<int>(" + Hex(simm) + "))"; };
        const auto ui = [&](const char* op) { return "(" + sd + op + Hex(zimm) + ")"; };
        switch (x.opcode) {
        case 0: Line(sd + " = " + Hex(simm) + ";"); return true;
        case 2: Line("if (scc) " + sd + " = " + Hex(simm) + ";"); return true;
        case 3: Line("scc = " + si("==") + ";"); return true;
        case 4: Line("scc = " + si("!=") + ";"); return true;
        case 5: Line("scc = " + si(">") + ";"); return true;
        case 6: Line("scc = " + si(">=") + ";"); return true;
        case 7: Line("scc = " + si("<") + ";"); return true;
        case 8: Line("scc = " + si("<=") + ";"); return true;
        case 9: Line("scc = " + ui("==") + ";"); return true;
        case 10: Line("scc = " + ui("!=") + ";"); return true;
        case 11: Line("scc = " + ui(">") + ";"); return true;
        case 12: Line("scc = " + ui(">=") + ";"); return true;
        case 13: Line("scc = " + ui("<") + ";"); return true;
        case 14: Line("scc = " + ui("<=") + ";"); return true;
        case 15: {
            const auto t = Temp();
            Line("const uint " + t + " = " + sd + " + " + Hex(simm) + ";");
            Line("scc = (((" + sd + "^" + t + ")&(" + Hex(simm) + "^" + t + "))>>31u)!=0u;");
            Line(sd + " = " + t + ";");
            return true;
        }
        case 16: Line(sd + " = " + sd + " * " + Hex(simm) + ";"); return true;
        case 19: case 21: return true; // S_SETREG: mode bits are not modeled
        default: return false;
        }
    }

    // Writes a 64-bit value given as lo/hi expressions.
    void WritePair(U d, const Text& lo, const Text& hi, bool flag) {
        const auto a = Temp(), b = Temp();
        Line("const uint " + a + " = " + lo + "; const uint " + b + " = " + hi + ";");
        if (flag) Line("scc = (" + a + "|" + b + ")!=0u;");
        Line(SReg(d) + " = " + a + ";");
        if (d + 1 < 128) Line(SReg(d + 1) + " = " + b + ";");
        if (d == 126) RefreshExec();
    }
    void Write32(U d, const Text& v, bool flag) {
        const auto a = Temp();
        Line("const uint " + a + " = " + v + ";");
        if (flag) Line("scc = " + a + "!=0u;");
        Line(SReg(d) + " = " + a + ";");
        if (d == 126 || d == 127) RefreshExec();
    }

    bool Sop1(const Instruction& x) {
        const U d = (x.lo >> 16) & 127u, r = x.lo & 255u;
        if (!ScalarReg(d)) return false;
        if (x.opcode == 31) { // S_GETPC_B64: byte address of the next instruction
            const auto pc = dispatch.shader_address + std::uint64_t(x.pc + 1) * 4u;
            WritePair(d, Hex(U(pc)), Hex(U(pc >> 32)), false);
            return true;
        }
        const auto a = SSrc(r, x.hi);
        if (a.empty()) return false;
        const auto wide = [&]() { return SSrcHi(r); };
        switch (x.opcode) {
        case 3: Write32(d, a, false); return true;
        case 5: Write32(d, "(scc ? " + a + " : " + SReg(d) + ")", false); return true;
        case 7: Write32(d, "(~" + a + ")", true); return true;
        case 11: Write32(d, "reverse_bits(" + a + ")", false); return true;
        case 13: Write32(d, "(32u-popcount(" + a + "))", true); return true;
        case 15: Write32(d, "popcount(" + a + ")", true); return true;
        case 17: Write32(d, "gFirstLow(~" + a + ")", false); return true;
        case 19: Write32(d, "gFirstLow(" + a + ")", false); return true;
        case 21: Write32(d, "gFirstHigh(" + a + ")", false); return true;
        case 23: Write32(d, "gFirstHighSigned(" + a + ")", false); return true;
        case 25: Write32(d, "uint(int(char(" + a + ")))", false); return true;
        case 26: Write32(d, "uint(int(short(" + a + ")))", false); return true;
        case 27: Write32(d, "(" + SReg(d) + "&~(1u<<(" + a + "&31u)))", false); return true;
        case 29: Write32(d, "(" + SReg(d) + "|(1u<<(" + a + "&31u)))", false); return true;
        case 52: Write32(d, "uint(abs(as_type<int>(" + a + ")))", true); return true;
        case 9: Write32(d, "gWqm(" + a + ")", true); return true;
        case 44: Write32(d, "gQuadMask(" + a + ")", true); return true;
        case 53: Write32(d, a, false); return true; // S_MOV_FED_B32
        default: break;
        }
        const auto ah = wide();
        if (ah.empty()) return false;
        if (r >= 240 && r <= 247) return false; // 64-bit inline floats are not raw dwords
        if (d + 1 >= 128 && d != 126) return false;
        switch (x.opcode) {
        case 4: WritePair(d, a, ah, false); return true;
        case 6: WritePair(d, "(scc ? " + a + " : " + SReg(d) + ")", "(scc ? " + ah + " : " + SReg(d + 1) + ")", false);
            return true;
        case 8: WritePair(d, "(~" + a + ")", "(~" + ah + ")", true); return true;
        case 10: WritePair(d, "gWqm(" + a + ")", "gWqm(" + ah + ")", true); return true;
        case 12: WritePair(d, "reverse_bits(" + ah + ")", "reverse_bits(" + a + ")", false); return true;
        case 14: Write32(d, "(64u-popcount(" + a + ")-popcount(" + ah + "))", true); return true;
        case 16: Write32(d, "(popcount(" + a + ")+popcount(" + ah + "))", true); return true;
        case 18: Write32(d, "gFirstLow64(~" + a + ",~" + ah + ")", false); return true;
        case 20: Write32(d, "gFirstLow64(" + a + "," + ah + ")", false); return true;
        case 22: Write32(d, "gFirstHigh64(" + a + "," + ah + ")", false); return true;
        case 28: case 30: {
            const auto bit = Temp();
            Line("const uint " + bit + " = " + a + "&63u;");
            const Text op = x.opcode == 28 ? "&~" : "|";
            WritePair(d, "(" + SReg(d) + op + "(" + bit + "<32u?(1u<<" + bit + "):0u))",
                      "(" + SReg(d + 1) + op + "(" + bit + ">=32u?(1u<<(" + bit + "-32u)):0u))", false);
            return true;
        }
        case 45: WritePair(d, "(gQuadMask(" + a + ")|(gQuadMask(" + ah + ")<<8u))", "0u", true); return true;
        case 36: case 37: case 38: case 39: case 40: case 41: case 42: case 43: {
            if (d == 126) return false;
            static constexpr const char* forms[] = {"(A&E)", "(A|E)", "(A^E)", "(A&~E)", "(A|~E)", "~(A&E)", "~(A|E)", "~(A^E)"};
            const auto form = Text(forms[x.opcode - 36]);
            const auto apply = [&](const Text& av, const Text& ev) {
                Text out = form;
                out.replace(out.find('A'), 1, av);
                out.replace(out.find('E'), 1, ev);
                return out;
            };
            const auto lo = Temp(), hi = Temp(), el = Temp(), eh = Temp();
            Line("const uint " + lo + " = " + a + "; const uint " + hi + " = " + ah + ";");
            Line("const uint " + el + " = s126; const uint " + eh + " = s127;");
            Line(SReg(d) + " = " + el + "; " + SReg(d + 1) + " = " + eh + ";");
            Line("s126 = " + apply(lo, el) + "; s127 = " + apply(hi, eh) + ";");
            Line("scc = (s126|s127)!=0u;");
            RefreshExec();
            return true;
        }
        default: return false;
        }
    }

    bool Sop2(const Instruction& x) {
        const U d = (x.lo >> 16) & 127u, ra = x.lo & 255u, rb = (x.lo >> 8) & 255u;
        if (!ScalarReg(d)) return false;
        const auto a = SSrc(ra, x.hi), b = SSrc(rb, x.hi);
        if (a.empty() || b.empty()) return false;
        const auto t = Temp();
        switch (x.opcode) {
        case 0:
            Line("const uint " + t + " = " + a + " + " + b + ";");
            Line("scc = " + t + " < (" + a + ");");
            Write32(d, t, false);
            return true;
        case 1:
            Line("scc = (" + b + ") > (" + a + ");");
            Write32(d, "(" + a + " - " + b + ")", false);
            return true;
        case 2:
            Line("const uint " + t + " = " + a + " + " + b + ";");
            Line("scc = (((" + a + "^" + t + ")&(" + b + "^" + t + "))>>31u)!=0u;");
            Write32(d, t, false);
            return true;
        case 3:
            Line("const uint " + t + " = " + a + " - " + b + ";");
            Line("scc = (((" + a + "^" + b + ")&(" + a + "^" + t + "))>>31u)!=0u;");
            Write32(d, t, false);
            return true;
        case 4:
            Line("const ulong " + t + " = ulong(" + a + ") + ulong(" + b + ") + ulong(scc);");
            Line("scc = (" + t + ">>32ul)!=0ul;");
            Write32(d, "uint(" + t + ")", false);
            return true;
        case 5:
            Line("const ulong " + t + " = ulong(" + b + ") + ulong(scc);");
            Line("const uint " + t + "r = " + a + " - uint(" + t + ");");
            Line("scc = " + t + " > ulong(" + a + ");");
            Write32(d, t + "r", false);
            return true;
        case 6: case 8: {
            const bool mn = x.opcode == 6;
            Line("scc = " + (mn ? SignedLess(a, b) : SignedLess(b, a)) + ";");
            Write32(d, "(scc ? " + a + " : " + b + ")", false);
            return true;
        }
        case 7: case 9: {
            const bool mn = x.opcode == 7;
            Line(Text("scc = (") + a + (mn ? ") < (" : ") > (") + b + ");");
            Write32(d, "(scc ? " + a + " : " + b + ")", false);
            return true;
        }
        case 10: Write32(d, "(scc ? " + a + " : " + b + ")", false); return true;
        case 30: Write32(d, "(" + a + " << (" + b + "&31u))", true); return true;
        case 32: Write32(d, "(" + a + " >> (" + b + "&31u))", true); return true;
        case 34: Write32(d, "as_type<uint>(as_type<int>(" + a + ") >> (" + b + "&31u))", true); return true;
        case 36: Write32(d, "(((1u<<(" + a + "&31u))-1u)<<(" + b + "&31u))", false); return true;
        case 38: Write32(d, "(" + a + " * " + b + ")", false); return true;
        case 39: Write32(d, "gBfeU(" + a + ", " + b + "&31u, (" + b + ">>16u)&127u)", true); return true;
        case 40: Write32(d, "gBfeI(" + a + ", " + b + "&31u, (" + b + ">>16u)&127u)", true); return true;
        case 44: Write32(d, "uint(abs(as_type<int>(" + a + ")-as_type<int>(" + b + ")))", true); return true;
        default: break;
        }
        if (x.opcode >= 14 && x.opcode <= 29) {
            static constexpr const char* forms[] = {"(A&B)", "(A|B)", "(A^B)", "(A&~B)", "(A|~B)", "~(A&B)", "~(A|B)", "~(A^B)"};
            const auto apply = [&](const Text& av, const Text& bv) {
                Text out = forms[(x.opcode - 14) / 2];
                out.replace(out.find('A'), 1, "(" + av + ")");
                out.replace(out.find('B'), 1, "(" + bv + ")");
                return out;
            };
            if (!(x.opcode & 1u)) {
                Write32(d, apply(a, b), true);
                return true;
            }
            const auto ah = SSrcHi(ra), bh = SSrcHi(rb);
            if (ah.empty() || bh.empty() || (ra >= 240 && ra <= 247) || (rb >= 240 && rb <= 247)) return false;
            WritePair(d, apply(a, b), apply(ah, bh), true);
            return true;
        }
        const auto ah = SSrcHi(ra), bh = SSrcHi(rb);
        if (ah.empty() || (ra >= 240 && ra <= 247)) return false;
        const auto pair = "gPair(" + a + "," + ah + ")";
        const auto split = [&](const Text& v, bool flag) {
            const auto w = Temp();
            Line("const ulong " + w + " = " + v + ";");
            WritePair(d, "uint(" + w + ")", "uint(" + w + ">>32ul)", flag);
        };
        switch (x.opcode) {
        case 11: {
            if (bh.empty()) return false;
            WritePair(d, "(scc ? " + a + " : " + b + ")", "(scc ? " + ah + " : " + bh + ")", false);
            return true;
        }
        case 31: split("(" + pair + " << (" + b + "&63u))", true); return true;
        case 33: split("(" + pair + " >> (" + b + "&63u))", true); return true;
        case 35: split("as_type<ulong>(as_type<long>(" + pair + ") >> (" + b + "&63u))", true); return true;
        case 37: split("(((1ul<<(" + a + "&63u))-1ul)<<(" + b + "&63u))", false); return true;
        case 41: split("gBfeU64(" + pair + ", " + b + "&63u, (" + b + ">>16u)&127u)", true); return true;
        case 42: split("gBfeI64(" + pair + ", " + b + "&63u, (" + b + ">>16u)&127u)", true); return true;
        default: return false;
        }
    }

    // ---- Scalar memory ----------------------------------------------------

    // Returns the binding index for a V# whose four words are unmodified
    // table words. Otherwise nullopt.
    std::optional<U> Descriptor(U base, bool vector_access) {
        const auto run = Run(prov, base, 4);
        if (!run) {
            why = "V# s" + std::to_string(base) + " prov";
            for (U j = 0; j < 4 && base + j < 128; ++j) why += " " + Show(prov[base + j]);
            return {};
        }
        const U offset = Flat(*run);
        if (offset + 4 > snapshot_count) return {};
        auto& buffers = layout.base.buffers;
        for (U i = 0; i < buffers.size(); ++i) {
            if (buffers[i].offset == offset) {
                buffers[i].vector_access = buffers[i].vector_access || vector_access;
                return i;
            }
        }
        if (buffers.size() + layout.windows.size() >= kGenericMaxBuffers) { why = "too many buffers"; return {}; }
        const auto d = std::span{snapshot}.subspan(offset, 4);
        const bool is_null = !TestMode() && d[0] == 0u && d[1] == 0u && d[2] == 0u && d[3] == 0u;
        const bool is_unbound = !TestMode() && !is_null && d[2] == 0xffffffffu;
        buffers.push_back({.offset = offset, .stride = (d[1] >> 16) & 0x3fffu, .control = d[3],
                           .vector_access = vector_access, .liverpool = liverpool, .null = is_null,
                           .unbound = is_unbound});
        return static_cast<U>(buffers.size() - 1);
    }

    bool Smrd(const Instruction& x) {
        const U d = (x.lo >> 15) & 127u, base = ((x.lo >> 9) & 63u) * 2u;
        if (x.opcode >= 29) {
            if (x.opcode == 30) WritePair(d, "0u", "0u", false); // S_MEMTIME
            return true;
        }
        const U count = 1u << std::min<U>(x.opcode & 7u, 4u);
        if (d + count > 104 && d < 104) return false;
        Text offset_bytes;
        bool constant = false;
        U imm = 0;
        if (x.lo & 0x100u) {
            imm = (x.lo & 255u) * 4u;
            constant = true;
        } else if ((x.lo & 255u) == 255u) {
            imm = x.hi * 4u;
            constant = true;
        } else {
            offset_bytes = SSrc(x.lo & 255u, 0);
            if (offset_bytes.empty()) return false;
        }
        if (x.opcode <= 4) {
            // A table load. The analysis proved the words.
            Provenance p = prov;
            Transfer(x, p);
            if (!Plain(p[d])) {
                // A run-time offset from a snapshot pointer reads through a
                // window bound at that pointer.
                const auto ptr = Run(prov, base, 2);
                if (constant || !ptr) {
                    why = "s_load base s" + std::to_string(base) + " " + Show(prov[base]) + " " + Show(prov[base + 1]);
                    return false;
                }
                const U flat = Flat(*ptr);
                auto& windows = layout.windows;
                U w = 0;
                for (; w < windows.size(); ++w) if (windows[w] == flat) break;
                if (w == windows.size()) {
                    if (layout.base.buffers.size() + windows.size() >= kGenericMaxBuffers) { why = "too many buffers"; return false; }
                    windows.push_back(flat);
                }
                const auto slot = std::to_string(WindowSlot(w));
                const auto o = Temp();
                Line("const uint " + o + " = (" + offset_bytes + ")&~3u;");
                for (U j = 0; j < count; ++j)
                    Line(SReg(d + j) + " = gWLoad(w" + std::to_string(w) + ", bytes[" + slot + "], " + o + " + " +
                         Number(4u * j) + ");");
                return true;
            }
            for (U j = 0; j < count; ++j) Line(SReg(d + j) + " = u[" + Number(Flat(p[d + j].sym)) + "];");
            return true;
        }
        // S_BUFFER_LOAD from a V#.
        const auto index = Descriptor(base, !constant);
        if (!index) return false;
        auto& buf = layout.base.buffers[*index];
        if (buf.null) {
            for (U j = 0; j < count; ++j) Line(SReg(d + j) + " = 0u;");
            return true;
        }
        const auto slot = std::to_string(*index + 1);
        if (constant) {
            buf.minimum = std::max(buf.minimum, imm + count * 4u);
            for (U j = 0; j < count; ++j)
                Line(SReg(d + j) + " = gSLoad(b" + slot + ", bytes[" + slot + "], " + SReg(base + 1) + ", " +
                     SReg(base + 2) + ", " + Number(imm + 4u * j) + ");");
        } else {
            const auto o = Temp();
            Line("const uint " + o + " = " + offset_bytes + ";");
            for (U j = 0; j < count; ++j)
                Line(SReg(d + j) + " = gSLoad(b" + slot + ", bytes[" + slot + "], " + SReg(base + 1) + ", " +
                     SReg(base + 2) + ", " + o + " + " + Number(4u * j) + ");");
        }
        return true;
    }

    // ---- Vector ALU -------------------------------------------------------

    void SetV(U v, U h, const Text& value) { Line(VReg(v, h) + " = " + Act(h) + " ? (" + value + ") : " + VReg(v, h) + ";"); }

    bool Vector(const Instruction& x) {
        const auto mark = body.size();
        const auto mark_temp = temp;
        if (Special(x)) return true;
        body.resize(mark);
        temp = mark_temp;
        const auto d = direct::DecodeVector(x);
        if (!d) return false;
        using F = direct::VectorForm;
        switch (d->form) {
        case F::ReadFirstLane: {
            const U v = d->src[0] - 256;
            Line(SReg(d->dst) + " = gFirstLane(" + VReg(v, 0) + ", " + VReg(v, 1) + ", s126, s127, lane);");
            if (d->dst == 126 || d->dst == 127) RefreshExec();
            return true;
        }
        case F::ReadLane: {
            const auto sel = SSrc(d->src[1], x.hi);
            if (sel.empty()) return false;
            const U v = d->src[0] - 256;
            Line(SReg(d->dst) + " = gReadLane(" + VReg(v, 0) + ", " + VReg(v, 1) + ", " + sel + ");");
            if (d->dst == 126 || d->dst == 127) RefreshExec();
            return true;
        }
        case F::WriteLane: {
            const auto value = SSrc(d->src[0], x.hi), sel = SSrc(d->src[1], x.hi);
            if (value.empty() || sel.empty()) return false;
            const U v = d->dst - 256;
            const auto s = Temp();
            Line("const uint " + s + " = " + sel + "&63u;");
            Line("if (lane == (" + s + "&31u)) { if (" + s + " < 32u) " + VReg(v, 0) + " = " + value + "; else " +
                 VReg(v, 1) + " = " + value + "; }");
            return true;
        }
        case F::MaskCountLow: case F::MaskCountHigh: {
            const bool low = d->form == F::MaskCountLow;
            const auto m = VSrc(d->src[0], x.hi, 0);
            if (m.empty() || d->src[0] >= 256) return false;
            const U v = d->dst - 256;
            for (U h = 0; h < 2; ++h) {
                const auto add = VSrc(d->src[1], x.hi, h);
                if (add.empty()) return false;
                const bool counts = low ? h == 0 : h == 1;
                const auto full = low ? (h == 1) : false;
                const Text bits = counts ? "popcount((" + m + ")&((1u<<lane)-1u))" : full ? "popcount(" + m + ")" : "0u";
                SetV(v, h, bits + "+" + add);
            }
            return true;
        }
        case F::RelativeSource: {
            const U base = d->src[0] - 256, v = d->dst - 256;
            for (U h = 0; h < 2; ++h) SetV(v, h, RelativeRead(base, "s124", h));
            return true;
        }
        case F::Normal: break;
        }
        std::array<std::array<Text, 3>, 2> args;
        for (U h = 0; h < 2; ++h) {
            for (U j = 0; j < d->count; ++j) {
                args[h][j] = VSrc(d->src[j], x.hi, h);
                if (args[h][j].empty()) return false;
            }
        }
        std::array<direct::VectorExpr, 2> out;
        for (U h = 0; h < 2; ++h) {
            const Text mask = d->mask_src != 0xffff ? MaskBit(d->mask_src, h) : Text{};
            out[h] = direct::EmitVector(x, args[h], mask);
            if (out[h].value.empty() && out[h].mask.empty()) return false;
        }
        std::array<Text, 2> values, masks;
        for (U h = 0; h < 2; ++h) {
            if (!out[h].value.empty()) {
                values[h] = Temp();
                Line("const uint " + values[h] + " = " + out[h].value + ";");
            }
            if (!out[h].mask.empty()) {
                masks[h] = Temp();
                Line("const bool " + masks[h] + " = " + out[h].mask + ";");
            }
        }
        if (!values[0].empty()) for (U h = 0; h < 2; ++h) SetV(d->dst - 256, h, values[h]);
        if (!masks[0].empty()) {
            Ballot(d->mask_dst, masks[0], masks[1]);
            if (d->writes_exec) {
                Line("s126 = " + SReg(d->mask_dst) + "; s127 = " + SReg(d->mask_dst + 1) + ";");
                RefreshExec();
            }
        }
        return true;
    }

    Text RelativeRead(U base, const Text& index, U h) {
        const U limit = std::max<U>(max_vgpr, ((dispatch.pgm_rsrc1 & 63u) + 1u) * 4u);
        Text e = "0u";
        for (U r = limit; r-- > base;) e = "(" + index + "==" + Number(r - base) + "?" + VReg(r, h) + ":" + e + ")";
        return e;
    }

    // Instructions outside direct::EmitVector, plus VOP3b and carry ops.
    // A 64-bit floating operand for one lane half, as a ulong expression.
    Text F64Src(U r, U literal, U h) {
        if (r >= 256 && r < 511) return "gPair(" + VReg(r - 256, h) + ", " + VReg(r - 255, h) + ")";
        if (ScalarReg(r) && r + 1 < 128 && ScalarReg(r + 1)) return "gPair(" + SReg(r) + ", " + SReg(r + 1) + ")";
        if (r >= 128 && r <= 192) return "ulong(" + Hex(r - 128) + ")";
        if (r >= 193 && r <= 208) return "ulong(long(" + std::to_string(-std::int32_t(r - 192)) + "))";
        if (r >= 240 && r <= 247) {
            constexpr std::array<const char*, 8> k{"0x3FE0000000000000ul", "0xBFE0000000000000ul",
                                                   "0x3FF0000000000000ul", "0xBFF0000000000000ul",
                                                   "0x4000000000000000ul", "0xC000000000000000ul",
                                                   "0x4010000000000000ul", "0xC010000000000000ul"};
            return k[r - 240];
        }
        if (r == 255) return "(ulong(" + Hex(literal) + ")<<32ul)";
        return {};
    }

    // Double-precision VALU through the gF64 software helpers.
    bool F64(const Instruction& x, U op) {
        const bool wide = x.format == Format::Vop3;
        const bool compare = op < 256 && ((op >= 32 && op <= 63) || (op >= 96 && op <= 127));
        enum class T { F64, F32, I32, U32 };
        struct Shape { U srcs; T in; T out; Text fn; };
        std::optional<Shape> shape;
        switch (op) {
        case 399: shape = Shape{1, T::F64, T::F32, "gF32FromF64"}; break;
        case 400: shape = Shape{1, T::F32, T::F64, "gF64FromF32"}; break;
        case 387: shape = Shape{1, T::F64, T::I32, "gI32FromF64"}; break;
        case 388: shape = Shape{1, T::I32, T::F64, "gF64FromI32"}; break;
        case 405: shape = Shape{1, T::F64, T::U32, "gU32FromF64"}; break;
        case 406: shape = Shape{1, T::U32, T::F64, "gF64FromU32b"}; break;
        case 407: shape = Shape{1, T::F64, T::F64, "gF64Trunc"}; break;
        case 408: shape = Shape{1, T::F64, T::F64, "gF64Ceil"}; break;
        case 409: shape = Shape{1, T::F64, T::F64, "gF64Rndne"}; break;
        case 410: shape = Shape{1, T::F64, T::F64, "gF64Floor"}; break;
        case 431: case 432: shape = Shape{1, T::F64, T::F64, "gF64Rcp"}; break;
        case 433: case 434: shape = Shape{1, T::F64, T::F64, "gF64Rsq"}; break;
        case 436: shape = Shape{1, T::F64, T::F64, "gF64Sqrt"}; break;
        case 444: shape = Shape{1, T::F64, T::I32, "gF64FrexpExp"}; break;
        case 445: shape = Shape{1, T::F64, T::F64, "gF64FrexpMant"}; break;
        case 446: shape = Shape{1, T::F64, T::F64, "gF64Fract"}; break;
        case 332: shape = Shape{3, T::F64, T::F64, "gF64Fma"}; break;
        case 356: shape = Shape{2, T::F64, T::F64, "gF64Add"}; break;
        case 357: shape = Shape{2, T::F64, T::F64, "gF64Mul"}; break;
        case 358: shape = Shape{2, T::F64, T::F64, "gF64Min"}; break;
        case 359: shape = Shape{2, T::F64, T::F64, "gF64Max"}; break;
        case 360: shape = Shape{2, T::F64, T::F64, "gF64Ldexp"}; break;
        default: break;
        }
        if (!shape && !compare) return false;
        U dst, abs = 0, neg = 0, omod = 0;
        bool clamp = false;
        std::array<U, 3> src{};
        U literal = x.hi;
        if (wide) {
            dst = x.lo & 255u;
            abs = (x.lo >> 8) & 7u;
            clamp = (x.lo >> 11) & 1u;
            src = {x.hi & 511u, (x.hi >> 9) & 511u, (x.hi >> 18) & 511u};
            omod = (x.hi >> 27) & 3u;
            neg = x.hi >> 29;
            literal = 0;
        } else if (x.format == Format::Vopc) {
            dst = kVcc;
            src = {x.lo & 511u, 256u + ((x.lo >> 9) & 255u), 0u};
        } else {
            dst = (x.lo >> 17) & 255u;
            src = {x.lo & 511u, 0u, 0u};
        }
        uses_f64 = true;
        const U srcs = compare ? 2u : shape->srcs;
        const T in = compare ? T::F64 : shape->in;
        std::array<Text, 2> pred;
        for (U h = 0; h < 2; ++h) {
            std::array<Text, 3> a;
            for (U k = 0; k < srcs; ++k) {
                // LDEXP takes a 32-bit integer exponent.
                const bool f64 = in == T::F64 && !(op == 360 && k == 1);
                Text v = f64 ? F64Src(src[k], literal, h) : VSrc(src[k], literal, h);
                if (v.empty()) return false;
                const Text sign = f64 ? "gF64Sign" : "0x80000000u";
                const bool fp = f64 || in == T::F32;
                if (fp && ((abs >> k) & 1u)) v = "((" + v + ")&~" + sign + ")";
                if (fp && ((neg >> k) & 1u)) v = "((" + v + ")^" + sign + ")";
                if (!fp && (((abs | neg) >> k) & 1u)) return false;
                a[k] = Temp();
                Line(Text(f64 ? "const ulong " : "const uint ") + a[k] + " = " + v + ";");
            }
            if (compare) {
                const U p = op & 15u;
                const Text lt = "gF64Lt(" + a[0] + "," + a[1] + ")", gt = "gF64Lt(" + a[1] + "," + a[0] + ")";
                const Text eq = "gF64Eq(" + a[0] + "," + a[1] + ")";
                const Text un = "(gF64IsNan(" + a[0] + ")||gF64IsNan(" + a[1] + "))";
                Text e;
                switch (p) {
                case 0: e = "false"; break;
                case 1: e = lt; break;
                case 2: e = eq; break;
                case 3: e = "(" + lt + "||" + eq + ")"; break;
                case 4: e = gt; break;
                case 5: e = "(" + lt + "||" + gt + ")"; break;
                case 6: e = "(" + gt + "||" + eq + ")"; break;
                case 7: e = "!" + un; break;
                case 8: e = un; break;
                case 9: e = "!(" + gt + "||" + eq + ")"; break;
                case 10: e = "!(" + lt + "||" + gt + ")"; break;
                case 11: e = "!" + gt; break;
                case 12: e = "!(" + lt + "||" + eq + ")"; break;
                case 13: e = "!" + eq; break;
                case 14: e = "!" + lt; break;
                default: e = "true"; break;
                }
                pred[h] = Temp();
                Line("const bool " + pred[h] + " = " + e + ";");
                continue;
            }
            Text call;
            if (shape->fn == "gF64FromU32b") call = "gF64FromU32(" + a[0] + ", 0ul)";
            else if (op == 360) call = "gF64Ldexp(" + a[0] + ", as_type<int>(" + a[1] + "))";
            else {
                call = shape->fn + "(" + a[0];
                for (U k = 1; k < srcs; ++k) call += ", " + a[k];
                call += ")";
            }
            const auto r = Temp();
            if (shape->out == T::F64) {
                Line("ulong " + r + " = " + call + ";");
                if (omod) {
                    constexpr std::array<const char*, 4> scale{"", "0x4000000000000000ul", "0x4010000000000000ul",
                                                               "0x3FE0000000000000ul"};
                    Line(r + " = gF64Mul(" + r + ", " + scale[omod] + ");");
                }
                if (clamp)
                    Line(r + " = gF64Min(gF64Max(" + r + ", 0ul), 0x3FF0000000000000ul);");
                SetV(dst, h, "uint(" + r + ")");
                SetV(dst + 1, h, "uint(" + r + ">>32ul)");
            } else {
                Line("uint " + r + " = " + call + ";");
                if (shape->out == T::F32 && (omod || clamp)) {
                    if (omod) {
                        constexpr std::array<const char*, 4> scale{"", "*2.0f", "*4.0f", "*0.5f"};
                        Line(r + " = dvU(dvF(" + r + ")" + scale[omod] + ");");
                    }
                    if (clamp) Line(r + " = dvU(clamp(dvF(" + r + "), 0.0f, 1.0f));");
                } else if (omod || clamp) {
                    return false;
                }
                SetV(dst, h, r);
            }
        }
        if (compare) {
            const U mask_dst = wide ? dst : kVcc;
            if (!(ScalarReg(mask_dst) && !(mask_dst & 1u))) return false;
            Ballot(mask_dst, pred[0], pred[1]);
            if (op & 16u) Ballot(126, pred[0], pred[1]);
        }
        return true;
    }

    bool Special(const Instruction& x) {
        const U op = x.opcode + (x.format == Format::Vop1 ? 384u : x.format == Format::Vop2 ? 256u : 0u);
        const bool wide = x.format == Format::Vop3;
        if (F64(x, op)) return true;
        // V_READLANE_B32 and V_READFIRSTLANE_B32 into any SGPR, including
        // VCC, M0 and EXEC.
        if (op == 257 || op == 386) {
            if (wide && (x.hi >> 27)) return false;
            const U dst = wide ? x.lo & 255u : (x.lo >> 17) & 255u;
            const U a = wide ? x.hi & 511u : x.lo & 511u;
            if (a < 256u || !ScalarReg(dst)) return false;
            const U v = a - 256u;
            if (op == 386) {
                Line(SReg(dst) + " = gFirstLane(" + VReg(v, 0) + ", " + VReg(v, 1) + ", s126, s127, lane);");
            } else {
                const U b = wide ? (x.hi >> 9) & 511u : (x.lo >> 9) & 255u;
                const auto sel = SSrc(b, x.hi);
                if (sel.empty()) return false;
                Line(SReg(dst) + " = gReadLane(" + VReg(v, 0) + ", " + VReg(v, 1) + ", " + sel + ");");
            }
            if (dst == 126 || dst == 127) RefreshExec();
            return true;
        }
        // Carry chain: ADD/SUB/SUBREV_I32 and ADDC/SUBB/SUBBREV_U32.
        if (op >= 293 && op <= 298) {
            U dst, sdst, s0, s1, cin;
            if (wide) {
                if (x.hi >> 27) return false; // no neg or omod for integers
                dst = x.lo & 255u; sdst = (x.lo >> 8) & 127u;
                s0 = x.hi & 511u; s1 = (x.hi >> 9) & 511u; cin = (x.hi >> 18) & 511u;
            } else {
                dst = (x.lo >> 17) & 255u; sdst = kVcc;
                s0 = x.lo & 511u; s1 = 256u + ((x.lo >> 9) & 255u); cin = kVcc;
            }
            const bool carry_in = op >= 296;
            if (carry_in && !(ScalarReg(cin) && !(cin & 1u))) return false;
            std::array<Text, 2> r, c;
            for (U h = 0; h < 2; ++h) {
                const auto a = VSrc(s0, x.hi, h), b = VSrc(s1, x.hi, h);
                if (a.empty() || b.empty()) return false;
                const Text ci = carry_in ? "ulong(" + MaskBit(cin, h) + ")" : "0ul";
                r[h] = Temp();
                c[h] = Temp();
                switch (op) {
                case 293: case 296:
                    Line("const ulong " + r[h] + "w = ulong(" + a + ")+ulong(" + b + ")+" + ci + ";");
                    break;
                case 294: case 297:
                    Line("const ulong " + r[h] + "w = ulong(" + a + ")-ulong(" + b + ")-" + ci + ";");
                    break;
                default:
                    Line("const ulong " + r[h] + "w = ulong(" + b + ")-ulong(" + a + ")-" + ci + ";");
                    break;
                }
                Line("const uint " + r[h] + " = uint(" + r[h] + "w);");
                Line("const bool " + c[h] + " = (" + r[h] + "w>>32ul)!=0ul;");
            }
            for (U h = 0; h < 2; ++h) SetV(dst, h, r[h]);
            Ballot(sdst, c[0], c[1]);
            return true;
        }
        if (wide && (op == 374 || op == 375)) { // V_MAD_U64_U32 / V_MAD_I64_I32
            if (x.hi >> 27) return false;
            const U dst = x.lo & 255u, sdst = (x.lo >> 8) & 127u;
            const U s0 = x.hi & 511u, s1 = (x.hi >> 9) & 511u, s2 = (x.hi >> 18) & 511u;
            std::array<Text, 2> c;
            std::array<Text, 2> lo, hi;
            for (U h = 0; h < 2; ++h) {
                const auto a = VSrc(s0, 0, h), b = VSrc(s1, 0, h), cl = VSrc(s2, 0, h);
                Text ch = s2 >= 256 ? VSrc(s2 + 1, 0, h) : SSrcHi(s2);
                if (a.empty() || b.empty() || cl.empty() || ch.empty()) return false;
                const auto p = Temp();
                if (op == 374)
                    Line("const ulong " + p + " = ulong(" + a + ")*ulong(" + b + ");");
                else
                    Line("const ulong " + p + " = as_type<ulong>(long(as_type<int>(" + a + "))*long(as_type<int>(" + b + ")));");
                Line("const ulong " + p + "s = " + p + " + gPair(" + cl + "," + ch + ");");
                c[h] = Temp();
                Line("const bool " + c[h] + " = " + p + "s < " + p + ";");
                lo[h] = "uint(" + p + "s)";
                hi[h] = "uint(" + p + "s>>32ul)";
            }
            for (U h = 0; h < 2; ++h) {
                const auto l = Temp(), u = Temp();
                Line("const uint " + l + " = " + lo[h] + "; const uint " + u + " = " + hi[h] + ";");
                SetV(dst, h, l);
                SetV(dst + 1, h, u);
            }
            Ballot(sdst, c[0], c[1]);
            return true;
        }
        if (wide && op == 365) { // V_DIV_SCALE_F32: no scaling in the normal range
            if (x.hi >> 27) return false;
            const U dst = x.lo & 255u, sdst = (x.lo >> 8) & 127u, s0 = x.hi & 511u;
            for (U h = 0; h < 2; ++h) {
                const auto a = VSrc(s0, 0, h);
                if (a.empty()) return false;
                SetV(dst, h, a);
            }
            Ballot(sdst, "false", "false");
            return true;
        }
        // Remaining simple three-input VOP3 forms.
        const auto three = [&](const char* f) -> bool {
            if (!wide || (x.lo & 0xf00u) || (x.hi >> 27)) return false;
            const U dst = x.lo & 255u;
            for (U h = 0; h < 2; ++h) {
                const auto a = VSrc(x.hi & 511u, 0, h), b = VSrc((x.hi >> 9) & 511u, 0, h),
                           c = VSrc((x.hi >> 18) & 511u, 0, h);
                if (a.empty() || b.empty() || c.empty()) return false;
                Text e = f;
                for (const auto& [k, v] : {std::pair{'A', a}, std::pair{'B', b}, std::pair{'C', c}}) {
                    for (std::size_t at; (at = e.find(k)) != Text::npos;) e.replace(at, 1, "(" + v + ")");
                }
                const auto t = Temp();
                Line("const uint " + t + " = " + e + ";");
                SetV(dst, h, t);
            }
            return true;
        };
        // Two-input forms in either VOP2 or VOP3 encoding.
        const auto two = [&](const char* f) -> bool {
            U dst, s0, s1;
            if (wide) {
                if ((x.lo & 0xf00u) || (x.hi >> 27)) return false;
                dst = x.lo & 255u; s0 = x.hi & 511u; s1 = (x.hi >> 9) & 511u;
            } else {
                dst = (x.lo >> 17) & 255u; s0 = x.lo & 511u; s1 = 256u + ((x.lo >> 9) & 255u);
            }
            for (U h = 0; h < 2; ++h) {
                const auto a = VSrc(s0, x.hi, h), b = VSrc(s1, x.hi, h);
                if (a.empty() || b.empty()) return false;
                Text e = f;
                for (std::size_t at; (at = e.find('A')) != Text::npos;) e.replace(at, 1, "(" + a + ")");
                for (std::size_t at; (at = e.find('B')) != Text::npos;) e.replace(at, 1, "(" + b + ")");
                const auto t = Temp();
                Line("const uint " + t + " = " + e + ";");
                SetV(dst, h, t);
            }
            return true;
        };
        const auto one = [&](const char* f) -> bool {
            U dst, s0;
            bool clamp = false;
            U omod = 0, neg = 0, abs_ = 0;
            if (wide) {
                dst = x.lo & 255u; s0 = x.hi & 511u;
                clamp = x.lo & 0x800u; abs_ = (x.lo >> 8) & 1u; neg = (x.hi >> 29) & 1u; omod = (x.hi >> 27) & 3u;
            } else {
                dst = (x.lo >> 17) & 255u; s0 = x.lo & 511u;
            }
            for (U h = 0; h < 2; ++h) {
                auto a = VSrc(s0, x.hi, h);
                if (a.empty()) return false;
                if (abs_) a = "(" + a + "&0x7fffffffu)";
                if (neg) a = "(" + a + "^0x80000000u)";
                Text e = f;
                for (std::size_t at; (at = e.find('A')) != Text::npos;) e.replace(at, 1, "(" + a + ")");
                if (omod || clamp) {
                    constexpr const char* scales[] = {"", "*2.0f", "*4.0f", "*0.5f"};
                    e = "dvF(" + e + ")" + Text(scales[omod]);
                    if (clamp) e = "dvSat(" + e + ")";
                    e = "dvU(" + e + ")";
                }
                const auto t = Temp();
                Line("const uint " + t + " = " + e + ";");
                SetV(dst, h, t);
            }
            return true;
        };
        switch (op) {
        // VOP2 / VOP3 two-input
        case 262: return false; // V_MAC_LEGACY_F32
        case 263: return two("gMulLegacy(A,B)");
        case 265: return two("as_type<uint>(gI24(A)*gI24(B))");
        case 266: return two("as_type<uint>(int((long(gI24(A))*long(gI24(B)))>>32))");
        case 268: return two("uint((ulong(A&0xffffffu)*ulong(B&0xffffffu))>>32ul)");
        case 269: return two("gMinLegacy(A,B)");
        case 270: return two("gMaxLegacy(A,B)");
        case 286: return two("(((1u<<(A&31u))-1u)<<(B&31u))");
        case 301: return two("gPkNormI16(A,B)");
        case 302: return two("gPkNormU16(A,B)");
        case 305: return two("((uint(clamp(as_type<int>(A),-32768,32767))&0xffffu)|(uint(clamp(as_type<int>(B),-32768,32767))<<16u))");
        case 364: return two("as_type<uint>(int((long(as_type<int>(A))*long(as_type<int>(B)))>>32))");
        // VOP3 three-input
        case 320: return three("dvU(gMadLegacy(dvF(A),dvF(B),dvF(C)))");
        case 322: return three("as_type<uint>(gI24(A)*gI24(B)+as_type<int>(C))");
        case 333: return three("gLerpU8(A,B,C)");
        case 334: return three("uint(gPair(B,A)>>(C&31u))");
        case 335: return three("uint(gPair(B,A)>>((C&3u)*8u))");
        case 338: return three("as_type<uint>(min(min(as_type<int>(A),as_type<int>(B)),as_type<int>(C)))");
        case 341: return three("as_type<uint>(max(max(as_type<int>(A),as_type<int>(B)),as_type<int>(C)))");
        case 345: return three("max(min(A,B),min(max(A,B),C))");
        case 346: return three("gSadU8(A,B,C)");
        case 351: return three("gDivFixup(A,B,C)");
        case 367: return three("dvU(fma(dvF(A),dvF(B),dvF(C)))");
        case 369: return three("gMsadU8(A,B,C)");
        // VOP1
        case 396: return one("gCvtRpi(A)");
        case 397: return one("gCvtFlr(A)");
        case 406: return one("A"); // V_MOV_FED_B32
        case 422: return one("dvU(gLogClamp(dvF(A)))");
        case 424: return one("dvU(gRcpClamp(dvF(A)))");
        case 425: return one("dvU(gRcpLegacy(dvF(A)))");
        case 427: return one("dvU(1.0f/dvF(A))");
        case 428: return one("dvU(gRsqClamp(dvF(A)))");
        case 429: return one("dvU(gRsqLegacy(dvF(A)))");
        case 443: return one("gFirstHighSigned(A)");
        case 447: return one("gFrexpExp(A)");
        case 448: return one("gFrexpMant(A)");
        default: break;
        }
        if (x.format == Format::Vop1 && x.opcode == 66) { // V_MOVRELD_B32: v[dst + M0] = src
            const U dst = (x.lo >> 17) & 255u;
            const U limit = std::max<U>(max_vgpr, ((dispatch.pgm_rsrc1 & 63u) + 1u) * 4u);
            for (U h = 0; h < 2; ++h) {
                const auto a = VSrc(x.lo & 511u, x.hi, h);
                if (a.empty()) return false;
                const auto t = Temp();
                Line("const uint " + t + " = " + a + ";");
                for (U r = dst; r < limit; ++r)
                    Line("if (" + Act(h) + " && s124 == " + Number(r - dst) + ") " + VReg(r, h) + " = " + t + ";");
            }
            return true;
        }
        return false;
    }

    // ---- LDS --------------------------------------------------------------

    bool Ds(const Instruction& x) {
        // GDS addresses are relative to M0[31:16] and bounded by M0[15:0].
        const bool gds = x.lo & 0x20000u;
        const U op = x.opcode;
        if (gds && (op == 53 || (op >= 25 && op <= 29) || op >= 61)) { why = "GDS op"; return false; }
        const U off0 = x.lo & 255u, off1 = (x.lo >> 8) & 255u, off16 = x.lo & 0xffffu;
        const U addr = x.hi & 255u, d0 = (x.hi >> 8) & 255u, d1 = (x.hi >> 16) & 255u, dst = x.hi >> 24;
        if (op == 53) { // DS_SWIZZLE_B32
            for (U h = 0; h < 2; ++h) {
                const auto src = Temp();
                Line("const uint " + src + " = gSwizzleLane(lane, " + Number(off16) + ");");
                const auto active_src = Temp();
                Line("const bool " + active_src + " = ((" + SReg(126 + h) + ">>" + src + ")&1u)!=0u;");
                const auto val = Temp();
                Line("const uint " + val + " = simd_shuffle(" + VReg(addr, h) + ", ushort(" + src + "));");
                SetV(dst, h, active_src + " ? " + val + " : 0u");
            }
            return true;
        }
        if (gds) uses_gds = true;
        else uses_lds = true;
        const Text size = gds ? Text("gdsSize") : Number(lds_bytes);
        if (gds) {
            Line("const uint gdsBase = min(s124>>16u, 65536u);");
            Line("const uint gdsSize = min(s124&0xffffu, 65536u-gdsBase);");
        }
        const Text mem = gds ? "gds" : "lds";
        const Text space = gds || lds_device ? "device" : "threadgroup";
        const auto index = [&](const Text& byte) {
            return gds ? "(gdsBase+(" + byte + "))>>2u" : "(" + byte + ")>>2u";
        };
        const auto word_at = [&](const Text& byte) { return mem + "[" + index(byte) + "]"; };
        const auto atomic_at = [&](const Text& byte) {
            return "((" + space + " atomic_uint*)&" + mem + "[" + index(byte) + "])";
        };
        for (U h = 0; h < 2; ++h) {
            const auto a = VReg(addr, h);
            const auto act = Act(h);
            const auto in = [&](const Text& byte, U width) {
                return "(" + act + " && (" + byte + ")+" + Number(width) + "<=" + size + ")";
            };
            const auto read_words = [&](const Text& byte, U to, U n) {
                const auto t = Temp();
                Line("const uint " + t + " = " + byte + ";");
                for (U j = 0; j < n; ++j)
                    SetV(to + j, h, "(" + t + ")+" + Number(4 * j + 4) + "<=" + size + " ? " +
                                        word_at(t + "+" + Number(4 * j)) + " : 0u");
            };
            const auto write_words = [&](const Text& byte, U from, U n) {
                const auto t = Temp();
                Line("const uint " + t + " = " + byte + ";");
                for (U j = 0; j < n; ++j)
                    Line("if " + in(t + "+" + Number(4 * j), 4) + " " + word_at(t + "+" + Number(4 * j)) + " = " +
                         VReg(from + j, h) + ";");
            };
            switch (op) {
            case 13: write_words(a + "+" + Number(off16), d0, 1); break;
            case 77: write_words(a + "+" + Number(off16), d0, 2); break;
            case 222: write_words(a + "+" + Number(off16), d0, 3); break;
            case 223: write_words(a + "+" + Number(off16), d0, 4); break;
            case 14: case 15: {
                const U scale = op == 14 ? 4 : 256;
                write_words(a + "+" + Number(off0 * scale), d0, 1);
                write_words(a + "+" + Number(off1 * scale), d1, 1);
                break;
            }
            case 78: case 79: {
                const U scale = op == 78 ? 8 : 512;
                write_words(a + "+" + Number(off0 * scale), d0, 2);
                write_words(a + "+" + Number(off1 * scale), d1, 2);
                break;
            }
            case 54: read_words(a + "+" + Number(off16), dst, 1); break;
            case 118: read_words(a + "+" + Number(off16), dst, 2); break;
            case 254: read_words(a + "+" + Number(off16), dst, 3); break;
            case 255: read_words(a + "+" + Number(off16), dst, 4); break;
            case 55: case 56: {
                const U scale = op == 55 ? 4 : 256;
                const auto t0 = Temp(), t1 = Temp();
                Line("const uint " + t0 + " = " + a + "+" + Number(off0 * scale) + "; const uint " + t1 + " = " + a +
                     "+" + Number(off1 * scale) + ";");
                const auto v0 = Temp(), v1 = Temp();
                Line("const uint " + v0 + " = " + t0 + "+4u<=" + size + " ? " + word_at(t0) + " : 0u;");
                Line("const uint " + v1 + " = " + t1 + "+4u<=" + size + " ? " + word_at(t1) + " : 0u;");
                SetV(dst, h, v0);
                SetV(dst + 1, h, v1);
                break;
            }
            case 119: case 120: {
                const U scale = op == 119 ? 8 : 512;
                const auto t0 = Temp(), t1 = Temp();
                Line("const uint " + t0 + " = " + a + "+" + Number(off0 * scale) + "; const uint " + t1 + " = " + a +
                     "+" + Number(off1 * scale) + ";");
                std::array<Text, 4> v;
                for (U j = 0; j < 4; ++j) {
                    v[j] = Temp();
                    const auto& base = j < 2 ? t0 : t1;
                    const auto byte = base + "+" + Number((j & 1u) * 4);
                    Line("const uint " + v[j] + " = " + byte + "+4u<=" + size + " ? " + word_at(byte) + " : 0u;");
                }
                for (U j = 0; j < 4; ++j) SetV(dst + j, h, v[j]);
                break;
            }
            case 57: case 58: case 59: case 60: {
                const auto t = Temp();
                Line("const uint " + t + " = " + a + "+" + Number(off16) + ";");
                const auto w = Temp();
                Line("const uint " + w + " = " + t + "+1u<=" + size + " ? " + word_at(t) + " : 0u;");
                const auto sh = "((" + t + "&3u)*8u)";
                Text e;
                switch (op) {
                case 57: e = "uint(int(char(" + w + ">>" + sh + ")))"; break;
                case 58: e = "((" + w + ">>" + sh + ")&255u)"; break;
                case 59: e = "uint(int(short(" + w + ">>" + sh + ")))"; break;
                default: e = "((" + w + ">>" + sh + ")&65535u)"; break;
                }
                SetV(dst, h, e);
                break;
            }
            case 30: case 31: {
                const auto t = Temp();
                Line("const uint " + t + " = " + a + "+" + Number(off16) + ";");
                const U mask = op == 30 ? 0xffu : 0xffffu;
                const auto sh = "((" + t + "&3u)*8u)";
                Line("if " + in(t, op == 30 ? 1 : 2) + " { atomic_fetch_and_explicit(" + atomic_at(t) + ", ~(" +
                     Number(mask) + "<<" + sh + "), memory_order_relaxed); atomic_fetch_or_explicit(" + atomic_at(t) +
                     ", (" + VReg(d0, h) + "&" + Number(mask) + ")<<" + sh + ", memory_order_relaxed); }");
                break;
            }
            default: {
                // Atomics: 0-12 and 16-19 without return, 32-51 with return.
                const bool rtn = op >= 32 && op <= 51;
                const U base_op = rtn ? op - 32 : op;
                const bool valid = base_op <= 12 || (base_op >= 16 && base_op <= 19) || (rtn && base_op == 13);
                if (!valid) return false;
                const auto t = Temp();
                Line("const uint " + t + " = " + a + "+" + Number(off16) + ";");
                const auto old = Temp();
                Line("uint " + old + " = 0u;");
                const auto v = VReg(d0, h);
                const auto w = VReg(d1, h);
                Text call;
                const auto ptr = atomic_at(t);
                switch (base_op) {
                case 0: call = old + " = atomic_fetch_add_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 1: call = old + " = atomic_fetch_sub_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 7: call = old + " = atomic_fetch_min_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 8: call = old + " = atomic_fetch_max_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 9: call = old + " = atomic_fetch_and_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 10: call = old + " = atomic_fetch_or_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 11: call = old + " = atomic_fetch_xor_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 13: call = old + " = atomic_exchange_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 5: case 6:
                    call = old + " = as_type<uint>(atomic_fetch_" + Text(base_op == 5 ? "min" : "max") +
                           "_explicit((" + space + " atomic_int*)&" + mem + "[" + index(t) + "], as_type<int>(" + v +
                           "), memory_order_relaxed));";
                    break;
                default: {
                    // Compare-and-swap loop for the remaining forms.
                    Text next;
                    switch (base_op) {
                    case 2: next = v + "-o"; break;
                    case 3: next = "(o>=" + v + ")?0u:o+1u"; break;
                    case 4: next = "(o==0u||o>" + v + ")?" + v + ":o-1u"; break;
                    case 12: next = "(o&~" + v + ")|" + w; break;
                    case 16: next = "(o==" + v + ")?" + w + ":o"; break;
                    case 17: next = "(dvF(o)==dvF(" + v + "))?" + w + ":o"; break;
                    case 18: next = "dvF(" + v + ")<dvF(o)?" + v + ":o"; break;
                    case 19: next = "dvF(" + v + ")>dvF(o)?" + v + ":o"; break;
                    default: return false;
                    }
                    call = "uint o = atomic_load_explicit(" + ptr + ", memory_order_relaxed); "
                           "for (uint i = 0u; i < 1024u; ++i) { uint n = " + next + "; "
                           "if (atomic_compare_exchange_weak_explicit(" + ptr + ", &o, n, memory_order_relaxed, "
                           "memory_order_relaxed)) break; } " + old + " = o;";
                    break;
                }
                }
                Line("if " + in(t, 4) + " { " + call + " }");
                if (rtn) SetV(dst, h, old);
                break;
            }
            }
        }
        return true;
    }

    // ---- Buffers ----------------------------------------------------------

    struct FormatInfo {
        U comps = 0;
        std::array<U, 4> bits{};
        U bytes = 0;
        bool packed = false; // components share one dword
    };
    static std::optional<FormatInfo> BufferFormat(U dfmt) {
        switch (dfmt) {
        case 1: return FormatInfo{1, {8}, 1, true};
        case 2: return FormatInfo{1, {16}, 2, true};
        case 3: return FormatInfo{2, {8, 8}, 2, true};
        case 4: return FormatInfo{1, {32}, 4, false};
        case 5: return FormatInfo{2, {16, 16}, 4, true};
        case 6: return FormatInfo{3, {11, 11, 10}, 4, true};
        case 7: return FormatInfo{3, {10, 11, 11}, 4, true};
        case 8: return FormatInfo{4, {2, 10, 10, 10}, 4, true};
        case 9: return FormatInfo{4, {10, 10, 10, 2}, 4, true};
        case 10: return FormatInfo{4, {8, 8, 8, 8}, 4, true};
        case 11: return FormatInfo{2, {32, 32}, 8, false};
        case 12: return FormatInfo{4, {16, 16, 16, 16}, 8, true};
        case 13: return FormatInfo{3, {32, 32, 32}, 12, false};
        case 14: return FormatInfo{4, {32, 32, 32, 32}, 16, false};
        default: return {};
        }
    }

    // Converts the raw component bits (uint expression) to the guest's
    // register value for one numeric format.
    static std::optional<Text> Convert(const Text& raw, U bits, U nfmt, bool packed_float) {
        const Text max = Hex(bits >= 32 ? ~0u : (1u << bits) - 1u);
        switch (nfmt) {
        case 0: // UNORM
            if (bits >= 32) return "dvU(float(" + raw + ")/4294967295.0f)";
            return "dvU(float(" + raw + ")/" + std::to_string((1ull << bits) - 1) + ".0f)";
        case 1: case 6: { // SNORM
            if (bits >= 32) return "dvU(max(float(as_type<int>(" + raw + "))/2147483647.0f,-1.0f))";
            const auto signed_ = "gSext(" + raw + "," + Number(bits) + ")";
            return "dvU(max(float(as_type<int>(" + signed_ + "))/" + std::to_string((1ull << (bits - 1)) - 1) +
                   ".0f,-1.0f))";
        }
        case 2: return "dvU(float(" + raw + "))";
        case 3: return "dvU(float(as_type<int>(gSext(" + raw + "," + Number(bits) + "))))";
        case 4: return raw;
        case 5: return bits >= 32 ? raw : "gSext(" + raw + "," + Number(bits) + ")";
        case 7:
            if (bits == 32) return raw;
            if (bits == 16) return "dvU(float(as_type<half>(ushort(" + raw + "))))";
            if (bits == 11 || bits == 10) return "dvU(gSmallFloat(" + raw + "," + Number(bits) + "))";
            (void)packed_float;
            return {};
        default: return {};
        }
    }
    // Inverse conversion for typed stores: register value to raw bits.
    static std::optional<Text> Pack(const Text& value, U bits, U nfmt) {
        const Text mask = Hex(bits >= 32 ? ~0u : (1u << bits) - 1u);
        switch (nfmt) {
        case 0:
            if (bits >= 32) return "uint(rint(dvSat(dvF(" + value + "))*4294967040.0f))";
            return "uint(rint(dvSat(dvF(" + value + "))*" + std::to_string((1ull << bits) - 1) + ".0f))";
        case 1: case 6:
            if (bits >= 32) return "uint(int(rint(clamp(dvF(" + value + "),-1.0f,1.0f)*2147483520.0f)))";
            return "(uint(int(rint(clamp(dvF(" + value + "),-1.0f,1.0f)*" + std::to_string((1ull << (bits - 1)) - 1) +
                   ".0f)))&" + mask + ")";
        case 4: case 5: return "(" + value + "&" + mask + ")";
        case 2: return "(dvUint(dvF(" + value + "))&" + mask + ")";
        case 3: return "(dvInt(dvF(" + value + "))&" + mask + ")";
        case 7:
            if (bits == 32) return value;
            if (bits == 16) return "uint(as_type<ushort>(half(dvF(" + value + "))))";
            return {};
        default: return {};
        }
    }

    bool BufferOp(const Instruction& x) {
        const bool typed_inst = x.format == Format::Mtbuf;
        const U op = x.opcode;
        const U offset = x.lo & 4095u;
        const bool offen = x.lo & 0x1000u, idxen = x.lo & 0x2000u, addr64 = x.lo & 0x8000u;
        if (addr64 || (!typed_inst && (x.lo & 0x10000u))) return false; // ADDR64, LDS
        if (x.hi & 0x00800000u) return false;                            // TFE
        const U vaddr = x.hi & 255u, vdata = (x.hi >> 8) & 255u, srsrc = ((x.hi >> 16) & 31u) * 4u;
        const U soff_reg = x.hi >> 24;
        const auto soff = SSrc(soff_reg, 0);
        if (soff.empty()) return false;
        enum class Kind { Load, Store, Atomic, Nop } kind = Kind::Nop;
        U lanes = 0, element = 4;
        bool format = false;
        U dfmt = 0, nfmt = 0;
        if (typed_inst) {
            if (op > 7) return false;
            format = true;
            kind = op < 4 ? Kind::Load : Kind::Store;
            lanes = (op & 3u) + 1u;
            dfmt = (x.lo >> 19) & 15u;
            nfmt = (x.lo >> 23) & 7u;
        } else if (op <= 7) {
            format = true;
            kind = op < 4 ? Kind::Load : Kind::Store;
            lanes = (op & 3u) + 1u;
        } else if (op >= 8 && op <= 11) {
            kind = Kind::Load; lanes = 1; element = op < 10 ? 1 : 2;
        } else if (op >= 12 && op <= 15) {
            kind = Kind::Load;
            constexpr std::array<U, 4> n{1, 2, 4, 3};
            lanes = n[op - 12];
        } else if (op == 24 || op == 26) {
            kind = Kind::Store; lanes = 1; element = op == 24 ? 1 : 2;
        } else if (op >= 28 && op <= 31) {
            kind = Kind::Store;
            constexpr std::array<U, 4> n{1, 2, 4, 3};
            lanes = n[op - 28];
        } else if ((op >= 48 && op <= 64) && op != 52) {
            kind = Kind::Atomic; lanes = op == 49 ? 2 : 1;
        } else if (op == 112 || op == 113) {
            return true; // cache invalidation
        } else {
            return false;
        }
        const auto index = Descriptor(srsrc, true);
        if (!index) return false;
        auto& buf = layout.base.buffers[*index];
        if (buf.null) {
            if (kind == Kind::Load || (kind == Kind::Atomic && (x.lo & 0x4000u))) {
                const U out_lanes = kind == Kind::Atomic ? 1u : lanes;
                for (U h = 0; h < 2; ++h)
                    for (U j = 0; j < out_lanes; ++j) SetV(vdata + j, h, "0u");
            }
            return true;
        }
        if (kind != Kind::Load) buf.writable = true;
        const U control = buf.control;
        if (format && !typed_inst) {
            dfmt = (control >> 15) & 15u;
            nfmt = (control >> 12) & 7u;
        }
        if (format && dfmt == 0) {
            if (TestMode()) {
                dfmt = 4;
                nfmt = 4;
            } else {
                // BUF_DATA_FORMAT_INVALID reads zero and drops writes.
                if (kind == Kind::Load)
                    for (U h = 0; h < 2; ++h)
                        for (U j = 0; j < lanes; ++j) SetV(vdata + j, h, "0u");
                return true;
            }
        }
        std::optional<FormatInfo> info;
        if (format) {
            info = BufferFormat(dfmt);
            if (!info) { why = "dfmt " + std::to_string(dfmt) + " nfmt " + std::to_string(nfmt); return false; }
        }
        const auto slot = std::to_string(*index + 1);
        const auto b = "b" + slot;
        const auto len = "bytes[" + slot + "]";
        const auto stride = Temp(), records = Temp();
        Line("const uint " + stride + " = (" + SReg(srsrc + 1) + ">>16u)&0x3fffu;");
        Line("const uint " + records + " = " + SReg(srsrc + 2) + ";");
        for (U h = 0; h < 2; ++h) {
            const auto act = Act(h);
            const Text idx = idxen ? VReg(vaddr, h) : "0u";
            const Text voff = offen ? VReg(vaddr + (idxen ? 1u : 0u), h) : "0u";
            const auto off = Temp(), addr = Temp(), ok = Temp();
            const U width = format ? info->bytes : (kind == Kind::Atomic ? 4u : element * lanes);
            Line("const uint " + off + " = " + soff + "+" + Number(offset) + "+" + voff + ";");
            Line("const uint " + addr + " = " + idx + "*" + stride + "+" + off + ";");
            Line("const bool " + ok + " = " + act + " && (" + stride + "==0u ? " + off + "+" + Number(width) +
                 "<=" + records + " : " + idx + "<" + records + ") && " + addr + "+" + Number(width) + "<=" + len +
                 ";");
            if (kind == Kind::Load && !format) {
                if (element < 4) {
                    const auto w = Temp();
                    Line("const uint " + w + " = " + ok + " ? " + b + "[" + addr + ">>2u] : 0u;");
                    const auto sh = "((" + addr + "&3u)*8u)";
                    Text e;
                    switch (op) {
                    case 8: e = "((" + w + ">>" + sh + ")&255u)"; break;
                    case 9: e = "uint(int(char(" + w + ">>" + sh + ")))"; break;
                    case 10: e = "((" + w + ">>" + sh + ")&65535u)"; break;
                    default: e = "uint(int(short(" + w + ">>" + sh + ")))"; break;
                    }
                    SetV(vdata, h, e);
                } else {
                    std::vector<Text> vals;
                    for (U j = 0; j < lanes; ++j) {
                        const auto t = Temp();
                        Line("const uint " + t + " = " + ok + " ? " + b + "[(" + addr + ">>2u)+" + Number(j) + "] : 0u;");
                        vals.push_back(t);
                    }
                    for (U j = 0; j < lanes; ++j) SetV(vdata + j, h, vals[j]);
                }
            } else if (kind == Kind::Store && !format) {
                if (element < 4) {
                    const U mask = element == 1 ? 0xffu : 0xffffu;
                    const auto sh = "((" + addr + "&3u)*8u)";
                    const auto ptr = "((device atomic_uint*)&" + b + "[" + addr + ">>2u])";
                    Line("if (" + ok + ") { atomic_fetch_and_explicit(" + ptr + ", ~(" + Number(mask) + "<<" + sh +
                         "), memory_order_relaxed); atomic_fetch_or_explicit(" + ptr + ", (" + VReg(vdata, h) + "&" +
                         Number(mask) + ")<<" + sh + ", memory_order_relaxed); }");
                } else {
                    Text s = "if (" + ok + ") {";
                    for (U j = 0; j < lanes; ++j)
                        s += " " + b + "[(" + addr + ">>2u)+" + Number(j) + "] = " + VReg(vdata + j, h) + ";";
                    Line(s + " }");
                }
            } else if (kind == Kind::Atomic) {
                const bool glc = x.lo & 0x4000u;
                const auto ptr = "((device atomic_uint*)&" + b + "[" + addr + ">>2u])";
                const auto sptr = "((device atomic_int*)&" + b + "[" + addr + ">>2u])";
                const auto v = VReg(vdata, h), w = VReg(vdata + 1, h);
                const auto old = Temp();
                Line("uint " + old + " = 0u;");
                Text call;
                const auto fetch = [&](const char* f, const Text& p, const Text& value, bool sign) {
                    return old + " = " + (sign ? "as_type<uint>(" : "(") + "atomic_fetch_" + f + "_explicit(" + p +
                           ", " + value + ", memory_order_relaxed));";
                };
                switch (op) {
                case 48: call = old + " = atomic_exchange_explicit(" + ptr + ", " + v + ", memory_order_relaxed);"; break;
                case 50: call = fetch("add", ptr, v, false); break;
                case 51: call = fetch("sub", ptr, v, false); break;
                case 53: call = fetch("min", sptr, "as_type<int>(" + v + ")", true); break;
                case 54: call = fetch("min", ptr, v, false); break;
                case 55: call = fetch("max", sptr, "as_type<int>(" + v + ")", true); break;
                case 56: call = fetch("max", ptr, v, false); break;
                case 57: call = fetch("and", ptr, v, false); break;
                case 58: call = fetch("or", ptr, v, false); break;
                case 59: call = fetch("xor", ptr, v, false); break;
                default: {
                    Text next;
                    switch (op) {
                    case 49: next = "(o==" + w + ")?" + v + ":o"; break; // CMPSWAP: data = {src, cmp}
                    case 60: next = "(o>=" + v + ")?0u:o+1u"; break;
                    case 61: next = "(o==0u||o>" + v + ")?" + v + ":o-1u"; break;
                    case 62: next = "(dvF(o)==dvF(" + w + "))?" + v + ":o"; break;
                    case 63: next = "dvF(" + v + ")<dvF(o)?" + v + ":o"; break;
                    case 64: next = "dvF(" + v + ")>dvF(o)?" + v + ":o"; break;
                    default: return false;
                    }
                    call = "uint o = atomic_load_explicit(" + ptr + ", memory_order_relaxed); "
                           "for (uint i = 0u; i < 1024u; ++i) { uint n = " + next + "; "
                           "if (atomic_compare_exchange_weak_explicit(" + ptr + ", &o, n, memory_order_relaxed, "
                           "memory_order_relaxed)) break; } " + old + " = o;";
                    break;
                }
                }
                Line("if (" + ok + ") { " + call + " }");
                if (glc) SetV(vdata, h, old);
            } else if (kind == Kind::Load) {
                // Typed load: decode the element, apply the V# selectors.
                std::array<Text, 4> comp{"0u", "0u", "0u", "0u"};
                if (info->packed) {
                    const auto w0 = Temp(), w1 = Temp();
                    Line("const uint " + w0 + " = " + ok + " ? " + b + "[" + addr + ">>2u] : 0u;");
                    const bool two_words = info->bytes == 8;
                    if (two_words) Line("const uint " + w1 + " = " + ok + " ? " + b + "[(" + addr + ">>2u)+1u] : 0u;");
                    U bit = 0;
                    for (U c = 0; c < info->comps; ++c) {
                        const U n = info->bits[c];
                        Text word = w0;
                        U at = bit;
                        if (two_words && bit >= 32) { word = w1; at = bit - 32; }
                        Text raw;
                        if (info->bytes < 4) {
                            raw = "((" + word + ">>(((" + addr + "&3u)*8u)+" + Number(at) + "))&" + Hex((1u << n) - 1u) + ")";
                        } else {
                            raw = "((" + word + ">>" + Number(at) + ")&" + Hex(n >= 32 ? ~0u : (1u << n) - 1u) + ")";
                        }
                        const auto conv = Convert(raw, n, nfmt, true);
                        if (!conv) return false;
                        comp[c] = *conv;
                        bit += n;
                    }
                } else {
                    for (U c = 0; c < info->comps; ++c) {
                        const auto raw = ok + " ? " + b + "[(" + addr + ">>2u)+" + Number(c) + "] : 0u";
                        const auto conv = Convert("(" + raw + ")", 32, nfmt, false);
                        if (!conv) return false;
                        comp[c] = *conv;
                    }
                }
                const bool integer = nfmt == 4 || nfmt == 5;
                const Text one = integer ? "1u" : "0x3f800000u";
                std::array<Text, 4> base_vals;
                for (U c = 0; c < 4; ++c) {
                    base_vals[c] = Temp();
                    Line("const uint " + base_vals[c] + " = " + (c < info->comps ? comp[c] : (c == 3 ? one : Text("0u"))) + ";");
                }
                std::vector<Text> out;
                for (U c = 0; c < lanes; ++c) {
                    const U sel = (control >> (3 * c)) & 7u;
                    Text v;
                    switch (sel) {
                    case 0: v = "0u"; break;
                    case 1: v = one; break;
                    case 4: case 5: case 6: case 7: v = base_vals[sel - 4]; break;
                    default: return false;
                    }
                    out.push_back(v);
                }
                for (U c = 0; c < lanes; ++c) SetV(vdata + c, h, "(" + ok + " || !" + act + ") ? " + out[c] + " : 0u");
            } else {
                // Typed store.
                if (info->packed) {
                    if (info->bytes > 4) return false;
                    Text packed = "0u";
                    U bit = 0;
                    for (U c = 0; c < info->comps; ++c) {
                        const U n = info->bits[c];
                        const Text value = c < lanes ? VReg(vdata + c, h) : Text("0u");
                        const auto p = Pack(value, n, nfmt);
                        if (!p) return false;
                        packed = "(" + packed + "|((" + *p + ")<<" + Number(bit) + "))";
                        bit += n;
                    }
                    if (info->bytes == 4) {
                        Line("if (" + ok + ") " + b + "[" + addr + ">>2u] = " + packed + ";");
                    } else {
                        const U mask = info->bytes == 1 ? 0xffu : 0xffffu;
                        const auto sh = "((" + addr + "&3u)*8u)";
                        const auto ptr = "((device atomic_uint*)&" + b + "[" + addr + ">>2u])";
                        Line("if (" + ok + ") { atomic_fetch_and_explicit(" + ptr + ", ~(" + Number(mask) + "<<" + sh +
                             "), memory_order_relaxed); atomic_fetch_or_explicit(" + ptr + ", ((" + packed + ")&" +
                             Number(mask) + ")<<" + sh + ", memory_order_relaxed); }");
                    }
                } else {
                    Text s = "if (" + ok + ") {";
                    for (U c = 0; c < std::min(lanes, info->comps); ++c) {
                        const auto p = Pack(VReg(vdata + c, h), 32, nfmt);
                        if (!p) return false;
                        s += " " + b + "[(" + addr + ">>2u)+" + Number(c) + "] = " + *p + ";";
                    }
                    Line(s + " }");
                }
            }
        }
        return true;
    }

    // ---- Images -----------------------------------------------------------

    static std::optional<std::pair<TextureFormat, char>> ImageFormat(U w1) {
        if (const auto f = DecodeMetalGuestFloatTextureFormat(w1)) return std::pair{*f, 'f'};
        const U data = (w1 >> 20) & 63u, number = (w1 >> 26) & 15u;
        if (number == 4) {
            switch (data) {
            case 1: return std::pair{TextureFormat::R8Uint, 'u'};
            case 2: return std::pair{TextureFormat::R16Uint, 'u'};
            case 4: return std::pair{TextureFormat::R32Uint, 'u'};
            case 10: return std::pair{TextureFormat::Rgba8Uint, 'u'};
            case 11: return std::pair{TextureFormat::Rg32Uint, 'u'};
            case 12: return std::pair{TextureFormat::Rgba16Uint, 'u'};
            case 14: return std::pair{TextureFormat::Rgba32Uint, 'u'};
            default: return {};
            }
        }
        if (number == 5 && data == 4) return std::pair{TextureFormat::R32Sint, 'i'};
        return {};
    }

    std::optional<U> ImageResource(U base, bool write, bool read, bool sample) {
        const auto run = Run(prov, base, 8);
        if (!run) {
            why = "T# provenance";
            for (U j = 0; j < 8 && base + j < 128; ++j) why += " " + Show(prov[base + j]);
            return {};
        }
        const U offset = Flat(*run);
        if (offset + 8 > snapshot_count) { why = "T# outside snapshot"; return {}; }
        auto& images = layout.images;
        U j = 0;
        for (; j < images.size(); ++j) if (images[j].offset == offset) break;
        if (j == images.size()) {
            if (images.size() >= 96) { why = "too many images"; return {}; }
            const auto d = std::span{snapshot}.subspan(offset, 8);
            const U tw = d[3] >> 28;
            if (!TestMode() && (tw & 8u) == 0u) {
                GImage img;
                img.offset = offset;
                img.null = true;
                img.type_word = tw;
                img.format_word = d[1] & 0x3ff00000u;
                images.push_back(img);
            } else {
                auto format = ImageFormat(d[1]);
                if (TestMode()) format = std::pair{TextureFormat::Rgba8Unorm, 'f'};
                if (!format) { why = "T# format " + Hex(d[1]); return {}; }
                GImage img;
                img.offset = offset;
                img.format = format->first;
                img.kind = format->second;
                img.type_word = tw;
                img.format_word = d[1] & 0x3ff00000u;
                switch (img.type_word) {
                case 9: img.type = MetalGuestTextureType::Texture2D; img.dims = 2; break;
                case 13: img.type = MetalGuestTextureType::Texture2DArray; img.dims = 2; img.array = true; break;
                case 10: img.type = MetalGuestTextureType::Texture3D; img.dims = 3; break;
                default:
                    if (!TestMode()) return {};
                    img.type = MetalGuestTextureType::Texture2D; img.dims = 2;
                    break;
                }
                images.push_back(img);
            }
        }
        auto& img = images[j];
        if (img.null) return j;
        img.writable = img.writable || write;
        img.read = img.read || read;
        img.sampled = img.sampled || sample;
        if (write) image_writes = true;
        if (img.writable && img.kind == 'f' && (img.format == TextureFormat::Bc1Unorm ||
                                                img.format == TextureFormat::Bc3Unorm ||
                                                img.format == TextureFormat::Bc7Unorm)) {
            why = "BC image write";
            return {};
        }
        return j;
    }

    std::optional<Text> Sampler(U base, bool& unnormalized, MetalGuestSampler* out = nullptr) {
        const auto run = Run(prov, base, 4);
        if (!run) {
            why = "S# provenance";
            for (U j = 0; j < 4 && base + j < 128; ++j) why += " " + Show(prov[base + j]);
            return {};
        }
        const U offset = Flat(*run);
        if (offset + 4 > snapshot_count) { why = "S# outside snapshot"; return {}; }
        std::array<U, 4> words;
        std::copy_n(snapshot.data() + offset, 4, words.data());
        auto decoded = DecodeMetalGuestSampler(std::span<const U, 4>(words), false);
        if (!decoded && TestMode()) {
            decoded = MetalGuestSampler{{MetalGuestClamp::Edge, MetalGuestClamp::Edge, MetalGuestClamp::Edge},
                                        MetalGuestMipFilter::Linear, MetalGuestBorder::TransparentBlack, {},
                                        0.0f, 15.0f, 0.0f, 1, true, true};
            words[0] &= ~0x8000u;
        }
        // Comparison sampling reads texels and filters them itself.
        if (!decoded || (decoded->depth_compare && !out)) {
            why = decoded ? "depth-compare sampler" : "sampler decode";
            return {};
        }
        unnormalized = (words[0] >> 15) & 1u;
        if (out) *out = *decoded;
        U index = 0;
        for (; index < layout.samplers.size(); ++index) if (layout.samplers[index].first == offset) break;
        const auto name = "smp" + std::to_string(index);
        if (index == layout.samplers.size()) {
            layout.samplers.emplace_back(offset, words);
            const auto addr = [&](MetalGuestClamp c) -> Text {
                switch (c) {
                case MetalGuestClamp::Repeat: return "repeat";
                case MetalGuestClamp::MirrorRepeat: return "mirrored_repeat";
                case MetalGuestClamp::Edge: return "clamp_to_edge";
                case MetalGuestClamp::MirrorEdge: return "mirrored_repeat";
                case MetalGuestClamp::Border: return "clamp_to_border";
                }
                return "clamp_to_edge";
            };
            const auto mode = [&](MetalGuestClamp c) -> Text {
                // Pixel coordinates admit only edge or zero clamping.
                if (!unnormalized) return addr(c);
                return c == MetalGuestClamp::Border ? "clamp_to_zero" : "clamp_to_edge";
            };
            Text s = "constexpr sampler " + name + "(";
            s += unnormalized ? "coord::pixel" : "coord::normalized";
            s += ", s_address::" + mode(decoded->address[0]) + ", t_address::" + mode(decoded->address[1]) +
                 ", r_address::" + mode(decoded->address[2]);
            const bool linear = unnormalized ? decoded->mag_linear : false;
            s += Text(", mag_filter::") + ((unnormalized ? linear : decoded->mag_linear) ? "linear" : "nearest");
            s += Text(", min_filter::") + ((unnormalized ? linear : decoded->min_linear) ? "linear" : "nearest");
            if (!unnormalized) {
                s += Text(", mip_filter::") + (decoded->mip_filter == MetalGuestMipFilter::Linear ? "linear" :
                                               decoded->mip_filter == MetalGuestMipFilter::Nearest ? "nearest" : "none");
            }
            if (!unnormalized) s += Text(", border_color::") + (decoded->border == MetalGuestBorder::White ? "opaque_white" :
                                              decoded->border == MetalGuestBorder::OpaqueBlack ? "opaque_black" :
                                              "transparent_black");
            if (decoded->anisotropy > 1 && !unnormalized)
                s += ", max_anisotropy(" + std::to_string(std::min<U>(16, decoded->anisotropy)) + ")";
            if (!unnormalized) {
                char clamp[96];
                std::snprintf(clamp, sizeof(clamp), ", lod_clamp(%.6ff, %.6ff)", decoded->min_lod,
                              std::max(decoded->min_lod, decoded->max_lod));
                s += clamp;
            }
            s += ");\n";
            helpers += s;
        }
        return name;
    }

    static U vdata0(const Instruction& x) { return (x.hi >> 8) & 255u; }

    bool ImageOp(const Instruction& x) {
        const U op = x.opcode;
        const U dmask = (x.lo >> 8) & 15u;
        const bool r128 = x.lo & 0x8000u, da = x.lo & 0x4000u;
        if (r128) { why = "R128"; return false; }
        // TFE/LWE append one status dword after the data. Nothing faults.
        if (x.lo & 0x30000u) {
            const U status = vdata0(x) + U(std::popcount(dmask == 0 ? 1u : dmask));
            Instruction plain = x;
            plain.lo &= ~0x30000u;
            if (!ImageOp(plain)) return false;
            const bool stores = x.opcode == 8 || x.opcode == 9;
            if (!stores)
                for (U h = 0; h < 2; ++h) SetV(status, h, "0u");
            return true;
        }
        const U vaddr = x.hi & 255u, vdata = (x.hi >> 8) & 255u;
        const U srsrc = ((x.hi >> 16) & 31u) * 4u, ssamp = ((x.hi >> 21) & 31u) * 4u;
        const bool load = op == 0 || op == 1, store = op == 8 || op == 9, info = op == 14;
        // Sampling ops supported: SAMPLE(32), SAMPLE_L(36), SAMPLE_B(37), SAMPLE_LZ(39),
        // SAMPLE_C(40), SAMPLE_C_L(44), SAMPLE_C_B(45), SAMPLE_C_LZ(47) and their
        // _O forms 16 higher.
        const U plain_op = op >= 48 && op < 64 ? op - 16 : op;
        const bool sample = plain_op == 32 || plain_op == 36 || plain_op == 37 || plain_op == 39 ||
                            plain_op == 40 || plain_op == 44 || plain_op == 45 || plain_op == 47;
        if (!load && !store && !info && !sample) { why = "image op"; return false; }
        const auto j = ImageResource(srsrc, store, load || info, sample);
        if (!j) return false;
        const auto& img = layout.images[*j];
        if (img.null) {
            if (!store) {
                for (U h = 0; h < 2; ++h) {
                    U out = 0;
                    for (U c = 0; c < 4; ++c) {
                        if (dmask & (1u << c)) SetV(vdata + out++, h, "0u");
                    }
                }
            }
            return true;
        }
        const auto t = "t" + std::to_string(*j);
        const U coords = img.dims + (img.array ? 1u : 0u);
        (void)da;
        const Text vec = img.kind == 'u' ? "uint4" : img.kind == 'i' ? "int4" : "float4";
        if (info) {
            for (U h = 0; h < 2; ++h) {
                const auto mip = Temp();
                Line("const uint " + mip + " = " + VReg(vaddr, h) + ";");
                std::array<Text, 4> q;
                q[0] = t + ".get_width(" + mip + ")";
                q[1] = t + ".get_height(" + mip + ")";
                q[2] = img.type == MetalGuestTextureType::Texture3D ? t + ".get_depth(" + mip + ")" :
                       img.array ? t + ".get_array_size()" : Text("1u");
                q[3] = t + ".get_num_mip_levels()";
                U out = 0;
                for (U c = 0; c < 4; ++c) {
                    if (!(dmask & (1u << c))) continue;
                    const auto v = Temp();
                    Line("const uint " + v + " = " + mip + " < " + t + ".get_num_mip_levels() ? uint(" + q[c] + ") : " +
                         (c == 3 ? "uint(" + q[3] + ")" : Text("0u")) + ";");
                    SetV(vdata + out++, h, v);
                }
            }
            return true;
        }
        if (load || store) {
            const bool mip = op == 1 || op == 9;
            for (U h = 0; h < 2; ++h) {
                std::array<Text, 4> c;
                for (U k = 0; k < coords + (mip ? 1u : 0u); ++k) c[k] = VReg(vaddr + k, h);
                const Text level = mip ? c[coords] : Text("0u");
                Text coord, bounds;
                const auto lv = Temp();
                Line("const uint " + lv + " = " + level + ";");
                bounds = Act(h) + " && " + lv + " < " + t + ".get_num_mip_levels() && " + c[0] + " < " + t +
                         ".get_width(" + lv + ") && " + c[1] + " < " + t + ".get_height(" + lv + ")";
                if (img.type == MetalGuestTextureType::Texture3D) {
                    coord = "uint3(" + c[0] + "," + c[1] + "," + c[2] + ")";
                    bounds += " && " + c[2] + " < " + t + ".get_depth(" + lv + ")";
                } else if (img.array) {
                    coord = "uint2(" + c[0] + "," + c[1] + "), " + c[2];
                    bounds += " && " + c[2] + " < " + t + ".get_array_size()";
                } else {
                    coord = "uint2(" + c[0] + "," + c[1] + ")";
                }
                const auto ok = Temp();
                Line("const bool " + ok + " = " + bounds + ";");
                if (load) {
                    const auto r = Temp();
                    if (img.writable)
                        Line("const uint4 " + r + " = " + ok + " ? as_type<uint4>(" + t + ".read(" + coord + ", " + lv +
                             ")) : uint4(0u);");
                    else
                        Line("const uint4 " + r + " = " + ok + " ? as_type<uint4>(" + t + ".read(" + coord + ", " + lv +
                             ")) : uint4(0u);");
                    U out = 0;
                    for (U k = 0; k < 4; ++k) {
                        if (!(dmask & (1u << k))) continue;
                        SetV(vdata + out++, h, r + "[" + Number(k) + "]");
                    }
                } else {
                    Text comps;
                    U in = 0;
                    for (U k = 0; k < 4; ++k) {
                        if (k) comps += ",";
                        comps += (dmask & (1u << k)) ? VReg(vdata + in++, h) : Text("0u");
                    }
                    Line("if (" + ok + ") " + t + ".write(as_type<" + vec + ">(uint4(" + comps + ")), " + coord + ", " + lv + ");");
                }
            }
            return true;
        }
        // Sampling.
        if (img.kind != 'f') return false;
        const bool has_offset = op >= 48;
        const U base_op = has_offset ? op - 16 : op;
        if (base_op >= 40) return SampleCompare(x, *j, ssamp, base_op, has_offset);
        bool unnormalized = false;
        const auto smp = Sampler(ssamp, unnormalized);
        if (!smp) return false;
        const bool lod = base_op == 36, bias = base_op == 37;
        for (U h = 0; h < 2; ++h) {
            U at = vaddr;
            Text offset;
            if (has_offset) offset = VReg(at++, h);
            if (bias) ++at; // bias ignored: compute has no implicit derivatives
            std::array<Text, 3> c;
            for (U k = 0; k < coords; ++k) c[k] = "dvF(" + VReg(at + k, h) + ")";
            at += coords;
            const Text level = lod ? "dvF(" + VReg(at, h) + ")" : Text("0.0f");
            Text coord, extra;
            if (img.type == MetalGuestTextureType::Texture3D) {
                coord = "float3(" + c[0] + "," + c[1] + "," + c[2] + ")";
            } else {
                coord = "float2(" + c[0] + "," + c[1] + ")";
                if (img.array) extra = ", uint(max(rint(" + c[2] + "),0.0f))";
            }
            if (has_offset) {
                // Texel offsets in 6-bit signed fields. Apply them in coordinate space.
                const auto o = Temp();
                Line("const int3 " + o + " = int3(gSext(" + offset + "&63u,6u), gSext((" + offset + ">>8u)&63u,6u), gSext((" +
                     offset + ">>16u)&63u,6u));");
                const auto lvl = "uint(max(" + level + ",0.0f))";
                if (img.type == MetalGuestTextureType::Texture3D) {
                    coord = "(" + coord + "+float3(" + o + ")" +
                            (unnormalized ? Text("") : "/float3(" + t + ".get_width(" + lvl + ")," + t + ".get_height(" +
                                                           lvl + ")," + t + ".get_depth(" + lvl + "))") + ")";
                } else {
                    coord = "(" + coord + "+float2(" + o + ".xy)" +
                            (unnormalized ? Text("") : "/float2(" + t + ".get_width(" + lvl + ")," + t + ".get_height(" +
                                                           lvl + "))") + ")";
                }
            }
            const auto r = Temp();
            Line("const uint4 " + r + " = " + Act(h) + " ? as_type<uint4>(" + t + ".sample(" + *smp + ", " + coord + extra +
                 (unnormalized ? Text("") : ", level(" + level + ")") + ")) : uint4(0u);");
            U out = 0;
            for (U k = 0; k < 4; ++k) {
                if (!(dmask & (1u << k))) continue;
                SetV(vdata + out++, h, r + "[" + Number(k) + "]");
            }
        }
        return true;
    }

    // SAMPLE_C: compares the reference with each texel the filter uses
    // and filters the 0 or 1 results, as depth-comparison hardware does.
    bool SampleCompare(const Instruction& x, U j, U ssamp, U base_op, bool has_offset) {
        const auto& img = layout.images[j];
        if (img.type == MetalGuestTextureType::Texture3D) { why = "3D compare"; return false; }
        bool unnormalized = false;
        MetalGuestSampler smp{};
        if (!Sampler(ssamp, unnormalized, &smp)) return false;
        const U offset_word = Flat(*Run(prov, ssamp, 4));
        const U func = (snapshot[offset_word] >> 12) & 7u;
        const bool linear = smp.mag_linear || smp.min_linear;
        const U dmask = (x.lo >> 8) & 15u;
        const U vaddr = x.hi & 255u, vdata = (x.hi >> 8) & 255u;
        const bool lod = base_op == 44, bias = base_op == 45;
        const auto t = "t" + std::to_string(j);
        constexpr std::array<const char*, 8> ops{"false", "<", "==", "<=", ">", "!=", ">=", "true"};
        const auto border = smp.border == MetalGuestBorder::White || smp.border == MetalGuestBorder::OpaqueBlack
                                ? Text(smp.border == MetalGuestBorder::White ? "1.0f" : "0.0f") : Text("0.0f");
        const auto wrap = [&](MetalGuestClamp c, const Text& i, const Text& n) -> Text {
            switch (c) {
            case MetalGuestClamp::Repeat: return "((" + i + "%" + n + ")+" + n + ")%" + n;
            case MetalGuestClamp::MirrorRepeat:
            case MetalGuestClamp::MirrorEdge: {
                const auto m = "(((" + i + "%(2*" + n + "))+2*" + n + ")%(2*" + n + "))";
                return "(" + m + "<" + n + "?" + m + ":2*" + n + "-1-" + m + ")";
            }
            default: return "clamp(" + i + ",0," + n + "-1)";
            }
        };
        for (U h = 0; h < 2; ++h) {
            U at = vaddr;
            Text offset;
            if (has_offset) offset = VReg(at++, h);
            if (bias) ++at;
            const auto ref = Temp();
            Line("const float " + ref + " = dvF(" + VReg(at++, h) + ");");
            std::array<Text, 3> c;
            for (U k = 0; k < img.dims + (img.array ? 1u : 0u); ++k) c[k] = "dvF(" + VReg(at + k, h) + ")";
            at += img.dims + (img.array ? 1u : 0u);
            const auto lvl = Temp();
            if (lod)
                Line("const uint " + lvl + " = min(uint(max(rint(dvF(" + VReg(at, h) + ")),0.0f)), " + t +
                     ".get_num_mip_levels()-1u);");
            else
                Line("const uint " + lvl + " = 0u;");
            const auto w = Temp(), hgt = Temp();
            Line("const int " + w + " = int(" + t + ".get_width(" + lvl + ")), " + hgt + " = int(" + t + ".get_height(" +
                 lvl + "));");
            const auto p = Temp();
            Line("float2 " + p + " = float2(" + c[0] + "," + c[1] + ");");
            if (!unnormalized) Line(p + " *= float2(" + w + "," + hgt + ");");
            if (has_offset)
                Line(p + " += float2(gSext(" + offset + "&63u,6u), gSext((" + offset + ">>8u)&63u,6u));");
            Text layer;
            if (img.array) {
                layer = Temp();
                Line("const uint " + layer + " = min(uint(max(rint(" + c[2] + "),0.0f)), " + t +
                     ".get_array_size()-1u);");
            }
            const auto fetch = [&](const Text& ix, const Text& iy) {
                const auto r = Temp();
                const auto inside = "(" + ix + ">=0&&" + ix + "<" + w + "&&" + iy + ">=0&&" + iy + "<" + hgt + ")";
                const auto u = wrap(smp.address[0], ix, w), v = wrap(smp.address[1], iy, hgt);
                const Text read = t + ".read(uint2(" + u + "," + v + ")" + (img.array ? ", " + layer : Text("")) + ", " +
                                  lvl + ").x";
                const Text texel = (smp.address[0] == MetalGuestClamp::Border || smp.address[1] == MetalGuestClamp::Border)
                                       ? "(" + inside + "?" + read + ":" + border + ")" : read;
                Line("const float " + r + " = (" + ref + Text(ops[func]) + texel + ")?1.0f:0.0f;");
                if (func == 0 || func == 7) Line("(void)" + texel + ";");
                return r;
            };
            const auto res = Temp();
            if (func == 0 || func == 7) {
                Line("const float " + res + " = " + (func == 7 ? "1.0f" : "0.0f") + ";");
            } else if (linear) {
                const auto q = Temp(), i = Temp(), f = Temp();
                Line("const float2 " + q + " = " + p + " - 0.5f;");
                Line("const int2 " + i + " = int2(floor(" + q + "));");
                Line("const float2 " + f + " = " + q + " - floor(" + q + ");");
                const auto a = fetch(i + ".x", i + ".y"), b = fetch(i + ".x+1", i + ".y");
                const auto cc = fetch(i + ".x", i + ".y+1"), d = fetch(i + ".x+1", i + ".y+1");
                Line("const float " + res + " = mix(mix(" + a + "," + b + "," + f + ".x), mix(" + cc + "," + d + "," + f +
                     ".x), " + f + ".y);");
            } else {
                const auto i = Temp();
                Line("const int2 " + i + " = int2(floor(" + p + "));");
                Line("const float " + res + " = " + fetch(i + ".x", i + ".y") + ";");
            }
            U out = 0;
            for (U k = 0; k < 4; ++k) {
                if (!(dmask & (1u << k))) continue;
                SetV(vdata + out++, h, "dvU(" + res + ")");
            }
        }
        return true;
    }

    // ---- Finish -----------------------------------------------------------

    bool Finish(Text& error) {
        for (const auto& img : layout.images) {
            if (!img.null && img.writable && img.sampled) {
                error = "Direct generic compute samples a written image";
                return false;
            }
        }
        const auto flat = std::span<const U>{snapshot}.first(snapshot_count);
        for (auto& b : layout.base.buffers) {
            if (b.null) continue;
            const auto d = flat.subspan(b.offset, 4);
            b.stride = (d[1] >> 16) & 0x3fffu;
            b.control = d[3];
            if (!b.vector_access && !b.minimum) b.minimum = 4;
        }
        if (!TestMode()) {
            Text reason;
            if (!layout.Check(flat, nullptr, &reason)) {
                error = "Direct generic compute range (" + reason + ")";
                return false;
            }
        }
        return true;
    }

    Text Prologue() const {
        Text s;
        const auto& wg = dispatch.workgroup_size;
        if (uses_lds && !lds_device) s += "    threadgroup uint lds[" + Number(lds_bytes / 4u) + "];\n";
        if (uses_lds && lds_device) {
            const auto slot = std::to_string(kLdsSlot);
            s += "    const ulong ldsGroup = ulong(group.x) + ulong(groups.x) * (ulong(group.y) + ulong(groups.y) * ulong(group.z));\n";
            s += "    if ((ldsGroup + 1ul) * " + std::to_string(lds_bytes) + "ul > ulong(bytes[" + slot + "])) return;\n";
            s += "    device uint* lds = ldsd + ldsGroup * " + std::to_string(lds_bytes / 4u) + "ul;\n";
        }
        s += "    bool scc = false;\n";
        for (U r = 0; r < 128; ++r) {
            if (!ScalarReg(r)) continue;
            s += "    uint s" + std::to_string(r) + " = 0u;\n";
        }
        for (U v = 0; v < max_vgpr; ++v)
            s += "    uint v" + std::to_string(v) + "_0 = 0u, v" + std::to_string(v) + "_1 = 0u;\n";
        s += "    const uint f0 = wave * 64u + lane, f1 = f0 + 32u;\n";
        s += "    bool act0 = f0 < " + Number(total) + ", act1 = f1 < " + Number(total) + ";\n";
        s += "    s126 = gBallot(act0); s127 = gBallot(act1);\n";
        for (U r = 0; r < users; ++r) s += "    s" + std::to_string(r) + " = u[" + Number(r) + "];\n";
        for (U axis = 0; axis < 3; ++axis) {
            if (tgid_reg[axis] != kInvalid)
                s += "    s" + std::to_string(tgid_reg[axis]) + " = group." + Text(1, "xyz"[axis]) + ";\n";
        }
        const Text wx = Number(wg[0]), wxy = Number(wg[0] * wg[1]), wy = Number(wg[1]);
        for (U h = 0; h < 2; ++h) {
            const Text f = h ? "f1" : "f0";
            if (max_vgpr > 0) s += "    v0_" + std::to_string(h) + " = " + f + " % " + wx + ";\n";
            if (tid >= 1 && max_vgpr > 1) s += "    v1_" + std::to_string(h) + " = (" + f + " / " + wx + ") % " + wy + ";\n";
            if (tid >= 2 && max_vgpr > 2) s += "    v2_" + std::to_string(h) + " = " + f + " / " + wxy + ";\n";
        }
        s += "    uint pc = 0u;\n";
        s += "    for (uint guard = 0u; guard < (1u << 22); ++guard) {\n";
        s += "        switch (pc) {\n";
        return s;
    }

    // IEEE binary64 arithmetic on 64-bit integers. Apple GPUs have no
    // double type. Results round to nearest even. Denormal inputs are
    // exact. Denormal results flush to signed zero.
    static constexpr const char* kF64Helpers = R"MSL(
constant ulong gF64Frac = 0xFFFFFFFFFFFFFul;
constant ulong gF64Sign = 0x8000000000000000ul;
constant ulong gF64Inf = 0x7FF0000000000000ul;
constant ulong gF64QNaN = 0x7FF8000000000000ul;
inline bool gF64IsNan(ulong a){return (a&~gF64Sign)>gF64Inf;}
inline bool gF64IsZero(ulong a){return (a&~gF64Sign)==0ul;}
inline ulong gF64Round(ulong sign,int e,ulong sig){
  // sig holds the significand with its leading one at bit 62.
  if(e<0)return sign<<63;
  if(e>=0x7FE)return (sign<<63)|gF64Inf;
  ulong rb=sig&0x3FFul;
  sig=(sig+0x200ul)>>10;
  if(rb==0x200ul)sig&=~1ul;
  ulong r=(sign<<63)+(ulong(e)<<52)+sig;
  if(((r>>52)&0x7FFul)==0x7FFul)return (sign<<63)|gF64Inf;
  return r;
}
inline void gF64Unpack(ulong a,thread int& e,thread ulong& m){
  e=int((a>>52)&0x7FFul);m=a&gF64Frac;
  if(e==0){if(m!=0ul){int sh=int(clz(m))-11;m<<=ulong(sh);e=1-sh;}}
  else m|=0x10000000000000ul;
}
inline ulong gF64Mul(ulong a,ulong b){
  ulong s=(a^b)>>63;
  if(gF64IsNan(a))return a|0x8000000000000ul;
  if(gF64IsNan(b))return b|0x8000000000000ul;
  bool ia=(a&~gF64Sign)==gF64Inf,ib=(b&~gF64Sign)==gF64Inf;
  if(ia||ib){if(gF64IsZero(a)||gF64IsZero(b))return gF64QNaN;return (s<<63)|gF64Inf;}
  if(gF64IsZero(a)||gF64IsZero(b))return s<<63;
  int ea,eb;ulong ma,mb;gF64Unpack(a,ea,ma);gF64Unpack(b,eb,mb);
  int e=ea+eb-0x3FF;
  ma<<=10ul;mb<<=11ul;
  ulong hi=mulhi(ma,mb),lo=ma*mb;
  ulong z=hi|(lo!=0ul?1ul:0ul);
  if(z<0x4000000000000000ul){--e;z<<=1ul;}
  return gF64Round(s,e,z);
}
inline ulong gF64Add(ulong a,ulong b){
  if(gF64IsNan(a))return a|0x8000000000000ul;
  if(gF64IsNan(b))return b|0x8000000000000ul;
  bool ia=(a&~gF64Sign)==gF64Inf,ib=(b&~gF64Sign)==gF64Inf;
  if(ia&&ib)return ((a^b)>>63)!=0ul?gF64QNaN:a;
  if(ia)return a;
  if(ib)return b;
  if(gF64IsZero(a)&&gF64IsZero(b))return a&b;
  if(gF64IsZero(a))return b;
  if(gF64IsZero(b))return a;
  int ea,eb;ulong ma,mb;gF64Unpack(a,ea,ma);gF64Unpack(b,eb,mb);
  ulong sa=a>>63,sb=b>>63;
  ma<<=9ul;mb<<=9ul;
  if(ea<eb||(ea==eb&&ma<mb)){int te=ea;ea=eb;eb=te;ulong tm=ma;ma=mb;mb=tm;ulong ts=sa;sa=sb;sb=ts;}
  int d=ea-eb;
  if(d>=63)mb=mb!=0ul?1ul:0ul;
  else if(d>0)mb=(mb>>ulong(d))|((mb<<ulong(64-d))!=0ul?1ul:0ul);
  ulong m=sa==sb?ma+mb:ma-mb;
  if(m==0ul)return 0ul;
  int sh=int(clz(m))-1;
  return gF64Round(sa,ea-sh,m<<ulong(sh));
}
inline ulong gF64Neg(ulong a){return a^gF64Sign;}
inline ulong gF64Fma(ulong a,ulong b,ulong c){return gF64Add(gF64Mul(a,b),c);}
inline bool gF64Lt(ulong a,ulong b){
  if(gF64IsNan(a)||gF64IsNan(b))return false;
  if(gF64IsZero(a)&&gF64IsZero(b))return false;
  bool na=(a>>63)!=0ul,nb=(b>>63)!=0ul;
  if(na!=nb)return na;
  return na?a>b:a<b;
}
inline bool gF64Eq(ulong a,ulong b){
  if(gF64IsNan(a)||gF64IsNan(b))return false;
  return a==b||(gF64IsZero(a)&&gF64IsZero(b));
}
inline ulong gF64Min(ulong a,ulong b){if(gF64IsNan(a))return b;if(gF64IsNan(b))return a;return gF64Lt(b,a)?b:a;}
inline ulong gF64Max(ulong a,ulong b){if(gF64IsNan(a))return b;if(gF64IsNan(b))return a;return gF64Lt(a,b)?b:a;}
inline ulong gF64FromF32(uint f){
  ulong s=ulong(f>>31u);uint e=(f>>23u)&255u,m=f&0x7FFFFFu;
  if(e==255u)return (s<<63)|gF64Inf|(ulong(m)<<29ul)|(m!=0u?0x8000000000000ul:0ul);
  if(e==0u){
    if(m==0u)return s<<63;
    int p=31-int(clz(m));
    return (s<<63)|(ulong(p-149+1023)<<52)|((ulong(m)<<ulong(52-p))&gF64Frac);
  }
  return (s<<63)|(ulong(int(e)-127+1023)<<52)|(ulong(m)<<29ul);
}
inline uint gF32FromF64(ulong d){
  uint s=uint(d>>63)<<31u;int e=int((d>>52)&0x7FFul);ulong m=d&gF64Frac;
  if(e==0x7FF)return s|0x7F800000u|(m!=0ul?0x400000u|uint(m>>29ul):0u);
  if(e==0)return s;
  int E=e-1023+127;
  ulong sig=m|0x10000000000000ul;
  if(E>=255)return s|0x7F800000u;
  if(E<=0){
    if(E<-24)return s;
    int sh=30-E;
    ulong r=sig>>ulong(sh),rem=sig&((1ul<<ulong(sh))-1ul),hv=1ul<<ulong(sh-1);
    if(rem>hv||(rem==hv&&(r&1ul)!=0ul))++r;
    return s|uint(r);
  }
  ulong r=sig>>29ul,rem=sig&0x1FFFFFFFul;
  if(rem>0x10000000ul||(rem==0x10000000ul&&(r&1ul)!=0ul))++r;
  if((r>>24ul)!=0ul){r>>=1ul;++E;if(E>=255)return s|0x7F800000u;}
  return s|(uint(E)<<23u)|(uint(r)&0x7FFFFFu);
}
inline ulong gF64FromU32(uint u,ulong s){
  if(u==0u)return 0ul;
  int p=31-int(clz(u));
  return (s<<63)|(ulong(p+1023)<<52)|((ulong(u)<<ulong(52-p))&gF64Frac);
}
inline ulong gF64FromI32(uint i){int x=as_type<int>(i);return x<0?gF64FromU32(0u-i,1ul):gF64FromU32(i,0ul);}
inline uint gI32FromF64(ulong d){
  if(gF64IsNan(d))return 0u;
  bool n=(d>>63)!=0ul;int e=int((d>>52)&0x7FFul)-1023;
  if(e<0)return 0u;
  if(e>=31)return n?0x80000000u:0x7FFFFFFFu;
  uint v=uint(((d&gF64Frac)|0x10000000000000ul)>>ulong(52-e));
  return n?0u-v:v;
}
inline uint gU32FromF64(ulong d){
  if(gF64IsNan(d))return 0u;
  int e=int((d>>52)&0x7FFul)-1023;
  if(e<0)return 0u;
  if((d>>63)!=0ul)return 0u;
  if(e>=32)return 0xFFFFFFFFu;
  return uint(((d&gF64Frac)|0x10000000000000ul)>>ulong(52-e));
}
inline ulong gF64Trunc(ulong d){
  int e=int((d>>52)&0x7FFul)-1023;
  if(e>=52)return d;
  if(e<0)return d&gF64Sign;
  return d&~(gF64Frac>>ulong(e));
}
inline ulong gF64Floor(ulong d){
  ulong t=gF64Trunc(d);
  if((d>>63)!=0ul&&t!=d&&!gF64IsNan(d))t=gF64Add(t,0xBFF0000000000000ul);
  return t;
}
inline ulong gF64Ceil(ulong d){
  ulong t=gF64Trunc(d);
  if((d>>63)==0ul&&t!=d&&!gF64IsNan(d))t=gF64Add(t,0x3FF0000000000000ul);
  return t;
}
inline ulong gF64Rndne(ulong d){
  int e=int((d>>52)&0x7FFul)-1023;
  if(e>=52||gF64IsNan(d))return d;
  ulong s=d&gF64Sign;
  ulong r=gF64Add(gF64Add(d&~gF64Sign,0x4330000000000000ul),0xC330000000000000ul);
  return r|s;
}
inline ulong gF64Fract(ulong d){
  if(gF64IsNan(d))return d;
  if((d&~gF64Sign)==gF64Inf)return gF64QNaN;
  ulong f=gF64Add(d,gF64Neg(gF64Floor(d)));
  return gF64Lt(f,0x3FEFFFFFFFFFFFFFul)?f:0x3FEFFFFFFFFFFFFFul;
}
inline ulong gF64Ldexp(ulong d,int n){
  if(gF64IsNan(d)||gF64IsZero(d)||(d&~gF64Sign)==gF64Inf)return d;
  int e;ulong m;gF64Unpack(d,e,m);
  long z=long(e)+long(n);
  if(z>=0x7FF)return (d&gF64Sign)|gF64Inf;
  if(z<=0)return d&gF64Sign;
  return (d&gF64Sign)|(ulong(z)<<52)|(m&gF64Frac);
}
inline ulong gF64Rcp(ulong d){
  if(gF64IsNan(d))return d|0x8000000000000ul;
  if(gF64IsZero(d))return (d&gF64Sign)|gF64Inf;
  if((d&~gF64Sign)==gF64Inf)return d&gF64Sign;
  int e;ulong m;gF64Unpack(d,e,m);
  // Scale into [1, 2), refine in f64, then restore the exponent.
  ulong x=(d&gF64Sign)|(0x3FFul<<52)|(m&gF64Frac);
  ulong y=gF64FromF32(as_type<uint>(1.0f/as_type<float>(gF32FromF64(x))));
  for(int i=0;i<3;++i){
    ulong err=gF64Add(0x3FF0000000000000ul,gF64Neg(gF64Mul(x,y)));
    y=gF64Add(y,gF64Mul(y,err));
  }
  return gF64Ldexp(y,0x3FF-e);
}
inline ulong gF64Rsq(ulong d){
  if(gF64IsNan(d))return d|0x8000000000000ul;
  if(gF64IsZero(d))return (d&gF64Sign)|gF64Inf;
  if((d>>63)!=0ul)return gF64QNaN;
  if(d==gF64Inf)return 0ul;
  int e;ulong m;gF64Unpack(d,e,m);
  int k=e-0x3FF;
  int hk=k>>1;
  ulong x=((ulong(0x3FF+(k-2*hk)))<<52)|(m&gF64Frac);
  ulong y=gF64FromF32(as_type<uint>(rsqrt(as_type<float>(gF32FromF64(x)))));
  for(int i=0;i<3;++i){
    ulong yy=gF64Mul(y,y);
    ulong t=gF64Add(0x3FF8000000000000ul,gF64Neg(gF64Mul(0x3FE0000000000000ul,gF64Mul(x,yy))));
    y=gF64Mul(y,t);
  }
  return gF64Ldexp(y,-hk);
}
inline ulong gF64Sqrt(ulong d){
  if(gF64IsZero(d)||d==gF64Inf||gF64IsNan(d))return gF64IsNan(d)?(d|0x8000000000000ul):d;
  if((d>>63)!=0ul)return gF64QNaN;
  ulong r=gF64Rsq(d);
  ulong y=gF64Mul(d,r);
  // One Newton step on the square root: y += (d - y*y) * r / 2.
  ulong res=gF64Add(d,gF64Neg(gF64Mul(y,y)));
  return gF64Add(y,gF64Mul(gF64Mul(res,r),0x3FE0000000000000ul));
}
inline uint gF64FrexpExp(ulong d){
  if(gF64IsNan(d)||gF64IsZero(d)||(d&~gF64Sign)==gF64Inf)return 0u;
  int e;ulong m;gF64Unpack(d,e,m);return as_type<uint>(e-0x3FE);
}
inline ulong gF64FrexpMant(ulong d){
  if(gF64IsNan(d)||gF64IsZero(d)||(d&~gF64Sign)==gF64Inf)return d;
  int e;ulong m;gF64Unpack(d,e,m);return (d&gF64Sign)|(0x3FEul<<52)|(m&gF64Frac);
}
)MSL";

    static constexpr const char* kGenericHelpers = R"MSL(
inline uint gBallot(bool x){return uint(simd_vote::vote_t(simd_ballot(x)));}
inline ulong gPair(uint lo,uint hi){return ulong(lo)|(ulong(hi)<<32ul);}
inline uint gFirstLow(uint x){return x!=0u?ctz(x):0xffffffffu;}
inline uint gFirstHigh(uint x){return x!=0u?clz(x):0xffffffffu;}
inline uint gFirstHighSigned(uint x){uint y=(x>>31u)!=0u?~x:x;return y!=0u?clz(y):0xffffffffu;}
inline uint gFirstLow64(uint lo,uint hi){return lo!=0u?ctz(lo):(hi!=0u?32u+ctz(hi):0xffffffffu);}
inline uint gFirstHigh64(uint lo,uint hi){return hi!=0u?clz(hi):(lo!=0u?32u+clz(lo):0xffffffffu);}
inline uint gWqm(uint x){uint r=0u;for(uint i=0u;i<32u;i+=4u){if(((x>>i)&15u)!=0u)r|=15u<<i;}return r;}
inline uint gQuadMask(uint x){uint r=0u;for(uint i=0u;i<8u;++i){if(((x>>(4u*i))&15u)!=0u)r|=1u<<i;}return r;}
inline uint gBfeU(uint x,uint o,uint w){if(w==0u)return 0u;if(o+w>=32u)return x>>o;return (x>>o)&((1u<<w)-1u);}
inline uint gBfeI(uint x,uint o,uint w){if(w==0u)return 0u;if(o+w>=32u)return as_type<uint>(as_type<int>(x)>>o);
    return as_type<uint>(as_type<int>(x<<(32u-o-w))>>(32u-w));}
inline ulong gBfeU64(ulong x,uint o,uint w){if(w==0u)return 0ul;if(o+w>=64u)return x>>o;return (x>>o)&((1ul<<w)-1ul);}
inline ulong gBfeI64(ulong x,uint o,uint w){if(w==0u)return 0ul;if(o+w>=64u)return as_type<ulong>(as_type<long>(x)>>o);
    return as_type<ulong>(as_type<long>(x<<(64u-o-w))>>(64u-w));}
inline uint gSext(uint x,uint n){return n>=32u?x:as_type<uint>(as_type<int>(x<<(32u-n))>>(32u-n));}
inline uint gFirstLane(uint a,uint b,uint lo,uint hi,uint lane){
    if(lo!=0u)return simd_shuffle(a,ushort(ctz(lo)));
    if(hi!=0u)return simd_shuffle(b,ushort(ctz(hi)));
    return simd_shuffle(a,ushort(0));}
inline uint gWLoad(const device uint* b,uint len,uint off){return off+4u<=len?b[off>>2u]:0u;}
inline uint gReadLane(uint a,uint b,uint sel){sel&=63u;uint x=sel<32u?a:b;return simd_shuffle(x,ushort(sel&31u));}
inline uint gSwizzleLane(uint lane,uint offset){
    if((offset&0x8000u)!=0u){uint q=lane&3u;return (lane&~3u)|((offset>>(2u*q))&3u);}
    uint a=offset&31u,o=(offset>>5u)&31u,x=(offset>>10u)&31u;return ((lane&a)|o)^x;}
inline uint gSLoad(const device uint* b,uint len,uint w1,uint records,uint off){
    uint stride=(w1>>16u)&0x3fffu;ulong limit=stride!=0u?ulong(records)*ulong(stride):ulong(records);
    if(ulong(off)+4ul>limit||off+4u>len)return 0u;return b[off>>2u];}
inline uint gSLoad(device uint* b,uint len,uint w1,uint records,uint off){
    return gSLoad((const device uint*)b,len,w1,records,off);}
inline int gI24(uint x){return as_type<int>(x<<8u)>>8;}
inline uint gMulLegacy(uint a,uint b){float x=dvF(a),y=dvF(b);if(x==0.0f||y==0.0f)return 0u;return dvU(x*y);}
inline uint gMinLegacy(uint a,uint b){float x=dvF(a),y=dvF(b);return (x<y)?a:b;}
inline uint gMaxLegacy(uint a,uint b){float x=dvF(a),y=dvF(b);return (x>y)?a:b;}
inline float gMadLegacy(float a,float b,float c){return (a==0.0f||b==0.0f)?c:dvMad(a,b,c);}
inline uint gPkNormI16(uint a,uint b){
    int x=int(rint(clamp(dvF(a),-1.0f,1.0f)*32767.0f)),y=int(rint(clamp(dvF(b),-1.0f,1.0f)*32767.0f));
    return (uint(x)&0xffffu)|(uint(y)<<16u);}
inline uint gPkNormU16(uint a,uint b){
    uint x=uint(rint(dvSat(dvF(a))*65535.0f)),y=uint(rint(dvSat(dvF(b))*65535.0f));return x|(y<<16u);}
inline uint gLerpU8(uint a,uint b,uint c){uint r=0u;for(uint i=0u;i<32u;i+=8u){
    uint x=(a>>i)&255u,y=(b>>i)&255u,z=(c>>i)&1u;r|=(((x+y+z)>>1u)&255u)<<i;}return r;}
inline uint gSadU8(uint a,uint b,uint c){uint r=c;for(uint i=0u;i<32u;i+=8u){
    uint x=(a>>i)&255u,y=(b>>i)&255u;r+=max(x,y)-min(x,y);}return r;}
inline uint gMsadU8(uint a,uint b,uint c){uint r=c;for(uint i=0u;i<32u;i+=8u){
    uint x=(a>>i)&255u,y=(b>>i)&255u;if(y!=0u)r+=max(x,y)-min(x,y);}return r;}
inline uint gDivFixup(uint q,uint d,uint n){
    float fq=dvF(q),fd=dvF(d),fn=dvF(n);
    if(isnan(fd)||isnan(fn))return dvU(isnan(fd)?fd:fn);
    if((fd==0.0f&&fn==0.0f)||(isinf(fd)&&isinf(fn)))return 0x7fc00000u;
    uint sign=(d^n)&0x80000000u;
    if(fd==0.0f||isinf(fn))return sign|0x7f800000u;
    if(isinf(fd))return sign;
    return q;}
inline uint gCvtRpi(uint a){float x=dvF(a);return dvInt(floor(x+0.5f));}
inline uint gCvtFlr(uint a){float x=dvF(a);return dvInt(floor(x));}
inline float gLogClamp(float x){float r=log2(x);return isinf(r)?(r<0.0f?-3.402823466e38f:3.402823466e38f):r;}
inline float gRcpClamp(float x){float r=1.0f/x;return isinf(r)?copysign(3.402823466e38f,r):r;}
inline float gRcpLegacy(float x){return x==0.0f?0.0f:1.0f/x;}
inline float gRsqClamp(float x){float r=rsqrt(x);return isinf(r)?copysign(3.402823466e38f,r):r;}
inline float gRsqLegacy(float x){return x==0.0f?0.0f:rsqrt(x);}
inline uint gFrexpExp(uint a){float x=dvF(a);if(isnan(x)||isinf(x)||x==0.0f)return 0u;int e;frexp(x,e);return as_type<uint>(e);}
inline uint gFrexpMant(uint a){float x=dvF(a);if(isnan(x)||isinf(x))return a;int e;return dvU(frexp(x,e));}
inline float gSmallFloat(uint raw,uint bits){
    uint mb=bits==11u?6u:5u;uint e=(raw>>mb)&31u,m=raw&((1u<<mb)-1u);
    if(e==31u)return m!=0u?NAN:INFINITY;
    if(e==0u)return float(m)*exp2(-14.0f-float(mb));
    return (1.0f+float(m)/float(1u<<mb))*exp2(float(e)-15.0f);}
)MSL";
};
