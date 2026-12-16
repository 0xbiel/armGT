#include "metal_direct_geometry.h"

#include <armgt/direct/decode.hpp>
#include <armgt/direct/vector.hpp>

#include <bit>
#include <bitset>
#include <cmath>
#include <limits>

namespace armgt::metal {
namespace {
using U = std::uint32_t;
using Address = std::uint64_t;
using Words = std::span<const U>;
using Stage = MetalGuestGraphicsStage;
using Ins = direct::Instruction;
using F = direct::Format;
namespace vertex = direct::air::vertex;
constexpr U kMaxVertices = 40, kFields = 21, kRingWords = 16, kUniformWords = 84;
constexpr U kMaxSteps = 1024, kMaxTyped = 8;
constexpr U kVertexUsers = 4;
constexpr U VertexResource(U attributes) { return attributes == 4 ? 0x32c0086 : 0x32c0085; }
constexpr U kLayerControl = (1u << 18) | (1u << 21) | (1u << 24);
constexpr U kEsMask = 0x1ff3; // XY, two four-component attributes and the instance ID
struct Layout {
    U attributes{}, ring{}, sgprs{}, vgprs{}, uniforms{};
    U Fields() const { return 5 + 4*attributes; }
    U Mask() const { return (1u << Fields()) - 1; }
    bool operator==(const Layout&) const = default;
};

std::optional<Layout> Eligible(const MetalGuestDraw& draw) {
    const auto& s = draw.state;
    const auto& es = s.Program(Stage::Es);
    const auto& gs = s.Program(Stage::Gs);
    const auto& vs = s.Program(Stage::Vs);
    // The four-PARAM variants relocate both ring descriptors and use
    // different register allocations and bounded uniform spans.
    Layout layout;
    switch (gs.Resources1()) {
    case 0x2c0114: layout = {3,8,40,84,64}; break;
    case 0x2c0154: layout = {4,20,48,84,68}; break;
    case 0x2c015f: layout = {4,20,48,128,78}; break;
    case 0x2c019f: layout = {4,20,56,128,84}; break;
    default: return {};
    }
    const auto n = layout.attributes;
    // One non-indexed line, one GS invocation, one triangle-strip stream.
    if (s.stage_enable != 0xb0 || s.primitive != 2 || draw.count != 2 || draw.initiator != 2 ||
        draw.indices || draw.indirect_args_address || draw.first_instance || s.instances != 1 ||
        s.index_offset == UINT32_MAX || s.primitive_restart ||
        s.geometry != MetalGeometryRegisters{0x180003, 2, kRingWords, 4*(n+2), kMaxVertices, 0, 0} ||
        !es.Address() || !gs.Address() || !vs.Address() || es.Resources1() != 0x32c0043 ||
        vs.Resources1() != (n == 4 ? 0x32c0085u : 0x32c0084u) ||
        es.Resources2() != 12 || gs.Resources2() != 12 || vs.Resources2() != 4 ||
        s.shaders.vs_output_control != kLayerControl || s.shaders.num_interp != n) return {};
    for (U j = 0; j < n; ++j) if (s.shaders.ps_inputs[j] != j) return {};
    return layout;
}

bool Decode(Words words, std::vector<Ins>& code, U limit) {
    if (words.empty() || words.size() > limit || words.back() != 0xbf810000) return false;
    for (U pc = 0; pc < words.size();) {
        const auto ins = direct::Decode(words, pc);
        if (!ins || (ins->format == F::Sopp && ins->opcode == 1 && pc + 1 != words.size())) return false;
        code.push_back(*ins);
        pc += ins->words;
    }
    // The leading S_MOV_B32 to VCC_HI carries metadata, never a live value.
    return code.front().lo == 0xbeeb03ff && code.back().lo == 0xbf810000;
}

constexpr U ScalarDest(const Ins& i) { return (i.lo >> 16) & 127; }
constexpr U Addr(const Ins& i) { return i.hi & 255; }
constexpr U Data(const Ins& i) { return (i.hi >> 8) & 255; }
constexpr bool Smrd(const Ins& i, U op, U dest, U base, U offset) {
    return i.format == F::Smrd && i.opcode == op &&
        (i.lo & 0x3fffffu) == ((dest << 15) | (base << 8) | 256 | offset);
}
// Both ring directions use coherent dword accesses with GLC and SLC.
// The implicit ring descriptors are consumed as local edges, never mapped.
constexpr bool Ring(const Ins& i, U op, U base, bool offen) {
    return i.format == F::Mubuf && i.opcode == op &&
        ((i.lo >> 12) & 63) == (4u | U(offen)) &&
        ((i.hi >> 16) & 255) == (64 + base / 4);
}

bool ExportStage(Words words, std::array<U, kRingWords>& sources) {
    std::vector<Ins> code;
    if (!Decode(words, code, 64) || code.size() != 16 || code[1].lo != 0xbe802100 ||
        !Smrd(code[2], 2, 0, 4, 8) || code[3].lo != 0xbf8c007f) return false;
    U mask = 0;
    for (std::size_t k = 4; k + 1 < code.size(); ++k) {
        const auto& i = code[k];
        const U offset = i.lo & 4095, dst = offset / 4, src = Data(i);
        if (!Ring(i, 28, 0, false) || Addr(i) || (i.hi >> 24) != 6 || offset % 4 ||
            dst >= kRingWords || (mask & (1u << dst)) || src >= 16 ||
            (dst == 12 ? src != 3 : src < 4)) return false;
        mask |= 1u << dst;
        sources[dst] = src;
    }
    return mask == kEsMask;
}

// Recover the copy shader's position, packed layer and PARAM mapping. Each
// component must come from a distinct live GS field in the same vertex.
bool CopyStage(Words words, const Layout& layout, std::array<U, kFields>& outputs) {
    const U address = layout.Fields()-1;
    std::vector<Ins> code;
    if (!Decode(words, code, 128) || code.size() < 4 ||
        code[1].lo != ((26u << 25) | (address << 17) | 130) ||
        !Smrd(code[2], 2, 0, 0, 32)) return false;
    std::array<U, 129> scalar{};
    std::array<unsigned, kFields> loaded{};
    U reads = 0, writes = 0, targets = 0;
    for (std::size_t k = 3; k + 1 < code.size(); ++k) {
        const auto& i = code[k];
        const U d = ScalarDest(i), a = i.lo & 255, b = (i.lo >> 8) & 255;
        if (i.format == F::Sopp && i.opcode == 12) continue;
        if (i.format == F::Sopk || i.format == F::Sop1 || i.format == F::Sop2) {
            // A wide copy reuses VCC_LO for its two last ring offsets.
            // Each load below snapshots the offset at its own instruction.
            if (reads && !(layout.attributes == 4 && d == 106 && !loaded[address])) return false;
            if (!((d >= 4 && d < 24) || d == 106 || d == 107)) return false;
            if (i.format == F::Sopk && !i.opcode && !(i.lo & 32768)) scalar[d] = i.lo & 65535;
            else if (i.format == F::Sop1 && i.opcode == 3 && a == 255) scalar[d] = i.hi;
            else if (i.format == F::Sop2 && i.opcode == 30 && a >= 128 && a <= 192 && b >= 128 && b < 160)
                scalar[d] = (a - 128) << (b - 128);
            else return false;
        } else if (Ring(i, 12, 0, true)) {
            const U r = i.hi >> 24, v = Data(i);
            if (targets || loaded[address] || Addr(i) != address || (i.lo & 4095) || v >= layout.Fields() ||
                loaded[v] || r > 128 || (r != 128 && !scalar[r])) return false;
            constexpr U row = kMaxVertices * 64;
            const U field = scalar[r] / row;
            if (scalar[r] % row || field >= layout.Fields() || (reads & (1u << field))) return false;
            reads |= 1u << field;
            loaded[v] = field + 1;
        } else if (i.format == F::Exp && reads == layout.Mask()) {
            const U t = i.lo >> 4 & 63;
            if (!(t == 12 || t == 13 || (t >= 32 && t < 32 + layout.attributes))) return false;
            const U slot = t < 32 ? t - 12 : t - 30;
            if ((targets & (1u << slot)) || (i.lo & 0x1c0f) != (t == 13 ? 0x804u : 15u)) return false;
            targets |= 1u << slot;
            for (U c = 0; c < 4; ++c) {
                if (!(i.lo & (1u << c))) continue;
                const U v = (i.hi >> (8*c)) & 255;
                if (v >= layout.Fields() || !loaded[v]) return false;
                const U field = loaded[v] - 1;
                if (writes & (1u << field)) return false;
                writes |= 1u << field;
                outputs[t == 12 ? c : t == 13 ? 4 : 5 + 4*(t-32) + c] = field;
            }
        } else return false;
    }
    return targets == (1u << (layout.attributes+2))-1 && writes == layout.Mask();
}

// A path contains only a bounded list of arithmetic operations and vertex
// references. The only branch source admitted is the uniform at dword 48.
enum class Kind : U {
    Empty, Constant, Input, Uniform, Typed, Result, Endpoint, Addressed, Selector, Mask, MaskHigh
};
struct Value {
    Kind kind{};
    U index{};
    bool Data() const { return kind >= Kind::Constant && kind <= Kind::Result; }
};
enum class Operation : U { Add, ReverseSubtract, Multiply, MultiplyAdd, Reciprocal };
struct Step {
    Operation op;
    std::array<Value, 3> src;
};
struct Path {
    std::bitset<kUniformWords> uniforms;
    std::array<std::array<U, 2>, kMaxTyped> typed{};
    U count{};
    std::vector<Step> steps;
    std::vector<std::array<Value, kFields>> emitted;
};

class Lower {
    Path& path;
    U selector;
    const Layout& layout;
    std::array<Value, 108> scalar{};
    std::array<Value, 128> vector{};
    std::array<Value, kFields> fields{};
    U written{}, strip{};
    bool rings{}, input_closed{}, uniform_closed{}, wave{}, done{};

    Value Get(U src) const {
        if (src < scalar.size()) return scalar[src];
        if (src >= 256 && src - 256 < vector.size()) return vector[src - 256];
        if (src >= 128 && src <= 192) return {Kind::Constant, src - 128};
        if (src == 242) return {Kind::Constant, std::bit_cast<U>(1.0f)};
        return {};
    }
    bool Scalar(const Ins& i) {
        const U d = ScalarDest(i), a = i.lo & 255, b = i.lo >> 8 & 255;
        if (i.format == F::Sop1 && i.opcode == 3 && d == 124 && a == 7) { wave = true; return true; }
        if (i.format == F::Sop2 && i.opcode == 15 && d == 106 && a == 126 && b <= 38 &&
            scalar[b].kind == Kind::Mask && scalar[b+1].kind == Kind::MaskHigh) {
            scalar[106] = scalar[b];
            scalar[107] = scalar[b+1];
            return true;
        }
        if (!rings || !((d >= 4 && d < 6) || (d >= 8 && d < layout.ring) ||
                        (d >= layout.ring+8 && d < layout.sgprs) || d == 106 || d == 107))
            return false;
        if (i.format == F::Sopk && i.opcode == 0 && !(i.lo & 32768))
            scalar[d] = {Kind::Constant, i.lo & 65535};
        else if (i.format == F::Sop1 && i.opcode == 3 && a >= 128 && a <= 192) scalar[d] = Get(a);
        else return false;
        return true;
    }
    bool Load(const Ins& i) {
        if (!rings) {
            rings = Smrd(i, 3, layout.ring, 4, 12);
            return rings;
        }
        const U d = (i.lo >> 15) & 127, offset = i.lo & 255;
        if (uniform_closed || i.opcode < 8 || i.opcode > (layout.attributes == 4 ? 12u : 11u) ||
            ((i.lo >> 8) & 127) != 1) return false;
        const U n = 1u << (i.opcode - 8);
        if (offset + n > layout.uniforms) return false;
        // A final load may replace the uniform descriptor itself. Retired
        // input ring registers may also hold uniforms. The output ring and
        // the implicit wave and ring offsets remain reserved throughout.
        if (d == 0 && n == 4 && layout.attributes == 4) uniform_closed = true;
        else if (!((d >= 4 && d+n <= 6) || (d >= 8 && d+n <= layout.ring+4) ||
                   (d >= layout.ring+8 && d+n <= layout.sgprs))) return false;
        if (d < layout.ring+4 && d+n > layout.ring) input_closed = true;
        for (U j = 0; j < n; ++j) {
            scalar[d+j] = {Kind::Uniform, offset+j};
            path.uniforms.set(offset+j);
        }
        return true;
    }
    bool Vector(const Ins& i) {
        const auto v = direct::DecodeVector(i);
        if (!v || v->form != direct::VectorForm::Normal || v->writes_exec ||
            (i.format == F::Vop3 && ((i.lo & 0xf00) || (i.hi >> 27)))) return false;
        const U op = i.opcode + (i.format == F::Vop1 ? 384 : i.format == F::Vop2 ? 256 : 0);
        std::array<Value, 3> values{};
        for (U j = 0; j < v->count; ++j) values[j] = Get(v->src[j]);
        const auto [x,y,z] = values;
        if (op == 6 || op == 197) {
            const U d = v->mask_dst;
            if (!(d == 4 || d == 8 || d == 10 || d == 106)) return false;
            bool outcome;
            if (op == 6 && x.kind == Kind::Uniform && x.index == 48 &&
                y.kind == Kind::Constant && y.index == std::bit_cast<U>(1.0f)) outcome = selector != 0;
            else if (op == 197 && x.kind == Kind::Constant && x.index >= 1 && x.index <= 4 &&
                     y.kind == Kind::Selector) outcome = x.index != selector;
            else return false;
            if (d >= layout.ring && d < layout.ring+4) input_closed = true;
            scalar[d] = {Kind::Mask, U(outcome)};
            scalar[d+1] = {Kind::MaskHigh};
            return true;
        }
        if (v->dst < 256 || v->dst - 256u >= layout.vgprs) return false;
        auto& dst = vector[v->dst - 256];
        if (op == 385 && x.Data()) dst = x;
        else if (op == 391 && x.kind == Kind::Uniform && x.index == 48) dst = {Kind::Selector};
        else if (op == 282 && x.kind == Kind::Constant && x.index == 2 && y.kind == Kind::Endpoint)
            dst = {Kind::Addressed, y.index};
        else if (op == 280 || op == 282 || op == 283 || op == 290) {
            if (x.kind != Kind::Constant || y.kind != Kind::Constant) return false;
            const U a = x.index, b = y.index;
            dst = {Kind::Constant, op == 280 ? U(std::bit_cast<std::int32_t>(b) >> (a&31)) : op == 282 ? b << (a&31) :
                                   op == 283 ? a & b : U(std::popcount(a)) + b};
        } else {
            Operation kind;
            switch (op) {
            case 259: kind = Operation::Add; break;
            case 261: kind = Operation::ReverseSubtract; break;
            case 264: kind = Operation::Multiply; break;
            case 287: case 321: kind = Operation::MultiplyAdd; break;
            case 426: kind = Operation::Reciprocal; break;
            default: return false;
            }
            if (path.steps.size() >= kMaxSteps) return false;
            for (U j = 0; j < v->count; ++j) if (!values[j].Data()) return false;
            dst = {Kind::Result, U(path.steps.size())};
            path.steps.push_back({kind, values});
        }
        return true;
    }
    bool Buffer(const Ins& i) {
        const U a = Addr(i), v = Data(i), offset = i.lo & 4095, s = i.hi >> 24;
        if (!rings || a >= layout.vgprs || v >= layout.vgprs) return false;
        const auto addr = vector[a];
        if (Ring(i, 12, layout.ring, true)) {
            const auto base = Get(s);
            if (input_closed || offset || addr.kind != Kind::Addressed ||
                base.kind != Kind::Constant || base.index % 256) return false;
            const U field = base.index / 256;
            if (field >= kRingWords || !(kEsMask & (1u << field))) return false;
            // The accepted ES writes the sole, zero-based instance to field 12.
            vector[v] = field == 12 ? Value{Kind::Constant, 0} :
                        Value{Kind::Input, addr.index * kRingWords + field};
        } else if (i.format == F::Mtbuf) {
            if (uniform_closed || i.opcode != 3 || (i.lo & 0x03ffffff) != ((7u<<23) | (14u<<19) | (3u<<16) | 0x3000u) ||
                (i.hi >> 16) != 0x8000 || a+1 >= layout.vgprs || v+4 > layout.vgprs ||
                addr.kind != Kind::Constant || vector[a+1].kind != Kind::Constant ||
                path.count == kMaxTyped) return false;
            const std::array key{addr.index,vector[a+1].index};
            U slot = 0;
            while (slot < path.count && path.typed[slot] != key) ++slot;
            if (slot == path.count) path.typed[path.count++] = key;
            for (U j = 0; j < 4; ++j) vector[v+j] = {Kind::Typed, slot*4+j};
        } else {
            const bool indexed = i.lo & 4096;
            if (!Ring(i, 28, layout.ring+4, indexed) || s != 6 || !vector[v].Data() ||
                (indexed ? addr.kind != Kind::Constant || addr.index >= 4*kMaxVertices : a != 0))
                return false;
            const U byte = offset + (indexed ? addr.index : 0);
            const U field = byte / (4*kMaxVertices);
            if (byte % 4 || field >= layout.Fields() || (byte/4) % kMaxVertices != path.emitted.size() ||
                (written & (1u << field))) return false;
            written |= 1u << field;
            fields[field] = vector[v];
        }
        return true;
    }
    bool Send(U message) {
        if (!wave) return false;
        if (message == 0x22) {
            if (written != layout.Mask() || strip == 4 || path.emitted.size() == kMaxVertices) return false;
            path.emitted.push_back(fields);
            ++strip;
            written = 0;
        } else if (message == 0x12) {
            if (written || strip != 4) return false;
            strip = 0;
        } else if (message == 3) {
            if (written || strip || path.emitted.empty()) return false;
            done = true;
        } else return false;
        return true;
    }
public:
    Lower(Path& dest, U choice, const Layout& limits) : path(dest), selector(choice), layout(limits) {
        vector[0] = {Kind::Endpoint, 0};
        vector[1] = {Kind::Endpoint, 1};
    }

    bool Run(std::span<const Ins> code, std::vector<bool>& seen, U& pc) {
        // Every edge goes forward. Six disjoint uniform cases cover x < 1
        // (also NaN), trunc(x) == 1, 2, 3 or 4, and all x >= 5.
        for (std::size_t k = 1; k < code.size(); ++k) {
            const auto& i = code[k];
            seen[k] = true;
            pc = i.pc;
            if (done) return k+1 == code.size() && i.lo == 0xbf810000;
            switch (i.format) {
            case F::Sop1: case F::Sopk: case F::Sop2:
                if (!Scalar(i)) return false;
                break;
            case F::Smrd:
                if (!Load(i)) return false;
                break;
            case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc:
                if (!Vector(i)) return false;
                break;
            case F::Mubuf: case F::Mtbuf:
                if (!Buffer(i)) return false;
                break;
            case F::Sopp:
                if (i.opcode == 12) break;
                if (i.opcode == 16) {
                    if (!Send(i.lo & 65535)) return false;
                    break;
                }
                if (i.opcode != 2 && i.opcode != 6 && i.opcode != 7) return false;
                if (i.opcode != 2 && (scalar[106].kind != Kind::Mask || scalar[107].kind != Kind::MaskHigh))
                    return false;
                if (i.lo & 32768) return false;
                {
                    const U target = i.pc + 1 + (i.lo & 65535);
                    auto it = std::lower_bound(code.begin()+k+1, code.end(), target,
                        [](const Ins& ins, U dst) { return ins.pc < dst; });
                    if (it == code.end() || it->pc != target) return false;
                    if (i.opcode == 2 || (i.opcode == 7) == bool(scalar[106].index))
                        k = std::size_t(it - code.begin()) - 1;
                }
                break;
            default: return false;
            }
        }
        return false;
    }
};
} // namespace

struct DirectGeometryPlan {
    Layout layout;
    std::array<U, kRingWords> sources{};
    std::array<U, kFields> outputs{};
    std::array<Path, 6> paths;
};

std::size_t DirectGeometryPlanSize(const DirectGeometryPlan& plan) noexcept {
    std::size_t bytes = sizeof(plan);
    for (const auto& path : plan.paths)
        bytes += path.steps.capacity()*sizeof(Step) + path.emitted.capacity()*sizeof(path.emitted[0]);
    return bytes;
}

std::shared_ptr<const DirectGeometryPlan> BuildDirectGeometry(
    const MetalGuestDraw& draw, Words es, Words gs, Words vs, std::string& error) try {
    error.clear();
    const auto layout = Eligible(draw);
    if (!layout) { error = "Unsupported Direct line geometry state"; return {}; }
    auto plan = std::make_shared<DirectGeometryPlan>();
    plan->layout = *layout;
    if (!ExportStage(es, plan->sources)) { error = "Unsupported Direct ES ring"; return {}; }
    if (!CopyStage(vs, *layout, plan->outputs)) { error = "Unsupported Direct VS copy"; return {}; }
    std::vector<Ins> code;
    if (!Decode(gs, code, 4096)) { error = "Unsupported Direct GS encoding"; return {}; }
    std::vector<bool> seen(code.size());
    seen[0] = true;
    for (U selector = 0; selector < plan->paths.size(); ++selector) {
        U pc = 0;
        if (!Lower(plan->paths[selector], selector, *layout).Run(code, seen, pc)) {
            error = "Unsupported Direct GS at word " + std::to_string(pc);
            return {};
        }
    }
    if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
        error = "Unreachable Direct GS instruction";
        return {};
    }
    return plan;
} catch (...) {
    error = "Direct geometry plan allocation";
    return {};
}

namespace {
struct Reader {
    const MetalShaderInputMemory& memory;
    const DirectGeometryMesh& mesh;
    bool Stable() const {
        return memory.map.MappingGeneration() == mesh.mapping &&
               memory.map.RendererWriteSequence() == mesh.writes;
    }
    bool Read(Address base, Address offset, std::span<U> out) const {
        constexpr auto limit = direct::kBindingAddressLimit;
        const auto n = out.size_bytes();
        if (!memory.HasReader() || !n || !base || base >= limit || (base & 3) ||
            offset > limit - base || n > limit - base - offset || (offset & 3) || !Stable()) return false;
        const auto addr = base + offset;
        return memory.map.HasUniqueBacking({addr,n}) && !memory.map.IsSubresourceGpuWritten(addr,n) &&
               Stable() && memory.Read(addr, std::as_writable_bytes(out)) && Stable();
    }
    bool Buffer(const direct::BufferBinding& b, Address offset, std::span<U> out) const {
        return offset <= b.byte_length && out.size_bytes() <= b.byte_length - offset &&
               Read(b.address, offset, out);
    }
    direct::BindingReader Bindings() const {
        direct::BindingReader reader;
        reader.extent = [this](U, direct::ResourceKind, U, Address base) -> std::optional<Address> {
            if (!Stable() || base >= direct::kBindingAddressLimit) return {};
            const auto limit = base + std::min<Address>(UINT32_MAX, direct::kBindingAddressLimit-base);
            const auto end = memory.map.MappedAreaEnd(base, limit);
            if (end <= base) return {};
            return end - base;
        };
        return reader;
    }
};

using Inputs = std::array<U, kRingWords*2>;

// PlanFetch already checked selectors and numeric format. Transcribe its
// unpacking for whole floats, half floats, packed normals and integer bytes.
bool Attribute(const vertex::VertexAttribute& a, Words data, std::span<U> out) {
    const U format = a.control >> 15 & 15, number = a.control >> 12 & 7;
    std::array<U, 4> bits{};
    switch (format) {
    case 1: bits = {8}; break;
    case 2: bits = {16}; break;
    case 3: bits = {8,8}; break;
    case 4: bits = {32}; break;
    case 5: bits = {16,16}; break;
    case 6: bits = {11,11,10}; break;
    case 9: bits = {10,10,10,2}; break;
    case 10: bits = {8,8,8,8}; break;
    case 11: bits = {32,32}; break;
    case 12: bits = {16,16,16,16}; break;
    case 13: bits = {32,32,32}; break;
    case 14: bits = {32,32,32,32}; break;
    default: return false;
    }
    for (U c = 0; c < a.count; ++c) {
        const U sel = (a.control >> (3*c)) & 7;
        auto& dst = out[a.destination+c];
        if (sel < 2) {
            dst = std::bit_cast<U>(float(sel));
            continue;
        }
        if (sel < 4 || !bits[sel-4]) return false;
        const U width = bits[sel-4];
        U bit = 0;
        for (U j = 0; j < sel-4; ++j) bit += bits[j];
        if (bit/32 >= data.size() || bit%32 + width > 32) return false;
        const U max = UINT32_MAX >> (32-width);
        const U x = (data[bit/32] >> (bit%32)) & max;
        const auto signed_x = std::bit_cast<std::int32_t>(x << (32-width)) >> (32-width);
        if (width == 32 || number == 4) dst = x;
        else if (number == 5) dst = U(signed_x);
        else if (number == 7) {
            const auto half = std::uint16_t(width == 16 ? x : (x << (15-width)));
            dst = std::bit_cast<U>(float(std::bit_cast<_Float16>(half)));
        } else if (number == 1)
            dst = std::bit_cast<U>(std::max(-1.0f,float(signed_x)/float(max>>1)));
        else if (number == 0 || number == 2)
            dst = std::bit_cast<U>(number == 0 ? float(x)/float(max) : float(x));
        else return false;
    }
    return true;
}

struct FetchRow {
    U load, low, high;
};

bool FetchRows(const Reader& reader, Address base, std::array<FetchRow,12>& rows, U& count,
               std::string& error) {
    constexpr U ret = 0xbe802000, wait = 0xbf8c0000;
    std::array<U,80> words{};
    // Bound the walk before taking a single coherent copy. Do not infer a
    // group boundary from the number of loads. The next SMRD can be issued
    // before a VM wait or between two MUBUF instructions.
    error = "Direct ES fetch read";
    U n = 0;
    while (n < words.size()) {
        if (!reader.Read(base,n*4,{&words[n],1})) return false;
        const U lo = words[n];
        if (lo == ret) break;
        if (lo >> 26 == 0x38) n += 2;
        else if (lo >> 22 == 0x302 || (lo & 0xffff0000) == wait) ++n;
        else {
            error = "Direct ES fetch instruction at word " + std::to_string(n) +
                    " tag " + std::to_string(lo>>26);
            return false;
        }
    }
    if (n >= words.size()) { error = "Direct ES fetch length"; return false; }
    if (!reader.Read(base,0,std::span(words).first(n+1)) || words[n] != ret) return false;

    // S0:1 is the return PC, S2:3 the table, S4:5 the ring and S6
    // the ring offset. The only aligned four-register temporaries are
    // S8:11 and S12:15. Each is consumed exactly once before being reused.
    struct Slot { U load{}; bool ready{}; };
    std::array<Slot,2> slots{};
    bool vector_pending = false;
    const auto code = std::span(words).first(n);
    const auto reject = [&](const char* why,U pc) {
        error = std::string("Direct ES ") + why + " at word " + std::to_string(pc);
        return false;
    };
    for (U pc = 0; pc < n;) {
        const auto i = direct::Decode(code,pc);
        if (!i) return reject("decode",pc);
        if (i->format == F::Smrd) {
            const U d = (i->lo >> 15) & 127;
            if ((d != 8 && d != 12) || (i->lo & 3) || !Smrd(*i,2,d,2,i->lo&255))
                return reject("descriptor",pc);
            auto& slot = slots[d/4-2];
            if (slot.load) return reject("unconsumed descriptor",pc);
            slot.load = i->lo;
        } else if (i->lo == wait || i->lo == (wait|127) || i->lo == (wait|0xf70)) {
            if (!(i->lo & 0xf00)) {
                for (auto& slot : slots) slot.ready = slot.load != 0;
            }
            if (!(i->lo & 15)) vector_pending = false;
        } else if (i->format == F::Mubuf && count < rows.size()) {
            const U d = (i->hi >> 16) & 31;
            if (d != 2 && d != 3) return reject("descriptor source",pc);
            auto& slot = slots[d-2];
            if (!slot.ready) return reject("unready descriptor",pc);
            // MUBUF reads its SGPR descriptor at issue. The outstanding
            // result is a VGPR write and cannot clobber a later SMRD.
            rows[count++] = {slot.load,i->lo,i->hi};
            slot = {};
            vector_pending = true;
        } else return reject("operation",pc);
        pc += i->words;
    }
    if (!count || vector_pending || slots[0].load || slots[1].load) return reject("pending fetch",n);
    return true;
}

bool Fetch(const Reader& reader, const MetalGraphicsState& state, const DirectGeometryPlan& plan,
           Inputs& inputs, std::string& error) {
    const auto users = state.Program(Stage::Es).UserData().first(6);
    const Address base = users[0] | (Address(users[1]) << 32);
    const Address table = users[2] | (Address(users[3]) << 32);
    std::array<FetchRow,12> rows{};
    U count = 0, defined = 0;
    if (!FetchRows(reader,base,rows,count,error)) return false;
    std::array<std::array<U,16>, 2> regs{};
    for (const auto& row : std::span(rows).first(count)) {
        // FetchRows proved the actual order and waits. Apply Direct's
        // standard ABI, address, selector and format checks to each pair.
        const std::array group{row.load,0xbf8c007fu,row.low,row.high,0xbf8c0000u,0xbe802000u};
        vertex::VertexFetchState fetch{group,{}};
        std::array<U,4> descriptor{};
        const U offset = (row.load & 255)*4;
        fetch.control = [&](U low,U word) -> std::optional<U> {
            if (low != 2 || word*4 != offset || !reader.Read(table,offset,descriptor)) return {};
            return descriptor[3];
        };
        const auto layout = vertex::PlanFetch(fetch,6,16,16,1,error);
        if (!layout) {
            error += " (ES format " + std::to_string((descriptor[3]>>12)&127) + ")";
            return false;
        }
        auto bindings = reader.Bindings();
        bindings.read = [&](U,U low,Address address,std::span<U> out) -> std::size_t {
            if (low != 2 || address != table+offset || out.size() != descriptor.size()) return 0;
            std::copy(descriptor.begin(),descriptor.end(),out.begin());
            return out.size();
        };
        const auto live = direct::ResolveBindings(layout->bindings,users,bindings);
        if (!live || !vertex::MatchesFetch(*layout,live.resources)) {
            error = "Direct ES fetch binding " + std::to_string(unsigned(live.error));
            return false;
        }
        const auto& attr = layout->attributes.front();
        const U mask = ((1u << attr.count)-1) << attr.destination;
        if (attr.destination < 4 || (defined & mask)) { error = "Direct ES fetch overlap"; return false; }
        defined |= mask;
        const auto& r = live.resources.front();
        std::array<U,8> raw{};
        const auto width = r.provenance.min_bytes/4;
        if (!width || width > 4) { error = "Direct ES format width"; return false; }
        const auto stride = r.buffer->stride;
        const auto first = Address(state.index_offset)*stride;
        error = "Direct ES vertex record";
        // Read adjacent records together, never touch interleaved gaps.
        if (stride == width*4) {
            if (!reader.Buffer(*r.buffer,first,std::span(raw).first(width*2))) return false;
        } else {
            if (!reader.Buffer(*r.buffer,first,std::span(raw).first(width))) return false;
            if (stride && !reader.Buffer(*r.buffer,first+stride,std::span(raw).subspan(width,width)))
                return false;
        }
        for (U j = 0; j < 2; ++j)
            if (!Attribute(attr,std::span(raw).subspan(stride ? j*width : 0,width),regs[j])) return false;
    }
    for (U field = 0; field < kRingWords; ++field) {
        if (!(kEsMask & (1u << field))) continue;
        const U src = plan.sources[field];
        if (src != 3 && !(defined & (1u << src))) { error = "Missing Direct ES field"; return false; }
        for (U j = 0; j < 2; ++j) inputs[j*kRingWords+field] = regs[j][src];
    }
    return true;
}

struct Values {
    Inputs input{};
    std::array<U,kUniformWords> uniform{};
    std::array<U,4*kMaxTyped> typed{};
    std::array<U,kMaxSteps> result{};

    U Read(Value v) const {
        switch (v.kind) {
        case Kind::Constant: return v.index;
        case Kind::Input: return input[v.index];
        case Kind::Uniform: return uniform[v.index];
        case Kind::Typed: return typed[v.index];
        case Kind::Result: return result[v.index];
        default: return 0; // Unused operands have no source.
        }
    }
    void Evaluate(const Path& path) {
        // Direct's V_MAD and V_MAC round the product separately from the sum.
#pragma clang fp contract(off)
        for (U k = 0; k < path.steps.size(); ++k) {
            const auto& s = path.steps[k];
            const float x = std::bit_cast<float>(Read(s.src[0]));
            const float y = std::bit_cast<float>(Read(s.src[1]));
            const float z = std::bit_cast<float>(Read(s.src[2]));
            float value = 0;
            switch (s.op) {
            case Operation::Add: value = x+y; break;
            case Operation::ReverseSubtract: value = y-x; break;
            case Operation::Multiply: value = x*y; break;
            case Operation::MultiplyAdd: value = x*y+z; break;
            case Operation::Reciprocal: value = 1.0f/x; break;
            }
            result[k] = std::bit_cast<U>(value);
        }
    }
};

const Path* Globals(const Reader& reader, const MetalGraphicsState& state, const DirectGeometryPlan& plan,
                    Values& values, std::string& error) {
    const auto users = state.Program(Stage::Gs).UserData().first(6);
    direct::Resource r{direct::ResourceKind::Buffer,4};
    r.formatted = r.dynamic = true;
    r.min_bytes = 16;
    for (U j = 0; j < 4; ++j) r.words[j] = {direct::WordSource::UserSGPR,j};
    const auto live = direct::ResolveBinding(r, users, reader.Bindings());
    if (!live || !vertex::MatchesExplicitFloat4(users[3],live.resources.front())) {
        error = "Direct GS float4 binding " + std::to_string(unsigned(live.error)) +
                " format " + std::to_string((users[3] >> 12) & 127) +
                " identity " + std::to_string((users[3] & 4095) == 0xfac);
        return nullptr;
    }
    const auto& b = *live.resources.front().buffer;
    // The selector is always consumed on the common path before any branch.
    U choice = 0;
    if (plan.paths[0].uniforms.test(48)) {
        if (!reader.Buffer(b,48*4,{&values.uniform[48],1})) {
            error = "Direct GS selector read";
            return nullptr;
        }
        const float x = std::bit_cast<float>(values.uniform[48]);
        choice = !(x >= 1.0f) ? 0 : x >= 5.0f ? 5 : U(x);
    }
    const auto& path = plan.paths[choice];
    // Copy only ranges the selected branch actually reads.
    for (U j = 0; j < kUniformWords;) {
        if (!path.uniforms.test(j) || j == 48) { ++j; continue; }
        const U first = j;
        while (j < kUniformWords && j != 48 && path.uniforms.test(j)) ++j;
        if (!reader.Buffer(b,first*4,std::span(values.uniform).subspan(first,j-first))) {
            error = "Direct GS constant range";
            return nullptr;
        }
    }
    for (U k = 0; k < path.count; ++k) {
        const auto [index, offset] = path.typed[k];
        if ((b.stride && (offset > b.stride || b.stride-offset < 16)) ||
            !reader.Buffer(b, Address(index)*b.stride + offset, std::span(values.typed).subspan(k*4,4))) {
            error = "Direct GS typed range";
            return nullptr;
        }
    }
    return &path;
}
} // namespace

std::optional<DirectGeometryMesh> EmitDirectGeometry(const DirectGeometryPlan& plan,
    const MetalGuestDraw& draw, const MetalShaderInputMemory& memory, std::string& error) try {
    if (Eligible(draw) != plan.layout) { error = "Direct line geometry state changed"; return {}; }
    DirectGeometryMesh mesh;
    mesh.mapping = memory.map.MappingGeneration();
    mesh.writes = memory.map.RendererWriteSequence();
    Reader reader{memory,mesh};
    Values values;
    if (!Fetch(reader,draw.state,plan,values.input,error)) return {};
    const auto* path = Globals(reader,draw.state,plan,values,error);
    if (!path) return {};
    values.Evaluate(*path);
    const auto emit = [&](auto& vertices) {
        using Vertex = typename std::remove_reference_t<decltype(vertices)>::value_type;
        vertices.reserve(path->emitted.size()/4*6);
        for (U base = 0; base < path->emitted.size(); base += 4) {
            std::array<Vertex,4> strip{};
            for (U j = 0; j < 4; ++j) {
                auto& dst = strip[j];
                const auto& fields = path->emitted[base+j];
                for (U k = 0; k < plan.layout.Fields(); ++k)
                    dst[k < 5 ? k : k+3] = values.Read(fields[plan.outputs[k]]);
                if ((dst[4] & 2047) != 0) return false;
            }
            for (const U i : {0,1,2,2,1,3}) vertices.push_back(strip[i]);
        }
        return true;
    };
    if (!(plan.layout.attributes == 4 ? emit(mesh.wide) : emit(mesh.vertices))) {
        error = "Nonzero Direct geometry layer";
        return {};
    }
    if (!reader.Stable()) { error = "Stale Direct geometry inputs"; return {}; }
    error.clear();
    return mesh;
} catch (...) {
    error = "Direct geometry input exception";
    return {};
}

MetalGuestDraw DirectGeometryRaster(const MetalGuestDraw& draw, U count) {
    auto d = draw;
    d.count = count;
    d.initiator = 2;
    d.indices.reset();
    d.first_instance = 0;
    d.indirect_args_address = 0;
    auto& s = d.state;
    s.stage_enable = s.ls_hs_config = s.tess_config = 0;
    s.index_type = s.index_offset = s.primitive_restart = s.num_indices = 0;
    s.index_base = s.indirect_args_addr = 0;
    s.instances = 1;
    s.geometry = {};
    s.primitive = 4;
    s.shaders.vertex_sgpr_offset = s.shaders.instance_sgpr_offset = 0;
    s.shaders.vgt_instance_step_rate_0 = s.shaders.vgt_instance_step_rate_1 = 0;
    const auto addr = s.Program(Stage::Vs).Address();
    for (U i = 0; i < s.programs.size(); ++i) if (i != U(Stage::Ps)) s.programs[i] = {};
    s.programs[U(Stage::Vs)].words = {U(addr>>8),U(addr>>40),VertexResource(s.shaders.num_interp),kVertexUsers*2};
    return d;
}

std::span<const U> DirectGeometryVertexWords(U attributes) {
    // Position and packed layer precede each 16-byte PARAM group.
    static constexpr auto make = []<U groups>() {
        std::array<U,4*groups+2> code{};
        U pc = 0;
        for (U j = 0; j < groups; ++j) {
            code[pc++] = 0xe0382000u | (16*j);
            code[pc++] = 0x80000000u | ((4+4*j)<<8);
        }
        code[pc++] = 0xbf8c0000u;
        for (U j = 0; j < groups; ++j) {
            const U target = j < 2 ? 12+j : 30+j;
            code[pc++] = 0xf8000000u | (target<<4) | (j == 1 ? 0x804u : 15u);
            code[pc++] = j == 1 ? (8u<<16) : 0x03020100u + (4+4*j)*0x01010101u;
        }
        code[pc] = 0xbf810000u;
        return code;
    };
    static constexpr auto narrow = make.operator()<5>();
    static constexpr auto wide = make.operator()<6>();
    if (attributes == 3) return narrow;
    if (attributes == 4) return wide;
    return {};
}

std::optional<DirectVertexUpload> UploadDirectGeometry(const DirectGeometryMesh& mesh,
    const MetalGuestDraw& normalized, const direct::air::VertexEntry& entry,
    std::span<const MetalTessellationBinding> rows, DirectBufferBudget& budget,
    const GuestMemoryMap& map) try {
    using Upload = DirectBufferUpload;
    const auto& s = normalized.state;
    const auto& vs = s.Program(Stage::Vs);
    const auto count = mesh.Count();
    const auto n = s.shaders.num_interp;
    if (n != (mesh.wide.empty() ? 3u : 4u) || (!mesh.wide.empty() && !mesh.vertices.empty())) return {};
    for (U j = 0; j < n; ++j) if (s.shaders.ps_inputs[j] != j) return {};
    if (!count || count % 6 || count > kMaxVertices/4*6 || normalized.count != count ||
        normalized.indices || normalized.initiator != 2 || normalized.first_instance ||
        normalized.indirect_args_address || s.primitive != 4 || s.stage_enable || s.instances != 1 ||
        s.index_offset || s.primitive_restart || s.geometry != MetalGeometryRegisters{} ||
        !vs.Address() || vs.Resources1() != VertexResource(n) || vs.Resources2() != kVertexUsers*2 ||
        !DirectVertexShape(entry,rows) || !entry.uses_parameters || entry.fetch ||
        entry.bindings.size() != 1 || entry.bindings[0].slot != 1 || !entry.output.layer ||
        entry.output.state.vs_output_control != kLayerControl ||
        s.shaders.vs_output_control != kLayerControl) return {};
    if (entry.name != direct::air::kVertexEntry || entry.instruction_count != 2*n + 6 ||
        !entry.buffer_controls.empty()) return {};
    for (U j = 0; j < entry.output.varying_masks.size(); ++j)
        if (entry.output.varying_masks[j] != (j < n ? 15 : 0)) return {};
    const auto& r = entry.bindings[0].resource;
    if (r.kind != direct::ResourceKind::Buffer || !r.dynamic || r.formatted || r.word_count != 4 ||
        r.min_bytes != mesh.Stride()) return {};
    for (U j = 0; j < 4; ++j)
        if (r.words[j] != direct::ResourceWord{direct::WordSource::UserSGPR,j}) return {};
    const auto align = [](std::size_t n) { return (n + Upload::kAlignment-1) & ~(Upload::kAlignment-1); };
    static_assert(sizeof(DirectGeometryMesh::Vertex) == 80);
    static_assert(sizeof(DirectGeometryMesh::WideVertex) == 96);
    const auto length = mesh.Stride() * count;
    const auto offset = align(sizeof(direct::Parameters));
    const auto total = offset + length;
    DirectVertexUpload upload;
    upload.mapping = mesh.mapping;
    upload.writes = mesh.writes;
    if (!upload.Stable(map) || align(total) > budget.bytes) return {};
    direct::Parameters args{};
    args.bytes[1] = U(length);
    args.stride[1] = U(mesh.Stride());
    upload.bytes.resize(total);
    std::memcpy(upload.bytes.data(),&args,sizeof(args));
    if (n == 4) std::memcpy(upload.bytes.data()+offset,mesh.wide.data(),length);
    else std::memcpy(upload.bytes.data()+offset,mesh.vertices.data(),length);
    for (const auto& row : rows)
        upload.slices.push_back(row.metal_index ? Upload::Slice{offset,length} : Upload::Slice{0,sizeof(args)});
    if (!upload.Stable(map) || !budget.Take(align(total))) return {};
    return upload;
} catch (...) {
    return {};
}

} // namespace armgt::metal
