#include <armgt/direct/air_image.hpp>
#include <armgt/direct/air_builder.hpp>

#include <bit>
#include <string_view>

namespace armgt::direct::air {
namespace {
using K = ImageKind;
using S = ImageScalar;
using U = unsigned;
using Text = std::string;
using View = std::string_view;
using Words = std::array<Text, 5>;
using Args = std::span<const Text>;

enum Opcode : U {
    Load = 0, LoadMip = 1, ResInfo = 14, Sample = 32, SampleL = 36,
    SampleLZ = 39, SampleC = 40, SampleCLZ = 47, SampleO = 48, GetLod = 96
};

constexpr bool IsArray(K k) {
    return k == K::D1Array || k == K::D2Array || k == K::D2MSArray || k == K::CubeArray;
}
constexpr bool IsCube(K k) { return k == K::Cube || k == K::CubeArray; }
constexpr bool Is1D(K k) { return k == K::D1 || k == K::D1Array; }
constexpr bool IsMS(K k) { return k == K::D2MS || k == K::D2MSArray; }
constexpr U Components(K k) { return Is1D(k) ? 1 : k == K::D3 ? 3 : 2; }

Text ResourceName(const ImageBinding& b) {
    const char* dimension;
    switch (b.kind) {
    case K::D1: dimension = "1d"; break;
    case K::D1Array: dimension = "1d_array"; break;
    case K::D2: dimension = "2d"; break;
    case K::D2Array: dimension = "2d_array"; break;
    case K::D3: dimension = "3d"; break;
    case K::Cube: dimension = "cube"; break;
    case K::CubeArray: dimension = "cube_array"; break;
    case K::D2MS: dimension = "2d_ms"; break;
    case K::D2MSArray: dimension = "2d_ms_array"; break;
    default: return {};
    }
    switch (b.scalar) {
    case S::Depth:
        if (Is1D(b.kind) || b.kind == K::D3) return {};
        return Text("depth_") + dimension;
    case S::Float: case S::UInt: case S::SInt:
        return Text("texture_") + dimension;
    default: return {};
    }
}

// Check the complete operation before writing any declarations or SSA values.
U AddressCount(const ImageInstruction& i, const ImageBinding& b, Args a) {
    switch (i.opcode) {
    case Load: case LoadMip: case ResInfo: case Sample: case SampleL:
    case SampleLZ: case SampleC: case SampleCLZ: case SampleO: case GetLod: break;
    default: return 0;
    }
    const K k = b.kind;
    const bool info = i.opcode == ResInfo, lod = i.opcode == GetLod;
    if (!ValidTexelOffset(i, k, b.scalar) ||
        !i.dmask || i.dmask > 15 || i.vdata + std::popcount(i.dmask) + i.tfe > 256 ||
        i.needs_sampler != (i.opcode >= Sample) ||
        i.comparison != (i.opcode == SampleC || i.opcode == SampleCLZ) ||
        (i.auxiliary_bit && i.opcode != Sample && i.opcode != SampleC) ||
        i.srsrc % 4 || i.srsrc > (i.r128 ? 100 : 96) ||
        (i.needs_sampler && (i.ssamp % 4 || i.ssamp > 100 || b.sampler.empty() || i.unorm)) ||
        b.texture.empty() || (i.lwe && !i.tfe) ||
        (i.tfe && (info || lod ||
            (b.known_zero_status ? b.sparse_depth_status : !SparseDepthStatus(i,b))))) return 0;
    if ((i.comparison && b.scalar != S::Depth) ||
        (b.scalar == S::Depth && !info && !lod && i.dmask != 1) ||
        (lod && (i.dmask & 12)) || (i.r128 && k != K::D1 && k != K::D2) ||
        (i.da && (k == K::Cube || k == K::D3)) ||
        (IsMS(k) && !info && i.opcode != Load) ||
        (Is1D(k) && (lod || i.opcode == LoadMip || i.opcode == SampleL))) return 0;
    const U count = info ? 1 : Components(k) + i.comparison + i.offset.has_value() + (i.da || IsCube(k)) +
                                   IsMS(k) + (i.opcode == LoadMip || i.opcode == SampleL);
    if (i.vaddr + count > 256 || a.size() < count) return 0;
    for (U j = i.offset.has_value(); j < count; ++j) {
        if (!a[j].empty()) continue;
        // Liveness can legitimately remove the mip input for a level count
        // and the encoded array slice of a non-array Metal view.
        if (info && !(i.dmask & (k == K::D3 ? 7u : 3u))) continue;
        if (!info && !IsCube(k) && i.da && (!IsArray(k) || lod) &&
            j == Components(k) + i.comparison) continue;
        return 0;
    }
    return count;
}

// Argument order, overload names and the access flag follow the Apple metal3.1
// frontend's signatures for the synthetic programs in tests/reference.cpp.
constexpr View kPointerAttrs = " nocapture readonly";
constexpr View kQueryAttrs = " argmemonly mustprogress nofree nounwind readonly willreturn";
constexpr View kSampleAttrs = " argmemonly convergent mustprogress nofree nounwind readonly willreturn";
constexpr View kSamplerAttrs = " inaccessiblememonly mustprogress nofree nounwind readonly willreturn";
constexpr View kZero = "0.000000e+00";
constexpr View kSamplerType = "%struct._sampler_t addrspace(2)*";

class Call {
    Text declaration, invocation;
    bool first{true};
public:
    Call(View result, View name) {
        Text head;
        head.append(result).append(" @air.").append(name).push_back('(');
        declaration = "declare " + head;
        invocation = "call " + head;
    }
    void Add(View type, View value, View attrs = {}) {
        if (!first) { declaration += ", "; invocation += ", "; }
        first = false;
        declaration.append(type).append(attrs);
        invocation.append(type).append(attrs).append(" ").append(value);
    }
    Text Issue(Builder& out, View attrs = {}) {
        declaration.push_back(')');
        declaration.append(attrs);
        invocation.push_back(')');
        out.Declare(declaration);
        return out.Assign(invocation);
    }
};

Text AsFloat(Builder& out, const Text& raw) {
    return out.Assign("bitcast i32 " + raw + " to float");
}
Text AsBits(Builder& out, const Text& value) {
    return out.Assign("bitcast float " + value + " to i32");
}
Text Round(Builder& out, const Text& value) {
    Call round("float", "rint.f32");
    round.Add("float", value);
    return round.Issue(out);
}
Text ToUInt(Builder& out, const Text& value) {
    Call convert("i32", "convert.u.i32.f.f32");
    convert.Add("float", value);
    return convert.Issue(out);
}

struct Texture {
    const ImageBinding& binding;
    Text name;
    Text pointer;

    void Bind(Call& call) const { call.Add(pointer, binding.texture, kPointerAttrs); }
    Text Query(Builder& out, const char* field, View mip = {}) const {
        Call call("i32", Text("get_") + field + "_" + name);
        Bind(call);
        if (!mip.empty()) call.Add("i32", mip);
        return call.Issue(out, kQueryAttrs);
    }
};

Words Info(Builder& out, const Texture& t, const ImageInstruction& i, const Text& mip) {
    const K k = t.binding.kind;
    View level = mip;
    if (Is1D(k)) level = "0";
    if (IsMS(k)) level = {};
    Words result;
    U n = 0;
    if (i.dmask & 1) result[n++] = t.Query(out, "width", level);
    if (i.dmask & 2) result[n++] = Is1D(k) ? "1" : t.Query(out, "height", level);
    if (i.dmask & 4) {
        if (k == K::D3) result[n++] = t.Query(out, "depth", mip);
        else if (k == K::CubeArray) result[n++] = out.Assign("mul i32 " + t.Query(out, "array_size") + ", 6");
        else if (IsArray(k)) result[n++] = t.Query(out, "array_size");
        else result[n++] = k == K::Cube ? "6" : "1";
    }
    if (i.dmask & 8) result[n] = IsMS(k) ? "1" : t.Query(out, "num_mip_levels");
    return result;
}

Text ArraySlice(Builder& out, const Texture& t, const Text& value) {
    const Text size = t.Query(out, "array_size");
    const Text rounded = Round(out, AsFloat(out, value));
    Call maximum("i32", "max.u.i32");
    maximum.Add("i32", size);
    maximum.Add("i32", "1");
    const Text last = out.Assign("sub i32 " + maximum.Issue(out) + ", 1");
    Call convert("float", "convert.f.f32.u.i32");
    convert.Add("i32", last);
    Call clamp("float", "clamp.f32");
    clamp.Add("float", rounded);
    clamp.Add("float", kZero);
    clamp.Add("float", convert.Issue(out));
    return ToUInt(out, clamp.Issue(out));
}

// Inverse of SC/TC divided by the absolute major axis and biased by 1.5.
// Keep the expression shared across the module. No branch labels are added
// to the caller, so the enclosing control-flow graph stays intact.
constexpr View kDirection = R"IR(define internal <3 x float> @armgt_image_direction(float %u, float %v, i32 %packed) alwaysinline nounwind readnone {
  %u2 = fmul float %u, 2.000000e+00
  %v2 = fmul float %v, 2.000000e+00
  %s = fsub float %u2, 3.000000e+00
  %t = fsub float %v2, 3.000000e+00
  %ns = fneg float %s
  %nt = fneg float %t
  %face = and i32 %packed, 7
  %xmajor = icmp ult i32 %face, 2
  %ymajor = icmp ult i32 %face, 4
  %odd = trunc i32 %face to i1
  %sign = select i1 %odd, float -1.000000e+00, float 1.000000e+00
  %sx = select i1 %odd, float %s, float %ns
  %sz = select i1 %odd, float %ns, float %s
  %ty = select i1 %odd, float %nt, float %t
  %xrest = select i1 %ymajor, float %s, float %sz
  %yrest = select i1 %ymajor, float %sign, float %nt
  %zrest = select i1 %ymajor, float %ty, float %sign
  %x = select i1 %xmajor, float %sign, float %xrest
  %y = select i1 %xmajor, float %nt, float %yrest
  %z = select i1 %xmajor, float %sx, float %zrest
  %a = insertelement <3 x float> poison, float %x, i32 0
  %b = insertelement <3 x float> %a, float %y, i32 1
  %c = insertelement <3 x float> %b, float %z, i32 2
  ret <3 x float> %c
})IR";

struct Coordinate {
    Text type;
    Text value;
    Text face;
    Text layer;
};

Coordinate GetCoordinate(Builder& out, const Texture& t, const ImageInstruction& i, Args a) {
    const K k = t.binding.kind;
    const bool load = !i.needs_sampler;
    const U start = i.comparison + i.offset.has_value();
    const U dim = Components(k);
    const U end = start + dim;
    Coordinate coord;
    if (IsCube(k) && !load) {
        out.Declare(kDirection);
        const Text u = AsFloat(out, a[start]);
        const Text v = AsFloat(out, a[start + 1]);
        const Text packed = ToUInt(out, Round(out, AsFloat(out, a[end])));
        coord.type = "<3 x float>";
        coord.value = out.Assign("call <3 x float> @armgt_image_direction(float " + u +
                                 ", float " + v + ", i32 " + packed + ")");
        if (k == K::CubeArray && i.opcode != GetLod)
            coord.layer = i.da ? out.Assign("lshr i32 " + packed + ", 3") : "0";
        return coord;
    }
    if (dim == 1) {
        coord.type = load ? "i32" : "float";
        coord.value = load ? a[start] : AsFloat(out, a[start]);
    } else {
        coord.type = dim == 2 ? "<2 x i32>" : "<3 x i32>";
        coord.value = "poison";
        for (U j = 0; j < dim; ++j)
            coord.value = out.Assign("insertelement " + coord.type + " " + coord.value +
                                     ", i32 " + a[start + j] + ", i32 " + std::to_string(j));
        if (!load) {
            const Text fp = dim == 2 ? "<2 x float>" : "<3 x float>";
            coord.value = out.Assign("bitcast " + coord.type + " " + coord.value + " to " + fp);
            coord.type = fp;
        }
    }
    if (IsCube(k)) coord.face = out.Assign("and i32 " + a[end] + ", 7");
    if (IsArray(k) && i.opcode != GetLod) {
        if (!i.da) coord.layer = "0";
        else if (IsCube(k)) coord.layer = out.Assign("lshr i32 " + a[end] + ", 3");
        else coord.layer = load ? a[end] : ArraySlice(out, t, a[end]);
    }
    return coord;
}

// Metal pixel samplers cannot repeat. For a nearest tap, wrap the
// integer texel first and address its center with a clamped pixel sampler.
// This avoids normalized-coordinate rounding at integral boundaries.
Text RepeatPixels(Builder& out, const Texture& t, const Text& xy) {
    constexpr View vec = "<2 x float>";
    Text dims = "poison";
    for (U j = 0; j < 2; ++j) {
        Call as_float("float","convert.f.f32.u.i32");
        as_float.Add("i32",t.Query(out,j ? "height" : "width","0"));
        dims = out.Assign("insertelement <2 x float> " + dims + ", float " +
                          as_float.Issue(out) + ", i32 " + std::to_string(j));
    }
    Call floor(vec, "floor.v2f32");
    floor.Add(vec,xy);
    Call mod(vec, "fmod.v2f32");
    mod.Add(vec,floor.Issue(out));
    mod.Add(vec,dims);
    const auto r = mod.Issue(out);
    const auto low = out.Assign("fcmp olt <2 x float> " + r + ", zeroinitializer");
    const auto positive = out.Assign("fadd <2 x float> " + r + ", " + dims);
    const auto wrapped = out.Assign("select <2 x i1> " + low + ", <2 x float> " +
                                    positive + ", <2 x float> " + r);
    return out.Assign("fadd <2 x float> " + wrapped + ", <float 5.000000e-01, float 5.000000e-01>");
}

Words QueryLod(Builder& out, const Texture& t, const Coordinate& c, U mask) {
    Words values;
    U n = 0;
    for (U lane = 0; lane < 2; ++lane) {
        if (!(mask & (1u << lane))) continue;
        Call call("float", (lane ? "calculate_unclamped_lod_" : "calculate_clamped_lod_") + t.name);
        t.Bind(call);
        call.Add(kSamplerType, t.binding.sampler, kPointerAttrs);
        call.Add(c.type, c.value);
        call.Add("i32", "0");
        values[n++] = AsBits(out, call.Issue(out, kSampleAttrs));
    }
    return values;
}

Words Fetch(Builder& out, const Texture& t, const Coordinate& c, const ImageInstruction& i, Args a) {
    const K k = t.binding.kind;
    const S s = t.binding.scalar;
    const bool depth = s == S::Depth;
    const bool sample = i.needs_sampler;
    const Text suffix = depth ? ".f32" : s == S::Float ? ".v4f32" :
                        s == S::UInt ? ".u.v4i32" : ".s.v4i32";
    const Text valueType = depth ? "float" : s == S::Float ? "<4 x float>" : "<4 x i32>";
    const Text resultType = "{ " + valueType + ", i8 }";
    const Text operation = i.comparison ? "sample_compare_" : sample ? "sample_" : "read_";
    Call call(resultType, operation + t.name + suffix);
    t.Bind(call);
    if (sample) call.Add(kSamplerType, t.binding.sampler, kPointerAttrs);
    else {
        Call sampler(kSamplerType, "get_read_sampler");
        call.Add(kSamplerType, sampler.Issue(out, kSamplerAttrs));
    }
    if (depth) call.Add("i32", "1");
    call.Add(c.type, c.value);
    if (!c.face.empty()) call.Add("i32", c.face);
    if (!c.layer.empty()) call.Add("i32", c.layer);
    const View offsetType = k == K::D3 ? "<3 x i32>" : "<2 x i32>";
    if (sample) {
        if (i.comparison) call.Add("float", AsFloat(out, a.front()));
        if (Is1D(k)) {
            call.Add("i1", "false");
            call.Add("i32", "0");
        } else if (!IsCube(k)) {
            call.Add("i1", "true");
            if (i.offset) call.Add(offsetType, "<i32 " + std::to_string(i.offset->x) +
                                   ", i32 " + std::to_string(i.offset->y) + ">");
            else call.Add(offsetType, "zeroinitializer");
        }
        const bool explicitLevel = !Is1D(k) &&
            (i.opcode == SampleL || i.opcode == SampleLZ || i.opcode == SampleCLZ ||
             SparseDepthStatus(i,t.binding));
        call.Add("i1", explicitLevel ? "true" : "false");
        if (i.opcode == SampleL) call.Add("float", AsFloat(out, a.back()));
        else call.Add("float", kZero);
        call.Add("float", kZero);
    } else {
        if (!Is1D(k) && !IsCube(k) && !IsMS(k)) call.Add(offsetType, "zeroinitializer");
        if (i.opcode == LoadMip || IsMS(k)) call.Add("i32", a.back());
        else call.Add("i32", "0");
    }
    call.Add("i32", IsMS(k) ? "1" : "0");
    const Text aggregate = call.Issue(out, sample ? kSampleAttrs : kQueryAttrs);
    Text value = out.Assign("extractvalue " + resultType + " " + aggregate + ", 0");
    Words result;
    U count = 0;
    if (depth) result[count++] = AsBits(out, value);
    else {
        if (s == S::Float) value = out.Assign("bitcast <4 x float> " + value + " to <4 x i32>");
        for (U lane = 0; lane < 4; ++lane)
            if (i.dmask & (1u << lane))
                result[count++] = out.Assign("extractelement <4 x i32> " + value +
                                             ", i32 " + std::to_string(lane));
    }
    if (SparseDepthStatus(i,t.binding)) {
        // Metal 3.1 lowers uint(!tap.resident()) to bit 0 of the second
        // result from this same comparison. Never use the whole byte.
        const Text status = out.Assign("extractvalue " + resultType + " " + aggregate + ", 1");
        const Text failed = out.Assign("and i8 " + status + ", 1");
        result[count] = out.Assign("zext i8 " + failed + " to i32");
    } else if (i.tfe) result[count] = "0";
    return result;
}

} // namespace

std::string ImageType(const ImageBinding& binding) {
    const auto name = ResourceName(binding);
    return name.empty() ? Text{} : "%struct._" + name + "_t addrspace(1)*";
}

std::string SamplerType() { return Text(kSamplerType); }

std::optional<std::array<std::string, 5>> BuildImage(
    Builder& out, const ImageInstruction& i, const ImageBinding& b, Args address, bool repeat_pixels) {
    if (repeat_pixels && (b.kind != K::D2 || b.scalar != S::Float || i.opcode != Sample ||
        !i.auxiliary_bit || i.dmask != 15 || i.da || i.tfe)) return std::nullopt;
    const U n = AddressCount(i, b, address);
    if (!n) return std::nullopt;
    Texture t{b, ResourceName(b), ImageType(b)};
    if (t.name.empty()) return std::nullopt;
    out.Declare("%struct._" + t.name + "_t = type opaque");
    if (i.opcode == ResInfo) return Info(out, t, i, address.front());
    out.Declare("%struct._sampler_t = type opaque");
    const auto a = address.first(n);
    auto coord = GetCoordinate(out, t, i, a);
    if (repeat_pixels) coord.value = RepeatPixels(out,t,coord.value);
    if (i.opcode == GetLod) return QueryLod(out, t, coord, i.dmask);
    return Fetch(out, t, coord, i, a);
}

} // namespace armgt::direct::air
