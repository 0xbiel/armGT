#include "air_program.hpp"

#include <armgt/direct/air_image.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace armgt::direct::air {
namespace {
using U = std::uint32_t;
using Text = std::string;

// This optional writer targets AIR 2.9 with the Metal 3.1 language. AIR
// 2.6 has a different texture-read signature even for the same MSL version.
// Keep this tuple in lockstep with the intrinsic and argument layouts.
constexpr std::string_view header =
    "source_filename = \"armGT-Direct\"\n"
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
    "f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-"
    "v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n"
    "target triple = \"air64_v29-apple-macosx27.2.0\"\n\n";

Text Num(std::size_t n) { return std::to_string(n); }
void Add(Text& list, const Text& item) {
    if (!list.empty()) list += ", ";
    list += item;
}

struct Metadata {
    Text data;
    U counter{};
    Text Node(const Text& values) {
        const auto ref = "!" + Num(counter++);
        data += ref + " = !{" + values + "}\n";
        return ref;
    }
    void Named(const Text& name, const Text& values) {
        data += "!" + name + " = !{" + values + "}\n";
    }
    void Finish(const Text& entries) {
        Named("air.fragment",entries);
        Text flags;
        Add(flags,Node("i32 2, !\"SDK Version\", [2 x i32] [i32 27, i32 2]"));
        for (auto flag : {"i32 1, !\"wchar_size\", i32 4", "i32 7, !\"frame-pointer\", i32 2",
                          "i32 7, !\"air.max_device_buffers\", i32 31",
                          "i32 7, !\"air.max_constant_buffers\", i32 31",
                          "i32 7, !\"air.max_threadgroup_buffers\", i32 31",
                          "i32 7, !\"air.max_textures\", i32 128",
                          "i32 7, !\"air.max_read_write_textures\", i32 8",
                          "i32 7, !\"air.max_samplers\", i32 16"})
            Add(flags,Node(flag));
        Named("llvm.module.flags",flags);
        Text options;
        for (auto opt : {"denorms_disable", "fast_math_disable", "framebuffer_fetch_enable"})
            Add(options,Node("!\"air.compile." + Text(opt) + "\""));
        Named("air.compile_options",options);
        Named("air.version",Node("i32 2, i32 9, i32 0"));
        Named("air.language_version",Node("!\"Metal\", i32 3, i32 1, i32 0"));
        Named("air.source_file_name",Node("!\"armGT-Direct\""));
    }
};

Text Location(U slot) {
    return "!\"air.location_index\", i32 " + Num(slot) + ", i32 1, ";
}

void AddBindings(Builder& out, Metadata& meta, const Entry& entry, Interface& io) {
    auto arg = [&](Text type, const Text& name, const Text& ms_type, const Text& attributes) {
        io.arguments.push_back({std::move(type),"%"+name,attributes+"!\"air.arg_type_name\", !\""+
            ms_type+"\", !\"air.arg_name\", !\""+name+"\""});
    };
    if (entry.uses_parameters) {
        out.Declare("%struct.DirectParameters = type { [16 x i32], [31 x i32], [31 x i32] }");
        const auto layout = meta.Node("i32 0, i32 4, i32 16, !\"uint\", !\"user\", "
            "i32 64, i32 4, i32 31, !\"uint\", !\"bytes\", "
            "i32 188, i32 4, i32 31, !\"uint\", !\"stride\"");
        arg("%struct.DirectParameters addrspace(2)*","args","DirectParameters",
            "!\"air.buffer\", !\"air.buffer_size\", i32 312, " + Location(0) +
            "!\"air.read\", !\"air.address_space\", i32 2, !\"air.struct_type_info\", " + layout +
            ", !\"air.arg_type_size\", i32 312, !\"air.arg_type_align_size\", i32 4, ");
    }
    for (const auto& b : entry.bindings) {
        if (b.metadata_only) continue;
        const auto slot = Num(b.slot);
        switch (b.resource.kind) {
        case ResourceKind::RootMemory: case ResourceKind::Buffer:
            arg("i32 addrspace(1)*","mem"+slot,"uint","!\"air.buffer\", " + Location(b.slot) +
                "!\"air.read\", !\"air.address_space\", i32 1, "
                "!\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, ");
            break;
        case ResourceKind::Sampler:
            out.Declare("%struct._sampler_t = type opaque");
            arg(SamplerType(),"samp"+slot,"sampler","!\"air.sampler\", " + Location(b.slot));
            break;
        case ResourceKind::Image: {
            const auto& view = *b.image;
            const ImageBinding info{{},{},view.kind,view.scalar,view.known_zero_status};
            const auto type = ImageType(info);
            out.Declare(type.substr(0,type.find(' ')) + " = type opaque");
            Text name = TextureType(info);
            const auto access = name.find("access::");
            if (access != Text::npos) name.erase(access,8);
            const bool read = view.kind == ImageKind::D2MS || view.kind == ImageKind::D2MSArray;
            arg(type,"tex"+slot,name,"!\"air.texture\", " + Location(b.slot) +
                (read ? "!\"air.read\", " : "!\"air.sample\", "));
            break;
        }
        }
    }
}

struct ModuleWriter {
    Builder builder;
    Metadata meta;
    Text functions, exports;

    bool Write(const Request& request, Entry& entry, const Text& name) {
        lower::Frontend stage;
        static_cast<FragmentInfo&>(entry) = lower::Prepare(request.code,request.state,stage);
        if (entry.failure != Failure::None) return false;
        const bool dual_abgr = request.order == ColorOrder::AbgrSourceAlpha ||
                               request.order == ColorOrder::AbgrOver ||
                               request.order == ColorOrder::AbgrAddSrcAlpha;
        if (request.order != ColorOrder::Rgba && (entry.outputs != 1 ||
            request.state.io.target_mask != 15 || request.state.io.shader_mask != 15 ||
            (request.order != ColorOrder::Abgr && request.order != ColorOrder::Argb &&
             !(dual_abgr && !entry.writes_depth &&
               request.state.io.spi_color_format == 4)))) {
            entry.failure = Failure::Exports;
            entry.reason = "channel permutation requires one full color export";
            return false;
        }
        if (request.reversed_float_targets && (request.order != ColorOrder::Rgba ||
            (request.reversed_float_targets & ~3u) || entry.outputs != 3 || entry.writes_depth ||
            request.state.io.target_mask != 0xff || request.state.io.shader_mask != 0xff ||
            request.state.io.spi_color_format != 0x44)) {
            entry.failure = Failure::Exports;
            entry.reason = "independent reversal requires two complete FP16 exports";
            return false;
        }
        entry.reversed_float_targets = request.reversed_float_targets;
        if (request.repeat_pixel_sampler && entry.images.size() == 1)
            entry.repeat_pixels = request.repeat_pixel_sampler(entry);
        entry.order = request.order;
        entry.abgr_source_alpha = request.order == ColorOrder::AbgrSourceAlpha;
        entry.abgr_source_factors = request.order == ColorOrder::AbgrOver ||
                                    request.order == ColorOrder::AbgrAddSrcAlpha;
        Interface io;
        Text body;
        if (!WriteProgram(builder,stage,request.state,entry,io,body)) {
            (void)builder.TakeBody();
            if (entry.failure == Failure::None) entry.failure = Failure::Unsupported;
            entry.bindings.clear();
            entry.triplet.reset();
            return false;
        }
        AddBindings(builder,meta,entry,io);
        Text params, types, args;
        for (U i=0; i<io.arguments.size(); ++i) {
            const auto& a = io.arguments[i];
            const bool ro_ptr = a.metadata.find("!\"air.buffer\"") != Text::npos &&
                                a.metadata.find("!\"air.read\"") != Text::npos;
            Add(params,a.type+(ro_ptr ? " nocapture readonly " : " ")+a.name);
            Add(types,a.type);
            Add(args,meta.Node("i32 "+Num(i)+", "+a.metadata));
        }
        Text colors;
        for (U i=0; i<8; ++i) {
            if (!(entry.outputs & (1u<<i))) continue;
            Add(colors,meta.Node("!\"air.render_target\", i32 "+Num(i)+", i32 0, "
                "!\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"c"+Num(i)+"\""));
        }
        if (entry.abgr_source_alpha || entry.abgr_source_factors)
            Add(colors,meta.Node("!\"air.render_target\", i32 0, i32 1, "
                "!\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"source_alpha\""));
        if (entry.writes_depth) {
            const auto& state=request.state.io;
            const Text qualifier=IsGreaterDepthExport(state.z_export_format,state.depth_shader_control)
                ? "air.greater" : "air.less";
            Add(colors,meta.Node("!\"air.depth\", !\"air.depth_qualifier\", !\""+qualifier+
                "\", !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"z\""));
        }
        const Text result = meta.Node(colors), inputs = meta.Node(args);
        Add(exports,meta.Node(io.result+" ("+types+")* @"+name+", "+result+", "+inputs));
        functions += "define "+io.result+" @"+name+"("+params+") convergent nounwind {\n";
        functions += body;
        functions += "}\n";
        entry.name = name;
        return true;
    }
};

} // namespace

Module Build(std::span<const Request> requests) {
    Module result;
    if (requests.empty() || requests.size() > 32) return result;
    ModuleWriter writer;
    result.entries.resize(requests.size());
    for (std::size_t i=0; i<requests.size(); ++i) {
        Text name(kFragmentEntry);
        if (requests.size()>1) name += "_"+Num(i);
        writer.Write(requests[i],result.entries[i],name);
        if (writer.functions.size() > 24*1024*1024) return {};
    }
    if (writer.exports.empty()) return result;
    writer.meta.Finish(writer.exports);
    auto& text = result.ir;
    text.reserve(header.size()+writer.builder.Declarations().size()+writer.functions.size()+
                 writer.meta.data.size()+4);
    text += header;
    text += writer.builder.Declarations();
    text += '\n';
    text += writer.functions;
    text += '\n';
    text += writer.meta.data;
    return result;
}

Module Build(std::span<const std::uint32_t> code, const FragmentState& state) {
    const Request request{code,state};
    return Build(std::span(&request,1));
}

} // namespace armgt::direct::air
