#include "metal_direct_link.h"
#include <armgt/direct/buffer.hpp>
#include "metal_direct_ui.h"

#include "armgt/direct/triangle_fetch.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_msl_source.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace armgt::metal {
namespace {
using U=std::uint32_t;
using Address=std::uint64_t;
using Stage=MetalGuestGraphicsStage;
using Words=std::span<const U>;
using Code=std::span<const direct::Instruction>;
using Format=direct::Format;
using Text=std::string_view;
constexpr U kLayer=1u<<18, kMisc=1u<<21, kSideBus=1u<<24;
constexpr U kAncillary=1u<<13;
constexpr U kOffset5=1u<<5, kFlat=1u<<10, kPassthrough=kOffset5|kFlat;

bool Decode(Words words,std::vector<direct::Instruction>& code) {
    if(words.empty() || words.size()>kMaxMetalGraphicsShaderWords)return false;
    code.reserve(words.size());
    for(U pc=0;pc<words.size();) {
        const auto i=direct::Decode(words,pc);
        if(!i)return false;
        code.push_back(*i);
        pc+=i->words;
    }
    return true;
}

std::array<U,4> Resources(const MetalGraphicsState& s) {
    const auto& vs=s.Program(Stage::Vs);
    const auto& ps=s.Program(Stage::Ps);
    return {vs.Resources1(),vs.Resources2(),ps.Resources1(),ps.Resources2()};
}

// The sparse shadow pass leaves a prior color format and blend state in
// the registers. With no color writes, prove the actual D16 attachment
// before linking the pixel shader for discard or depth export only.
bool SparseDepthTarget(const MetalGraphicsState& s) {
    static const bool enabled=[] {
        const auto* flag=std::getenv("ARMGT_DIRECT_SPARSE_DEPTH_TARGET");
        return flag && !std::strcmp(flag,"1");
    }();
    const auto& c=s.shaders;
    const auto& d=s.depth;
    if(!enabled || s.primitive!=4 || s.stage_enable || c.aa_config ||
       s.color.info!=0x8824 || c.color_info[0]!=s.color.info || s.color.attrib!=0x14a ||
       s.color.view || c.blend_control[0]!=0x25010501 || !d.control_written ||
       d.control!=0x96 || d.z_info!=0x80604001 || d.view || (d.render_control&1u))return false;
    std::string error;
    const auto depth=ResolveMetalGuestDepth(d,error);
    return depth && depth->surface && depth->surface->IsSparseDepth16() && depth->write &&
           depth->raw_write && !depth->stencil && depth->slices==MetalDepthSlices{0,1};
}

// The following overlay can keep the preceding EQAA register value.
// These single-sample attachments have no depth or stencil test. Only
// interpolants equivalent to center may be consumed, never a sample ID
// or coverage. For the sample input also require explicit 1x raster mode.
bool SingleSampleCenterUi(const MetalGuestDraw& draw) {
    const auto& s=draw.state;
    if(s.primitive==21)return DirectUiPolygon(s);
    static const bool enabled=[] {
        const auto* v=std::getenv("ARMGT_DIRECT_UI_CENTER");
        return v && !std::strcmp(v,"1");
    }();
    const auto& a=s.shaders;
    if(!enabled || a.aa_config!=0x20c002 || s.color.view || s.color_target_mask!=15 ||
       s.color_export!=4 || a.color_shader_mask!=15 || a.color_control!=0xcc0010 ||
       a.barycentric_control || a.z_export_format ||
       a.ps_input_ena!=a.ps_input_addr || s.depth.z_info || (s.depth.render_control&3u) ||
       (s.primitive!=4 && s.primitive!=5 && s.primitive!=6))return false;
    const U blend=a.blend_control[0];
    // The line geometry path links a three-vertex description, then
    // emits up to ten quads as non-indexed triangle lists.
    const bool line=s.primitive==4 && s.instances==1 && !s.index_offset && !s.primitive_restart &&
                    !draw.indices && !draw.indirect_args_address && !draw.first_instance && draw.initiator==2 &&
                    (draw.count==3 || (draw.count && draw.count<=60 && !(draw.count%6)));
    // Scanout lines retain the preceding MSAA mode, but their attachment
    // is 1x and the only enabled barycentrics are perspective center.
    if(s.depth.control==0x7007c0)
        return line && s.depth.control_written && s.scissor.mode_control_written && s.scissor.mode_control==3 &&
               s.color.info==0x8824 && s.color.attrib==0x14a && blend==0x61000504 &&
               a.depth_shader_control==0x50 && a.ps_input_ena==2 && a.num_interp==3 &&
               !a.ps_inputs[0] && a.ps_inputs[1]==1 && a.ps_inputs[2]==2 &&
               a.vs_output_control==(kLayer|kMisc|kSideBus) &&
               Resources(s)==std::array{0x32c0085u,8u,0x2c00c4u,0x20u};
    if(s.depth.control!=0x7007e0 && s.depth.control!=0x5005e0 && s.depth.control!=0x2002e0)return false;
    const bool half=s.color.info==0x40730;
    if(half || a.depth_shader_control==0x10 || s.depth.control==0x2002e0) {
        if(!a.num_interp || a.num_interp>4)return false;
        for(U i=0;i<a.num_interp;++i)if(a.ps_inputs[i]!=i)return false;
        if(s.depth.control==0x2002e0)
            return s.color.info==0x8824 && s.color.attrib==0x14a && s.primitive==5 &&
                   a.depth_shader_control==0x50 && a.ps_input_ena==0x22 && a.num_interp==4 &&
                   a.vs_output_control==(kLayer|kMisc|kSideBus) && blend==0x61000401;
        if(s.color.attrib!=0x1ce || s.depth.control!=0x7007e0)return false;
        // Six vertices form a non-indexed triangle list on a 1x RGBA8
        // attachment. At 1x the sample interpolant is at pixel center.
        if(a.depth_shader_control==0x10 && a.ps_input_ena==1)
            return s.color.info==0x9028 && blend==0x21000504 && !a.vs_output_control &&
                   a.num_interp==1 && DirectUiRaster1x(s) && s.primitive==4 && s.instances==1 &&
                   !s.index_offset && !s.primitive_restart && !draw.indices &&
                   !draw.indirect_args_address && !draw.first_instance && draw.initiator==2 && draw.count==6;
        // Full RGBA writes on four-vertex fans. On the reversed RGBA8
        // attachment the only permitted equation has blending disabled.
        if(a.depth_shader_control==0x10)
            return s.primitive==5 && a.ps_input_ena==2 && !a.vs_output_control && a.num_interp==1 &&
                   ((half && (blend==0x20010001 || blend==0x21000504 ||
                              blend==0x21000401 || blend==0x25010504)) ||
                    (s.color.info==0x9028 && blend==0x21000504));
        if(!half || a.depth_shader_control!=0x50 || a.vs_output_control!=(kLayer|kMisc|kSideBus))
            return false;
        if(s.primitive==5)return a.ps_input_ena==0x22 && a.num_interp==4 && blend==0x60010001;
        return line && a.ps_input_ena==2 && a.num_interp>=3 && blend==0x65010504;
    }
    if(a.depth_shader_control!=0x50)return false;
    if(s.color.info==0x8824 && s.color.attrib==0x14a)
        return (a.ps_input_ena==2 || a.ps_input_ena==0x22) &&
               (blend==0x61000504 || blend==0x61000401 || blend==0x61000104);
    return s.color.info==0x9028 && s.color.attrib==0x1ce && a.ps_input_ena==2 &&
           (blend==0x21000504 || blend==0x21000401);
}

bool StaleAaWith1xRaster(const MetalGraphicsState& s) {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_STALE_AA_1X");
        return v && !std::strcmp(v, "1");
    }();
    if (!enabled) return false;
    const auto& c = s.shaders;
    if (!DirectUiRaster1x(s) || !(c.aa_config & 0x700007u)) return false;
    if ((s.depth.z_info & 3u) && ((s.depth.z_info >> 2) & 7u)) return false;
    if (c.ps_input_addr & (1u << 14)) return false;
    return true;
}

// CIK SPI_SHADER_PGM_RSRC2_PS[15:8] is the extra LDS allocation in
// 128-dword groups. Scratch, trap, wave count and exception modes are
// deliberately outside the accepted profile.
bool Supported(const MetalGuestDraw& draw,const DirectColorMasks& colors,U raster_samples) {
    const bool eqaa=raster_samples==2;
    if(raster_samples!=1 && (!eqaa || (!DirectEqaaDraw(draw) && !DirectMsaa2HdrDraw(draw))))return false;
    const auto& s=draw.state;
    const auto& c=s.shaders;
    if(colors.DepthOnly()) {
        if(!direct::IsGreaterDepthExport(c.z_export_format,c.depth_shader_control) &&
           !direct::IsRasterDepthOnly(c.z_export_format,c.depth_shader_control,s.color_target_mask))return false;
    } else if(c.z_export_format && (!direct::IsLessDepthExport(c.z_export_format,c.depth_shader_control) ||
              !colors.Dual() || colors.rg_zero_alpha || colors.exports!=0x44))return false;
    if(!s.Program(Stage::Vs).Address() || !s.Program(Stage::Ps).Address() ||
       s.stage_enable || !DirectRasterTopology(draw) || s.geometry.streamout_config ||
       c.num_interp>32 || c.ps_input_ena!=c.ps_input_addr ||
       (c.ps_input_addr&~0x7f77u) || (c.barycentric_control&~0x1131111u) ||
       ((c.barycentric_control>>16)&3)==3 ||
       (!eqaa && (c.aa_config&0x700007u) && !SingleSampleCenterUi(draw) && !StaleAaWith1xRaster(s)) ||
       (c.vs_output_control&~(kLayer|kMisc|kSideBus)))return false;
    if(s.polygon_control&(1u<<19)) { // Last provoking vertex for flat attributes
        for(U i=0;i<c.num_interp;++i)
            if(c.ps_inputs[i]&kFlat)return false;
    }
    const auto [v1,v2,p1,p2]=Resources(s);
    const U vm=v1&~0x30003ffu, pm=p1&~0x3ffu;
    if((vm && vm!=0x2c0000u) || (pm && pm!=0x2c0000u) ||
       (v2&~0x3eu) || ((v2>>1)&31)>16 || (p2&~0x7f3eu) || ((p2>>1)&31)>16)
        return false;
    const U count=colors.Count();
    for(U i=0;i<count;++i) {
        const auto& rt=s.ColorTarget(i);
        const U format=colors.exports>>(i*4)&15;
        const U number=rt.info>>8&7;
        // Exact pixel formats, depth, blending, slices and write mask are
        // verified against the resolved attachments at PSO construction.
        if((format!=4 && format!=9 && !(colors.float_info[i] && format==1)) || !(rt.info&0x7cu) ||
           (number!=0 && number!=6 && number!=7) || (!eqaa && (rt.attrib&0x1f000u)) ||
           (c.color_info[i] && c.color_info[i]!=rt.info) ||
           NeedsReversedAlphaFetch(rt.info,c.blend_control[i]))return false;
    }
    return true;
}

bool FirstVertexRaster(const MetalGraphicsState& s) {
    return s.primitive==4 && !s.primitive_restart && !(s.polygon_control&(1u<<19));
}

const char* TriangleRestriction(const MetalGuestDraw& d) {
    const auto& s=d.state;
    if(s.primitive!=4 || !d.count || d.count%3)return "Direct gather needs complete triangles";
    if(d.indirect_args_address)return "Direct gather indirect arguments";
    if(s.instances!=1 || d.first_instance)return "Direct gather instance range";
    if(s.primitive_restart)return "Direct gather primitive restart";
    if(d.indices && s.index_type>1)return "Direct gather index type";
    if((d.initiator&~0xe0000000u)!=(d.indices?0u:2u))return "Direct gather initiator";
    return nullptr;
}

Address FetchAddress(const MetalGuestGraphicsProgram& vs) {
    if(((vs.Resources2()>>1)&31)<4)return 0;
    const auto data=vs.UserData();
    const auto a=Address(data[0]) | (Address(data[1])<<32);
    return a%4==0 && a<(Address{1}<<40) ? a : 0;
}

bool ReadFetch(const MetalShaderInputMemory& memory,Address address,std::span<U> out) {
    if(!address || out.empty() || address>=(Address{1}<<40) ||
       out.size_bytes()>(Address{1}<<40)-address)return false;
    const auto& map=memory.map;
    const auto generation=map.MappingGeneration();
    if(map.HasFileAliases() && !map.HasUniqueBacking({address,out.size_bytes()}))return false;
    // Live shader reads also account for pending UMA, attachments and
    // fences that have not entered the map's GPU-dirty list yet.
    if(memory.HasReader()) {
        return !map.IsSubresourceGpuWritten(address,out.size_bytes()) &&
               memory.Read(address,std::as_writable_bytes(out)) &&
               generation==map.MappingGeneration();
    }
    // A standalone snapshot has no live GPU reader.
    return map.VisitCpuSubresource(address,out.size_bytes(),
        [](void* dst,std::span<const std::byte> bytes) noexcept {
            std::memcpy(dst,bytes.data(),bytes.size());
        },out.data()) && generation==map.MappingGeneration();
}

constexpr std::array<U,2> base_adds{(37u<<25)|8u,(37u<<25)|(3u<<17)|(3u<<9)|9u};

bool ZeroFetchBases(const MetalGraphicsState& s) {
    const auto& vs=s.Program(Stage::Vs);
    return ((vs.Resources2()>>1)&31)>=10 && !vs.UserData()[8] && !vs.UserData()[9];
}

bool ReplayEndpoints(const MetalGuestDraw& draw) {
    return !TriangleRestriction(draw) && !draw.indices && !draw.resolved_indirect &&
           draw.state.index_offset%3==0 && FirstVertexRaster(draw.state);
}

bool CaptureFetch(const MetalShaderInputMemory& memory,const MetalGraphicsState& s,
                  DirectLink& link,std::vector<direct::Instruction>& code,bool triplet,bool& adjusted,
                  Stage stage=Stage::Vs) {
    const auto base=FetchAddress(s.Program(stage));
    if(!base)return false;
    // A conventional (non-gather) VS may add s8/s9 to v0/v3 first.
    // The verified VS still executes both instructions, including VCC.
    // Gather may ignore them only for the identity case, rechecked per draw.
    std::array<U,2> head{};
    if(!ReadFetch(memory,base,head))return false;
    const U skip=head==base_adds ? 2 : 0;
    adjusted=skip!=0;
    if(skip && ((triplet && !ZeroFetchBases(s)) || ((s.Program(stage).Resources2()>>1)&31)<10))return false;
    // Each accepted table row has one SMRD and one two-word MUBUF.
    // Determine the length, then take a single coherent bounded copy.
    for(U n=0;n<=25;++n) {
        U first{};
        if(!ReadFetch(memory,base+(skip+n)*4,{&first,1}))return false;
        if((first>>27)==24 && ((first>>22)&31)==2)continue;
        if(!n || first!=0xbf8c007fu)return false;
        link.fetch_words=skip+3*n+3;
        auto words=std::span(link.fetch).first(link.fetch_words);
        if(!ReadFetch(memory,base,words) || (skip && !std::equal(base_adds.begin(),base_adds.end(),words.begin())))
            return false;
        direct::triangle::detail::Registers registers{};
        // A second scalar load in place of the final wait starts another
        // group. Re-read and validate the whole program as one snapshot.
        if(!triplet && !skip && n==1 && (words[4]>>22)==((24u<<5)|2u)) {
            if(stage==Stage::Ls) {
                // Diagnostic only. LS may reuse one descriptor quartet for
                // more than two attributes. Size the stream, then validate
                // every group and the common return from one bounded read.
                U groups=2;
                for(;;++groups) {
                    if(4*groups+2>link.fetch.size())return false;
                    U next{};
                    if(!ReadFetch(memory,base+16*groups,{&next,1}))return false;
                    if(next==0xbf8c0000u)break;
                    if((next>>22)!=((24u<<5)|2u))return false;
                }
                link.fetch_words=4*groups+2;
                words=std::span(link.fetch).first(link.fetch_words);
                if(!ReadFetch(memory,base,words) || !Decode(words,code) || code.size()!=3*groups+2)return false;
                return direct::triangle::detail::InterleavedFetch(code,registers,groups);
            }
            link.fetch_words=10;
            words=std::span(link.fetch).first(link.fetch_words);
            return ReadFetch(memory,base,words) && Decode(words,code) &&
                   direct::triangle::detail::InterleavedFetch(code,registers);
        }
        return Decode(words,code) && direct::triangle::detail::Fetch(Code(code).subspan(skip),registers);
    }
    return false;
}

// The VS is still compiled by the verified renderer. Derive the PS
// interface from its native PARAM exports, never the VINTRP ordinal.
bool Outputs(DirectLink& link,Code vertex,bool& fetch) {
    const auto entries=direct::integer_detail::Entries(vertex,true);
    if(entries.empty() || vertex.back().format!=Format::Sopp || vertex.back().opcode!=1)return false;
    bool pos=false,done=false;
    U last_target=0;
    for(U k=0;k<vertex.size();++k) {
        const auto& i=vertex[k];
        if(i.format==Format::Sopp) {
            if(i.opcode==1 && k+1!=vertex.size())return false;
            if(i.opcode>=2 && i.opcode<=9) {
                if(i.lo&32768u)return false;
                last_target=std::max(last_target,i.pc+1+(i.lo&65535));
            }
        }
        if(i.format==Format::Sop1 && i.opcode==33)fetch=true;
        if(i.format!=Format::Exp)continue;
        const U dst=i.lo>>4&63,mask=i.lo&15;
        if(i.pc<last_target || !mask || (i.lo&0x03fff400u))return false;
        if(i.lo&2048) {
            if(done || dst>=32)return false;
            done=true;
        }
        if(dst==12) {
            if(pos || mask!=15)return false;
            pos=true;
        } else if(dst==13) {
            if(link.vertex_layer || mask!=4)return false;
            link.vertex_layer=true;
        } else if(dst>=32) {
            auto& v=link.io.varyings[dst-32];
            if(v.mask)return false;
            v={static_cast<std::uint8_t>(dst-32),static_cast<std::uint8_t>(mask)};
        } else return false;
    }
    if(!pos || !done)return false;
    const auto bits=link.vs_output_control;
    return link.vertex_layer ? (bits&(kLayer|kMisc))==(kLayer|kMisc) : !(bits&kLayer);
}

// Accept only the generated return declaration for the actual entry. No
// search for a matching field in another struct, argument or function body.
struct Tokens {
    Text text;
    void Space() {
        while(!text.empty() && (text.front()==' ' || text.front()=='\t' ||
              text.front()=='\r' || text.front()=='\n'))text.remove_prefix(1);
    }
    bool Take(Text value) {
        Space();
        if(!text.starts_with(value))return false;
        text.remove_prefix(value.size());
        return true;
    }
    Text Word() {
        Space();
        const auto start=text;
        while(!text.empty()) {
            const char c=text.front();
            if(!(c=='_' || (c>='a' && c<='z') || (c>='A' && c<='Z') ||
                 (c>='0' && c<='9' && start.size()!=text.size())))break;
            text.remove_prefix(1);
        }
        return start.substr(0,start.size()-text.size());
    }
};

bool Signature(const DirectLink& link,const MetalMslSource& shader) {
    Text entry=shader.entry_point;
    const Text src=shader.source;
    if(entry.empty() || entry.size()>128 || Tokens{entry}.Word()!=entry || src.empty() ||
       src.size()>(8u<<20))return false;
    const auto vertex=src.find("vertex ");
    if(vertex==Text::npos || (vertex && src[vertex-1]!='\n'))return false;
    const Text prefix=src.substr(0,vertex);
    if(prefix.find('\0')!=Text::npos || prefix.find("//")!=Text::npos ||
       prefix.find("/*")!=Text::npos || prefix.find('\\')!=Text::npos)return false;
    for(auto pos=prefix.find('#');pos!=Text::npos;pos=prefix.find('#',pos+1)) {
        const auto r=prefix.substr(pos);
        if(!r.starts_with("#include ") && !r.starts_with("#pragma "))return false;
    }
    Tokens header{src.substr(vertex+7)};
    const auto result=header.Word();
    const auto type=shader.entry_point+"_out";
    if(result!=type || header.Word()!=entry || !header.Take("("))return false;
    const auto marker="struct "+type;
    const auto begin=prefix.find(marker);
    if(begin==Text::npos || (begin && prefix[begin-1]!='\n') ||
       prefix.find(marker,begin+marker.size())!=Text::npos)return false;
    Tokens t{prefix.substr(begin+marker.size())};
    if(!t.Take("{"))return false;
    std::array<bool,32> seen{};
    bool pos=false,layer=false;
    for(U index=0;!t.Take("}");++index) {
        if(index>=34)return false;
        const auto kind=t.Word();
        if(t.Word().empty() || !t.Take("[["))return false;
        const auto attr=t.Word();
        if(attr=="position") {
            if(pos || kind!="float4" || (t.Take(",") && t.Word()!="invariant"))return false;
            pos=true;
        } else if(attr=="render_target_array_index") {
            if(layer || kind!="uint")return false;
            layer=true;
        } else if(attr=="user") {
            if(kind!="float4" || !t.Take("("))return false;
            auto name=t.Word();
            if(!name.starts_with("locn"))return false;
            name.remove_prefix(4);
            if(name.empty() || name.size()>2 || (name.size()>1 && name.front()=='0'))return false;
            U n{};
            const auto parsed=std::from_chars(name.data(),name.data()+name.size(),n);
            if(parsed.ec!=std::errc{} || parsed.ptr!=name.data()+name.size() ||
               n>=32 || seen[n] || !t.Take(")"))return false;
            seen[n]=true;
        } else return false;
        if(!t.Take("]]") || !t.Take(";"))return false;
    }
    if(!t.Take(";") || !pos || layer!=link.vertex_layer)return false;
    for(U p=0;p<32;++p)
        if(seen[p]!=bool(link.io.varyings[p].mask))return false;
    return true;
}
} // namespace

bool DirectPackedRgExports(Words words) {
    // The ordinary float4 return is zero initialized. Restrict the second
    // attachment to exactly one compressed RG export with no alpha source.
    // The full link and compiler separately prove kill paths and coverage.
    constexpr U rg=(62u<<26)|(5u<<10)|(1u<<4)|3u;
    constexpr U rgba=(62u<<26)|(3u<<10)|15u;
    constexpr U kill=(62u<<26)|(7u<<10)|(1u<<4);
    if(words.empty() || words.size()>kMaxMetalGraphicsShaderWords)return false;
    U count=0;
    for(U pc=0;pc<words.size();) {
        const auto i=direct::Decode(words,pc);
        if(!i)return false;
        pc+=i->words;
        if(i->format!=Format::Exp)continue;
        if(count>2 || i->lo!=(count==0?rg:count==1?rgba:kill))return false;
        if(pc>=words.size() || words[pc]!=(count==0?rgba:0xbf810000u))return false;
        ++count;
    }
    return count>=2;
}

// CB_TARGET_MASK can cover slots with no SPI export, or lanes that are
// absent in a float attachment. Only project a complete set of physical
// channels, with blending disabled and a matching declaration per slot.
std::optional<DirectColorMasks> DirectFloatTargets(const MetalGraphicsState& s) {
    static const bool enabled=[] {
        const auto* v=std::getenv("ARMGT_DIRECT_FLOAT_TARGETS");
        return v && !std::strcmp(v,"1");
    }();
    const auto& c=s.shaders;
    if(!enabled || c.color_control!=0xcc0010 || c.depth_shader_control!=0x10 ||
       c.z_export_format || ((c.aa_config&0x700007u) && !StaleAaWith1xRaster(s)) || s.stage_enable ||
       (s.primitive!=4 && s.primitive!=5))return {};
    const U mask=c.color_shader_mask,raw=s.color_target_mask,spi=s.color_export;
    if(raw!=0xf && raw!=0xff && raw!=0xffff)return {};
    if((mask&raw)!=mask)return {};
    if(!((spi==1 && mask==1) || (spi==4 && (mask==1 || mask==3 || mask==7)) ||
         (spi==0x44 && (mask==0xff || mask==0x71)) ||
         (spi==0x4444 && mask==0x1337)))return {};
    DirectColorMasks out{mask,mask,spi};
    for(U i=0;i<out.Count();++i) {
        const auto& rt=s.ColorTarget(i);
        const U channels=(mask>>(4*i))&15;
        if((c.blend_control[i]&(1u<<30)) || rt.view || (rt.attrib&0x1f000u) ||
           rt.info!=c.color_info[i])return {};
        if(!DirectFloatChannels(rt.info, channels))return {};
        out.float_info[i]=rt.info;
    }
    return out;
}

std::optional<DirectColorMasks> DirectColors(const MetalGraphicsState& s,bool allow_rg_zero_alpha,
                                             bool allow_depth_only) {
    const auto& c=s.shaders;
    const U mode=(c.color_control>>4)&7;
    if(!s.color_target_mask) {
        // The guest executes a real pixel shader and exports a packed
        // color, but the color buffer has no active attachment or writes.
        static const bool allow_stale_color = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_DEPTH_ONLY_STALE_COLOR");
            return v && !std::strcmp(v, "1");
        }();
        const bool active_depth_only = allow_stale_color && (s.depth.z_info & 3u) &&
                                       s.depth.control_written && !(s.depth.render_control & 1u) &&
                                       !s.stage_enable;
        if(!allow_depth_only || !(direct::IsGreaterDepthExport(c.z_export_format,c.depth_shader_control) ||
           direct::IsRasterDepthOnly(c.z_export_format,c.depth_shader_control,s.color_target_mask)) ||
           !s.Program(Stage::Ps).Address() || mode>1 || c.color_shader_mask!=15 || s.color_export!=4 ||
           (((s.color.info|c.color_info[0])&0x7cu) && !DirectEqaaState(s) && !SparseDepthTarget(s) &&
            !active_depth_only))return {};
        return DirectColorMasks{0,15,4};
    }
    if(mode!=1)return {};
    if(c.color_shader_mask!=15 && c.color_shader_mask!=0x3f)
        if(auto projected=DirectFloatTargets(s))return projected;
    const auto valid=[](U f){return f==4 || f==9;};
    DirectColorMasks out{s.color_target_mask,c.color_shader_mask,s.color_export};
    if(!valid(out.exports&15))return {};
    // CB_TARGET_MASK is often left enabled on unused slots. Both SPI and
    // the shader mask must confirm the absence of every secondary output.
    if(out.shader==15 && !(out.exports>>4))out.target&=15;
    if(out.target==7 && DirectUiPolygon(s))return out;
    if(out.target==0xf) {
        // A shader may always export MRT1 while CB_TARGET_MASK disables it.
        // Dual-source blending would make that second value observable.
        if(out.shader==0x3f && valid(out.exports>>4)) {
            const auto blend=c.blend_control[0];
            if((blend&(1u<<30)) && !(s.color.info&(1u<<16))) {
                const auto simple=[](U pair) {return (pair&31)<=10 && ((pair>>8)&31)<=10;};
                if(!simple(blend) || ((blend&(1u<<29)) && !simple(blend>>16)))return {};
            }
            out.shader&=15;
            out.exports&=15;
        }
        if(out.shader!=15 || out.exports>>4)return {};
        return out;
    }
    if(out.target==0xff && out.shader==0x3f) {
        // The programmed BA bits address no channels on unswizzled RG16F.
        // An alpha-dependent blend could still consume the missing value.
        const auto info=s.ColorTarget(1).info;
        if(((info>>2)&31)!=5 || ((info>>8)&7)!=7 || ((info>>11)&3) ||
           (c.color_info[1] && c.color_info[1]!=info))return {};
        const auto blend=c.blend_control[1];
        if((blend&(1u<<30)) && !(info&(1u<<16))) {
            const auto independent=[](U f){return f<=3 || f==8 || f==9;};
            if(!independent(blend&31) || !independent((blend>>8)&31)) {
                // Narrow RG11B10F + RG16F profile. The actual EXP pair is
                // checked before linkage and again on the PS compiler input.
                if(!allow_rg_zero_alpha || out.exports!=0x44 || c.color_control!=0xcc0010 ||
                   s.color.info!=0x42718 || c.color_info[0]!=s.color.info ||
                   info!=0x40714 || c.color_info[1]!=info ||
                   c.blend_control[0]!=kDirectRgBlend || blend!=kDirectRgBlend)return {};
                out.rg_zero_alpha=true;
            }
        }
        out.target=0x3f;
    }
    if(out.target!=0x3f || (out.shader&out.target)!=out.target || out.shader>>8 ||
       !valid(out.exports>>4))return {};
    return out;
}

std::optional<DirectLink> BuildDirectLink(
    const MetalShaderInputMemory& memory,const MetalGuestDraw& draw,
    Words vertex_gcn,Words pixel_gcn,DirectLinkCaps caps,std::string& error,
    std::vector<std::uint32_t>* failed_triplet_fetch) {
    auto reject=[&](const char* reason)->std::optional<DirectLink>{error=reason;return {};};
    const auto& s=draw.state;
    const auto colors=DirectColors(s,caps.allow_rg_zero_alpha,caps.allow_depth_only);
    const U samples=caps.allow_eqaa && (DirectEqaaDraw(draw) || DirectMsaa2HdrDraw(draw))?2:1;
    if(!colors || !Supported(draw,*colors,samples))return reject("Unsupported Direct graphics registers or color mask");
    if(s.shaders.z_export_format && !colors->DepthOnly() && !caps.allow_depth_export)
        return reject("Direct fragment depth export unavailable");
    std::vector<direct::Instruction> vertex,pixel,fetch;
    if(!Decode(vertex_gcn,vertex) || !Decode(pixel_gcn,pixel) ||
       pixel.back().format!=Format::Sopp || pixel.back().opcode!=1)
        return reject("Malformed Direct stage");
    if(colors->rg_zero_alpha && !DirectPackedRgExports(pixel_gcn))
        return reject("Unproved Direct RG16F source alpha");
    DirectLink link{};
    link.raster_samples=samples;
    link.rg_zero_alpha=colors->rg_zero_alpha;
    link.resources=Resources(s);
    link.extra_lds_bytes=((link.resources[3]>>8)&127)*512;
    const auto& c=s.shaders;
    link.vs_output_control=c.vs_output_control;
    bool calls_fetch=false;
    if(!Outputs(link,vertex,calls_fetch))return reject("Unsupported Direct vertex outputs");
    auto& io=link.io;
    io.input_ena=c.ps_input_ena;
    io.input_addr=c.ps_input_addr;
    io.num_interp=c.num_interp;
    io.baryc=c.barycentric_control;
    io.barycentrics=caps.barycentrics;
    io.allow_deferred_sample_width=true;
    io.assembly=DirectAssembly(s);
    io.samples=c.ps_input_ena==1?samples:1;
    io.fused_interpolation_only=(samples==2 || SingleSampleCenterUi(draw)) &&
                                c.aa_config==0x20c002 && c.ps_input_ena==1;
    link.raw_colors={s.color_target_mask,c.color_shader_mask,s.color_export};
    link.float_info=colors->float_info;
    io.target_mask=colors->target;
    io.shader_mask=colors->shader;
    io.spi_color_format=colors->exports;
    io.z_export_format=c.z_export_format;
    io.depth_shader_control=c.depth_shader_control;
    std::fill_n(io.targets.begin(),colors->Count(),direct::IoTarget::Float);
    U passthrough=0;
    for(U n=0;n<io.num_interp;++n) {
        const U ctl=c.ps_inputs[n];
        if(ctl&~0x4073fu)
            return reject("Unsupported Direct interpolation controls");
        if((ctl&kPassthrough)==kPassthrough)passthrough|=1u<<n;
        io.input_cntl[n]=ctl;
    }
    if(io.input_addr&kAncillary) {
        // Single sample, triangle primitive. The dynamic layer comes only
        // from the exact vertex output, never the render-target base slice.
        io.ancillary=2;
        if(link.vertex_layer && !caps.layer_input)return reject("Direct layer input unavailable");
        io.render_target_array_index=link.vertex_layer;
    }
    bool triplet=false;
    for(const auto& i:pixel) {
        if(i.format!=Format::Vintrp)continue;
        const U attr=i.lo>>10&63;
        if(attr>=io.num_interp)return reject("Invalid Direct pixel parameter");
        const U mode=c.ps_inputs[attr]&kPassthrough;
        if(mode==kPassthrough) {
            // CIK SPI_PS_INPUT_CNTL passes P0, P1 and P2 through unchanged.
            // With first-vertex provoking, a Metal flat input supplies P0.
            // Check every read against the original control, even after
            // lowering another component of the same attribute.
            if(s.primitive!=4 || i.opcode!=2 || (i.lo&255)!=2)
                return reject("Unsupported Direct passthrough interpolation");
            link.passthrough_p0|=1u<<attr;
            io.input_cntl[attr]&=~kOffset5;
        } else if(!mode && i.opcode==2)triplet=true;
    }
    if(link.passthrough_p0!=passthrough)
        return reject("Unproved Direct passthrough input");
    // MOV selector 2 is the untouched P0 coefficient. A second flat varying
    // preserves it per instance without recovering the other two endpoints.
    if(triplet && caps.native_first_vertex && (samples==1 || DirectMsaa2HdrDraw(draw)) && FirstVertexRaster(s)) {
        io.first_vertex_param=direct::FirstVertexParam(io,pixel);
        if(!io.first_vertex_param && !calls_fetch && ReplayEndpoints(draw)) {
            io.replay_endpoints=true;
            io.first_vertex_param=direct::FirstVertexParam(io,pixel);
            if(!io.first_vertex_param)io.replay_endpoints=false;
        }
        if(io.first_vertex_param)triplet=false;
    }
    if(triplet) {
        // The gather reads the three submitted vertices by primitive ID,
        // which does not depend on the sample count. Besides single-sample
        // targets, allow it on the 2x MSAA HDR scene (Home shore foam and car
        // materials, R494), never on EQAA. The interior sky varied run to
        // run (R487-R491) with and without it, so it is not a known cause.
        const bool gather_samples=samples==1 || (caps.allow_msaa_triplet && DirectMsaa2HdrDraw(draw));
        if(!gather_samples || !caps.allow_triplet || !caps.primitive_id)return reject("Direct triangle gather unavailable");
        if(!calls_fetch)return reject("Direct gather without fetch");
        if(const auto* reason=TriangleRestriction(draw))return reject(reason);
    }
    bool adjusted=false;
    if(calls_fetch && !CaptureFetch(memory,s,link,fetch,triplet,adjusted)) {
        if(triplet && adjusted)return reject("Direct gather adjusted fetch");
        return reject(link.fetch_words ? "Unverified Direct fetch body" : "Unverified Direct fetch header");
    }
    if(triplet) {
        io.triplet=direct::triangle::FindTriplet(Code(fetch).subspan(adjusted?2:0),vertex,pixel,io);
        if(!io.triplet) {
            // Preserve the exact fetch already decoded for this failed link;
            // rereading guest memory after the decline can observe another draw.
            if(failed_triplet_fetch && link.fetch_words<=link.fetch.size())
                failed_triplet_fetch->assign(link.fetch.begin(),link.fetch.begin()+link.fetch_words);
            return reject("Unproved Direct triangle dataflow");
        }
    }
    // Only a data-less export immediately after s_mov_b64 exec,0 on the
    // same path is a kill. The full compiler independently checks exits.
    for(U k=0;k<pixel.size();++k) {
        const auto& i=pixel[k];
        if(i.format!=Format::Exp || (i.lo&15))continue;
        if(!k || pixel[k-1].lo!=0xbefe0480u || i.pc!=pixel[k-1].pc+1)
            return reject("Unproved Direct null export");
        if(!io.null_exports_killed) {
            const auto targets=direct::integer_detail::Entries(pixel);
            if(targets.empty())return reject("Unknown Direct pixel control flow");
            for(const auto& exp:pixel)
                if(exp.format==Format::Exp && !(exp.lo&15) && targets[exp.pc])
                    return reject("Branch into Direct null export");
            io.null_exports_killed=true;
        }
    }
    const auto plan=direct::PlanIo(io,pixel);
    if(!plan) { error=plan.error;return {}; }
    if(plan.approximate || plan.output_mask!=colors->Outputs())
        return reject("Unsupported Direct stage linkage");
    return link;
}

bool VerifyDirectVertex(const DirectLink& link,const MetalMslSource& shader,std::string& error) {
    if(!link.io.first_vertex_param && Signature(link,shader))return true;
    error="Direct vertex signature does not match its native exports";
    return false;
}

bool MatchesDirectLink(const DirectLink& link,const MetalShaderInputMemory& memory,
                       const MetalGuestDraw& draw) {
    const auto& s=draw.state;
    const auto& c=s.shaders;
    const auto& io=link.io;
    const auto colors=DirectColors(s,link.rg_zero_alpha,!io.target_mask);
    if(!colors || colors->rg_zero_alpha!=link.rg_zero_alpha || colors->float_info!=link.float_info ||
       !Supported(draw,*colors,link.raster_samples) || io.assembly!=DirectAssembly(s) || link.resources!=Resources(s) ||
       link.raw_colors!=std::array{s.color_target_mask,c.color_shader_mask,s.color_export} ||
       link.vs_output_control!=c.vs_output_control ||
       io.samples!=(c.ps_input_ena==1?link.raster_samples:1) ||
       io.fused_interpolation_only!=((link.raster_samples==2 || SingleSampleCenterUi(draw)) &&
                                     c.aa_config==0x20c002 && c.ps_input_ena==1) ||
       io.z_export_format!=c.z_export_format || io.depth_shader_control!=c.depth_shader_control ||
       io.input_addr!=c.ps_input_addr || io.num_interp!=c.num_interp || io.baryc!=c.barycentric_control ||
       io.target_mask!=colors->target || io.spi_color_format!=colors->exports ||
       io.shader_mask!=colors->shader ||
       (io.first_vertex_param && (!FirstVertexRaster(s) || (link.raster_samples!=1 && !DirectMsaa2HdrDraw(draw)))) ||
       (io.replay_endpoints && (!io.first_vertex_param || !ReplayEndpoints(draw) || link.fetch_words)) ||
       (io.triplet && (TriangleRestriction(draw) || !link.fetch_words ||
                       (link.raster_samples!=1 && !DirectMsaa2HdrDraw(draw)))))return false;
    for(U i=0;i<io.targets.size();++i)
        if(io.targets[i]!=(i<colors->Count()?direct::IoTarget::Float:direct::IoTarget::Absent))return false;
    for(U n=0;n<io.num_interp;++n) {
        const U offset=(link.passthrough_p0&(1u<<n))?kOffset5:0;
        if((offset && (io.input_cntl[n]&kPassthrough)!=kFlat) ||
           (io.input_cntl[n]|offset)!=c.ps_inputs[n])return false;
    }
    if(!link.fetch_words)return true;
    if(link.fetch_words>link.fetch.size())return false;
    const auto base=FetchAddress(s.Program(Stage::Vs));
    if(io.triplet && std::equal(base_adds.begin(),base_adds.end(),link.fetch.begin()) && !ZeroFetchBases(s))
        return false;
    decltype(link.fetch) current;
    auto words=std::span(current).first(link.fetch_words);
    return ReadFetch(memory,base,words) &&
           std::equal(words.begin(),words.end(),link.fetch.begin());
}
// Probe only the layout consumed by the matched S_BUFFER_LOAD_DWORDs.
// Never return an address, descriptor or unrestricted guest word.
static std::optional<DirectPatchLayout> PatchLayoutWords(const MetalShaderInputMemory& memory,
        const MetalGraphicsState& s, Words hs, Words vs, bool authorize = false) {
    if (s.primitive!=9 || s.stage_enable!=0x45 || hs.size()<29 || vs.size()<6 ||
        hs[0]!=0xbeeb03ff || vs[0]!=0xbeeb03ff) return {};
    const U cp=(s.ls_hs_config>>8)&63, threads=(s.ls_hs_config>>14)&63;
    const bool quad=cp==4 && threads==1;
    const bool wide=cp==18 && threads==4;
    const bool compact=wide && hs[4]==0xc08a0318;
    // Twenty-point patches occur in two physical layouts. Select the
    // 32-byte LS form only via its distinct ten-entry profile below.
    const auto kernel = direct::IndexedMesh::Packed(s.ls_hs_config);
    if (kernel && (hs.size()!=kernel->hull_words || vs.size()!=(kernel->ShortRow()?990u:979u) ||
                   hs[4]!=0xc0880310 || s.Program(Stage::Vs).Resources1()!=0x32c0313 ||
                   s.Program(Stage::Hs).Resources1()!=(kernel->ShortRow()?0x2c030fu:0x2c030eu))) return {};
    const bool packed=(kernel || cp==19 || (cp==20 && s.ls_hs_config!=0x1140a) ||
                       s.ls_hs_config==0x1160b) && threads==4 &&
                      (hs[4]==0xc0880310 || (cp==20 && hs[4]==0xc0880314));
    U local_stride=quad?36u:compact?16u:24u;
    if (compact || packed) {
        if (hs[2]!=0xd2ba0000 || hs[3]!=0x04010006) return {};
        const U moves=compact?0xbe900307:0xbe940307;
        for(U i=0;i<4;i++) if(hs[i+5]!=moves+i*0x10001u)return {};
        if(compact) {
            constexpr std::array<U,7> prefix{0x084602f2,0xbe8c0406,0xbe8e0408,0xc2a40d03,0xbe8a0408,0xbe880406,0xc2030901};
            if(vs.size()<9 || hs[12]!=0xc2071100 || hs[13]!=0xc2051102 ||
               !std::ranges::equal(vs.subspan(2,7),prefix)) return {};
        } else if (((kernel && kernel->ShortRow()) || s.ls_hs_config==0x1140c || s.ls_hs_config==0x1160b) &&
                   (hs.size()==1244 || hs.size()==1223 || s.Program(Stage::Hs).Resources1()==0x2c030f)) {
            if ((hs.size()!=1223 && (hs.size()!=1244 || s.ls_hs_config!=0x1140c)) || vs.size()!=990 || hs[12]!=0xc2051500 || hs[13]!=0xc2031502 ||
                vs[2]!=0x087e02f2 || vs[3]!=0xc2040506 || vs[4]!=0xc2048503 ||
                vs[5]!=0xc2030501 || s.Program(Stage::Hs).Resources1()!=0x2c030f) return {};
        } else if(hs[12]!=0xc2051500 || hs[13]!=0xc2031502 ||
                  vs[2]!=0x087602f2 || vs[3]!=0xc2048506 || vs[4]!=0xc2040503 || vs[5]!=0xc2030501)return {};
    } else if (quad) {
        if(hs[2]!=0xd2900006 || hs[3]!=0x02210101 || hs[4]!=0xc2058500 || hs[28]!=0xc2030502 ||
           vs[2]!=0xc2040506 || vs[3]!=0xc2048503 || vs[4]!=0xc20d0501)return {};
    } else {
        // Match paired prologues, not individual loads from unrelated shaders.
        // These forms copy the unaligned user quartet to s[20:23].
        struct Profile {
            U points, lanes, table_load, layout_pc, stride;
            std::array<U,2> hull_loads;
            std::array<U,4> domain_prefix;
        };
        static constexpr Profile profiles[]{
            {18,4,0xc0880310,12,24,{0xc2051500,0xc2031502},{0x087e02f2,0xc2040506,0xc2048503,0xc2030501}},
            {16,4,0xc0880310,12,24,{0xc2051500,0xc2031502},{0x087e02f2,0xc2040506,0xc2048503,0xc2030501}},
            {8,3,0xc0880314,12,24,{0xc2071500,0xc2051502},{0x060c0300,0xc2280506,0xc2288503,0xc2290501}},
            {8,4,0xc0880310,12,24,{0xc2031500,0xc2051502},{0x088002f2,0xc22e0506,0xc22e8503,0xc22f0501}},
            {18,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501}},
            {18,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x08b402f2,0xc2040506,0xc2048503,0xc2020501}},
            {18,4,0xc0880314,12,24,{0xc2051500,0xc2031502},{0x087602f2,0xc2048506,0xc2040503,0xc2030501}},
            {22,4,0xc0880314,12,24,{0xc2051500,0xc2031502},{0x087602f2,0xc2048506,0xc2040503,0xc2030501}},
            {22,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501}},
            {18,4,0xc0880310,12,24,{0xc2051500,0xc2031502},{0x087602f2,0xc2048506,0xc2040503,0xc2030501}},
            {20,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501}},
            {20,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x06060300,0xc2120506,0xc2128503,0xc2130501}},
            {16,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x08b002f2,0xc2040506,0xc2048503,0xc2020501}},
        {22,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x08b002f2,0xc2040506,0xc2048503,0xc2020501}},
        {24,4,0xc0880314,9,32,{0xc2031500,0xc2051502},{0x08b002f2,0xc2040506,0xc2048503,0xc2020501}},
            {16,4,0xc0880310,10,32,{0xc2051500,0xc2031502},{0x06080300,0xc2040506,0xc2048503,0xc2030501}},
        {20,4,0xc0880310,10,32,{0xc2051500,0xc2031502},{0x06080300,0xc2040506,0xc2048503,0xc2030501}},
            {22,4,0xc0880310,10,32,{0xc2051500,0xc2031502},{0x06080300,0xc2040506,0xc2048503,0xc2030501}},
            {24,4,0xc0880310,10,32,{0xc2051500,0xc2031502},{0x06080300,0xc2040506,0xc2048503,0xc2030501}},
            {24,4,0xc0880310,10,32,{0xc2051500,0xc2031502},{0x089402f2,0xc2040506,0xc2048503,0xc2020501}},
        };
        // The narrow 18-point kernel also has a short-row register allocation.
        // Its domain prologue, HS register count and program lengths must agree.
        if (cp==18 && threads==4 && hs[4]==0xc0880310 &&
            (vs[2]==0x087e02f2 || hs.size()==1223 || s.Program(Stage::Hs).Resources1()==0x2c030f) &&
            (s.ls_hs_config!=0x1120d || vs[2]!=0x087e02f2 || vs.size()!=990 ||
             hs.size()!=1223 || s.Program(Stage::Hs).Resources1()!=0x2c030f)) return {};
        const auto profile=std::ranges::find_if(profiles,[&](const Profile& p) {
            return p.points==cp && p.lanes==threads && hs[4]==p.table_load &&
                   std::ranges::equal(hs.subspan(p.layout_pc,2),p.hull_loads) &&
                   std::ranges::equal(vs.subspan(2,4),p.domain_prefix);
        });
        if (profile==std::end(profiles) || hs[2]!=0xd2ba0000 || hs[3]!=0x04010006) return {};
        if (profile->layout_pc==12 && (hs[9]!=0xbf8c007f || hs[10]!=0xe0042000 ||
            hs[11]!=(threads==3?0x80040800u:0x80040300u))) return {};
        const bool extra_load=profile->layout_pc==10;
        if (extra_load && hs[5]!=0xc0d801ac) return {};
        for (U i=0;i<4;++i) if(hs[5+extra_load+i]!=0xbe940307u+0x10001u*i)return {};
        local_stride=profile->stride;
    }
    const auto& hull=s.Program(Stage::Hs);
    const auto& domain=s.Program(Stage::Vs);
    const U start=quad?4:7, domain_start=compact?6:4;
    if(((hull.Resources2()>>1)&31)<start+4 || ((domain.Resources2()>>1)&31)<domain_start+4)return {};
    const auto a=direct::DecodeBuffer(hull.UserData().subspan(start,4));
    const auto b=direct::DecodeBuffer(domain.UserData().subspan(domain_start,4));
    if (!a || !b || a->unbound || b->unbound || a->address!=b->address ||
        a->byte_length<12 || b->byte_length<28)return {};
    const auto& map=memory.map;
    const auto before=map.RendererWriteSequence();
    std::array<U,7> words{};
    const GuestMemoryRange range{a->address,sizeof(words)};
    if (map.RangeMayFileAlias(range.address,range.size) || !ReadFetch(memory,a->address,words) ||
        map.WrittenSince(before,range))return {};
    // Observation is weaker than validation: dispatch also requires the exact physical LDS layout.
    if(words[0]!=local_stride || !words[1] || words[1]>1024 || !words[6] || words[6]>32768 ||
       !words[2] || words[2]>256 || words[3]>65536 || ((words[1]|words[3]|words[6])&3))return {};
    const DirectPatchLayout layout{words[0],words[1],words[2],words[3],words[6]};
    if (authorize && direct::IndexedMesh::Find(s.ls_hs_config)) {
        const auto mesh=direct::IndexedMesh::ForDomain(s.ls_hs_config,vs);
        if (!mesh || !mesh->Paired(hs,vs,domain.Resources1()) ||
            (mesh->Extra() && hull.Resources1() !=
                ((mesh->config == 0x1100a || (mesh->config == 0x11609 && hs.size()==1255)) ? 0x2c0310u : 0x2c0311u))) return {};
        if (s.ls_hs_config == 0x1100b && (hs.size()!=1282 || vs.size()!=1197 ||
            hull.Resources1()!=0x2c0312 || domain.Resources1()!=0x32c0317)) return {};
        if (mesh->Eight() && (hs.size()!=1276 || vs.size()!=1039 ||
            hull.Resources1()!=0x2c030d || domain.Resources1()!=0x32c0318)) return {};
        if ((s.ls_hs_config==0xbf31140c || s.ls_hs_config==0xc001140c) &&
            (hs.size()!=1229 || vs.size()!=979 || hull.Resources1()!=0x2c030e ||
             domain.Resources1()!=0x32c0313)) return {};
        if (packed && (hs[4]!=0xc0880310 || hs[9]!=0xbf8c007f || hs[10]!=0xe0042000 ||
                       hs[11]!=0x80040300)) return {};
        if (compact || !mesh->Matches(layout) || words[4] != direct::QuadGroups::factor_bytes ||
            words[5] != mesh->InputBytes() + mesh->capacity * mesh->PatchBytes() ||
            words[5] + mesh->capacity * words[4] > 16384) return {};
    }
    if (authorize && s.ls_hs_config == direct::IndexedQuad::config &&
        (!compact || !direct::IndexedQuad::Matches(layout, s.ls_hs_config,
            direct::IndexedQuad::points, words[4], words[5]))) return {};
    return layout;
}

std::optional<DirectPatchLayout> InspectDirectPatchLayout(const MetalShaderInputMemory& memory,
        const MetalGraphicsState& s, Words hs, Words vs) {
    if (memory.HasReader()) return {};
    return PatchLayoutWords(memory, s, hs, vs);
}

std::optional<DirectPatchLayout> ReadDirectQuadLayout(const MetalShaderInputMemory& memory,
        const MetalGraphicsState& s, Words hs, Words vs) {
    if ((s.ls_hs_config != 0x4440 && s.ls_hs_config != direct::IndexedQuad::config &&
         !direct::IndexedMesh::Find(s.ls_hs_config)) ||
        s.tess_config != 0x4a) return {};
    return PatchLayoutWords(memory, s, hs, vs, true);
}

std::vector<U> DirectLocalFetchCode(const MetalShaderInputMemory& memory, const MetalGraphicsState& s,
                                    Words local, std::vector<U>* controls) {
    if (controls) controls->clear();
    // Only the canonical LS entry calling through s[0:1]. CaptureFetch
    // verifies a bounded coherent instruction stream, not descriptor data.
    if (s.primitive != 9 || s.stage_enable != 0x45 || local.size() < 4 ||
        local[0] != 0xbeeb03ffu || local[2] != 0xbe802100u || local.back() != 0xbf810000u)
        return {};
    DirectLink link{};
    std::vector<direct::Instruction> code;
    bool adjusted{};
    const auto& map = memory.map;
    const auto generation = map.MappingGeneration();
    const auto before = map.RendererWriteSequence();
    if (!CaptureFetch(memory, s, link, code, false, adjusted, Stage::Ls)) return {};
    // Only consecutive s_load_dwordx4 groups rooted at s[2:3]. Never
    // publish a partial table or any pointer, record count or payload.
    if (controls && (link.fetch_words == 6 || link.fetch_words == 10 || link.fetch_words == 14)) {
        const auto& ls = s.Program(Stage::Ls);
        const auto data = ls.UserData();
        const Address base = data[2] | (Address{data[3]} << 32);
        const U count = (link.fetch_words - 2) / 4;
        bool consecutive = true;
        for (U i = 0; i < count; ++i) consecutive &= link.fetch[4*i] == 0xc0820300u + 4*i;
        std::array<U,12> table{};
        const GuestMemoryRange range{base, 16u * count};
        const GuestMemoryRange program{FetchAddress(ls), 4u * link.fetch_words};
        if (consecutive && base && !(base & 3) && base < (Address{1} << 40) &&
            !map.RangeMayFileAlias(base, range.size) &&
            ReadFetch(memory, base, std::span(table).first(4*count)) &&
            !map.WrittenSince(before, range) && !map.WrittenSince(before, program) &&
            generation == map.MappingGeneration()) {
            std::vector<U> result;
            for (U i = 0; i < count; ++i) {
                const auto buffer = direct::DecodeBuffer(std::span(table).subspan(4*i,4));
                if (!buffer || buffer->unbound || !buffer->byte_length) break;
                result.push_back(table[4*i+3]);
            }
            if (result.size() == count) *controls = std::move(result);
        }
    }
    return {link.fetch.begin(), link.fetch.begin() + link.fetch_words};
}
} // namespace armgt::metal
