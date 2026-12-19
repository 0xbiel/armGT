#include <armgt/direct/air_vertex_fetch.hpp>
#include <armgt/direct/triangle_fetch.hpp>

#include <algorithm>

namespace armgt::direct::air::vertex {
namespace {
using U = std::uint32_t;
using Text = std::string;
using Registers = std::array<Text, 512>;
using Kind = ResourceKind;
constexpr U vg = 256;

struct Layout {
    std::array<U,4> bits{};
    U number{}, words{};
};

// CIK V# DATA_FORMAT / NUM_FORMAT. Sub-dword descriptors are accepted
// only for aligned, whole-dword records. The two packed types name the
// high component first, e.g. 2_10_10_10 has X in the lowest ten bits.
std::optional<Layout> Describe(U control, U count) {
    if ((control & 0xc7f80000u) || !count || count > 4) return {};
    const U fmt = control >> 15 & 15, number = control >> 12 & 7;
    Layout t{};
    t.number = number;
    switch (fmt) {
    case 1:  t.bits={8}; break;
    case 2:  t.bits={16}; break;
    case 3:  t.bits={8,8}; break;
    case 4:  t.bits={32}; break;
    case 5:  t.bits={16,16}; break;
    case 6:  t.bits={11,11,10}; break;
    case 9:  t.bits={10,10,10,2}; break;
    case 10: t.bits={8,8,8,8}; break;
    case 11: t.bits={32,32}; break;
    case 12: t.bits={16,16,16,16}; break;
    case 13: t.bits={32,32,32}; break;
    case 14: t.bits={32,32,32,32}; break;
    default: return {};
    }
    const U selectors = control & 0xfffu;
    // Sea Islands table 8.5. Narrow integer fields use X000, X001, or
    // XY01; the constant one has integer bits, unlike the scaled forms.
    const bool byte_tail = (number == 4 || number == 5) &&
                           ((fmt == 1 && (selectors == 0x204 || selectors == 0x004)) ||
                            (fmt == 3 && selectors == 0x22c));
    const bool byte_integer = byte_tail || (fmt == 10 && (number == 4 || number == 5) && selectors == 0xfac);
    const bool padded = byte_tail || (fmt == 1 && (number == 0 || number == 2) && selectors == 0x204) ||
                        (fmt == 4 && number == 7 && selectors == 0x204) ||
                        (fmt == 5 && (number == 2 || number == 7) && selectors == 0x22c) ||
                        (fmt == 6 && number == 7 && selectors == 0x3ac) ||
                        (fmt == 11 && number == 7 && selectors == 0x22c) ||
                        (fmt == 13 && number == 7 && selectors == 0x3ac);
    if (fmt == 6 || t.bits[0] == 32) {
        if (number != 7) return {};
    } else if (!byte_integer && number != 0 && number != 1 && number != 2 &&
               !(number == 7 && t.bits[0] == 16)) return {};
    for (U c = 0; c < count; ++c) {
        const U selector = control >> (3*c) & 7;
        if (padded && selector <= 1) continue;
        if (selector < 4 || !t.bits[selector - 4]) return {};
    }
    U total = 0;
    for (U width : t.bits) total += width;
    t.words = (total + 31) / 32;
    return t;
}

// Only a leading XY or XYZ with the same bit widths and selectors is
// interchangeable. The CPU still validates the live descriptor's full
// record. Use this also for emission so accepted aliases load exactly the
// same words, even when the source carries additional unused components.
constexpr U FetchControl(U control, U count) {
    constexpr U half2 = 0x2002f22c, half4 = 0x20067fac;
    constexpr U float2 = 0x2005f22c, float3 = 0x2006f3ac, float4 = 0x20077fac;
    if (count == 2 && control == half4) return half2;
    if (count == 2 && (control == float3 || control == float4)) return float2;
    if (count == 3 && control == float4) return float3;
    return control;
}

Text Num(U value) { return std::to_string(value); }

Text Parameter(Builder& b, U field, U slot) {
    const auto ptr = b.Assign("getelementptr inbounds %struct.DirectParameters, "
        "%struct.DirectParameters addrspace(2)* %args, i32 0, i32 "+Num(field)+", i32 "+Num(slot));
    return b.Assign("load i32, i32 addrspace(2)* "+ptr+", align 4");
}

// Do not form any device pointer on the failing branch. Only a complete
// aligned record can be read, and all bytes come from the resolved range.
constexpr std::string_view kReadWord = R"AIR(define internal i32 @armgt_vertex_word(i32 addrspace(1)* nocapture readonly %base, i32 %index, i1 %valid) alwaysinline argmemonly nounwind readonly willreturn {
entry:
  br i1 %valid, label %read, label %done
read:
  %offset = zext i32 %index to i64
  %ptr = getelementptr inbounds i32, i32 addrspace(1)* %base, i64 %offset
  %v = load i32, i32 addrspace(1)* %ptr, align 4
  br label %done
done:
  %result = phi i32 [ 0, %entry ], [ %v, %read ]
  ret i32 %result
})AIR";

std::array<Text,4> Raw(Builder& b, U slot, U width, const Text& index, Text& ok) {
    const auto bytes = Parameter(b, 1, slot);
    const auto stride = Parameter(b, 2, slot);
    b.Declare("declare i32 @air.mul_hi.u.i32(i32, i32)");
    b.Declare(kReadWord);
    const auto hi = b.Assign("call i32 @air.mul_hi.u.i32(i32 "+index+", i32 "+stride+") nounwind readnone willreturn");
    const auto row = b.Assign("mul i32 "+index+", "+stride);
    const auto low = b.Assign("and i32 "+stride+", 3");
    const auto bad = b.Assign("or i32 "+low+", "+hi);
    const auto aligned = b.Assign("icmp eq i32 "+bad+", 0");
    const auto size = Num(width * 4);
    // Stride zero means byte-sized NUM_RECORDS and the same base for
    // every vertex. These formatted loads have zero offset and no swizzle.
    auto layout = aligned;
    if (width > 1) {
        const auto wide = b.Assign("icmp uge i32 "+stride+", "+size);
        const auto constant = b.Assign("icmp eq i32 "+stride+", 0");
        const auto range = b.Assign("or i1 "+wide+", "+constant);
        layout = b.Assign("and i1 "+aligned+", "+range);
    }
    const auto fits = b.Assign("icmp uge i32 "+bytes+", "+size);
    const auto last = b.Assign("sub i32 "+bytes+", "+size);
    const auto valid = b.Assign("icmp ule i32 "+row+", "+last);
    const auto mapped = b.Assign("and i1 "+valid+", "+fits);
    ok = b.Assign("and i1 "+layout+", "+mapped);
    const auto first = b.Assign("lshr i32 "+row+", 2");
    std::array<Text,4> result{};
    for (U i=0;i<width;++i) {
        const auto offset = i ? b.Assign("add i32 "+first+", "+Num(i)) : first;
        result[i] = b.Assign("call i32 @armgt_vertex_word(i32 addrspace(1)* %mem"+Num(slot)+
                             ", i32 "+offset+", i1 "+ok+")");
    }
    return result;
}

Text Component(Builder& b,const Layout& t,U lane,const std::array<Text,4>& words) {
    U shift = 0;
    for (U i=0;i<lane;++i) shift += t.bits[i];
    const U width = t.bits[lane];
    Text x = words[shift/32];
    shift %= 32;
    if (width == 32) return x;
    if (shift) x = b.Assign("lshr i32 "+x+", "+Num(shift));
    if (t.number == 4 || t.number == 5) {
        const auto byte = b.Assign("trunc i32 "+x+" to i8");
        return b.Assign(Text(t.number == 4 ? "zext" : "sext")+" i8 "+byte+" to i32");
    }
    Text value;
    if (t.number == 7) {
        // Unsigned 11/10-bit floats share binary16's exponent. Reposition
        // the significand before the half conversion, retaining subnormals.
        if (width != 16) {
            x = b.Assign("and i32 "+x+", "+Num((1u << width) - 1));
            x = b.Assign("shl i32 "+x+", "+Num(15-width));
        }
        const auto narrow = b.Assign("trunc i32 "+x+" to i16");
        const auto half = b.Assign("bitcast i16 "+narrow+" to half");
        value = b.Assign("fpext half "+half+" to float");
    } else {
        const bool snorm = t.number == 1;
        const U max = (1u << (width - unsigned(snorm))) - 1;
        if (snorm) {
            x = b.Assign("shl i32 "+x+", "+Num(32-width));
            x = b.Assign("ashr i32 "+x+", "+Num(32-width));
            const auto clip = b.Assign("icmp slt i32 "+x+", -"+Num(max));
            x = b.Assign("select i1 "+clip+", i32 -"+Num(max)+", i32 "+x);
        } else {
            x = b.Assign("and i32 "+x+", "+Num(max));
        }
        value = b.Assign(Text(snorm ? "sitofp" : "uitofp")+" i32 "+x+" to float");
        if (t.number != 2 && max != 1) value = b.Assign("fdiv float "+value+", "+Num(max)+".0");
    }
    return b.Assign("bitcast float "+value+" to i32");
}

bool Load(Builder& b, U slot, U control, U dst, U count, U address, Registers& regs) {
    control = FetchControl(control, count);
    const auto t = Describe(control, count);
    if (!t || !slot || slot >= kBufferSlots || dst > vg-count || address >= vg ||
        regs[vg+address].empty()) return false;
    Text ok;
    const auto words = Raw(b, slot, t->words, regs[vg+address], ok);
    for (U i=0;i<count;++i) {
        const U selector = control >> (3*i) & 7;
        if (!selector) regs[vg+dst+i] = "0";
        else if (selector == 1) {
            // An out-of-bounds buffer load yields zero on all channels.
            const U one = (t->number == 4 || t->number == 5) ? 1u : 0x3f800000u;
            regs[vg+dst+i] = b.Assign("select i1 "+ok+", i32 "+Num(one)+", i32 0");
        } else regs[vg+dst+i] = Component(b,*t,selector-4,words);
    }
    return true;
}

struct ParsedFetch {
    std::vector<Instruction> code;
    triangle::detail::Registers checked{};
    bool adjust{}, interleaved{};
};

const char* ParseFetch(std::span<const U> words, ParsedFetch& parsed) {
    if (words.size()<6 || words.size()>80) return "Invalid vertex fetch state";
    constexpr std::array<U,2> adjust{(37u<<25)|8u,(37u<<25)|(3u<<17)|(3u<<9)|9u};
    if (std::equal(adjust.begin(),adjust.end(),words.begin())) {
        parsed.adjust=true;
        words=words.subspan(2);
    }
    auto& code = parsed.code;
    for (U pc=0;pc<words.size();) {
        const auto ins=Decode(words,pc);
        if (!ins || !ins->words) return "Malformed vertex fetch";
        code.push_back(*ins);
        pc+=ins->words;
    }
    auto& checked = parsed.checked;
    parsed.interleaved = !parsed.adjust && triangle::detail::InterleavedFetch(code,checked,3);
    if (!parsed.interleaved && !triangle::detail::Fetch(code,checked))
        return "Unverified vertex fetch instruction sequence";
    return nullptr;
}

} // namespace

std::uint64_t FetchDescriptorSlots(std::span<const U> words) {
    ParsedFetch parsed;
    if (ParseFetch(words,parsed)) return 0;
    std::uint64_t slots{};
    for (const auto& reg : parsed.checked)
        if (reg.form == triangle::detail::Form::Fetched) slots |= std::uint64_t{1} << (reg.offset / 4);
    return slots;
}

std::optional<VertexFetchPlan> PlanFetch(const VertexFetchState& state, unsigned users,
    unsigned vgprs, unsigned sgprs, unsigned first_slot, std::string& error) {
    auto reject = [&](const char* reason) -> std::optional<VertexFetchPlan> { error=reason; return {}; };
    auto words = state.words;
    if (!state.control || words.size()<6 || words.size()>80 || users<4 || users>16 ||
        users>sgprs || sgprs>104 || !vgprs || vgprs>vg || !first_slot || first_slot>=kBufferSlots)
        return reject("Invalid vertex fetch state");
    ParsedFetch parsed;
    if (const auto* reason = ParseFetch(words,parsed)) return reject(reason);
    if (parsed.adjust && (users<10 || vgprs<4)) return reject("Missing vertex base inputs");
    VertexFetchPlan plan;
    plan.adjust=parsed.adjust;
    const auto& [code,checked,adjust,interleaved] = parsed;
    const U count = static_cast<U>(interleaved ? (code.size()-2)/3 : (code.size()-3)/2);
    if (count > kBufferSlots-first_slot) return reject("Too many vertex fetch bindings");
    for (U i=0;i<count;++i) {
        const U dst=code[interleaved ? 3*i : i].lo>>15&127;
        if (dst<users || dst+4>sgprs) return reject("Vertex fetch descriptor overlaps live user data");
    }
    plan.attributes.reserve(count);
    plan.bindings.reserve(count);
    for (U i=0;i<count;++i) {
        const auto& ins=code[interleaved ? 3*i+2 : count+1+i];
        const U dst=ins.hi>>8&255, lanes=ins.opcode+1u;
        const U sgpr=(ins.hi>>16&31)*4, dword=checked[dst].offset, slot=first_slot+i;
        if (dst+lanes>vgprs) return reject("Invalid vertex fetch destination");
        const auto control=state.control(2,dword);
        if (!control) return reject("Unresolved vertex descriptor format");
        const bool empty=state.empty_fetch && !*control;
        const auto t=Describe(empty?0x20077facu:*control,lanes);
        if (!t) {
            error = "Unsupported vertex descriptor format " + Num((*control >> 15) & 15) + "/" +
                    Num((*control >> 12) & 7) + " selectors=" + Num(*control & 4095) + " lanes=" + Num(lanes);
            return {};
        }
        Resource r{Kind::Buffer,4};
        for (U j=0;j<4;++j) r.words[j]={WordSource::RootWord,dword+j,2};
        r.min_bytes=empty?0:t->words*4;
        r.dynamic=r.formatted=true;
        plan.bindings.push_back({r,slot,{}});
        plan.attributes.push_back({dst,lanes,sgpr,2,dword,*control,slot});
    }
    return plan;
}

namespace {
bool MatchesBuffer(U control,const ResolvedResource& x,U width) noexcept {
    if (!x.slot || x.slot>=kBufferSlots || x.provenance.kind!=Kind::Buffer ||
        !x.provenance.formatted || x.provenance.word_count!=4 || x.word_count!=4 ||
        x.words[3]!=control || !x.buffer || x.dummy || x.buffer->unbound) return false;
    const auto b=DecodeBuffer(x.Words());
    return b && !b->unbound && b->address==x.address && b->address==x.buffer->address &&
        b->byte_length==x.byte_length && b->byte_length==x.buffer->byte_length &&
        b->stride==x.buffer->stride && b->num_records==x.buffer->num_records &&
        b->address<kBindingAddressLimit && b->byte_length<=kBindingAddressLimit-b->address &&
        b->num_records && b->byte_length>=width && !(b->stride%4) &&
        (!b->stride || b->stride>=width);
}
} // namespace

bool MatchesFormatted(U control,const ResolvedResource& x) noexcept {
    const auto layout=Describe(control,1);
    return layout && MatchesBuffer(control,x,layout->words*4);
}

bool MatchesExplicitFloat4(U control,const ResolvedResource& x,U width) noexcept {
    return ExplicitFloat4Control(control) && width && width<=16 && MatchesBuffer(control,x,width);
}

bool EmptyFetch(const ResolvedResource& x) noexcept {
    return x.provenance.kind==Kind::Buffer && x.word_count==4 &&
        x.provenance.word_count==4 && x.dummy && x.buffer && x.buffer->unbound &&
        !x.address && !x.byte_length && !x.buffer->address && !x.buffer->stride &&
        !x.buffer->num_records && !x.buffer->byte_length &&
        std::all_of(x.Words().begin(),x.Words().end(),[](U word){return word==0;});
}

bool MatchesFetchControl(const VertexAttribute& a,const ResolvedResource& x) noexcept {
    if (!a.control) return EmptyFetch(x);
    const U live=x.words[3];
    return !x.dummy && x.buffer && Describe(a.control,a.count) && Describe(live,a.count) &&
           (live==a.control || (x.buffer->stride &&
              FetchControl(live,a.count)==FetchControl(a.control,a.count)));
}

bool MatchesFetch(const VertexFetchPlan& plan,std::span<const ResolvedResource> resources) noexcept {
    if (resources.empty() || resources.size()!=plan.attributes.size() ||
        resources.size()!=plan.bindings.size()) return false;
    for (std::size_t i=0;i<resources.size();++i) {
        const auto& x=resources[i];
        const auto& a=plan.attributes[i];
        const auto& b=plan.bindings[i];
        if (x.slot!=a.slot || b.slot!=a.slot || !x.provenance.formatted ||
            x.provenance.words!=b.resource.words || !MatchesFetchControl(a,x)) return false;
        if (a.control ? !MatchesFormatted(x.words[3],x)
                      : (b.resource.min_bytes || x.provenance.min_bytes)) return false;
    }
    return true;
}

bool EmitFetch(Builder& out,const VertexFetchPlan& plan,Registers& regs,std::string& error) {
    if (plan.adjust) {
        if (regs[8].empty() || regs[9].empty() || regs[vg].empty() || regs[vg+3].empty()) {
            error="Missing vertex base registers";
            return false;
        }
        regs[vg]=out.Assign("add i32 "+regs[vg]+", "+regs[8]);
        const auto instance=regs[vg+3];
        regs[vg+3]=out.Assign("add i32 "+instance+", "+regs[9]);
        // The second V_ADD_I32 overwrites VCC with its unsigned carry.
        const auto carry=out.Assign("icmp ult i32 "+regs[vg+3]+", "+instance);
        regs[106]=regs[107]=out.Assign("sext i1 "+carry+" to i32");
    }
    for (const auto& a:plan.attributes) {
        // An exact empty V# receives zero logical bytes, so Raw cannot
        // issue a load or form an out-of-range address. A real zeroed
        // buffer is still bound for Metal's argument validation.
        if (!Load(out,a.slot,a.control?a.control:0x20077facu,a.destination,a.count,0,regs)) {
            error="Invalid vertex fetch load";
            return false;
        }
    }
    return !plan.attributes.empty();
}

bool EmitFormatted(Builder& out,const Instruction& ins,U slot,U control,
                   Registers& regs,std::string& error) {
    if (ins.format!=Format::Mubuf || ins.words!=2 || ins.opcode>3 ||
        ins.lo!=(0xe0002000u | (U{ins.opcode}<<18)) || (ins.hi&0xffe00000u)!=0x80000000u ||
        ((ins.hi>>16)&31)>25 ||
        !Load(out,slot,control,ins.hi>>8&255,ins.opcode+1u,ins.hi&255,regs)) {
        error="Unsupported formatted vertex load";
        return false;
    }
    return true;
}

} // namespace armgt::direct::air::vertex
