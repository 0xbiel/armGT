#include <armgt/direct/air_buffer.hpp>

#include <charconv>
#include <cstdint>
#include <limits>

namespace armgt::direct::air {
namespace {

// The device argument is uint*, with four-byte alignment. Only materialize
// pointers inside the corresponding live lane. All address arithmetic before
// that guard is wrapping i32 with explicit unsigned overflow tests.
constexpr std::string_view kMulHi = "declare i32 @air.mul_hi.u.i32(i32, i32)";
constexpr std::string_view kLoad = R"AIR(define internal <4 x i32> @armgt_load_dw(i32 addrspace(1)* nocapture readonly %p, i32 %bytes, i32 %stride, i32 %idx, i32 %voff, i32 %soff, i32 %imm, i32 %lanes, i1 %indexed) local_unnamed_addr alwaysinline argmemonly nounwind readonly willreturn {
entry:
  %high = call i32 @air.mul_hi.u.i32(i32 %idx, i32 %stride) nounwind readnone willreturn
  %row = mul i32 %idx, %stride
  %off = add i32 %voff, %imm
  %base = add i32 %row, %soff
  %pos = add i32 %base, %off
  %high.ok = icmp eq i32 %high, 0
  %off.ok = icmp uge i32 %off, %imm
  %base.ok = icmp uge i32 %base, %row
  %pos.ok = icmp uge i32 %pos, %base
  %left.ok = and i1 %high.ok, %off.ok
  %right.ok = and i1 %base.ok, %pos.ok
  %address.ok = and i1 %left.ok, %right.ok
  %first = lshr i32 %pos, 2
  %words = lshr i32 %bytes, 2
  %mapped = icmp ult i32 %first, %words
  %nonzero = icmp ne i32 %stride, 0
  %bounded = and i1 %indexed, %nonzero
  %limit = select i1 %bounded, i32 %stride, i32 -1
  %within = icmp ult i32 %off, %limit
  %bounds.ok = and i1 %mapped, %within
  %valid = and i1 %address.ok, %bounds.ok
  br i1 %valid, label %x, label %exit
x:
  %remaining = sub i32 %words, %first
  %room = sub i32 %limit, %off
  %last = sub i32 %room, 1
  %extra = lshr i32 %last, 2
  %record = add i32 %extra, 1
  %a = icmp ult i32 %remaining, %record
  %available = select i1 %a, i32 %remaining, i32 %record
  %b = icmp ult i32 %available, %lanes
  %count = select i1 %b, i32 %available, i32 %lanes
  %word = zext i32 %first to i64
  %px = getelementptr inbounds i32, i32 addrspace(1)* %p, i64 %word
  %is4 = icmp eq i32 %count, 4
  br i1 %is4, label %v4, label %not4
v4:
  %pv4 = bitcast i32 addrspace(1)* %px to <4 x i32> addrspace(1)*
  %r4 = load <4 x i32>, <4 x i32> addrspace(1)* %pv4, align 4
  br label %exit
not4:
  %is2 = icmp eq i32 %count, 2
  br i1 %is2, label %v2, label %x1
v2:
  %pv2 = bitcast i32 addrspace(1)* %px to <2 x i32> addrspace(1)*
  %q2 = load <2 x i32>, <2 x i32> addrspace(1)* %pv2, align 4
  %r2v = shufflevector <2 x i32> %q2, <2 x i32> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  br label %exit
x1:
  %vx = load i32, i32 addrspace(1)* %px, align 4
  %r0 = insertelement <4 x i32> zeroinitializer, i32 %vx, i32 0
  %has.y = icmp ugt i32 %count, 1
  br i1 %has.y, label %y, label %exit
y:
  %py = getelementptr inbounds i32, i32 addrspace(1)* %px, i64 1
  %vy = load i32, i32 addrspace(1)* %py, align 4
  %r1 = insertelement <4 x i32> %r0, i32 %vy, i32 1
  %has.z = icmp ugt i32 %count, 2
  br i1 %has.z, label %z, label %exit
z:
  %pz = getelementptr inbounds i32, i32 addrspace(1)* %px, i64 2
  %vz = load i32, i32 addrspace(1)* %pz, align 4
  %r2 = insertelement <4 x i32> %r1, i32 %vz, i32 2
  br label %exit
exit:
  %result = phi <4 x i32> [ zeroinitializer, %entry ], [ %r4, %v4 ], [ %r2v, %v2 ], [ %r0, %x1 ], [ %r1, %y ], [ %r2, %z ]
  ret <4 x i32> %result
})AIR";

constexpr bool Digit(char c) noexcept { return c >= '0' && c <= '9'; }

bool Name(std::string_view s) noexcept {
    if (s.size() < 2 || s.front() != '%') return false;
    s.remove_prefix(1);
    const bool numeric = Digit(s.front());
    for (char c : s) {
        if (Digit(c)) continue;
        if (numeric || !((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                         c == '.' || c == '_' || c == '$' || c == '-')) return false;
    }
    return true;
}

bool Integer(std::string_view s) noexcept {
    if (s.empty()) return false;
    if (s.front() == '%') return Name(s);
    std::int64_t value = 0;
    const auto end = s.data() + s.size();
    const auto parse = std::from_chars(s.data(), end, value, 10);
    return parse.ec == std::errc{} && parse.ptr == end &&
           value >= std::numeric_limits<std::int32_t>::min() &&
           value <= std::numeric_limits<std::uint32_t>::max();
}
} // namespace

std::optional<std::array<std::string, 4>> BuildBuffer(
    Builder& out, const Instruction& ins, const ResourceUse& use, std::string_view pointer,
    std::string_view byte_length, std::string_view stride, std::string_view index,
    std::string_view vector_offset, std::string_view scalar_offset) {
    const auto load = DecodeBufferLoad(ins, use);
    if (!load || !Name(pointer) || !Integer(byte_length) || !Integer(stride) ||
        (load->indexed && !Integer(index)) || (load->offset && !Integer(vector_offset)) ||
        (use.offset_sgpr != kNoSgpr && !Integer(scalar_offset))) return std::nullopt;

    const auto immediate = ins.lo & 4095u;
    std::string call = "call <4 x i32> @armgt_load_dw(i32 addrspace(1)* ";
    call.reserve(176);
    call.append(pointer);
    auto word = [&](std::string_view operand) { call.append(", i32 ").append(operand); };
    word(byte_length);
    word(stride);
    word(load->indexed ? index : "0");
    word(load->offset ? vector_offset : "0");
    if (use.offset_sgpr != kNoSgpr) word(scalar_offset);
    else word(std::to_string(use.offset_bytes - immediate));
    word(std::to_string(immediate));
    word(std::to_string(load->lanes));
    call += load->indexed ? ", i1 true)" : ", i1 false)";

    out.Declare(kMulHi);
    out.Declare(kLoad);
    const auto packed = out.Assign(call);
    std::array<std::string, 4> result{};
    for (std::size_t k = 0; k < load->lanes; ++k) {
        result[k] = out.Assign("extractelement <4 x i32> " + packed + ", i32 " + std::to_string(k));
    }
    return result;
}

} // namespace armgt::direct::air
