#include "armgt/srt_walker_arm64.hpp"
#include "gcn_compile_memory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <queue>
#include <unordered_map>
#include <vector>

#include <boost/container/flat_map.hpp>
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <sys/mman.h>

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/read_capture.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/opcodes.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/passes/srt.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/reg.h"
#include "shader_recompiler/ir/srt_gvn_table.h"
#include "shader_recompiler/ir/value.h"

namespace armgt {

enum class SrtOpKind : std::uint8_t {
    PushImm32 = 1,
    LoadFlat32 = 2,      // push flat_dst[arg0]
    IAdd32 = 3,
    ISub32 = 4,
    IMul32 = 5,
    Shl32 = 6,
    Shr32 = 7,
    BitAnd32 = 8,
    BitOr32 = 9,
    BitXor32 = 10,
    BitNot32 = 11,
    UMin32 = 12,
    UMax32 = 13,
    BitFieldUExtract = 14, // stack: val, offset, count -> extracted
    PushPtrImm = 20,       // push_ptr(read64(cur_ptr + arg0*4) & 0xFFFFFFFFFFFF)
    PushPtrDyn = 21,       // off = pop32(); push_ptr(read64(cur_ptr + (off<<2)) & 0xFFFFFFFFFFFF)
    PopPtr = 22,
    CopyLeafImm = 23,      // flat_dst[arg1] = read32(cur_ptr + arg0*4); flat_src[arg1] = addr
    CopyLeafDyn = 24,      // off = pop32(); flat_dst[arg1] = read32(cur_ptr + (off<<2)); flat_src[arg1] = addr
    CopyBufferDword = 25,  // Pop a V# and offset, then read a bounded scalar dword.
    PushBufferPtr = 26,    // Read two bounded dwords as a nested pointer.
};

struct SrtOp {
    SrtOp() = default;
    SrtOp(SrtOpKind kind, std::uint16_t dst = 0, std::uint32_t imm = 0) noexcept
        : kind(kind), dst_dw(dst), imm(imm) {}

    SrtOpKind kind{};
    std::uint8_t following_copy_words = 0;
    std::uint16_t dst_dw = 0;
    std::uint32_t imm = 0;
};

struct SrtBytecodeProgram {
    std::vector<SrtOp> ops;
    std::size_t flat_dwords{};
    std::uint64_t ops_hash{};
    std::uint16_t input_reg_mask{};

    struct TableRead {
        std::uint32_t src;
        std::uint16_t root;
        std::uint16_t dest;
        std::uint16_t count;
        std::uint16_t following{};
        std::uint32_t first_src{};
        std::uint32_t span{};
    };
    std::vector<TableRead> tables;

    // Straight-line walks whose only reads use immediate offsets into a
    // top-level table can be reduced to ordered spans. Require each span to
    // initialize the next part of the output, including every tail word.
    void PrepareTables() noexcept try {
        constexpr std::size_t n = SrtLayout::kUserDataDwords;
        std::uint32_t root = n;
        std::size_t dest = n;
        std::vector<TableRead> plan;
        for (std::size_t pc = 0; pc < ops.size(); ++pc) {
            const auto& op = ops[pc];
            switch (op.kind) {
            case SrtOpKind::PushPtrImm:
                if (root != n || op.imm > n - 2) return;
                root = op.imm;
                break;
            case SrtOpKind::PopPtr:
                if (root == n) return;
                root = n;
                break;
            case SrtOpKind::CopyLeafImm: {
                if (root == n || op.dst_dw != dest || dest >= flat_dwords) return;
                const auto first = pc;
                while (ops[pc].following_copy_words) pc += ops[pc].following_copy_words;
                const auto count = pc - first + 1;
                plan.push_back({op.imm, static_cast<std::uint16_t>(root), op.dst_dw,
                                static_cast<std::uint16_t>(count)});
                dest += count;
                break;
            }
            default:
                return;
            }
        }
        if (root != n || dest != flat_dwords) return;
        // After the first read, one validated page may cover the other
        // scattered fields of this table. Never fetch the gaps between them.
        for (std::size_t i = 0, end; i < plan.size(); i = end) {
            end = i + 1;
            auto& first = plan[i];
            std::uint32_t low = first.src;
            std::uint64_t high = std::uint64_t{low} + first.count;
            while (end < plan.size() && plan[end].root == first.root) {
                low = std::min(low, plan[end].src);
                high = std::max(high, std::uint64_t{plan[end].src} + plan[end].count);
                ++end;
            }
            // Amortize the page check over at least four more fields.
            if (end - i >= 5 && end - i <= UINT16_MAX && high - low <= UINT32_MAX) {
                first.following = static_cast<std::uint16_t>(end - i - 1);
                first.first_src = low;
                first.span = static_cast<std::uint32_t>(high - low);
            }
        }
        tables = std::move(plan);
    } catch (const std::bad_alloc&) {
        // A missing plan just uses the original program.
    }

    void Finalize() noexcept {
        // Use the padding byte in each instruction to skip consecutive descriptor
        // words. Longer runs chain skips and still issue a single guest read.
        for (std::size_t end = ops.size(); end > 1; --end) {
            auto& prev = ops[end - 2];
            const auto& next = ops[end - 1];
            if (prev.kind == SrtOpKind::CopyLeafImm && next.kind == SrtOpKind::CopyLeafImm &&
                next.imm == std::uint64_t{prev.imm} + 1 && next.dst_dw == prev.dst_dw + 1 &&
                next.dst_dw < flat_dwords) {
                prev.following_copy_words = static_cast<std::uint8_t>(
                    std::min<unsigned>(UINT8_MAX, 1u + next.following_copy_words));
            }
        }

        std::uint64_t h = 0xcbf29ce484222325ull ^ flat_dwords;
        h *= 0x100000001b3ull;
        std::uint16_t mask = 0;
        std::size_t ptr_depth = 0;
        for (const auto& op : ops) {
            const std::uint64_t packed =
                static_cast<std::uint64_t>(op.kind) |
                (static_cast<std::uint64_t>(op.dst_dw) << 8) |
                (static_cast<std::uint64_t>(op.imm) << 24);
            h ^= packed;
            h *= 0x100000001b3ull;
            switch (op.kind) {
            case SrtOpKind::LoadFlat32:
                if (op.imm < 16u) mask |= static_cast<std::uint16_t>(1u << op.imm);
                break;
            case SrtOpKind::PushPtrImm:
                if (ptr_depth == 0) {
                    if (op.imm < 16u) mask |= static_cast<std::uint16_t>(1u << op.imm);
                    if (op.imm + 1u < 16u) mask |= static_cast<std::uint16_t>(1u << (op.imm + 1u));
                }
                ++ptr_depth;
                break;
            case SrtOpKind::PushPtrDyn:
                if (ptr_depth == 0) mask = 0xffffu;
                ++ptr_depth;
                break;
            case SrtOpKind::PushBufferPtr:
                ++ptr_depth;
                break;
            case SrtOpKind::PopPtr:
                if (ptr_depth > 0) --ptr_depth;
                break;
            case SrtOpKind::CopyLeafImm:
                if (ptr_depth == 0 && op.imm < 16u) mask |= static_cast<std::uint16_t>(1u << op.imm);
                break;
            case SrtOpKind::CopyLeafDyn:
                if (ptr_depth == 0) mask = 0xffffu;
                break;
            default:
                break;
            }
        }
        ops_hash = h ? h : 1ull;
        input_reg_mask = mask;
    }
};

} // namespace armgt

namespace {

using armgt::SrtBytecodeProgram;
using armgt::SrtOp;
using armgt::SrtOpKind;
using armgt::SrtRefreshFault;
using armgt::SrtRefreshResult;

std::atomic<armgt::SrtSafeReadFn> g_safe_reader{nullptr};
constexpr u64 kGuestAddressLimit = 1ULL << 48;

static_assert(armgt::SrtLayout::kUserDataDwords == Shader::NUM_USER_DATA_REGS);

inline bool ReadGuestBytes(std::uint64_t addr, void* dst, std::size_t size) noexcept {
    if (addr < 0x10000ull) {
        std::memset(dst, 0, size);
        return false;
    }
    if (auto* reader = g_safe_reader.load(std::memory_order_acquire)) {
        if (!reader(addr, dst, size)) {
            std::memset(dst, 0, size);
            return false;
        }
        return true;
    }
    // Standalone / 1:1 mapped path: read through shadGT's ReadCapture if active, else direct.
    Common::CopyGuest(dst, reinterpret_cast<const void*>(addr), size);
    return true;
}

SrtRefreshResult ReadCheckedGuestBytes(armgt::SrtReadContext reader, u64 addr,
                                      std::span<std::byte> bytes) noexcept {
    if (!reader.read || addr > kGuestAddressLimit - bytes.size()) {
        return {SrtRefreshFault::Unreadable, addr, bytes.size()};
    }
    switch (reader.read(reader.context, addr, bytes)) {
    case armgt::SrtReadStatus::Ok:
        return {};
    case armgt::SrtReadStatus::GpuOwned:
        return {SrtRefreshFault::GpuOwned, addr, bytes.size()};
    case armgt::SrtReadStatus::Unreadable:
        return {SrtRefreshFault::Unreadable, addr, bytes.size()};
    }
    return {SrtRefreshFault::Unreadable, addr, bytes.size()};
}

// Checked reads preserve guest ownership validation, split mappings and
// the exact first failing word of an unreadable span.
[[clang::always_inline]] inline SrtRefreshResult ReadTable(
    armgt::SrtReadContext reader, u64 address, std::span<u32> words) noexcept {
    const auto result = ReadCheckedGuestBytes(reader, address, std::as_writable_bytes(words));
    if (result || words.size() == 1) return result;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const auto one = ReadCheckedGuestBytes(reader, address + i * sizeof(u32),
                                              std::as_writable_bytes(words.subspan(i, 1)));
        if (!one) return one;
    }
    return {};
}

template <bool Checked>
SrtRefreshResult RunSrtBytecode(const SrtBytecodeProgram& prog, const u32* user_data,
                                u32* flat_dst, u64* flat_src, std::size_t flat_dwords,
                                armgt::SrtReadContext reader) noexcept {
    const auto read_guest = [&](u64 addr, auto& value) noexcept -> SrtRefreshResult {
        if constexpr (Checked) {
            return ReadCheckedGuestBytes(reader, addr,
                                         std::as_writable_bytes(std::span{&value, 1}));
        } else {
            ReadGuestBytes(addr, &value, sizeof(value));
            return {};
        }
    };

    std::array<u64, 32> ptr_stack;
    std::size_t ptr_sp = 0;
    ptr_stack[ptr_sp++] = reinterpret_cast<std::uint64_t>(user_data);

    std::array<u32, 64> val_stack;
    std::size_t val_sp = 0;
    bool invalid_stack = false;

    const auto push32 = [&](std::uint32_t v) noexcept {
        if (val_sp < val_stack.size()) {
            val_stack[val_sp++] = v;
        } else if constexpr (Checked) {
            invalid_stack = true;
        }
    };
    const auto pop32 = [&]() noexcept -> std::uint32_t {
        if (val_sp > 0) {
            return val_stack[--val_sp];
        }
        if constexpr (Checked) {
            invalid_stack = true;
        }
        return 0;
    };

    for (std::size_t pc = 0; pc < prog.ops.size(); ++pc) {
        const SrtOp& op = prog.ops[pc];
        switch (op.kind) {
        case SrtOpKind::PushImm32:
            push32(op.imm);
            break;
        case SrtOpKind::LoadFlat32:
            if constexpr (Checked) {
                if (op.imm >= flat_dwords) {
                    return {SrtRefreshFault::InvalidProgram};
                }
            }
            push32(flat_dst[op.imm]);
            break;
        case SrtOpKind::IAdd32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a + b);
            break;
        }
        case SrtOpKind::ISub32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a - b);
            break;
        }
        case SrtOpKind::IMul32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a * b);
            break;
        }
        case SrtOpKind::Shl32: {
            const u32 b = pop32() & 31u;
            const u32 a = pop32();
            push32(a << b);
            break;
        }
        case SrtOpKind::Shr32: {
            const u32 b = pop32() & 31u;
            const u32 a = pop32();
            push32(a >> b);
            break;
        }
        case SrtOpKind::BitAnd32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a & b);
            break;
        }
        case SrtOpKind::BitOr32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a | b);
            break;
        }
        case SrtOpKind::BitXor32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a ^ b);
            break;
        }
        case SrtOpKind::BitNot32: {
            push32(~pop32());
            break;
        }
        case SrtOpKind::UMin32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a < b ? a : b);
            break;
        }
        case SrtOpKind::UMax32: {
            const u32 b = pop32();
            const u32 a = pop32();
            push32(a > b ? a : b);
            break;
        }
        case SrtOpKind::BitFieldUExtract: {
            const u32 count = pop32();
            const u32 offset = pop32();
            const u32 base = pop32();
            const u32 shifted = (offset < 32u) ? (base >> offset) : 0u;
            const u32 mask = (count >= 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);
            push32(shifted & mask);
            break;
        }
        case SrtOpKind::PushPtrImm:
        case SrtOpKind::PushPtrDyn: {
            const u32 off = op.kind == SrtOpKind::PushPtrDyn ? pop32() : op.imm;
            if constexpr (Checked) {
                if (invalid_stack || ptr_sp == ptr_stack.size()) {
                    return {SrtRefreshFault::InvalidProgram};
                }
                if (ptr_sp == 1 && off > armgt::SrtLayout::kUserDataDwords - 2) {
                    return {SrtRefreshFault::UserDataBounds};
                }
            }
            const u64 cur = ptr_stack[ptr_sp - 1];
            u64 next_ptr = 0;
            if (cur != 0) {
                const u64 src_addr = cur + (static_cast<u64>(off) << 2);
                if (ptr_sp == 1) {
                    std::memcpy(&next_ptr, reinterpret_cast<const void*>(src_addr), sizeof(u64));
                } else {
                    if (const auto result = read_guest(src_addr, next_ptr); !result) {
                        return result;
                    }
                }
            }
            if (ptr_sp < ptr_stack.size()) {
                ptr_stack[ptr_sp++] = next_ptr & (kGuestAddressLimit - 1);
            }
            break;
        }
        case SrtOpKind::PopPtr:
            if constexpr (Checked) {
                if (ptr_sp == 1) {
                    return {SrtRefreshFault::InvalidProgram};
                }
            }
            if (ptr_sp > 1) --ptr_sp;
            break;
        case SrtOpKind::CopyLeafImm:
        case SrtOpKind::CopyLeafDyn: {
            const u32 off = op.kind == SrtOpKind::CopyLeafDyn ? pop32() : op.imm;
            if constexpr (Checked) {
                if (invalid_stack || ptr_sp == 1 || op.dst_dw < armgt::SrtLayout::kUserDataDwords ||
                    op.dst_dw >= flat_dwords) {
                    return {SrtRefreshFault::InvalidProgram};
                }
            }
            const u64 cur = ptr_stack[ptr_sp - 1];
            const u64 src_addr = cur ? (cur + (static_cast<u64>(off) << 2)) : 0ull;
            if constexpr (Checked) {
                if (cur && op.kind == SrtOpKind::CopyLeafImm) {
                    std::size_t words = 1;
                    for (auto skip = op.following_copy_words; skip; skip = prog.ops[pc + words - 1].following_copy_words) {
                        words += skip;
                    }
                    if (words > 1) {
                        auto dest = std::span{flat_dst + op.dst_dw, words};
                        if (const auto result = ReadTable(reader, src_addr, dest); !result) {
                            return result;
                        }
                        if (flat_src) {
                            for (std::size_t i = 0; i < words; ++i) {
                                flat_src[op.dst_dw + i] = src_addr + i * sizeof(u32);
                            }
                        }
                        pc += words - 1;
                        break;
                    }
                }
            }
            u32 val = 0;
            if (cur != 0) {
                if (const auto result = read_guest(src_addr, val); !result) {
                    return result;
                }
            }
            flat_dst[op.dst_dw] = val;
            if (flat_src) {
                flat_src[op.dst_dw] = src_addr;
            }
            break;
        }
        case SrtOpKind::CopyBufferDword:
        case SrtOpKind::PushBufferPtr: {
            const u64 index = pop32();
            std::array<u32, 4> words;
            for (auto word = words.rbegin(); word != words.rend(); ++word) *word = pop32();
            const auto buffer = std::bit_cast<AmdGpu::Buffer>(words);
            const bool pointer = op.kind == SrtOpKind::PushBufferPtr;
            if constexpr (Checked) {
                if (invalid_stack || (pointer ? ptr_sp == ptr_stack.size() :
                        op.dst_dw < armgt::SrtLayout::kUserDataDwords || op.dst_dw >= flat_dwords)) {
                    return {SrtRefreshFault::InvalidProgram};
                }
            }
            const auto read_word = [&](u64 slot, u32& value, u64& source) -> SrtRefreshResult {
                const auto byte = slot * sizeof(u32);
                if (!buffer.Valid() || !buffer.base_address || byte + sizeof(u32) > buffer.GetSize()) return {};
                source = u64{buffer.base_address} + byte;
                return read_guest(source, value);
            };
            u64 source = 0;
            u32 low = 0;
            if (const auto result = read_word(index, low, source); !result) return result;
            if (pointer) {
                u32 high = 0;
                if (const auto result = read_word(index + 1, high, source); !result) return result;
                if (ptr_sp < ptr_stack.size()) ptr_stack[ptr_sp++] = (u64{high & 0xffffu} << 32) | low;
            } else {
                flat_dst[op.dst_dw] = low;
                if (flat_src) flat_src[op.dst_dw] = source;
            }
            break;
        }
        default:
            if constexpr (Checked) {
                return {SrtRefreshFault::InvalidProgram};
            }
            break;
        }
        if constexpr (Checked) {
            if (invalid_stack) {
                return {SrtRefreshFault::InvalidProgram};
            }
        }
    }
    if constexpr (Checked) {
        if (ptr_sp != 1 || val_sp != 0) {
            return {SrtRefreshFault::InvalidProgram};
        }
    }
    return {};
}

// The MAP_JIT trampoline preserves the shadGT walker ABI and supplies prog in x4.
extern "C" void ExecuteSrtBytecodeArm64(const u32* user_data, u32* flat_dst, u64* flat_src,
                                        const Common::SrtPreflightInvocation*,
                                        const SrtBytecodeProgram* prog) noexcept {
    if (prog && user_data && flat_dst && flat_src) {
        if (auto* scope = armgt::GcnCompileMemoryScope::Current()) {
            constexpr auto first = armgt::SrtLayout::kUserDataDwords;
            if (prog->flat_dwords < first) {
                scope->RecordFailure(0);
                return;
            }
            const auto result = RunSrtBytecode<true>(*prog, user_data, flat_dst, flat_src,
                                                      prog->flat_dwords, scope->Reader());
            if (!result) {
                scope->RecordFailure(result.guest_address, result.bytes);
                std::fill(flat_dst + first, flat_dst + prog->flat_dwords, 0u);
                std::fill(flat_src + first, flat_src + prog->flat_dwords, u64{});
            }
            return;
        }
        RunSrtBytecode<false>(*prog, user_data, flat_dst, flat_src, 0, {});
    }
}

// Executable MAP_JIT trampoline arena for Apple Silicon arm64.
// Each walker takes exactly 32 bytes (4 arm64 instructions + 2 64-bit pointers).
class Arm64TrampolineArena {
public:
    static constexpr std::size_t kCapacityBytes = 32ull * 1024ull * 1024ull; // 1M walkers
    static constexpr std::size_t kSlotBytes = 32;

    static Arm64TrampolineArena& Get() {
        static Arm64TrampolineArena arena;
        return arena;
    }

    Shader::PFN_SrtWalker Allocate(std::unique_ptr<SrtBytecodeProgram> program, u64 key = 0) {
        std::scoped_lock lk(mutex_);
        if (key != 0) {
            if (auto it = by_key_.find(key); it != by_key_.end()) {
                return it->second;
            }
        }
        if (!base_) {
            base_ = static_cast<std::uint8_t*>(
                ::mmap(nullptr, kCapacityBytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0));
            if (base_ == MAP_FAILED) {
                base_ = nullptr;
                return nullptr;
            }
        }
        if (used_ + kSlotBytes > kCapacityBytes) {
            return nullptr;
        }

        program->PrepareTables();
        const SrtBytecodeProgram* raw_prog = program.get();
        programs_.push_back(std::move(program));

        std::uint8_t* slot = base_ + used_;
        used_ += kSlotBytes;

        // 32-byte arm64 tail-call trampoline:
        //   +0:  ldr x4, [pc, #16]   (0x58000084) -> x4 = raw_prog
        //   +4:  ldr x16, [pc, #20]  (0x580000B0) -> x16 = &ExecuteSrtBytecodeArm64
        //   +8:  br  x16             (0xD61F0200) -> tail-call preserving x0..x3 & x30
        //   +12: nop                 (0xD503201F)
        //   +16: .quad raw_prog
        //   +24: .quad &ExecuteSrtBytecodeArm64
        const std::uint32_t insns[4] = {
            0x58000084u,
            0x580000B0u,
            0xD61F0200u,
            0xD503201Fu,
        };
        const std::uint64_t ptrs[2] = {
            reinterpret_cast<std::uint64_t>(raw_prog),
            reinterpret_cast<std::uint64_t>(&ExecuteSrtBytecodeArm64),
        };

        pthread_jit_write_protect_np(0);
        std::memcpy(slot, insns, sizeof(insns));
        std::memcpy(slot + 16, ptrs, sizeof(ptrs));
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(slot, kSlotBytes);

        auto fn = reinterpret_cast<Shader::PFN_SrtWalker>(slot);
        if (key != 0) {
            by_key_.emplace(key, fn);
        }
        return fn;
    }

    bool Contains(const void* addr) const noexcept {
        if (!base_) return false;
        const auto p = reinterpret_cast<std::uintptr_t>(addr);
        const auto lo = reinterpret_cast<std::uintptr_t>(base_);
        return p >= lo && p < lo + used_;
    }

    const SrtBytecodeProgram* FindProgram(Shader::PFN_SrtWalker walker) const noexcept {
        const auto address = reinterpret_cast<std::uintptr_t>(walker);
        std::scoped_lock lk(mutex_);
        const auto start = reinterpret_cast<std::uintptr_t>(base_);
        if (address < start) return nullptr;
        const auto offset = address - start;
        if (offset >= used_ || offset % kSlotBytes != 0) return nullptr;
        return programs_[offset / kSlotBytes].get();
    }

    std::size_t BytesRemaining(const void* addr) const noexcept {
        if (!Contains(addr)) return 0;
        const auto p = reinterpret_cast<std::uintptr_t>(addr);
        const auto end = reinterpret_cast<std::uintptr_t>(base_) + used_;
        return end - p;
    }

    Shader::SrtWalkerCodeUsage Usage() const noexcept {
        std::scoped_lock lk(mutex_);
        return Shader::SrtWalkerCodeUsage{used_, kCapacityBytes};
    }

private:
    mutable std::mutex mutex_;
    std::uint8_t* base_ = nullptr;
    std::size_t used_ = 0;
    std::vector<std::unique_ptr<SrtBytecodeProgram>> programs_;
    std::unordered_map<u64, Shader::PFN_SrtWalker> by_key_;
};

struct PassInfo {
    struct PointerListCompare {
        bool operator()(const Shader::IR::Value& a, const Shader::IR::Value& b) const {
            if (a.IsImmediate() && b.IsImmediate()) {
                return a.U32() < b.U32();
            } else if (!a.IsImmediate() && !b.IsImmediate()) {
                auto* a_inst = a.Inst();
                auto* b_inst = b.Inst();
                if (a_inst == b_inst) return false;
                auto* a_block = a_inst->GetParent();
                auto* b_block = b_inst->GetParent();
                if (a_block != b_block) return a_block < b_block;
                auto it = a_block->Instructions().iterator_to(*a_inst);
                auto end = a_block->Instructions().end();
                for (; it != end; ++it) {
                    if (&*it == b_inst) return true;
                }
                return false;
            } else {
                return a.IsImmediate();
            }
        }
    };

    using PtrUserList =
        boost::container::flat_multimap<Shader::IR::Value, Shader::IR::Inst*, PointerListCompare>;

    Shader::Optimization::SrtGvnTable gvn_table;
    std::unordered_map<Shader::IR::Inst*, PtrUserList> pointer_uses;
    boost::container::small_flat_map<Shader::IR::ScalarReg, Shader::IR::Inst*, 1> srt_roots;
    std::unordered_map<u32, Shader::IR::Inst*> vn_to_inst;
    u16 dst_off_dw = 0;

    PtrUserList* GetUsesAsPointer(Shader::IR::Inst* inst) {
        auto it = pointer_uses.find(inst);
        return it != pointer_uses.end() ? &it->second : nullptr;
    }

    Shader::IR::Inst* DeduplicateInstruction(Shader::IR::Inst* inst) {
        auto it = vn_to_inst.try_emplace(gvn_table.GetValueNumber(inst), inst);
        return it.first->second;
    }
};

u16 GetFlatbufOffset(const Shader::IR::Inst* inst) {
    if (inst->GetOpcode() == Shader::IR::Opcode::ReadConstBuffer) {
        return inst->Flags<Shader::IR::BufferInstInfo>().flatbuf_off_dw;
    }
    if (inst->GetOpcode() == Shader::IR::Opcode::ReadConst) {
        return inst->Flags<u16>();
    }
    UNREACHABLE_MSG("Instruction not supported");
}

void SetFlatbufOffset(Shader::IR::Inst* inst, u16 offset) {
    if (inst->GetOpcode() == Shader::IR::Opcode::ReadConstBuffer) {
        auto info = inst->Flags<Shader::IR::BufferInstInfo>();
        info.flatbuf_off_dw.Assign(offset);
        inst->SetFlags(info);
        return;
    }
    if (inst->GetOpcode() == Shader::IR::Opcode::ReadConst) {
        inst->SetFlags(offset);
        return;
    }
    UNREACHABLE_MSG("Instruction not supported");
}

bool IsAllowedOffsetInstruction(const Shader::IR::Inst* inst) {
    using Shader::IR::Opcode;
    switch (inst->GetOpcode()) {
    case Opcode::GetUserData:
    case Opcode::ReadConst:
    case Opcode::ReadConstBuffer:
    case Opcode::IAdd32:
    case Opcode::ISub32:
    case Opcode::IMul32:
    case Opcode::ShiftLeftLogical32:
    case Opcode::ShiftRightLogical32:
    case Opcode::BitwiseAnd32:
    case Opcode::BitwiseOr32:
    case Opcode::BitwiseXor32:
    case Opcode::BitwiseNot32:
    case Opcode::UMin32:
    case Opcode::UMax32:
    case Opcode::BitFieldUExtract:
        return true;
    default:
        return false;
    }
}

bool CanComputeOffset(PassInfo& pass_info, const Shader::IR::Value& value) {
    if (value.IsImmediate()) return true;
    auto* inst = value.Inst();
    if (inst->GetOpcode() == Shader::IR::Opcode::GetUserData) return true;
    if (inst->GetOpcode() == Shader::IR::Opcode::ReadConst ||
        inst->GetOpcode() == Shader::IR::Opcode::ReadConstBuffer) {
        return GetFlatbufOffset(pass_info.DeduplicateInstruction(inst)) != 0;
    }
    if (!IsAllowedOffsetInstruction(inst)) return false;
    for (size_t i = 0; i < inst->NumArgs(); ++i) {
        if (!CanComputeOffset(pass_info, inst->Arg(i))) return false;
    }
    return true;
}

bool EmitOffsetExpr(SrtBytecodeProgram& prog, PassInfo& pass_info, const Shader::IR::Value& val) {
    if (val.IsImmediate()) {
        prog.ops.push_back(SrtOp{SrtOpKind::PushImm32, 0, val.U32()});
        return true;
    }
    auto* inst = val.Inst();
    using Shader::IR::Opcode;
    switch (inst->GetOpcode()) {
    case Opcode::GetUserData:
        prog.ops.push_back(
            SrtOp{SrtOpKind::LoadFlat32, 0, static_cast<u32>(inst->Arg(0).ScalarReg())});
        return true;
    case Opcode::ReadConst:
    case Opcode::ReadConstBuffer: {
        const u16 off = GetFlatbufOffset(pass_info.DeduplicateInstruction(inst));
        if (off == 0) return false;
        prog.ops.push_back(SrtOp{SrtOpKind::LoadFlat32, 0, off});
        return true;
    }
    case Opcode::IAdd32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::IAdd32}), true);
    case Opcode::ISub32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::ISub32}), true);
    case Opcode::IMul32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::IMul32}), true);
    case Opcode::ShiftLeftLogical32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::Shl32}), true);
    case Opcode::ShiftRightLogical32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::Shr32}), true);
    case Opcode::BitwiseAnd32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::BitAnd32}), true);
    case Opcode::BitwiseOr32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::BitOr32}), true);
    case Opcode::BitwiseXor32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::BitXor32}), true);
    case Opcode::BitwiseNot32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::BitNot32}), true);
    case Opcode::UMin32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::UMin32}), true);
    case Opcode::UMax32:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::UMax32}), true);
    case Opcode::BitFieldUExtract:
        return EmitOffsetExpr(prog, pass_info, inst->Arg(0)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(1)) &&
               EmitOffsetExpr(prog, pass_info, inst->Arg(2)) &&
               (prog.ops.push_back(SrtOp{SrtOpKind::BitFieldUExtract}), true);
    default:
        return false;
    }
}

bool EmitBufferRead(SrtBytecodeProgram& prog, PassInfo& pass_info, const Shader::IR::Inst& read,
                    const Shader::IR::Value& offset, SrtOpKind kind, u16 dst_dw = 0) {
    const auto* descriptor = read.Arg(0).TryInst();
    if (!descriptor || descriptor->GetOpcode() != Shader::IR::Opcode::CompositeConstructU32x4) return false;
    for (std::size_t i = 0; i < 4; ++i) {
        if (!CanComputeOffset(pass_info, descriptor->Arg(i))) return false;
    }
    for (std::size_t i = 0; i < 4; ++i) ASSERT(EmitOffsetExpr(prog, pass_info, descriptor->Arg(i)));
    ASSERT(EmitOffsetExpr(prog, pass_info, offset));
    prog.ops.push_back(SrtOp{kind, dst_dw});
    return true;
}

void VisitPointer(const Shader::IR::Value& off_dw,
                  Shader::IR::Inst* subtree,
                  PassInfo& pass_info,
                  SrtBytecodeProgram& prog) {
    if ((subtree->GetOpcode() == Shader::IR::Opcode::ReadConst && subtree->Flags<u16>() == 0) ||
        (subtree->GetOpcode() == Shader::IR::Opcode::ReadConstBuffer &&
         subtree->Flags<Shader::IR::BufferInstInfo>().flatbuf_off_dw == 0)) {
        return;
    }
    if (!CanComputeOffset(pass_info, off_dw)) {
        return;
    }

    if (subtree->GetOpcode() == Shader::IR::Opcode::ReadConstBuffer) {
        if (!EmitBufferRead(prog, pass_info, *subtree, off_dw, SrtOpKind::PushBufferPtr)) return;
    } else if (off_dw.IsImmediate()) {
        prog.ops.push_back(SrtOp{SrtOpKind::PushPtrImm, 0, off_dw.U32()});
    } else {
        ASSERT(EmitOffsetExpr(prog, pass_info, off_dw));
        prog.ops.push_back(SrtOp{SrtOpKind::PushPtrDyn});
    }

    PassInfo::PtrUserList* use_list = pass_info.GetUsesAsPointer(subtree);
    ASSERT(use_list);

    for (auto [src_off_dw, use] : *use_list) {
        if (GetFlatbufOffset(use) != 0 || !CanComputeOffset(pass_info, src_off_dw)) {
            continue;
        }
        if (use->GetOpcode() == Shader::IR::Opcode::ReadConstBuffer) {
            if (!EmitBufferRead(prog, pass_info, *use, src_off_dw, SrtOpKind::CopyBufferDword,
                                pass_info.dst_off_dw)) continue;
        } else if (src_off_dw.IsImmediate()) {
            prog.ops.push_back(SrtOp{SrtOpKind::CopyLeafImm, pass_info.dst_off_dw, src_off_dw.U32()});
        } else {
            ASSERT(EmitOffsetExpr(prog, pass_info, src_off_dw));
            prog.ops.push_back(SrtOp{SrtOpKind::CopyLeafDyn, pass_info.dst_off_dw, 0});
        }
        SetFlatbufOffset(use, pass_info.dst_off_dw);
        pass_info.dst_off_dw++;
    }

    for (const auto [src_off_dw, use] : *use_list) {
        if (pass_info.GetUsesAsPointer(use)) {
            VisitPointer(src_off_dw, use, pass_info, prog);
        }
    }

    prog.ops.push_back(SrtOp{SrtOpKind::PopPtr});
}

bool IsReadConstSource(const Shader::IR::Value base) {
    auto* inst = base.TryInst();
    if (!inst) return false;
    return inst->GetOpcode() == Shader::IR::Opcode::GetUserData ||
           inst->GetOpcode() == Shader::IR::Opcode::ReadConst ||
           inst->GetOpcode() == Shader::IR::Opcode::ReadConstBuffer;
}

void SimplifyReadConstAddressAdd(Shader::IR::Inst& inst) {
    if (inst.GetOpcode() != Shader::IR::Opcode::ReadConst) return;
    Shader::IR::Inst* addr = inst.Arg(0).Inst();
    Shader::IR::Inst* hi = addr->Arg(1).TryInst();
    Shader::IR::Inst* lo = addr->Arg(0).TryInst();
    if (!hi || !lo) return;
    if (lo->GetOpcode() != Shader::IR::Opcode::IAdd32 ||
        hi->GetOpcode() != Shader::IR::Opcode::IAdd32) {
        return;
    }
    Shader::IR::Value add_offset;
    Shader::IR::Value base;
    if (base = lo->Arg(0); IsReadConstSource(base)) {
        add_offset = lo->Arg(1);
    } else if (base = lo->Arg(1); IsReadConstSource(base)) {
        add_offset = lo->Arg(0);
    } else {
        return;
    }
    if (!add_offset.IsImmediate() || !inst.Arg(1).IsImmediate()) return;
    Shader::IR::Value hi_base;
    if (hi_base = hi->Arg(0); !IsReadConstSource(hi_base)) {
        if (hi_base = hi->Arg(1); !IsReadConstSource(hi_base)) return;
    }
    const u32 byte_offset = add_offset.U32();
    if ((byte_offset & 3u) != 0) return;
    addr->SetArg(0, base);
    addr->SetArg(1, hi_base);
    inst.SetArg(1, Shader::IR::Value(inst.Arg(1).U32() + (byte_offset >> 2)));
}

} // namespace

namespace armgt {

std::uint64_t SrtLayout::ProgramHash() const noexcept {
    return program_ ? program_->ops_hash : 0;
}

std::uint16_t SrtLayout::InputRegMask() const noexcept {
    return program_ ? program_->input_reg_mask : 0u;
}

void SrtLayout::Serialize(std::vector<std::uint8_t>& out) const {
    const auto append = [&](const void* ptr, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(ptr);
        out.insert(out.end(), b, b + n);
    };
    const std::uint32_t dwords = static_cast<std::uint32_t>(flat_dwords_);
    const std::uint32_t op_count = program_ ? static_cast<std::uint32_t>(program_->ops.size()) : 0u;
    const std::uint8_t has_prog = program_ != nullptr ? 1u : 0u;
    append(&dwords, sizeof(dwords));
    append(&has_prog, sizeof(has_prog));
    append(&op_count, sizeof(op_count));
    if (program_ && op_count > 0) {
        for (const auto& op : program_->ops) {
            const std::uint8_t kind = static_cast<std::uint8_t>(op.kind);
            append(&kind, sizeof(kind));
            append(&op.dst_dw, sizeof(op.dst_dw));
            append(&op.imm, sizeof(op.imm));
        }
    }
}

std::optional<SrtLayout> SrtLayout::Deserialize(std::span<const std::uint8_t> data, std::size_t& offset) noexcept {
    const auto read = [&](void* dst, std::size_t n) -> bool {
        if (offset > data.size() || n > data.size() - offset) return false;
        std::memcpy(dst, data.data() + offset, n);
        offset += n;
        return true;
    };
    std::uint32_t dwords = 0, op_count = 0;
    std::uint8_t has_prog = 0;
    if (!read(&dwords, sizeof(dwords)) || !read(&has_prog, sizeof(has_prog)) || !read(&op_count, sizeof(op_count))) {
        return std::nullopt;
    }
    if (!has_prog) {
        if (op_count != 0 || dwords != kUserDataDwords) return std::nullopt;
        return SrtLayout{nullptr, dwords};
    }
    if (dwords < kUserDataDwords || op_count > 65536) return std::nullopt;
    SrtBytecodeProgram prog;
    prog.flat_dwords = dwords;
    prog.ops.resize(op_count);
    for (std::uint32_t i = 0; i < op_count; ++i) {
        std::uint8_t kind = 0;
        if (!read(&kind, sizeof(kind)) ||
            !read(&prog.ops[i].dst_dw, sizeof(prog.ops[i].dst_dw)) ||
            !read(&prog.ops[i].imm, sizeof(prog.ops[i].imm))) {
            return std::nullopt;
        }
        prog.ops[i].kind = static_cast<SrtOpKind>(kind);
    }
    prog.Finalize();
    struct InternedArena {
        std::mutex mutex;
        std::deque<SrtBytecodeProgram> storage;
        std::unordered_multimap<std::uint64_t, const SrtBytecodeProgram*> by_hash;
    };
    static InternedArena arena;
    std::lock_guard lock(arena.mutex);
    const auto [b, e] = arena.by_hash.equal_range(prog.ops_hash);
    for (auto it = b; it != e; ++it) {
        const auto* existing = it->second;
        if (existing->flat_dwords == prog.flat_dwords && existing->ops.size() == prog.ops.size() &&
            std::memcmp(existing->ops.data(), prog.ops.data(), prog.ops.size() * sizeof(SrtOp)) == 0) {
            return SrtLayout{existing, dwords};
        }
    }
    prog.PrepareTables();
    arena.storage.push_back(std::move(prog));
    const auto* ptr = &arena.storage.back();
    arena.by_hash.emplace(ptr->ops_hash, ptr);
    return SrtLayout{ptr, dwords};
}

std::optional<SrtLayout> SrtLayout::Prepare(const Shader::PersistentSrtInfo& info) noexcept {
    const auto count = info.flattened_bufsize_dw;
    if (!info.walker_func) {
        if (info.walker_func_size != 0 || count != kUserDataDwords) {
            return std::nullopt;
        }
        return SrtLayout{nullptr, count};
    }
    if (info.walker_func_size != Arm64TrampolineArena::kSlotBytes || count < kUserDataDwords) {
        return std::nullopt;
    }
    const auto* program = Arm64TrampolineArena::Get().FindProgram(info.walker_func);
    if (!program || program->flat_dwords != count) {
        return std::nullopt;
    }
    return SrtLayout{program, count};
}

SrtRefreshResult SrtLayout::Refresh(std::span<const u32, kUserDataDwords> user_data,
                                    SrtReadContext reader, std::span<u32> flat,
                                    std::span<u64> sources) const noexcept {
    const auto clear_outputs = [&] {
        std::ranges::fill(flat, 0u);
        std::ranges::fill(sources, u64{});
    };
    if (flat.size() != flat_dwords_ || (!sources.empty() && sources.size() != flat_dwords_)) {
        clear_outputs();
        return {SrtRefreshFault::OutputSize};
    }

    std::array<u32, kUserDataDwords> registers;
    std::ranges::copy(user_data, registers.begin());
    std::ranges::copy(registers, flat.begin());
    if (program_ && !program_->tables.empty() && sources.empty()) {
        const auto& tables = program_->tables;
        for (std::size_t i = 0; i < tables.size(); ++i) {
            const auto& table = tables[i];
            u64 root;
            std::memcpy(&root, registers.data() + table.root, sizeof(root));
            root &= kGuestAddressLimit - 1;
            const auto dest = flat.subspan(table.dest, table.count);
            if (!root) {
                std::ranges::fill(dest, 0u);
                continue;
            }
            const auto src = root + static_cast<u64>(table.src) * sizeof(u32);
            if (const auto result = ReadTable(reader, src, dest); !result) {
                clear_outputs();
                return result;
            }
            if (table.following && reader.borrow) {
                const u64 low = root + static_cast<u64>(table.first_src) * sizeof(u32);
                const std::size_t bytes = table.span * sizeof(u32);
                if (low > kGuestAddressLimit - bytes) continue;
                if (const auto* page = reader.borrow(reader.context, low, bytes)) {
                    const auto end = i + table.following;
                    while (i != end) {
                        const auto& part = tables[++i];
                        const auto* input = page + (part.src - table.first_src) * sizeof(u32);
                        auto* output = flat.data() + part.dest;
                        const auto n = part.count * sizeof(u32);
                        // Load both ends of a short span, including irregular
                        // descriptor lengths, without touching adjacent fields.
                        const auto both = [&](std::size_t width) {
                            std::memcpy(output, input, width);
                            std::memcpy(reinterpret_cast<u8*>(output) + n - width, input + n - width, width);
                        };
                        if (n >= 16 && n <= 32) both(16);
                        else if (n > 32 && n <= 64) both(32);
                        else if (n == 4) std::memcpy(output, input, 4);
                        else if (n >= 8 && n < 16) both(8);
                        else std::memcpy(output, input, n);
                    }
                }
            }
        }
        return {};
    }
    std::ranges::fill(sources, u64{});
    if (!program_) {
        return {};
    }
    std::ranges::fill(flat.subspan(kUserDataDwords), 0u);
    const auto result = RunSrtBytecode<true>(*program_, registers.data(), flat.data(),
                                              sources.empty() ? nullptr : sources.data(), flat_dwords_, reader);
    if (!result) {
        clear_outputs();
    }
    return result;
}

void SetSrtSafeMemoryReader(SrtSafeReadFn fn) noexcept {
    g_safe_reader.store(fn, std::memory_order_release);
}

} // namespace armgt

namespace Shader {

bool IsSrtWalkerCodeAddress(const void* address) noexcept {
    return Arm64TrampolineArena::Get().Contains(address);
}

std::size_t SrtWalkerCodeBytesRemaining(const void* address) noexcept {
    return Arm64TrampolineArena::Get().BytesRemaining(address);
}

SrtWalkerCodeUsage GetSrtWalkerCodeUsage() noexcept {
    return Arm64TrampolineArena::Get().Usage();
}

PFN_SrtWalker RegisterWalkerCode(const u8* ptr, size_t size, u64 key) {
    if (!ptr || size < 8 || std::memcmp(ptr, "ASRT", 4) != 0) {
        return nullptr;
    }
    u32 count = 0;
    std::memcpy(&count, ptr + 4, sizeof(u32));
    if (size != 8 + static_cast<size_t>(count) * sizeof(SrtOp)) {
        return nullptr;
    }
    auto prog = std::make_unique<SrtBytecodeProgram>();
    prog->ops.resize(count);
    if (count > 0) {
        std::memcpy(prog->ops.data(), ptr + 8, count * sizeof(SrtOp));
    }
    prog->Finalize();
    return Arm64TrampolineArena::Get().Allocate(std::move(prog), key);
}

namespace Optimization {

void FlattenExtendedUserdataPass(IR::Program& program) {
    PassInfo pass_info;
    std::vector<IR::Inst*> all_readconsts;
    std::vector<IR::Inst*> visited;
    std::queue<IR::Inst*> queue;

    for (IR::Block* block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            const auto opcode = inst.GetOpcode();
            if (opcode != IR::Opcode::ReadConst && opcode != IR::Opcode::ReadConstBuffer) {
                continue;
            }
            if (opcode == IR::Opcode::ReadConstBuffer) {
                const auto inst_info = inst.Flags<IR::BufferInstInfo>();
                if (!inst_info.sharp_source) {
                    continue;
                }
            }

            SimplifyReadConstAddressAdd(inst);
            all_readconsts.push_back(&inst);

            auto offset = inst.Arg(1);
            if (offset.IsImmediate()) continue;

            queue.push(offset.Inst());
            while (!queue.empty()) {
                IR::Inst* cur = queue.front();
                queue.pop();
                if (cur->GetOpcode() == IR::Opcode::ReadConstBuffer) {
                    auto bi = cur->Flags<IR::BufferInstInfo>();
                    if (!bi.sharp_source.Value()) {
                        all_readconsts.push_back(cur);
                        auto off = cur->Arg(1);
                        if (!off.IsImmediate()) {
                            auto* arg_inst = off.Inst();
                            if (std::ranges::find(visited, arg_inst) == visited.end()) {
                                visited.push_back(arg_inst);
                                queue.push(arg_inst);
                            }
                        }
                    }
                    continue;
                }
                if (cur->GetOpcode() == IR::Opcode::GetUserData ||
                    cur->GetOpcode() == IR::Opcode::ReadConst ||
                    !IsAllowedOffsetInstruction(cur)) {
                    continue;
                }
                for (size_t arg = cur->NumArgs(); arg--;) {
                    const IR::Value av = cur->Arg(arg);
                    if (av.IsImmediate()) continue;
                    IR::Inst* arg_inst = av.Inst();
                    if (std::ranges::find(visited, arg_inst) == visited.end()) {
                        visited.push_back(arg_inst);
                        queue.push(arg_inst);
                    }
                }
            }
        }
    }

    if (all_readconsts.empty()) {
        program.info.RefreshFlatBuf(SrtRefreshDiagnostics::Context::InitialCompile);
        return;
    }

    for (auto* inst : all_readconsts) {
        if (pass_info.DeduplicateInstruction(inst) != inst) continue;

        IR::Inst* base = inst->Arg(0).Inst();
        if (auto* first = base->Arg(0).TryInst();
            first && first->GetOpcode() == IR::Opcode::ReadFirstLane) {
            continue;
        }
        ASSERT_MSG(IsReadConstSource(base->Arg(0)), "ReadConst base low not from constant memory");
        ASSERT_MSG(IsReadConstSource(base->Arg(1)), "ReadConst base high not from constant memory");

        IR::Inst* ptr_lo = pass_info.DeduplicateInstruction(base->Arg(0).Inst());
        auto [it, _] = pass_info.pointer_uses.try_emplace(ptr_lo, PassInfo::PtrUserList{});
        it->second.emplace(inst->Arg(1), inst);

        if (ptr_lo->GetOpcode() == IR::Opcode::GetUserData) {
            pass_info.srt_roots[ptr_lo->Arg(0).ScalarReg()] = ptr_lo;
        }
    }

    if (!pass_info.srt_roots.empty()) {
        auto prog = std::make_unique<SrtBytecodeProgram>();
        pass_info.dst_off_dw = NUM_USER_DATA_REGS;
        ASSERT(pass_info.dst_off_dw == program.info.srt_info.flattened_bufsize_dw);

        const auto has_unresolved = [&] {
            for (const auto& [pointer, uses] : pass_info.pointer_uses) {
                for (const auto& [offset, use] : uses) {
                    if (GetFlatbufOffset(use) == 0) return true;
                }
            }
            return false;
        };

        u16 prev_size = 0;
        do {
            prev_size = pass_info.dst_off_dw;
            for (const auto& [sgpr_base, root] : pass_info.srt_roots) {
                VisitPointer(IR::Value(static_cast<u32>(sgpr_base)), root, pass_info, *prog);
            }
        } while (pass_info.dst_off_dw != prev_size && has_unresolved());

        prog->flat_dwords = pass_info.dst_off_dw;
        prog->Finalize();
        auto fn = Arm64TrampolineArena::Get().Allocate(std::move(prog));
        ASSERT_MSG(fn != nullptr, "arm64 SRT trampoline arena exhausted");
        program.info.srt_info.walker_func = fn;
        program.info.srt_info.walker_func_size = Arm64TrampolineArena::kSlotBytes;
        program.info.srt_info.flattened_bufsize_dw = pass_info.dst_off_dw;
    }

    for (IR::Inst* rc : all_readconsts) {
        ASSERT(pass_info.vn_to_inst.contains(pass_info.gvn_table.GetValueNumber(rc)));
        IR::Inst* orig = pass_info.DeduplicateInstruction(rc);
        SetFlatbufOffset(rc, GetFlatbufOffset(orig));
    }

    program.info.RefreshFlatBuf(SrtRefreshDiagnostics::Context::InitialCompile);
}

} // namespace Optimization
} // namespace Shader
