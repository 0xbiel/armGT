#include "armgt/srt_walker_arm64.hpp"
#include "gcn_image_table.hpp"
#include "test_check.hpp"

#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/recompiler.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cstdio>
#include <cstring>
#include <thread>

namespace {

constexpr std::size_t kFlatDwords = 20;

struct MemoryImage {
    static constexpr u64 kRoot = 0x10000;
    static constexpr u64 kLeaf = 0x20000;

    std::array<u32, 8> root{0x11223344u, 0, kLeaf, 0xABCD0000u};
    std::array<u32, 8> leaf{0xCAFE1234u, 0, 0, 0, 0xAABBCCDDu};
    u64 gpu_owned_address = 0;

    static armgt::SrtReadStatus Read(const void* context, u64 address,
                                     std::span<std::byte> output) noexcept {
        const auto& image = *static_cast<const MemoryImage*>(context);
        if (address == image.gpu_owned_address) {
            return armgt::SrtReadStatus::GpuOwned;
        }
        const auto copy = [&](u64 start, std::span<const u32> data) {
            const auto bytes = std::as_bytes(data);
            if (address < start || address - start > bytes.size() ||
                output.size() > bytes.size() - (address - start)) {
                return false;
            }
            std::ranges::copy(bytes.subspan(address - start, output.size()), output.begin());
            return true;
        };
        return copy(kRoot, image.root) || copy(kLeaf, image.leaf)
                   ? armgt::SrtReadStatus::Ok
                   : armgt::SrtReadStatus::Unreadable;
    }

    armgt::SrtReadContext Reader() const noexcept { return {this, Read}; }
};

void CheckRefresh(const Shader::PersistentSrtInfo& info) {
    using armgt::SrtRefreshFault;
    const auto layout = armgt::SrtLayout::Prepare(info);
    ARMGT_CHECK(layout && layout->FlatDwordCount() == kFlatDwords);

    MemoryImage image;
    std::array<u32, 16> user_data{MemoryImage::kRoot};
    user_data[4] = 3;
    user_data[15] = 0x12345678u;
    std::array<u32, kFlatDwords> flat;
    std::array<u64, kFlatDwords> sources;
    ARMGT_CHECK(layout->Refresh(user_data, image.Reader(), flat, sources));
    ARMGT_CHECK(std::ranges::equal(user_data, std::span{flat}.first<16>()));
    ARMGT_CHECK(std::ranges::all_of(std::span{sources}.first<16>(), [](u64 x) { return x == 0; }));
    const std::array<u32, 4> words{0x11223344u, MemoryImage::kLeaf, 0xABCD0000u, 0xAABBCCDDu};
    const std::array<u64, 4> addresses{MemoryImage::kRoot, MemoryImage::kRoot + 8,
                                      MemoryImage::kRoot + 12, MemoryImage::kLeaf + 16};
    ARMGT_CHECK(std::ranges::equal(words, std::span{flat}.last<4>()));
    ARMGT_CHECK(std::ranges::equal(addresses, std::span{sources}.last<4>()));

    image.root[0] = 0xDEADC0DEu;
    user_data[4] = 0xFFFFFFFFu;
    ARMGT_CHECK(layout->Refresh(user_data, image.Reader(), flat, sources));
    ARMGT_CHECK(flat[4] == 0xFFFFFFFFu && flat[16] == 0xDEADC0DEu && flat[19] == 0xCAFE1234u);
    ARMGT_CHECK(sources[19] == MemoryImage::kLeaf);

    const auto outputs_clear = [&] {
        return std::ranges::all_of(flat, [](u32 x) { return x == 0; }) &&
               std::ranges::all_of(sources, [](u64 x) { return x == 0; });
    };
    image.gpu_owned_address = MemoryImage::kLeaf;
    const auto gpu_owned = layout->Refresh(user_data, image.Reader(), flat, sources);
    ARMGT_CHECK(gpu_owned.fault == SrtRefreshFault::GpuOwned);
    ARMGT_CHECK(gpu_owned.guest_address == MemoryImage::kLeaf && gpu_owned.bytes == sizeof(u32) && outputs_clear());
    image.gpu_owned_address = 0;

    image.root[2] = 0x30000;
    const auto unmapped = layout->Refresh(user_data, image.Reader(), flat, sources);
    ARMGT_CHECK(unmapped.fault == SrtRefreshFault::Unreadable);
    ARMGT_CHECK(unmapped.guest_address == 0x30000 && unmapped.bytes == sizeof(u32) && outputs_clear());

    image.root[2] = 0;
    image.root[3] = 0;
    ARMGT_CHECK(layout->Refresh(user_data, image.Reader(), flat, sources));
    ARMGT_CHECK(flat[16] == 0xDEADC0DEu && flat[19] == 0 && sources[19] == 0);

    user_data[0] = 0;
    ARMGT_CHECK(layout->Refresh(user_data, {}, flat, sources));
    ARMGT_CHECK(std::ranges::equal(user_data, std::span{flat}.first<16>()));
    ARMGT_CHECK(std::ranges::all_of(std::span{flat}.last<4>(), [](u32 x) { return x == 0; }));
    ARMGT_CHECK(std::ranges::all_of(sources, [](u64 x) { return x == 0; }));

    sources.fill(1);
    const auto short_output = layout->Refresh(user_data, {}, std::span{flat}.first<19>(), sources);
    ARMGT_CHECK(short_output.fault == SrtRefreshFault::OutputSize && outputs_clear());
    auto mismatched_info = info;
    --mismatched_info.flattened_bufsize_dw;
    ARMGT_CHECK(!armgt::SrtLayout::Prepare(mismatched_info));

    const auto inline_layout = armgt::SrtLayout::Prepare(Shader::PersistentSrtInfo{});
    ARMGT_CHECK(inline_layout && inline_layout->FlatDwordCount() == 16);
    ARMGT_CHECK(inline_layout->Refresh(user_data, {}, std::span{flat}.first<16>(),
                                      std::span{sources}.first<16>()));
    ARMGT_CHECK(std::ranges::equal(user_data, std::span{flat}.first<16>()));

    user_data[0] = MemoryImage::kRoot;
    std::barrier start(2);
    const auto refresh_in_thread = [&](u32 expected) {
        MemoryImage local_image;
        local_image.leaf[0] = expected;
        std::array<u32, kFlatDwords> local_flat;
        std::array<u64, kFlatDwords> local_sources;
        start.arrive_and_wait();
        ARMGT_CHECK(layout->Refresh(user_data, local_image.Reader(), local_flat, local_sources));
        ARMGT_CHECK(local_flat[19] == expected && local_sources[19] == MemoryImage::kLeaf);
    };
    std::thread first(refresh_in_thread, 0x01234567u);
    std::thread second(refresh_in_thread, 0x89ABCDEFu);
    first.join();
    second.join();
}

template <typename Emit>
armgt::SrtLayout CachedWalk(u32 tail_words, u32 op_count, Emit emit) {
    std::vector<std::uint8_t> disk;
    const auto append = [&](const auto word) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&word);
        disk.insert(disk.end(), p, p + sizeof(word));
    };
    append(u32{16 + tail_words});
    append(std::uint8_t{1});
    append(op_count);
    const auto op = [&](std::uint8_t kind, std::uint16_t dest, u32 offset) {
        append(kind);
        append(dest);
        append(offset);
    };
    emit(op);

    std::size_t offset = 0;
    const auto layout = armgt::SrtLayout::Deserialize(disk, offset);
    ARMGT_CHECK(layout && offset == disk.size());
    std::vector<std::uint8_t> encoded;
    layout->Serialize(encoded);
    ARMGT_CHECK(encoded == disk);
    return *layout;
}

void CheckLongCachedDescriptorRead() {
    // Older serialized walkers store one CopyLeafImm per dword.
    constexpr u32 count = 600;
    constexpr u32 base = 0x210000;
    const auto layout = CachedWalk(count, 2 + count, [](auto op) {
        op(20, 0, 0); // PushPtrImm
        for (u32 i = 0; i < count; ++i) op(23, 16 + i, i);
        op(22, 0, 0); // PopPtr
    });

    std::array<u32, 16> regs{base};
    std::array<u32, 16 + count> flat{};
    std::array<u64, 16 + count> sources{};
    const armgt::SrtReadContext reader{nullptr, [](const void*, u64 address, std::span<std::byte> bytes) noexcept {
        if (address != base || bytes.size() != count * sizeof(u32)) return armgt::SrtReadStatus::Unreadable;
        std::ranges::fill(bytes, std::byte{0x36});
        return armgt::SrtReadStatus::Ok;
    }};
    ARMGT_CHECK(layout.Refresh(regs, reader, flat, sources));
    for (u32 i = 0; i < count; ++i) {
        ARMGT_CHECK(flat[16 + i] == 0x36363636 && sources[16 + i] == base + i * sizeof(u32));
    }
    const auto expected = flat;
    flat.fill(0);
    ARMGT_CHECK(layout.Refresh(regs, reader, flat) && flat == expected);
}

void CheckImmediateTableReads() {
    const auto layout = CachedWalk(4, 8, [](auto op) {
        op(20, 0, 0);
        op(23, 16, 4);
        op(23, 17, 0);
        op(22, 0, 0);
        op(20, 0, 14);
        op(23, 18, 0);
        op(23, 19, 1);
        op(22, 0, 0);
    });
    MemoryImage image;
    image.root[4] = 0x1234;
    image.leaf[1] = 0x5678;
    std::array<u32, 16> regs{MemoryImage::kRoot, 0xABCD0000u};
    regs[14] = MemoryImage::kLeaf;
    std::array<u32, 20> flat, expected;
    std::array<u64, 20> sources;
    ARMGT_CHECK(layout.Refresh(regs, image.Reader(), expected, sources));
    // The destination may contain the input registers. A null table must
    // overwrite its own tail even when the previous refresh read valid data.
    flat.fill(0xFFFFFFFFu);
    std::ranges::copy(regs, flat.begin());
    const auto aliased = std::span{flat}.first<16>();
    ARMGT_CHECK(layout.Refresh(aliased, image.Reader(), flat) && flat == expected);
    ARMGT_CHECK(flat[16] == 0x1234 && flat[17] == image.root[0] &&
                flat[18] == image.leaf[0] && flat[19] == 0x5678);
    flat[0] = 0;
    ARMGT_CHECK(layout.Refresh(aliased, image.Reader(), flat));
    ARMGT_CHECK(flat[16] == 0 && flat[17] == 0 && flat[18] == image.leaf[0] && flat[19] == 0x5678);

    // Simulate adjacent mappings that cannot service a single two-word read.
    const armgt::SrtReadContext split{&image, [](const void* ctx, u64 address,
                                                 std::span<std::byte> bytes) noexcept {
        if (bytes.size() > sizeof(u32)) return armgt::SrtReadStatus::Unreadable;
        return MemoryImage::Read(ctx, address, bytes);
    }};
    ARMGT_CHECK(layout.Refresh(regs, split, flat) && flat == expected);
    image.gpu_owned_address = MemoryImage::kLeaf + 4;
    const auto owned = layout.Refresh(regs, split, flat);
    ARMGT_CHECK(owned.fault == armgt::SrtRefreshFault::GpuOwned &&
                owned.guest_address == image.gpu_owned_address && owned.bytes == sizeof(u32));
    ARMGT_CHECK(std::ranges::all_of(flat, [](u32 x) { return x == 0; }));

    regs[14] = 0xFFFFFFFCu;
    regs[15] = 0xFFFFu;
    const auto overflow = layout.Refresh(regs, image.Reader(), flat);
    ARMGT_CHECK(overflow.fault == armgt::SrtRefreshFault::Unreadable &&
                overflow.guest_address == (1ull << 48) - sizeof(u32) && overflow.bytes == sizeof(u32));
    ARMGT_CHECK(std::ranges::all_of(flat, [](u32 x) { return x == 0; }));
}

void CheckScatteredTableReads() {
    // Non-monotonic offsets and unaligned addresses exercise both ends of
    // every copy length, including the slow path past sixteen words.
    constexpr u32 count = 24;
    constexpr u32 total = count * (count + 1) / 2;
    const auto layout = CachedWalk(total, total + 2, [](auto op) {
        op(20, 0, 0);
        u32 dest = 16;
        for (u32 n = 1; n <= count; ++n) {
            for (u32 i = 0; i < n; ++i) op(23, dest++, (count - n) * 32 + i);
        }
        op(22, 0, 0);
    });
    constexpr u32 base = 0x210001;
    struct Fixture {
        std::array<std::uint8_t, 4 * (32 * (count - 1) + 1)> data{};
        mutable unsigned reads{};
        bool loan{};
        u64 blocked{};
    } fixture;
    for (std::size_t i = 0; i < fixture.data.size(); ++i) fixture.data[i] = (i * 13 + i / 7) & 255;
    const armgt::SrtReadContext reader{
        &fixture, [](const void* ctx, u64 address, std::span<std::byte> bytes) noexcept {
            const auto& f = *static_cast<const Fixture*>(ctx);
            ++f.reads;
            const auto start = address - base;
            if (start >= f.data.size() || bytes.size() > f.data.size() - start) {
                return armgt::SrtReadStatus::Unreadable;
            }
            if (f.blocked - address < bytes.size()) return armgt::SrtReadStatus::GpuOwned;
            std::memcpy(bytes.data(), f.data.data() + start, bytes.size());
            return armgt::SrtReadStatus::Ok;
        }, [](const void* ctx, u64 address, std::size_t size) noexcept -> const std::uint8_t* {
            const auto& f = *static_cast<const Fixture*>(ctx);
            if (!f.loan || f.blocked || address != base || size != f.data.size()) return nullptr;
            return f.data.data();
        }};
    std::array<u32, 16> regs{base};
    std::array<u32, total + 16> expected{}, actual{};
    ARMGT_CHECK(layout.Refresh(regs, reader, expected) && fixture.reads == count);
    fixture.reads = 0;
    fixture.loan = true;
    ARMGT_CHECK(layout.Refresh(regs, reader, actual) && actual == expected && fixture.reads == 1);
    fixture.blocked = base + 12;
    const auto fault = layout.Refresh(regs, reader, actual);
    ARMGT_CHECK(fault.fault == armgt::SrtRefreshFault::GpuOwned && fault.guest_address == fixture.blocked);
    ARMGT_CHECK(std::ranges::all_of(actual, [](u32 x) { return x == 0; }));
}

void CheckRootBounds(std::span<const u32> code) {
    // Give the legacy compile-time walker backing for both words at s15. The checked API only
    // receives the 16 legal user registers and must reject the same walk.
    std::array<u32, 17> backing{};
    const auto user_data = std::span{backing}.first<16>();
    Shader::Pools pools;
    Shader::ShaderParams params{.user_data = user_data, .code = code, .hash = 0x5A770002ull};
    Shader::Info info(Shader::HwStage::Compute, Shader::SwStage::Compute, params);
    Shader::IR::Program program(info);
    auto* block = pools.block_pool.Create(pools.inst_pool);
    program.blocks.push_back(block);
    Shader::IR::IREmitter ir(*block, block->begin());
    const auto lo = ir.GetUserData(Shader::IR::ScalarReg::S15);
    const auto hi = ir.GetUserData(Shader::IR::ScalarReg::S16);
    (void)ir.ReadConst(ir.CompositeConstruct(lo, hi), ir.Imm32(0));
    Shader::Optimization::FlattenExtendedUserdataPass(program);

    const auto layout = armgt::SrtLayout::Prepare(info.srt_info);
    ARMGT_CHECK(layout && layout->FlatDwordCount() == 17);
    std::array<u32, 17> flat{};
    std::array<u64, 17> sources{};
    const auto result = layout->Refresh(user_data, {}, flat, sources);
    ARMGT_CHECK(result.fault == armgt::SrtRefreshFault::UserDataBounds);
}

void CheckImageTable() {
    namespace IR = Shader::IR;
    Shader::Pools pools;
    auto* block = pools.block_pool.Create(pools.inst_pool);
    IR::IREmitter ir(*block, block->begin());
    const auto row = ir.ReadLane(ir.GetUserData(IR::ScalarReg::S0), ir.Imm32(1));
    const auto load = [&](IR::U32 id, u32 buffer, u32 stride, u32 bytes, u32 extra) {
        const auto address = ir.IAdd(ir.IMul(id, ir.Imm32(stride)), ir.Imm32(bytes));
        auto word = ir.ShiftRightLogical(address, ir.Imm32(2));
        if (extra) word = ir.IAdd(word, ir.Imm32(extra));
        return ir.ReadConstBuffer(ir.Imm32(buffer), IR::U32{word}, {});
    };
    Shader::Optimization::SharpReference sharp{};
    sharp.num_dwords = 8;
    for (u32 i = 0; i < 8; ++i) {
        sharp.dwords[i] = load(row, 2, 188, 156 + 4 * (i & ~1u), i & 1);
    }
    sharp.dwords[0] = load(row, 2, 188, 128, 7);
    const auto table = armgt::DecodeImageTable(sharp, 5);
    ARMGT_CHECK(table && table->row == row.Inst() && table->buffer == 2 && table->image == 5 &&
                table->stride == 188 && table->offset == 156);
    const auto other = ir.ReadLane(ir.GetUserData(IR::ScalarReg::S1), ir.Imm32(1));
    for (auto mismatch : {load(other, 2, 188, 184, 0), load(row, 3, 188, 184, 0),
                          load(row, 2, 192, 184, 0), load(row, 2, 188, 180, 0),
                          load(row, 2, 188, 188, 0), load(row, 2, 188, 184, 1u << 30)}) {
        sharp.dwords[7] = mismatch;
        ARMGT_CHECK(!armgt::DecodeImageTable(sharp, 5));
    }
}

void CheckScalarBufferBounds(std::span<const u32> code) {
    constexpr u32 shader_index = 4;
    std::array<u32, 2> payload{0xaabbccddu, 0x12345678u};
    const AmdGpu::Buffer descriptor{.base_address = reinterpret_cast<u64>(payload.data()),
                                    .num_records = sizeof(payload)};
    const auto words = std::bit_cast<std::array<u32, 4>>(descriptor);
    std::array<u32, 16> user_data{};
    const auto table_address = reinterpret_cast<u64>(words.data());
    std::memcpy(user_data.data(), &table_address, sizeof(table_address));
    user_data[shader_index] = 1;
    Shader::Pools pools;
    Shader::Info info(Shader::HwStage::Compute, Shader::SwStage::Compute,
                      {.user_data = user_data, .code = code, .hash = 0x5A770003ull});
    Shader::IR::Program program(info);
    auto* block = pools.block_pool.Create(pools.inst_pool);
    program.blocks.push_back(block);
    Shader::IR::IREmitter ir(*block, block->begin());
    using Reg = Shader::IR::ScalarReg;
    const auto table = ir.CompositeConstruct(ir.GetUserData(Reg::S0), ir.GetUserData(Reg::S1));
    const auto buffer = ir.CompositeConstruct(ir.ReadConst(table, ir.Imm32(0)), ir.ReadConst(table, ir.Imm32(1)),
                                              ir.ReadConst(table, ir.Imm32(2)), ir.ReadConst(table, ir.Imm32(3)));
    Shader::IR::BufferInstInfo flags{};
    flags.sharp_source.Assign(1);
    const auto load = ir.ReadConstBuffer(buffer, ir.GetUserData(static_cast<Reg>(shader_index)), flags);
    Shader::Optimization::FlattenExtendedUserdataPass(program);

    const auto offset = load.Inst()->Flags<Shader::IR::BufferInstInfo>().flatbuf_off_dw.Value();
    ARMGT_CHECK(offset == 20 && info.flattened_ud_buf[offset] == payload[1]);
    const auto layout = armgt::SrtLayout::Prepare(info.srt_info);
    ARMGT_CHECK(layout && layout->FlatDwordCount() == 21);
    std::array<u32, 21> flat{};
    std::array<u64, 21> sources{};
    struct Fixture {
        std::span<const std::byte> table;
        mutable unsigned buffer_reads = 0;
        mutable unsigned table_reads = 0;
        bool block_last_word = false;
    };
    Fixture fixture{std::as_bytes(std::span{words})};
    const armgt::SrtReadContext reader{&fixture, [](const void* context, u64 address,
                                                  std::span<std::byte> out) noexcept {
        const auto& fixture = *static_cast<const Fixture*>(context);
        const auto base = reinterpret_cast<u64>(fixture.table.data());
        if (address >= base && address - base <= fixture.table.size() &&
            out.size() <= fixture.table.size() - (address - base)) {
            ++fixture.table_reads;
            if (fixture.block_last_word && address + out.size() > base + 3 * sizeof(u32)) {
                return armgt::SrtReadStatus::GpuOwned;
            }
            std::memcpy(out.data(), fixture.table.data() + (address - base), out.size());
            return armgt::SrtReadStatus::Ok;
        }
        ++fixture.buffer_reads;
        return armgt::SrtReadStatus::Unreadable;
    }};
    user_data[shader_index] = 2;
    ARMGT_CHECK(layout->Refresh(user_data, reader, flat, sources));
    ARMGT_CHECK(!flat[offset] && !sources[offset] && fixture.buffer_reads == 0);
    ARMGT_CHECK(fixture.table_reads == 2); // The four descriptor words and the nested pointer.
    fixture.block_last_word = true;
    const auto blocked = layout->Refresh(user_data, reader, flat, sources);
    ARMGT_CHECK(blocked.fault == armgt::SrtRefreshFault::GpuOwned);
    ARMGT_CHECK(blocked.guest_address == table_address + 3 * sizeof(u32) && blocked.bytes == sizeof(u32));
    ARMGT_CHECK(std::ranges::all_of(flat, [](u32 word) { return word == 0; }));
    ARMGT_CHECK(std::ranges::all_of(sources, [](u64 address) { return address == 0; }));
    fixture.block_last_word = false;
    user_data[shader_index] = 0x3ffffffeu;
    ARMGT_CHECK(layout->Refresh(user_data, reader, flat, sources));
    ARMGT_CHECK(!flat[offset] && !sources[offset] && fixture.buffer_reads == 0);
    user_data[shader_index] = 1;
    const auto miss = layout->Refresh(user_data, reader, flat, sources);
    ARMGT_CHECK(miss.fault == armgt::SrtRefreshFault::Unreadable && fixture.buffer_reads == 1);
    ARMGT_CHECK(miss.guest_address == reinterpret_cast<u64>(payload.data()) + sizeof(u32));
}

} // namespace

int main() {
    CheckImageTable();
    // Construct a 2-level nested guest SRT in memory:
    //   user_data[0..1] = 64-bit pointer to root_table
    //   root_table[0]   = 0x11223344
    //   root_table[2..3]= 64-bit pointer to leaf_table
    //   user_data[4]    = dynamic index = 3 (offset = (3 + 1) = 4 dwords -> leaf_table[4])
    //   leaf_table[4]   = 0xAABBCCDD
    alignas(16) std::array<u32, 8> leaf_table{};
    leaf_table[0] = 0x55667788u;
    leaf_table[4] = 0xAABBCCDDu;

    alignas(16) std::array<u32, 8> root_table{};
    root_table[0] = 0x11223344u;
    const u64 leaf_addr = reinterpret_cast<u64>(leaf_table.data());
    std::memcpy(&root_table[2], &leaf_addr, sizeof(u64));

    std::array<u32, 16> user_data{};
    const u64 root_addr = reinterpret_cast<u64>(root_table.data());
    std::memcpy(&user_data[0], &root_addr, sizeof(u64));
    user_data[4] = 3u;

    // Build an IR program that reads root_table[0], root_table[2..3] (nested ptr),
    // and leaf_table[user_data[4] + 1].
    Shader::Pools pools;
    std::array<u32, 1> dummy_code{0xBF810000u};
    Shader::ShaderParams params{
        .user_data = std::span<const u32, 16>(user_data),
        .code = std::span<const u32>(dummy_code),
        .hash = 0x5A770001ull,
    };
    Shader::Info info(Shader::HwStage::Compute, Shader::SwStage::Compute, params);
    Shader::IR::Program program(info);
    auto* block = pools.block_pool.Create(pools.inst_pool);
    program.blocks.push_back(block);

    Shader::IR::IREmitter ir(*block, block->begin());
    const auto ud0 = ir.GetUserData(static_cast<Shader::IR::ScalarReg>(0));
    const auto ud1 = ir.GetUserData(static_cast<Shader::IR::ScalarReg>(1));
    const auto root_ptr = ir.CompositeConstruct(ud0, ud1);

    // Read root_table[0] and nested ptr root_table[2..3]
    const auto root_val0 = ir.ReadConst(root_ptr, ir.Imm32(0));
    const auto sub_lo = ir.ReadConst(root_ptr, ir.Imm32(2));
    const auto sub_hi = ir.ReadConst(root_ptr, ir.Imm32(3));
    const auto sub_ptr = ir.CompositeConstruct(sub_lo, sub_hi);

    // Dynamic offset: user_data[4] + 1 = 4
    const auto ud4 = ir.GetUserData(static_cast<Shader::IR::ScalarReg>(4));
    const auto dyn_off = ir.IAdd(ud4, ir.Imm32(1));
    const auto leaf_val = ir.ReadConst(sub_ptr, dyn_off);
    (void)root_val0;
    (void)leaf_val;

    // Run our native arm64 FlattenExtendedUserdataPass!
    Shader::Optimization::FlattenExtendedUserdataPass(program);

    ARMGT_CHECK(info.srt_info.walker_func != nullptr);
    ARMGT_CHECK(Shader::IsSrtWalkerCodeAddress(reinterpret_cast<const void*>(info.srt_info.walker_func)));
    ARMGT_CHECK(info.srt_info.flattened_bufsize_dw > 16);

    const u16 off_root0 = root_val0.Inst()->Flags<u16>();
    const u16 off_leaf = leaf_val.Inst()->Flags<u16>();
    ARMGT_CHECK(off_root0 >= 16);
    ARMGT_CHECK(off_leaf >= 16);
    ARMGT_CHECK(info.flattened_ud_buf[off_root0] == 0x11223344u);
    ARMGT_CHECK(info.flattened_ud_buf[off_leaf] == 0xAABBCCDDu);
    ARMGT_CHECK(info.flattened_ud_src[off_root0] == root_addr);
    ARMGT_CHECK(info.flattened_ud_src[off_leaf] == leaf_addr + 4 * sizeof(u32));

    // Mutate guest SRT + dynamic index and re-run RefreshFlatBuf (calls native arm64 MAP_JIT trampoline!).
    root_table[0] = 0xDEADC0DEu;
    leaf_table[0] = 0xCAFE1234u;
    user_data[4] = 0xFFFFFFFFu; // -1 + 1 = 0 -> leaf_table[0]
    info.RefreshFlatBuf();
    ARMGT_CHECK(info.flattened_ud_buf[off_root0] == 0xDEADC0DEu);
    ARMGT_CHECK(info.flattened_ud_buf[off_leaf] == 0xCAFE1234u);

    // Null root pointer must NOT fault — must cleanly produce zero!
    user_data[0] = 0;
    user_data[1] = 0;
    info.RefreshFlatBuf();
    ARMGT_CHECK(info.flattened_ud_buf[off_root0] == 0u);
    ARMGT_CHECK(info.flattened_ud_buf[off_leaf] == 0u);

    CheckRefresh(info.srt_info);
    CheckLongCachedDescriptorRead();
    CheckImmediateTableReads();
    CheckScatteredTableReads();
    CheckRootBounds(dummy_code);
    CheckScalarBufferBounds(dummy_code);

    std::printf("[PASS] test_arm64_srt_walker: legacy and checked ARM64 SRT refreshes\n");
    return 0;
}
