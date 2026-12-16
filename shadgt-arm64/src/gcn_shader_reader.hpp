#pragma once

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/srt_walker_arm64.hpp"

#include <algorithm>
#include <cstring>

namespace armgt {

inline SrtReadContext ReadShaderMemory(const MetalShaderInputMemory& memory) {
    if (memory.fast_read_fn) {
        return {&memory, [](const void* context, std::uint64_t address, std::span<std::byte> bytes) noexcept {
            const auto& mem = *static_cast<const MetalShaderInputMemory*>(context);
            return mem.fast_read_fn(mem.fast_read_ctx, address, bytes, nullptr) ? SrtReadStatus::Ok : SrtReadStatus::Unreadable;
        }};
    }
    if (memory.read) {
        return {&memory.read, [](const void* context, std::uint64_t address, std::span<std::byte> bytes) noexcept {
            const auto& read = *static_cast<const MetalShaderInputReader*>(context);
            return read(address, bytes) ? SrtReadStatus::Ok : SrtReadStatus::Unreadable;
        }};
    }
    return {&memory.map, [](const void* context, std::uint64_t address, std::span<std::byte> bytes) noexcept {
        const auto& map = *static_cast<const GuestMemoryMap*>(context);
        bool gpu_written = false;
        if (!map.ReadSubresource(address, bytes.data(), bytes.size(), &gpu_written)) return SrtReadStatus::Unreadable;
        return gpu_written ? SrtReadStatus::GpuOwned : SrtReadStatus::Ok;
    }};
}

// Each reader belongs to one synchronous walk. Between consecutive reads the
// walker can only interpret its bytecode, so no renderer work can be submitted.
// A read outside the page can synchronize a GPU write and invalidates the loan.
struct SrtRecordingReader {
    const MetalShaderInputMemory& memory;
    std::vector<GuestMemoryRange>& reads;
    SrtReadContext fallback = memory.fast_read_fn ? SrtReadContext{} : ReadShaderMemory(memory);
    mutable MetalShaderReadPage page{};

    SrtReadContext Context() const & noexcept {
        return {this, [](const void* context, std::uint64_t address, std::span<std::byte> bytes) noexcept {
            return static_cast<const SrtRecordingReader*>(context)->Read(address, bytes);
        }, [](const void* context, std::uint64_t address, std::size_t bytes) noexcept {
            return static_cast<const SrtRecordingReader*>(context)->Borrow(address, bytes);
        }};
    }

private:
    const std::uint8_t* Borrow(std::uint64_t address, std::size_t size) const noexcept {
        const auto offset = address - page.address;
        if (offset >= page.bytes.size() || size > page.bytes.size() - offset ||
            page.mapping_generation != memory.map.MappingGeneration() ||
            page.write_sequence != memory.map.RendererWriteSequence()) return nullptr;
        // Conservatively cover any gap to keep every byte in the write log check.
        auto& previous = reads.back();
        const auto begin = std::min(address, previous.address);
        previous.size = std::max(previous.address - begin + previous.size, address - begin + size);
        previous.address = begin;
        return page.bytes.data() + offset;
    }

    SrtReadStatus Read(std::uint64_t address, std::span<std::byte> bytes) const noexcept {
        if (const auto* input = Borrow(address, bytes.size())) {
            // Most spans are one to sixteen dwords. Keep those unaligned
            // copies inline without reading past the validated descriptor.
            switch (bytes.size()) {
            case 4: std::memcpy(bytes.data(), input, 4); break;
            case 8: std::memcpy(bytes.data(), input, 8); break;
            case 16: std::memcpy(bytes.data(), input, 16); break;
            case 32: std::memcpy(bytes.data(), input, 32); break;
            case 64: std::memcpy(bytes.data(), input, 64); break;
            default:
                if (!bytes.empty()) std::memcpy(bytes.data(), input, bytes.size());
                break;
            }
            return SrtReadStatus::Ok;
        }
        page = {};
        try {
            reads.push_back({address, bytes.size()});
        } catch (...) {
            return SrtReadStatus::Unreadable;
        }
        if (!memory.fast_read_fn) return fallback.read(fallback.context, address, bytes);
        if (memory.fast_read_fn(memory.fast_read_ctx, address, bytes, &page)) return SrtReadStatus::Ok;
        page = {};
        return SrtReadStatus::Unreadable;
    }
};

} // namespace armgt
