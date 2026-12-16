#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Shader {
struct PersistentSrtInfo;
}

namespace armgt {

struct SrtBytecodeProgram;

enum class SrtReadStatus { Ok, Unreadable, GpuOwned };

struct SrtReadContext {
    const void* context{};
    // Ok means the reader filled the entire span with CPU-visible guest bytes.
    SrtReadStatus (*read)(const void* context, std::uint64_t guest_address,
                          std::span<std::byte> bytes) noexcept{};
    // Optional loan from the last successful read. It must cover the entire
    // span, record its dependencies and stay valid up to the next reader call.
    const std::uint8_t* (*borrow)(const void* context, std::uint64_t guest_address,
                                  std::size_t bytes) noexcept{};
};

enum class SrtRefreshFault { None, OutputSize, InvalidProgram, UserDataBounds, Unreadable, GpuOwned };

struct SrtRefreshResult {
    SrtRefreshFault fault{};
    std::uint64_t guest_address{};
    std::size_t bytes{};

    explicit operator bool() const noexcept { return fault == SrtRefreshFault::None; }
};

class SrtLayout {
public:
    static constexpr std::size_t kUserDataDwords = 16;

    // The layout refers to the immutable program owned by the ARM64 walker arena.
    [[nodiscard]] static std::optional<SrtLayout> Prepare(
        const Shader::PersistentSrtInfo& info) noexcept;

    std::size_t FlatDwordCount() const noexcept { return flat_dwords_; }
    const void* ProgramKey() const noexcept { return program_; }
    std::uint64_t ProgramHash() const noexcept;
    // Bitmask of the 16 input user-data registers actually read by this SRT walker.
    std::uint16_t InputRegMask() const noexcept;

    void Serialize(std::vector<std::uint8_t>& out) const;
    [[nodiscard]] static std::optional<SrtLayout> Deserialize(
        std::span<const std::uint8_t> data, std::size_t& offset) noexcept;

    // The flat output and any requested source addresses must match FlatDwordCount().
    // A null table contributes zero words and addresses. A failed refresh clears both spans.
    [[nodiscard]] SrtRefreshResult Refresh(
        std::span<const std::uint32_t, kUserDataDwords> user_data, SrtReadContext reader,
        std::span<std::uint32_t> flat, std::span<std::uint64_t> sources = {}) const noexcept;

private:
    SrtLayout(const SrtBytecodeProgram* program, std::size_t flat_dwords) noexcept
        : program_(program), flat_dwords_(flat_dwords) {}

    const SrtBytecodeProgram* program_;
    std::size_t flat_dwords_;
};

// Optional non-faulting memory reader callback installed by armgt-daemon so
// the native arm64 SRT bytecode walker checks GuestMemoryMap instead of faulting.
// Returns true and writes size_bytes into dst if [guest_addr, guest_addr+size_bytes) is mapped.
using SrtSafeReadFn = bool (*)(std::uint64_t guest_addr, void* dst, std::size_t size_bytes);

void SetSrtSafeMemoryReader(SrtSafeReadFn fn) noexcept;

} // namespace armgt
