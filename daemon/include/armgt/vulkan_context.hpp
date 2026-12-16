#pragma once

#include "armgt/protocol.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace armgt {

struct VulkanDeviceInfo {
    std::string loader_path;
    std::string device_name;
    std::uint32_t api_version = 0;
    std::uint32_t driver_version = 0;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t graphics_queue_family = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    bool native_arm64 = true;
#else
    bool native_arm64 = false;
#endif
    bool initialized = false;
};

// Native arm64 Vulkan / MoltenVK device wrapper (no Wine, no winevulkan, no Rosetta 2).
// Loads libMoltenVK.dylib directly via dlopen and drives Apple Silicon Metal queues.
class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    // Initializes Vulkan directly on arm64 MoltenVK.
    // If explicit_library_path is empty, searches ARMGT_MOLTENVK_PATH and standard macOS locations.
    Status Initialize(const std::string& explicit_library_path = {});
    void Shutdown();

    bool IsInitialized() const noexcept { return info_.initialized; }
    const VulkanDeviceInfo& Info() const noexcept { return info_; }

    // Executes a real native arm64 Vulkan empty command-buffer submit + fence wait on Metal.
    // Returns roundtrip duration in nanoseconds if out_elapsed_ns != nullptr.
    Status SubmitNoopAndWait(std::uint64_t* out_elapsed_ns = nullptr);

    // Creates and destroys a VkShaderModule on arm64 MoltenVK to verify SPIR-V validity.
    Status VerifySpirvModule(const std::vector<std::uint32_t>& spirv);

    std::string LastError() const { return last_error_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    VulkanDeviceInfo info_{};
    std::string last_error_;
};

} // namespace armgt
