#include "armgt/vulkan_context.hpp"
#include "armgt/shm_ring.hpp"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

namespace armgt {

struct VulkanContext::Impl {
    void* lib = nullptr;
    PFN_vkGetInstanceProcAddr get_instance_proc = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys_devices = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_phys_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_props = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc = nullptr;

    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkGetDeviceQueue get_device_queue = nullptr;
    PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd_bufs = nullptr;
    PFN_vkResetCommandBuffer reset_cmd_buf = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd_buf = nullptr;
    PFN_vkEndCommandBuffer end_cmd_buf = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
};

namespace {

std::vector<std::string> CandidateMoltenVkPaths(const std::string& explicit_path) {
    std::vector<std::string> paths;
    if (!explicit_path.empty()) {
        paths.push_back(explicit_path);
    }
    if (const char* env_path = std::getenv("ARMGT_MOLTENVK_PATH"); env_path && env_path[0]) {
        paths.emplace_back(env_path);
    }
    paths.emplace_back("/opt/homebrew/lib/libMoltenVK.dylib");
    paths.emplace_back("/opt/homebrew/lib/libMoltenVK.dylib");
    paths.emplace_back("/usr/local/lib/libMoltenVK.dylib");
    paths.emplace_back("libMoltenVK.dylib");
    return paths;
}

template <typename Fn>
Fn LoadInstanceFn(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, const char* name) {
    return reinterpret_cast<Fn>(gipa(inst, name));
}

template <typename Fn>
Fn LoadDeviceFn(PFN_vkGetDeviceProcAddr gdpa, VkDevice dev, const char* name) {
    return reinterpret_cast<Fn>(gdpa(dev, name));
}

} // namespace

VulkanContext::~VulkanContext() {
    Shutdown();
}

Status VulkanContext::Initialize(const std::string& explicit_library_path) {
    Shutdown();
    impl_ = new Impl();
    info_ = VulkanDeviceInfo{};
#if defined(__aarch64__) || defined(_M_ARM64)
    info_.native_arm64 = true;
#endif

    for (const auto& candidate : CandidateMoltenVkPaths(explicit_library_path)) {
        void* handle = ::dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle) {
            impl_->lib = handle;
            info_.loader_path = candidate;
            break;
        }
    }
    if (!impl_->lib) {
        last_error_ = "Failed to dlopen arm64 libMoltenVK.dylib (set ARMGT_MOLTENVK_PATH)";
        Shutdown();
        return Status::VulkanError;
    }

    impl_->get_instance_proc =
        reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(impl_->lib, "vkGetInstanceProcAddr"));
    if (!impl_->get_instance_proc) {
        last_error_ = "vkGetInstanceProcAddr not found in MoltenVK library";
        Shutdown();
        return Status::VulkanError;
    }

    impl_->create_instance =
        LoadInstanceFn<PFN_vkCreateInstance>(impl_->get_instance_proc, VK_NULL_HANDLE, "vkCreateInstance");
    if (!impl_->create_instance) {
        last_error_ = "vkCreateInstance not resolved";
        Shutdown();
        return Status::VulkanError;
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "armGT";
    app_info.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.pEngineName = "armGT-shadGT-arm64";
    app_info.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    VkResult vr = impl_->create_instance(&inst_ci, nullptr, &impl_->instance);
    if (vr != VK_SUCCESS) {
        last_error_ = "vkCreateInstance failed with VkResult " + std::to_string(vr);
        Shutdown();
        return Status::VulkanError;
    }

    impl_->destroy_instance = LoadInstanceFn<PFN_vkDestroyInstance>(
        impl_->get_instance_proc, impl_->instance, "vkDestroyInstance");
    impl_->enum_phys_devices = LoadInstanceFn<PFN_vkEnumeratePhysicalDevices>(
        impl_->get_instance_proc, impl_->instance, "vkEnumeratePhysicalDevices");
    impl_->get_phys_props = LoadInstanceFn<PFN_vkGetPhysicalDeviceProperties>(
        impl_->get_instance_proc, impl_->instance, "vkGetPhysicalDeviceProperties");
    impl_->get_queue_props = LoadInstanceFn<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        impl_->get_instance_proc, impl_->instance, "vkGetPhysicalDeviceQueueFamilyProperties");
    impl_->create_device = LoadInstanceFn<PFN_vkCreateDevice>(
        impl_->get_instance_proc, impl_->instance, "vkCreateDevice");
    impl_->get_device_proc = LoadInstanceFn<PFN_vkGetDeviceProcAddr>(
        impl_->get_instance_proc, impl_->instance, "vkGetDeviceProcAddr");

    std::uint32_t gpu_count = 0;
    vr = impl_->enum_phys_devices(impl_->instance, &gpu_count, nullptr);
    if (vr != VK_SUCCESS || gpu_count == 0) {
        last_error_ = "No Vulkan physical devices available";
        Shutdown();
        return Status::VulkanError;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    impl_->enum_phys_devices(impl_->instance, &gpu_count, gpus.data());
    impl_->phys_device = gpus[0];

    VkPhysicalDeviceProperties props{};
    impl_->get_phys_props(impl_->phys_device, &props);
    info_.device_name = props.deviceName;
    info_.api_version = props.apiVersion;
    info_.driver_version = props.driverVersion;
    info_.vendor_id = props.vendorID;
    info_.device_id = props.deviceID;

    std::uint32_t qf_count = 0;
    impl_->get_queue_props(impl_->phys_device, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    impl_->get_queue_props(impl_->phys_device, &qf_count, qf_props.data());

    std::uint32_t chosen_qf = 0;
    bool found_qf = false;
    for (std::uint32_t i = 0; i < qf_count; ++i) {
        if ((qf_props[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            chosen_qf = i;
            found_qf = true;
            break;
        }
    }
    if (!found_qf) {
        last_error_ = "No graphics+compute queue family found";
        Shutdown();
        return Status::VulkanError;
    }
    info_.graphics_queue_family = chosen_qf;

    const float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = chosen_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &queue_priority;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    vr = impl_->create_device(impl_->phys_device, &dci, nullptr, &impl_->device);
    if (vr != VK_SUCCESS) {
        last_error_ = "vkCreateDevice failed with VkResult " + std::to_string(vr);
        Shutdown();
        return Status::VulkanError;
    }

    impl_->destroy_device = LoadDeviceFn<PFN_vkDestroyDevice>(impl_->get_device_proc, impl_->device, "vkDestroyDevice");
    impl_->get_device_queue = LoadDeviceFn<PFN_vkGetDeviceQueue>(impl_->get_device_proc, impl_->device, "vkGetDeviceQueue");
    impl_->create_cmd_pool = LoadDeviceFn<PFN_vkCreateCommandPool>(impl_->get_device_proc, impl_->device, "vkCreateCommandPool");
    impl_->destroy_cmd_pool = LoadDeviceFn<PFN_vkDestroyCommandPool>(impl_->get_device_proc, impl_->device, "vkDestroyCommandPool");
    impl_->alloc_cmd_bufs = LoadDeviceFn<PFN_vkAllocateCommandBuffers>(impl_->get_device_proc, impl_->device, "vkAllocateCommandBuffers");
    impl_->reset_cmd_buf = LoadDeviceFn<PFN_vkResetCommandBuffer>(impl_->get_device_proc, impl_->device, "vkResetCommandBuffer");
    impl_->begin_cmd_buf = LoadDeviceFn<PFN_vkBeginCommandBuffer>(impl_->get_device_proc, impl_->device, "vkBeginCommandBuffer");
    impl_->end_cmd_buf = LoadDeviceFn<PFN_vkEndCommandBuffer>(impl_->get_device_proc, impl_->device, "vkEndCommandBuffer");
    impl_->queue_submit = LoadDeviceFn<PFN_vkQueueSubmit>(impl_->get_device_proc, impl_->device, "vkQueueSubmit");
    impl_->create_fence = LoadDeviceFn<PFN_vkCreateFence>(impl_->get_device_proc, impl_->device, "vkCreateFence");
    impl_->destroy_fence = LoadDeviceFn<PFN_vkDestroyFence>(impl_->get_device_proc, impl_->device, "vkDestroyFence");
    impl_->wait_for_fences = LoadDeviceFn<PFN_vkWaitForFences>(impl_->get_device_proc, impl_->device, "vkWaitForFences");
    impl_->reset_fences = LoadDeviceFn<PFN_vkResetFences>(impl_->get_device_proc, impl_->device, "vkResetFences");
    impl_->create_shader_module = LoadDeviceFn<PFN_vkCreateShaderModule>(impl_->get_device_proc, impl_->device, "vkCreateShaderModule");
    impl_->destroy_shader_module = LoadDeviceFn<PFN_vkDestroyShaderModule>(impl_->get_device_proc, impl_->device, "vkDestroyShaderModule");

    impl_->get_device_queue(impl_->device, chosen_qf, 0, &impl_->queue);

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = chosen_qf;
    vr = impl_->create_cmd_pool(impl_->device, &pool_ci, nullptr, &impl_->cmd_pool);
    if (vr != VK_SUCCESS) {
        last_error_ = "vkCreateCommandPool failed";
        Shutdown();
        return Status::VulkanError;
    }

    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = impl_->cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    vr = impl_->alloc_cmd_bufs(impl_->device, &cb_ai, &impl_->cmd_buf);
    if (vr != VK_SUCCESS) {
        last_error_ = "vkAllocateCommandBuffers failed";
        Shutdown();
        return Status::VulkanError;
    }

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vr = impl_->create_fence(impl_->device, &fence_ci, nullptr, &impl_->fence);
    if (vr != VK_SUCCESS) {
        last_error_ = "vkCreateFence failed";
        Shutdown();
        return Status::VulkanError;
    }

    info_.initialized = true;
    return Status::Ok;
}

void VulkanContext::Shutdown() {
    if (!impl_) return;
    if (impl_->device) {
        if (impl_->fence && impl_->destroy_fence) {
            impl_->destroy_fence(impl_->device, impl_->fence, nullptr);
        }
        if (impl_->cmd_pool && impl_->destroy_cmd_pool) {
            impl_->destroy_cmd_pool(impl_->device, impl_->cmd_pool, nullptr);
        }
        if (impl_->destroy_device) {
            impl_->destroy_device(impl_->device, nullptr);
        }
    }
    if (impl_->instance && impl_->destroy_instance) {
        impl_->destroy_instance(impl_->instance, nullptr);
    }
    if (impl_->lib) {
        ::dlclose(impl_->lib);
    }
    delete impl_;
    impl_ = nullptr;
    info_.initialized = false;
}

Status VulkanContext::SubmitNoopAndWait(std::uint64_t* out_elapsed_ns) {
    if (!impl_ || !info_.initialized) {
        return Status::VulkanError;
    }
    const std::uint64_t t0 = MonotonicNowNs();
    impl_->reset_fences(impl_->device, 1, &impl_->fence);
    impl_->reset_cmd_buf(impl_->cmd_buf, 0);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (impl_->begin_cmd_buf(impl_->cmd_buf, &bi) != VK_SUCCESS) {
        return Status::VulkanError;
    }
    if (impl_->end_cmd_buf(impl_->cmd_buf) != VK_SUCCESS) {
        return Status::VulkanError;
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &impl_->cmd_buf;
    if (impl_->queue_submit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS) {
        return Status::VulkanError;
    }
    if (impl_->wait_for_fences(impl_->device, 1, &impl_->fence, VK_TRUE, 5'000'000'000ull) != VK_SUCCESS) {
        return Status::Timeout;
    }
    if (out_elapsed_ns) {
        *out_elapsed_ns = MonotonicNowNs() - t0;
    }
    return Status::Ok;
}

Status VulkanContext::VerifySpirvModule(const std::vector<std::uint32_t>& spirv) {
    if (!impl_ || !info_.initialized || spirv.empty()) {
        return Status::InvalidArg;
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = spirv.size() * sizeof(std::uint32_t);
    ci.pCode = spirv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    const VkResult vr = impl_->create_shader_module(impl_->device, &ci, nullptr, &mod);
    if (vr != VK_SUCCESS) {
        last_error_ = "vkCreateShaderModule failed with VkResult " + std::to_string(vr);
        return Status::VulkanError;
    }
    impl_->destroy_shader_module(impl_->device, mod, nullptr);
    return Status::Ok;
}

} // namespace armgt
