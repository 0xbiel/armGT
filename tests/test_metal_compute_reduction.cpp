#include "metal_compute_reduction.h"
#include "metal_compute_reduction_fixture.h"
#include "test_check.hpp"

#include <string>
#include <string_view>

using namespace armgt::metal::reduction;

static std::string Mutate(std::string_view before, std::string_view after) {
    std::string source(kReduction);
    const auto offset = source.find(before);
    ARMGT_CHECK(offset != std::string::npos);
    return source.replace(offset, before.size(), after);
}

static void CheckLowering() {
    const auto split = Lower(kReduction, "main0");
    ARMGT_CHECK(split);
    ARMGT_CHECK((split->shape.lanes == Dimensions{4, 8, 16}));
    ARMGT_CHECK(split->shape.bytes == 4096);
    ARMGT_CHECK(split->shape.scratch_slot == 2);
    ARMGT_CHECK(split->shape.mask == 2);
    ARMGT_CHECK(split->start.find("threadgroup_barrier") == std::string::npos);
    ARMGT_CHECK(split->start.find("ssbo_3.data") == std::string::npos);
    ARMGT_CHECK(split->start.find("ssbo_shmem.data[_10] = _4;") != std::string::npos);
    ARMGT_CHECK(split->finish.find("ssbo_1.data") == std::string::npos);
    ARMGT_CHECK(split->finish.find("ssbo_shmem.data[_10] : 0u;") != std::string::npos);
    const auto barrier = split->finish.find("threadgroup_barrier");
    ARMGT_CHECK(barrier != std::string::npos);
    ARMGT_CHECK(split->finish.find("threadgroup_barrier", barrier + 1) == std::string::npos);
    ARMGT_CHECK(split->finish.find("ssbo_3.data[0] = _12;") > barrier);
    ARMGT_CHECK(split->finish.find("ssbo_3.data[0] = _12;") != std::string::npos);
    ARMGT_CHECK(!Lower(split->start, "main0"));
    ARMGT_CHECK(!Lower(split->finish, "main0"));

    const auto transposed = Lower(Mutate("24u) * 4u)", "24u) * 8u)"), "main0");
    ARMGT_CHECK((transposed && transposed->shape.lanes == Dimensions{8, 4, 16}));
}

static void CheckFallbacks() {
    const auto reject = [](std::string_view before, std::string_view after) {
        ARMGT_CHECK(!Lower(Mutate(before, after), "main0"));
    };
    ARMGT_CHECK(!Lower(kReduction, "notMain"));
    ARMGT_CHECK(!Lower({}, "main0"));
    reject("ssbo_shmem [[buffer(2)]]", "ssbo_shmem [[buffer(6)]]");
    reject("spvBufferSizeConstants[2]", "spvBufferSizeConstants[1]");
    reject("valid_buffers.x & 2u", "valid_buffers.x & 3u");
    reject("ssbo_shmemBufferSize - 0", "ssbo_shmemBufferSize - 4");
    reject("4096u;", "4095u;");
    reject("24u) * 4u)", "24u) * 5u)");
    reject("_5 << 3u", "_5 << 4u");
    reject("(_6 + 4u)", "(_6 + 0u)");
    reject("(_10 < _9)", "(_8 < _9)");
    reject("ssbo_shmem.data[_10] = _4;", "ssbo_shmem.data[_8] = _4;");
    reject("ssbo_shmem.data[_10] = _4;", "ssbo_shmem.data[_10] = _3;");
    reject("ssbo_shmem.data[_10] = _4;", "");
    reject("0u != gl_LocalInvocationID.y", "1u != gl_LocalInvocationID.y");
    reject("0u == gl_LocalInvocationID.z", "1u == gl_LocalInvocationID.z");
    reject("_3 = _2 +", "ssbo_3.data[3] = 4u;\n    _3 = _2 +");
    reject("_3 = _2 +", "ssbo_shmem.data[1] = 4u;\n    _3 = _2 +");
    reject("_3 = _2 +", "_1 = false;\n    _3 = _2 +");
    reject("_3 = _2 +", "unknown_store();\n    _3 = _2 +");
    reject("_3 = _2 +", "simd_shuffle(1u, 2u);\n    _3 = _2 +");
    reject("_3 = _2 +", "if (_1) return;\n    _3 = _2 +");
    reject("threadgroup_barrier(", "threadgroup_barrier(mem_flags::mem_device);\n    threadgroup_barrier(");
    reject("threadgroup_barrier(", "simdgroup_barrier(");
    reject("\n    }\n}\n", "\n    }\n    ssbo_3.data[0] = 0u;\n}\n");
}

int main() {
    CheckLowering();
    CheckFallbacks();
}
