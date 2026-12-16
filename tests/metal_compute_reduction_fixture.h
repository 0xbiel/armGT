#pragma once
#include <string_view>

// Synthetic SPIRV-Cross-style kernel. Each 4x8 tile writes two words per
// lane to private scratch, then the origin of each slice reduces the tile.
// A final fold writes the result. No cached shader or game data is needed.
constexpr std::string_view kReduction = R"msl(
#include <metal_stdlib>
using namespace metal;
struct AuxData {
    uint4 a;
    uint4 b;
    uint4 c;
    uint2 d;
    uint2 valid_buffers;
    uint2 valid_images;
};
struct Data {
    uint data[1];
};
kernel void main0(constant uint* spvBufferSizeConstants [[buffer(25)]], constant AuxData& push_data [[buffer(0)]], device Data& ssbo_1 [[buffer(1)]], volatile device Data& ssbo_shmem [[buffer(2)]], device Data& ssbo_3 [[buffer(3)]], uint3 gl_WorkGroupID [[threadgroup_position_in_grid]], uint3 gl_NumWorkGroups [[threadgroups_per_grid]], uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]])
{
    constant uint& ssbo_shmemBufferSize = spvBufferSizeConstants[2];
    bool _1 = (push_data.valid_buffers.x & 2u) != 0u;
    uint _2 = ssbo_1.data[gl_LocalInvocationID.x];
    uint _3;
    uint _4;
    _3 = _2 + gl_LocalInvocationID.y;
    _4 = _2 + gl_LocalInvocationID.z;
    uint _5 = (extract_bits(gl_LocalInvocationID.z, 0u, 24u) * 32u) + ((extract_bits(gl_LocalInvocationID.y, 0u, 24u) * 4u) + gl_LocalInvocationID.x);
    uint _6 = _5 << 3u;
    uint _7 = ((gl_WorkGroupID.x + (gl_WorkGroupID.y * gl_NumWorkGroups.x)) + (gl_WorkGroupID.z * (gl_NumWorkGroups.x * gl_NumWorkGroups.y))) * 4096u;
    uint _8 = (_6 + _7) >> 2u;
    uint _9 = (ssbo_shmemBufferSize - 0) / 4;
    if ((_8 < _9) && _1)
    {
        ssbo_shmem.data[_8] = _3;
    }
    uint _10 = ((_6 + 4u) + _7) >> 2u;
    if ((_10 < _9) && _1)
    {
        ssbo_shmem.data[_10] = _4;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    bool _11 = !((0u != gl_LocalInvocationID.x) || (0u != gl_LocalInvocationID.y));
    if (_11)
    {
        uint _12 = _3 + _4;
        for (uint _13 = 1u; _13 < 32u; ++_13)
        {
            _12 += ssbo_shmem.data[_8 + 2u * _13] + ssbo_shmem.data[_8 + 2u * _13 + 1u];
        }
        ssbo_shmem.data[_8] = _12;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (_11 && (0u == gl_LocalInvocationID.z))
        {
            for (uint _14 = 1u; _14 < 16u; ++_14)
            {
                _12 += ssbo_shmem.data[_14 * 64u];
            }
            ssbo_3.data[0] = _12;
        }
    }
}
)msl";
