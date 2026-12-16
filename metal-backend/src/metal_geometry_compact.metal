#include <metal_stdlib>
using namespace metal;

struct CompactParams {
    uint primitive_count;
    uint record_stride;
    uint max_vertices;
    uint max_indices;
    uint component_count;
    uint layer_component;
    uint target_layers;
    uint assembly_dwords;
    uint geometry_dwords;
    uint output_dwords;
};

struct IndexedDraw {
    uint index_count;
    uint instance_count;
    uint index_start;
    int base_vertex;
    uint base_instance;
    uint error;
};

kernel void armgt_geometry_compact(
    const device uint* assembly [[buffer(0)]],
    const device uint* geometry [[buffer(1)]],
    device uint* indices [[buffer(2)]],
    device IndexedDraw& draw [[buffer(3)]],
    constant CompactParams& params [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint compact_lanes = 64;
    constexpr uint no_error = 0xffffffffu;
    threadgroup uint offsets[compact_lanes];
    threadgroup uint errors[compact_lanes];
    threadgroup uint total;
    threadgroup uint draw_error;

    if (params.assembly_dwords < 4 || assembly[0] != 0) {
        if (lane == 0) draw = {0, 1, 0, 0, 0, 1};
        return;
    }
    if (params.primitive_count > 4096 || params.max_vertices == 0 ||
        params.max_vertices > 256 || params.max_indices > 768 ||
        params.component_count == 0 || params.component_count > 128 ||
        params.layer_component >= params.component_count || params.target_layers == 0) {
        if (lane == 0) draw = {0, 1, 0, 0, 0, 2};
        return;
    }
    const uint index_offset = 4 + params.max_vertices * params.component_count;
    if (params.record_stride != index_offset + params.max_indices ||
        params.assembly_dwords != 4 + params.primitive_count * 8 ||
        params.primitive_count > params.geometry_dwords / params.record_stride ||
        params.primitive_count * params.max_indices > params.output_dwords) {
        if (lane == 0) draw = {0, 1, 0, 0, 0, 4};
        return;
    }

    // Contiguous ranges preserve primitive order after the scan of lane totals.
    const uint records_per_lane = (params.primitive_count + compact_lanes - 1) / compact_lanes;
    const uint first = lane * records_per_lane;
    const uint end = min(first + records_per_lane, params.primitive_count);
    uint count = 0;
    uint error = no_error;
    for (uint primitive = first; primitive < end; ++primitive) {
        const device uint* record = geometry + primitive * params.record_stride;
        const uint vertices = record[0];
        const uint record_indices = record[1];
        const uint base_vertex = primitive * params.max_vertices;
        if (record[2] != 0 || vertices > params.max_vertices ||
            record_indices > params.max_indices || record_indices % 3 != 0) {
            error = primitive * 4;
            break;
        }
        for (uint i = 0; i < record_indices; ++i) {
            const uint index = record[index_offset + i];
            if (index < base_vertex || index - base_vertex >= vertices) {
                error = primitive * 4 + 1;
                break;
            }
            const uint layer = record[4 + (index - base_vertex) * params.component_count +
                                      params.layer_component];
            if (layer >= params.target_layers) error = primitive * 4 + 2;
        }
        if (error != no_error) break;
        count += record_indices;
    }
    offsets[lane] = count;
    errors[lane] = error;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0) {
        uint earliest = no_error;
        uint prefix = 0;
        for (uint i = 0; i < compact_lanes; ++i) {
            earliest = min(earliest, errors[i]);
            const uint lane_count = offsets[i];
            offsets[i] = prefix;
            prefix += lane_count;
        }
        total = prefix;
        draw_error = earliest == no_error ? 0 : (8u << (earliest % 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (draw_error != 0) {
        if (lane == 0) draw = {0, 1, 0, 0, 0, draw_error};
        return;
    }
    uint cursor = offsets[lane];
    for (uint primitive = first; primitive < end; ++primitive) {
        const device uint* record = geometry + primitive * params.record_stride;
        for (uint i = 0; i < record[1]; ++i) indices[cursor++] = record[index_offset + i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0) draw = {total, 1, 0, 0, 0, 0};
}
