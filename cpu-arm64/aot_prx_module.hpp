#pragma once
// A game module that prx_module.py compiled for loading while the game runs.
#include "aot_runtime_api.hpp"

struct PrxSegment {
    Address start;
    size_t size;
    int protection;
    const char* data;
};

struct PrxExport {
    const char* nid;
    Address pc;
};

struct PrxModule {
    static constexpr int current = 1;
    int version;
    const char* name;
    Address base, end, start;
    const Target* targets;
    size_t target_count;
    const PrxSegment* segments;
    size_t segment_count;
    const Import* imports;
    size_t import_count;
    const PrxExport* exports;
    size_t export_count;
};
