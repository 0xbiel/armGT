#pragma once

#include "metal_compile_profile.h"

#include <cstdio>
#include <memory>

namespace armgt::metal {

// Diagnostic for admitted asynchronous work. Stage timestamps use the same
// monotonic clock as the Metal library and PSO traces. No guest addresses or
// source text are recorded. The renderer owns the record until Merge. A job
// has one reader and then one compiler, synchronized by the existing queues.
struct PipelineDemandTrace {
    using Ns = unsigned long long;
    Ns enqueue = CompileProfileNowNs();
    Ns first = 0, requests = 0; // touched only on the renderer
    Ns read_start = 0, read_finish = 0;
    Ns start = 0, finish = 0;
    Ns cold = 0, cold_ns = 0, offline = 0, offline_ns = 0;
    Ns psos = 0, pso_ns = 0, archived = 0, blocked_ns = 0;
    unsigned borrowed = 0, cost = 0;
    static inline thread_local PipelineDemandTrace* current = nullptr;

    static std::unique_ptr<PipelineDemandTrace> Create(std::size_t count) {
        static const bool enabled = [] {
            const char* v = std::getenv("ARMGT_TRACE_PIPELINE_DEMAND");
            return v && !std::strcmp(v, "1");
        }();
        if (!enabled) return {};
        auto result = std::make_unique<PipelineDemandTrace>();
        result->first = count ? result->enqueue : 0;
        result->requests = count;
        return result;
    }

    void Requested(std::size_t count) {
        if (!count) return;
        if (!first) first = CompileProfileNowNs();
        requests += count;
    }

    // Stop before publishing the result to the next queue. A merged record
    // can be released immediately, while its worker is still running.
    class Build {
    public:
        explicit Build(PipelineDemandTrace* record) : outer(current) {
            current = record;
            if (current) current->start = CompileProfileNowNs();
        }
        ~Build() {
            if (current) current->finish = CompileProfileNowNs();
            current = outer;
        }
        Build(const Build&) = delete;
        Build& operator=(const Build&) = delete;
    private:
        PipelineDemandTrace* outer;
    };

    static void Library(Ns begin, bool loaded) {
        if (!current) return;
        const auto elapsed = CompileProfileNowNs() - begin;
        if (loaded) {
            ++current->offline;
            current->offline_ns += elapsed;
        } else {
            ++current->cold;
            current->cold_ns += elapsed;
        }
    }

    static void Pipeline(Ns begin, bool archive_hit) {
        if (!current) return;
        ++current->psos;
        current->pso_ns += CompileProfileNowNs() - begin;
        current->archived += archive_hit;
    }

    void Report(const char* kind, Ns key, Ns fragment, const char* result) const {
        static std::atomic_uint records{};
        const auto index = records.fetch_add(1, std::memory_order_relaxed);
        if (index >= 32768) {
            if (index == 32768) std::fprintf(stderr, "[armgt-pipeline-truncated] limit=32768\n");
            return;
        }
        const Ns ready = CompileProfileNowNs();
        std::fprintf(stderr,
            "[armgt-pipeline-flow] kind=%s key=%llx frag=%llx result=%s enqueue=%llu first=%llu "
            "read_start=%llu read_end=%llu start=%llu finish=%llu ready=%llu requests=%llu "
            "cold=%llu cold_ns=%llu offline=%llu offline_ns=%llu pso=%llu pso_ns=%llu "
            "archive=%llu blocked_ns=%llu borrowed=%u cost=%u\n", kind, key, fragment, result, enqueue, first,
            read_start, read_finish, start, finish, ready, requests, cold, cold_ns,
            offline, offline_ns, psos, pso_ns, archived, blocked_ns, borrowed, cost);
    }
};

} // namespace armgt::metal
