#include "metal_pipeline_demand_trace.h"
#include "test_check.hpp"

#include <thread>

int main() {
    using Trace = armgt::metal::PipelineDemandTrace;
    ARMGT_CHECK(!setenv("ARMGT_TRACE_PIPELINE_DEMAND", "1", 1));
    auto first = Trace::Create(0);
    auto second = Trace::Create(1);
    ARMGT_CHECK(first && second && !first->first && !first->requests);
    ARMGT_CHECK(second->first == second->enqueue);
    first->Requested(0);
    ARMGT_CHECK(!first->requests && !first->first);
    first->Requested(4);
    const auto visible = first->first;
    ARMGT_CHECK(visible >= first->enqueue);
    {
        Trace::Build outer(first.get());
        Trace::Library(first->start, false);
        std::thread other([&] {
            ARMGT_CHECK(!Trace::current);
            Trace::Build local(second.get());
            Trace::Library(second->start, true);
            Trace::Pipeline(second->start, true);
        });
        second->Requested(1);
        {
            Trace::Build none(nullptr);
            Trace::Pipeline(first->start, true);
        }
        Trace::Pipeline(first->start, false);
        other.join();
    }
    ARMGT_CHECK(!Trace::current);
    first->Requested(2);
    ARMGT_CHECK(first->first == visible && first->requests == 6 && second->requests == 2);
    ARMGT_CHECK(first->cold == 1 && !first->offline && first->psos == 1 && !first->archived);
    ARMGT_CHECK(second->offline == 1 && !second->cold && second->psos == 1 && second->archived == 1);
    ARMGT_CHECK(first->start && first->start <= second->start);
    ARMGT_CHECK(second->start <= second->finish && second->finish <= first->finish);
}
