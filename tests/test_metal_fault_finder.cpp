#undef NDEBUG
#include "metal_fault_finder.h"
#include <cassert>

using namespace armgt::metal;

int main() {
    const FaultItem a{'R', 1, 2}, b{'R', 3, 4}, c{'D', 1, 0}, bad{'G', 7, 8};
    FaultFinder f;
    // Nothing is recorded while there is no fault.
    f.Completed({a, b}, false);
    f.Update();
    assert(!f.Active() && !f.Skip(bad) && !f.Alone(a));

    // Runs frames until the culprit is found, the way the renderer splits them.
    const auto frame = [&](std::initializer_list<FaultItem> draws) {
        std::vector<FaultItem> shared;
        for (const auto& draw : draws) {
            if (f.Skip(draw)) continue;
            if (f.Alone(draw)) f.Completed({draw}, draw == bad);
            else shared.push_back(draw);
        }
        if (!shared.empty()) f.Completed(shared, std::ranges::find(shared, bad) != shared.end());
        f.Update();
    };
    frame({a, b, a, bad, c});
    assert(f.Searching() && f.Alone(a) && f.Alone(b) && f.Alone(c) && f.Alone(bad) && !f.Skip(bad));
    frame({a, b, a, bad, c});
    assert(!f.Skip(bad) && f.Alone(bad));  // one fault can be a coincidence
    frame({a, b, a, bad, c});
    assert(f.Skip(bad) && !f.Alone(bad) && f.Alone(b) && f.Searching());
    for (int i = 0; i < 4; ++i) frame({a, b, a, bad, c});
    assert(f.Active() && !f.Searching() && f.Skip(bad) && !f.Alone(a) && !f.Skip(a));

    // A fault without known shaders changes nothing.
    f.Completed({}, true);
    f.Update();
    assert(!f.Searching() && f.Skip(bad));

    // A single fault is forgotten after enough clean runs.
    f.Completed({a}, true);
    f.Update();
    assert(f.Alone(a) && !f.Skip(a));
    for (int i = 0; i < 4; ++i) f.Completed({a}, false);
    f.Update();
    assert(!f.Alone(a) && !f.Skip(a));

    // Compute work is only reported: it can't be moved or left out.
    const FaultItem compute{'C', 9, 0};
    f.Completed({compute}, true);
    f.Completed({compute, a}, true);
    f.Update();
    assert(!f.Skip(compute) && !f.Alone(compute) && f.Alone(a));
    for (int i = 0; i < 4; ++i) f.Completed({a}, false);
    f.Update();
    assert(!f.Alone(a) && !f.Searching());

    // A second culprit is found on its own.
    f.Completed({b, c}, true);
    f.Completed({c}, false);
    f.Update();
    assert(f.Alone(b) && f.Alone(c));
    f.Completed({c}, true);
    f.Update();
    assert(!f.Skip(c) && f.Alone(c));
    f.Completed({c}, true);
    f.Update();
    assert(f.Skip(c) && f.Skip(bad) && !f.Skip(b));
}
