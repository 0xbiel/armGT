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

    bool copies_help = false;
    // Runs frames until the culprit is found, the way the renderer splits them.
    const auto frame = [&](std::initializer_list<FaultItem> draws) {
        std::vector<FaultItem> shared;
        for (const auto& draw : draws) {
            if (f.Skip(draw)) continue;
            auto run = draw;
            run.copied = f.Copy(draw);
            if (f.Alone(draw)) f.Completed({run}, draw == bad && !(copies_help && run.copied));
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
    assert(f.Copy(bad) && f.Alone(bad) && !f.Skip(bad) && !f.Copy(b));  // copies come first
    f.Completed({bad}, true);
    f.Completed({bad}, true);
    f.Update();
    assert(!f.Skip(bad));  // these were submitted before it got copies
    frame({a, b, a, bad, c});
    frame({a, b, a, bad, c});
    assert(f.Skip(bad) && !f.Copy(b) && !f.Alone(bad) && f.Searching() == f.Alone(b));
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
    assert(f.Copy(c) && !f.Skip(c));
    auto copied = c;
    copied.copied = true;
    f.Completed({copied}, true);
    f.Completed({copied}, true);
    f.Update();
    assert(f.Skip(c) && f.Skip(bad) && !f.Skip(b));

    // Copies cure a shader for good. Only a few get them, as copies are slow.
    FaultFinder g;
    const auto cure = [&](FaultItem item) {
        g.Completed({item}, true);
        g.Completed({item}, true);
        g.Update();
        assert(g.Copy(item) && g.Alone(item));
        item.copied = true;
        for (int i = 0; i < 4; ++i) g.Completed({item}, false);
        g.Update();
        assert(g.Copy(item) && !g.Alone(item) && !g.Skip(item) && !g.Searching() && g.Active());
    };
    cure(a);
    cure(b);
    cure(c);
    cure(bad);
    const FaultItem late{'R', 11, 12};
    g.Completed({late}, true);
    g.Completed({late}, true);
    g.Update();
    assert(!g.Copy(late) && g.Skip(late) && !g.Copy(compute));
    // A cured shader that faults again is left out.
    copied = a;
    copied.copied = true;
    g.Completed({copied}, true);
    g.Completed({copied}, true);
    g.Update();
    assert(g.Skip(a) && !g.Skip(b));
}
