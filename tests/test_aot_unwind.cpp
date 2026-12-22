#include "aot_unwind.hpp"
#include <cassert>
#include <sys/mman.h>
using namespace armgt::aot;
int main() {
    // One module: code and unwind tables in the first segment, data in the second.
    constexpr size_t size = 0x8000;
    auto* memory = static_cast<char*>(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
    assert(memory != MAP_FAILED);
    const auto base = reinterpret_cast<Address>(memory);
    const auto put = [&](size_t at, uint32_t value) { std::memcpy(memory + at, &value, 4); };
    constexpr size_t frames = 0x1000, header = 0x1100;
    // The marker alone is not enough. Ignore a decoy whose entries point nowhere.
    put(0x800, 0x3b031b01); put(0x804, 0x7ffffff0); put(0x808, 1);
    put(header, 0x3b031b01);
    put(header + 4, uint32_t(int32_t(frames) - int32_t(header + 4)));
    put(header + 8, 2);
    put(header + 12, uint32_t(0x100 - int32_t(header))); put(header + 16, uint32_t(int32_t(frames + 0x20) - int32_t(header)));
    put(header + 20, uint32_t(0x200 - int32_t(header))); put(header + 24, uint32_t(int32_t(frames + 0x40) - int32_t(header)));
    const Module modules[] = {{"game.bin", base, base + size, 0, 0}, {"empty.prx", base + size, base + size + 16, 0, 0}};
    const Segment segments[] = {{base, 0x4000, PROT_READ, "code"}, {base + 0x4000, 0x1000, PROT_READ | PROT_WRITE, "data"}};
    unwind::locate(modules, segments);
    assert(unwind::tables().size() == 1);
    const auto* table = unwind::find(base + 0x150);
    assert(table && table->name == "game.bin" && table->header == base + header && table->frames == base + frames);
    assert(table->framesEnd == base + header && table->code == base && table->codeSize == 0x4000);
    assert(!unwind::find(base + size) && !unwind::find(base - 1));
    // Descending functions are not a search table.
    put(header + 20, uint32_t(0x80 - int32_t(header)));
    unwind::tables().clear();
    unwind::locate(modules, segments);
    assert(unwind::tables().empty());
}
