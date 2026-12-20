#include "aot_local_shop.hpp"
#include "test_check.hpp"

int main() {
    using namespace armgt::aot::local_shop;
    ThreadState s{};
    constexpr Address base = 1ull << 40;
    Address return_pc = base + caller;
    File missing{};
    missing.status = 0xce900201;
    Files request{0, Address(&missing), Address(&missing + 1), Address(&missing + 1)};
    s.gpr[SP] = Address(&return_pc);
    s.gpr[SI] = Address(&request);
    ARMGT_CHECK(supply(s, base));
    const auto* files = reinterpret_cast<const Files*>(s.gpr[SI]);
    const auto* slot = reinterpret_cast<const File*>(files->begin);
    ARMGT_CHECK(files->end - files->begin == sizeof(File) && !slot->status);
    ARMGT_CHECK(slot->length == std::strlen(guest_path));
    ARMGT_CHECK(std::strcmp(reinterpret_cast<const char*>(slot->path), guest_path) == 0);
    ARMGT_CHECK(!supply(s, base));
    s.gpr[SI] = Address(&request);
    missing.status = 0;
    ARMGT_CHECK(!supply(s, base));
    missing.status = 0xce900202;
    ARMGT_CHECK(!supply(s, base));
    missing.status = 0xce900201;
    missing.length = 5;
    ARMGT_CHECK(!supply(s, base));
    missing.length = 0;
    return_pc++;
    ARMGT_CHECK(!supply(s, base));
    return_pc--;
    request.end = request.begin;
    ARMGT_CHECK(!supply(s, base));
    s.gpr[SI] = 0;
    ARMGT_CHECK(!supply(s, base));
}
