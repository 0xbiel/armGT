#pragma once
#include "common/types.h"

namespace Core {

class AddressSpace {
public:
    VAddr SystemReservedVirtualBase() const noexcept { return 0x700000000ULL; }
    u64 SystemReservedVirtualSize() const noexcept { return 0x100000000ULL; }
};

} // namespace Core
