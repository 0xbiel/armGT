#pragma once
#include "common/singleton.h"
#include "core/address_space.h"

namespace Core {

class MemoryManager {
public:
    AddressSpace& GetAddressSpace() noexcept { return address_space_; }

private:
    AddressSpace address_space_{};
};

using Memory = Common::Singleton<MemoryManager>;

} // namespace Core
