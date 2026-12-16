#pragma once
#include "common/singleton.h"
#include "common/types.h"
#include "core/address_space.h"

#include <cstddef>

namespace Core {

class MemoryManager {
public:
    AddressSpace& GetAddressSpace() noexcept { return address_space_; }

    bool IsValidMapping(VAddr addr, std::size_t size = 1) const noexcept {
        return addr >= 0x10000u && size > 0;
    }

private:
    AddressSpace address_space_{};
};

using Memory = Common::Singleton<MemoryManager>;

}  // namespace Core
