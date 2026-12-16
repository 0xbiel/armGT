// Validate native pages before a PS4 kernel import accesses an output buffer.
#pragma once
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <cstdint>

namespace armgt::aot {
inline bool accessible(const void* pointer, size_t size, vm_prot_t required) {
    mach_vm_address_t at = reinterpret_cast<mach_vm_address_t>(pointer);
    if (size > UINT64_MAX - at) return false;
    const auto end = at + size;
    while (at < end) {
        mach_vm_address_t first = at;
        mach_vm_size_t length = 0;
        vm_region_basic_info_data_64_t info{};
        mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object = MACH_PORT_NULL;
        auto result = mach_vm_region(mach_task_self(),&first,&length,VM_REGION_BASIC_INFO_64,
                                     reinterpret_cast<vm_region_info_t>(&info),&count,&object);
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(),object);
        if (result != KERN_SUCCESS || first > at || length <= at-first ||
            (info.protection & required) != required) return false;
        if (length >= end-first) return true;
        at = first+length;
    }
    return true;
}
}
