// Link against the staged arm64 runtime. Exercise the real kernel import dispatcher.
#include "aot_runtime_api.hpp"
#include "aot_services.hpp"
#include "native_direct_memory.hpp"
#include "test_check.hpp"
#include <sys/mman.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

namespace {
using armgt::aot::DirectMemory;
constexpr Address entry = 0x10000001000, resume = entry + 16, batch = entry + 32;
constexpr auto page = DirectMemory::page;
struct Entry {
    Address start, offset, length;
    uint8_t protection, type;
    uint16_t padding;
    int operation;
};
static_assert(sizeof(Entry) == 32);
Entry* table;
Address base;
int done = -1;
bool passed;

void Begin(ThreadState* cpu) {
    auto& memory = *armgt::aot::active_direct_memory();
    Address off = 0;
    for (unsigned i = 0; i < 4; ++i) {
        ARMGT_CHECK(!memory.allocate(0, 4 * page, page, page, 0, &off) && off == i * page);
    }
    ARMGT_CHECK(!memory.reserve(&base, 3 * page, 0, page));
    table = static_cast<Entry*>(mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
    ARMGT_CHECK(table != MAP_FAILED);
    // One combined mapping over two allocations, then a single fixed mapping.
    table[0] = {base, page, page, 3};
    table[1] = {base + page, 2 * page, page, 3};
    table[2] = {base + 2 * page, 3 * page, page, 1};
    ARMGT_CHECK(!mprotect(table, page, PROT_READ));
    cpu->gpr[DI] = reinterpret_cast<Address>(table);
    cpu->gpr[SI] = 3;
    cpu->gpr[DX] = reinterpret_cast<Address>(&done);
    cpu->gpr[SP] -= sizeof(Address);
    *reinterpret_cast<Address*>(cpu->gpr[SP]) = resume;
    cpu->pc = batch;
}
void Finish(ThreadState* cpu) {
    ARMGT_CHECK(!cpu->gpr[AX] && done == 3);
    auto& memory = *armgt::aot::active_direct_memory();
    DirectMemory::VirtualQueryInfo info{};
    ARMGT_CHECK(!memory.release(0, page, true));
    ARMGT_CHECK(memory.query_virtual(base, false, info) && info.offset == page);
    ARMGT_CHECK(!memory.release(2 * page, page, true));
    ARMGT_CHECK(!memory.query_virtual(base + page, false, info));
    ARMGT_CHECK(memory.query_virtual(base + 2 * page, false, info) && info.protection == 1);
    // The host can reuse the released page before the guest unmaps it.
    mach_vm_address_t hole = base + page;
    ARMGT_CHECK(mach_vm_allocate(mach_task_self(), &hole, page, VM_FLAGS_FIXED) == KERN_SUCCESS);
    *reinterpret_cast<unsigned*>(hole) = 123;
    // Physical release already removed the middle page. A duplicate unmap
    // must not abort the batch before the still-live last page is retired.
    ARMGT_CHECK(!mprotect(table, page, PROT_READ | PROT_WRITE));
    table[0] = {base, 0, page, 0, 0, 0, 1};
    table[1] = {base + page, 0, page, 0, 0, 0, 1};
    table[2] = {base + 2 * page, 0, page, 0, 0, 0, 1};
    done = -1;
    cpu->gpr[DI] = reinterpret_cast<Address>(table);
    cpu->gpr[SI] = 3;
    cpu->gpr[DX] = reinterpret_cast<Address>(&done);
    cpu->gpr[SP] -= sizeof(Address);
    *reinterpret_cast<Address*>(cpu->gpr[SP]) = resume + 1;
    cpu->pc = batch;
}
void AfterUnmap(ThreadState* cpu) {
    ARMGT_CHECK(!cpu->gpr[AX] && done == 3);
    auto& memory = *armgt::aot::active_direct_memory();
    DirectMemory::VirtualQueryInfo info{};
    ARMGT_CHECK(!memory.query_virtual(base, false, info));
    ARMGT_CHECK(!memory.query_virtual(base + 2 * page, false, info));
    ARMGT_CHECK(*reinterpret_cast<unsigned*>(base + page) == 123);
    ARMGT_CHECK(mach_vm_deallocate(mach_task_self(), base + page, page) == KERN_SUCCESS);
    ARMGT_CHECK(!memory.release(0, 4 * page, false));
    ARMGT_CHECK(!memory.query_virtual(base, false, info));
    ARMGT_CHECK(!memory.query_virtual(base + 2 * page, false, info));
    ARMGT_CHECK(!munmap(table, page));
    passed = true;
    cpu->pc = UINT64_MAX;
}
}
int main(int argc, char** argv) {
    const TlsTemplate tls{0, 0, 16, 16};
    const Target targets[]{{entry, Begin}, {resume, Finish}, {resume + 1, AfterUnmap}};
    const Import imp{batch, "batch-test", KernelFunction::BatchMap};
    const Module module{"batch-test", entry, batch + 16, entry, 0};
    const AotImageDesc desc{.targets = targets, .target_count = 3, .direct_memory_size = 1 << 24,
        .guard_address = 0x10100000000, .tls_templates = &tls, .tls_template_count = 1,
        .images = &module, .image_count = 1, .startup = &module, .startup_count = 1,
        .imports = &imp, .import_count = 1};
    return armgt_aot_main(argc, argv, &desc) == 1 && passed ? 0 : 1;
}
