#import <Metal/Metal.h>
#include "../cpu-arm64/native_direct_memory.hpp"
#include "armgt/native_memory_backing.hpp"
#include <spawn.h>
#include <sys/wait.h>
#include <array>
extern char** environ;
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <thread>

extern "C" void armgt_guest_4000(void*);
extern "C" void armgt_guest_4007(void*);
extern "C" void armgt_guest_400e(void*);
extern "C" void armgt_guest_4019(void*);

// Rellume's x86-64 register file starts with RIP followed by the general registers.
struct alignas(16) CpuState {
    std::uint64_t rip, rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi;
    std::array<std::uint64_t, 55> rest;
};

void check_mapping_edits(armgt::aot::DirectMemory& memory);

void check_direct_memory(char* peer) {
    using Memory = armgt::aot::DirectMemory;
    using Addr = Memory::Address;
    constexpr Addr page = Memory::page;
    Memory memory(8 * page);
    Addr offset = 0, base = 0;
    assert(memory.allocate(page, 8*page, 3*page, page, 3, &offset) == 0 && offset == page);
    assert(memory.reserve(&base, 5*page, 0, 4*page) == 0 && base % (4*page) == 0);
    Addr address = base + page;
    assert(memory.map(&address,3*page,0x33,0x10,offset,0) == 0);
    Addr alias = 0;
    assert(memory.map(&alias,page,0x33,0,offset,0) == EBUSY && alias == 0);
    memory.enable_aliases();
    assert(memory.map(&alias,page,0x33,0,offset,0) == 0 && alias != address);
    CpuState cpu{.rip=0x400e, .rdi=address};
    armgt_guest_400e(&cpu);
    assert(cpu.rip == 0x4019 && cpu.rax == 0);
    pid_t child;
    char* args[] = {peer, const_cast<char*>(memory.backing_path().c_str()), nullptr};
    posix_spawn_file_actions_t actions;
    assert(posix_spawn_file_actions_init(&actions) == 0);
    int peer_fd = -1;
    if (const char* encoded = std::getenv(armgt::kNativeDirectFdEnv)) {
        const int fd = std::stoi(encoded);
        peer_fd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
        assert(peer_fd >= 0);
        assert(posix_spawn_file_actions_adddup2(&actions, peer_fd, fd) == 0);
    }
    assert(posix_spawn(&child, peer, &actions, nullptr, args, environ) == 0);
    assert(posix_spawn_file_actions_destroy(&actions) == 0);
    if (peer_fd >= 0) close(peer_fd);
    int status;
    assert(waitpid(child,&status,0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    cpu = {.rip=0x400e, .rdi=alias};
    armgt_guest_400e(&cpu);
    assert(cpu.rax == 0x2a2a2a2a && cpu.rip == 0x4019);
    cpu = {.rip=0x4019, .rdi=alias+4};
    armgt_guest_4019(&cpu);
    assert(cpu.rax == 0x2a && cpu.rip == 0x4023);
    assert(*reinterpret_cast<uint32_t*>(address + 4) == 0x2a2a6a2a);
    assert(memory.release(offset+page,page,true) == 0);
    assert(memory.release(offset+page,page,true) == ENOENT);
    assert(memory.release(offset,3*page,true) == ENOENT);
    Addr recycled;
    assert(memory.allocate(offset,offset+3*page,page,page,0,&recycled)==0 && recycled==offset+page);
    // The Metal process can map the physical backing even when Mach protects the guest VA.
    Addr gpu = 0x2900000000;
    Memory::VirtualQueryInfo info;
    Addr observed_address = 0, observed_offset = 0;
    memory.set_observers([&](Addr a, Addr, Addr off, unsigned, const std::string&) {
        observed_address = a;
        observed_offset = off;
    }, {});
    assert(memory.map(&gpu, 2 * page, 0x30, 0x10, offset, page) == 0);
    assert(gpu == 0x2900000000 && observed_address == gpu && observed_offset == offset);
    assert(memory.query_virtual(gpu, false, info) && info.offset == offset && info.protection == 0x30);
    assert(memory.map(&gpu, page, 0x30, 0x90, offset, page) == ENOMEM);
    assert(memory.protect(gpu, page, 0x33) != 0);
    assert(memory.map(&gpu, page, 0x33, 0x10, offset, page) != 0);
    assert(memory.unmap(gpu, page) == 0 && !memory.query_virtual(gpu, false, info));
    assert(memory.query_virtual(gpu + page, false, info) && info.offset == offset + page);
    assert(memory.unmap(address, page) == 0);
    assert(*reinterpret_cast<uint32_t*>(alias + 4) == 0x2a2a6a2a);
    assert(memory.release(offset,3*page,true) == 0);
    assert(memory.unmap(alias,page) == 0);
    assert(memory.unmap(base,page) == 0);
    assert(memory.unmap(base+4*page,page) == 0);
    memory.set_observers({}, {});
    check_mapping_edits(memory);
}

void check_mapping_edits(armgt::aot::DirectMemory& memory) {
    using Memory = armgt::aot::DirectMemory;
    using Addr = Memory::Address;
    constexpr Addr page = Memory::page;
    Addr physical = 0, base = 0;
    assert(memory.allocate(0, 8 * page, 8 * page, page, 3, &physical) == 0);
    assert(memory.reserve(&base, 8 * page, 0, page) == 0);
    Memory::VirtualQueryInfo info;
    assert(!memory.query_virtual(base, false, info));
    Addr probe = base + 3 * page;
    assert(memory.map(&probe, page, 0x33, 0x10, physical + 3 * page, page) == 0);
    assert(memory.query_virtual(base, true, info));
    assert(info.start == probe && info.end == probe + page && info.memory_type == 3);
    assert(!memory.query_virtual(probe - 1, false, info));
    assert(memory.query_virtual(probe - 1, true, info) && info.start == probe);
    assert(memory.query_virtual(probe + page - 1, false, info) && info.start == probe);
    assert(!memory.query_virtual(probe + page, false, info));
    assert(memory.map(&base, 8 * page, 0x33, 0x10, physical, page) == 0);
    const auto at = [&](unsigned i) { return base + i * page; };
    for (unsigned i = 0; i < 8; ++i) *reinterpret_cast<unsigned*>(at(i)) = 100 + i;
    const auto check = [&](unsigned i, unsigned first, unsigned end, unsigned offset, int prot) {
        assert(memory.query_virtual(at(i), false, info));
        assert(info.start == at(first) && info.end == at(end) && info.offset == physical + offset * page);
        assert(info.is_direct && info.protection == prot && info.memory_type == 3);
    };
    assert(memory.protect(at(1), 5 * page, 0x31) == 0);
    assert(memory.protect(at(2), 2 * page, 0x33) == 0);
    check(0, 0, 1, 0, 0x33);
    check(1, 1, 2, 1, 0x31);
    check(3, 2, 4, 2, 0x33);
    check(4, 4, 6, 4, 0x31);
    check(7, 6, 8, 6, 0x33);
    Addr middle = at(1);
    assert(memory.map(&middle, 3 * page, 0x33, 0x10, physical + 4 * page, page) == 0);
    assert(memory.map(&middle, 3 * page, 0x33, 0x10, physical + 5 * page, page) == 0);
    check(1, 1, 4, 5, 0x33);
    assert(*reinterpret_cast<unsigned*>(at(2)) == 106);
    assert(memory.release(physical + 6 * page, page, true) == 0);
    assert(!memory.query_virtual(at(2), false, info));
    assert(!memory.query_virtual(at(6), false, info));
    check(1, 1, 2, 5, 0x33);
    check(3, 3, 4, 7, 0x33);
    check(7, 7, 8, 7, 0x33);
    assert(memory.protect(at(1), 3 * page, 0x33) == EINVAL);
    assert(memory.query_virtual(at(2), true, info) && info.start == at(3));
    assert(memory.query_virtual(at(6), true, info) && info.start == at(7));
    // Sparse unmap across the released hole at at(6) unmaps [at(3), at(6))
    // without disturbing at(7), matching Orbis munmap / BatchMap OP_UNMAP.
    assert(memory.unmap(at(3), 4 * page) == 0);
    assert(!memory.query_virtual(at(3), false, info));
    assert(!memory.query_virtual(at(4), false, info));
    assert(!memory.query_virtual(at(5), false, info));
    assert(!memory.query_virtual(at(6), false, info));
    check(7, 7, 8, 7, 0x33);
    assert(memory.query_virtual(at(2), true, info) && info.start == at(7));
    assert(memory.release(physical, 8 * page, false) == 0);
    for (unsigned i = 0; i < 8; ++i) assert(!memory.query_virtual(at(i), false, info));

    // Fixed virtual pages with descending backing offsets preserve aliases.
    // A missing physical page publishes the completed prefix only.
    assert(memory.allocate(0, 8 * page, 8 * page, page, 3, &physical) == 0);
    base = 0;
    assert(memory.reserve(&base, 8 * page, 0, page) == 0);
    assert(memory.map(&base, 8 * page, 0x33, 0x10, physical, page) == 0);
    for (unsigned i = 0; i < 8; ++i) *reinterpret_cast<unsigned*>(at(i)) = 200 + i;
    std::array<Addr, 4> offsets{physical + 7 * page, physical + 6 * page,
                                physical + 8 * page, physical + 4 * page};
    std::size_t published = 0, batches = 0, singles = 0, mapped = 0;
    memory.set_observers([&](Addr, Addr, Addr, unsigned, const std::string&) { ++singles; }, {},
        [&](Addr first, Addr stride, unsigned prot, std::span<const Addr> pages, const std::string& path) {
            assert(first == base && stride == page && prot == 0x12 && path == memory.backing_path());
            assert(!pages.empty() && pages.size() <= offsets.size());
            for (std::size_t i = 0; i < pages.size(); ++i) assert(pages[i] == offsets[i]);
            published = pages.size();
            ++batches;
        });
    singles = 0;
    assert(memory.map_fixed_pages(base, page, 0x12, offsets, mapped) == ENOMEM);
    assert(mapped == 2 && batches == 1 && published == 2 && !singles);
    check(0, 0, 1, 7, 0x12);
    check(1, 1, 2, 6, 0x12);
    check(2, 2, 8, 2, 0x33);
    assert(*reinterpret_cast<unsigned*>(at(1)) == 206);
    offsets[2] = physical + 5 * page;
    assert(memory.map_fixed_pages(base, page, 0x12, offsets, mapped) == 0);
    assert(mapped == 4 && batches == 2 && published == 4 && !singles);
    *reinterpret_cast<unsigned*>(at(5)) = 209;
    assert(*reinterpret_cast<unsigned*>(at(2)) == 209);
    assert(memory.map_fixed_pages(base, page, 4, offsets, mapped) == EACCES);
    assert(mapped == 0 && batches == 2);
    memory.set_observers([&](Addr, Addr, Addr, unsigned, const std::string&) { ++singles; }, {});
    singles = 0;
    assert(memory.map_fixed_pages(base, page, 0x12, offsets, mapped) == 0);
    assert(mapped == 4 && singles == 4);
    memory.set_observers({}, {});
    assert(memory.release(physical, 8 * page, true) == 0);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    check_direct_memory(argv[1]);
    constexpr std::uint32_t count = 2'000'000;
    alignas(16) std::uint32_t shared = 0;
    std::barrier start{2};
    auto worker = [&] {
        CpuState cpu{.rip = 0x4000, .rcx = count, .rdi = reinterpret_cast<uintptr_t>(&shared)};
        start.arrive_and_wait();
        armgt_guest_4000(&cpu);
        assert(cpu.rip == 0x4007 && cpu.rcx == 0);
    };
    std::thread peer(worker);
    worker();
    peer.join();
    assert(shared == 2 * count);

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLBuffer> label = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        assert(label);
        *static_cast<uint32_t*>(label.contents) = 0;
        CpuState cpu{.rip = 0x4007, .rax = reinterpret_cast<uintptr_t>(label.contents), .rdx = 0x01010101};
        std::atomic<bool> started{}, finished{};
        std::thread guest([&] {
            started.store(true, std::memory_order_release);
            armgt_guest_4007(&cpu);
            finished.store(true, std::memory_order_release);
        });
        while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        assert(!finished.load(std::memory_order_acquire));
        id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:label range:NSMakeRange(0,4) value:1];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        guest.join();
        assert(cpu.rip == 0x400e && cpu.rsi == 0x01010101);
    }
}
