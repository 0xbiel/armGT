// Link against the staged arm64 runtime with the graphics translation unit's include flags.
#include "armgt/shm_ring.hpp"
#include "core/libraries/videoout/driver.h"
#include "test_check.hpp"
#include "aot_services.hpp"
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

using namespace armgt;
using namespace Libraries::VideoOut;

int main() {
    // Create a private port first, then connect it to a controlled daemon on submit.
    unsetenv("ARMGT_SHM_PATH");
    setenv("ARMGT_USER_NAME", "First", 1);
    setenv("ARMGT_USER_NAME_2", "Second", 1);
    VideoOutDriver driver(1920, 1080);
    auto* port = driver.GetPort(1);
    for (int i = 0; i < 3; ++i) port->buffer_slots[i].group_index = 0;
    port->prev_index = 0;
    port->buffer_labels[0] = 1;
    char path[] = "/tmp/armgt-flip-XXXXXX";
    int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && !ftruncate(fd, sizeof(SharedSessionLayout)));
    auto* session = static_cast<SharedSessionLayout*>(mmap(nullptr, sizeof(SharedSessionLayout),
        PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    ARMGT_CHECK(session != MAP_FAILED);
    close(fd);
    InitSharedSession(session, getpid());
    session->daemon_ready.store(1);
    setenv("ARMGT_SHM_PATH", path, 1);
    alarm(5);
    std::thread attach([&] {
        auto& rpc = session->rpc;
        while (rpc.state.load() != static_cast<uint32_t>(RpcState::RequestReady)) std::this_thread::yield();
        ARMGT_CHECK(rpc.request.opcode == Opcode::AttachSession);
        unlink(path);
        rpc.status = static_cast<int>(Status::Ok);
        rpc.state.store(static_cast<uint32_t>(RpcState::ResponseReady));
        WakeRpcWaiterIfSleeping(session);
    });
    ARMGT_CHECK(driver.SubmitFlip(port, 1, 41));
    attach.join();
    // The following flip completions also fence the two input messages.
    for (int i = 1; i <= 2; ++i) {
        ReversePacket packet{};
        packet.opcode = i == 1 ? ReverseOpcode::GuestPadInput : ReverseOpcode::GuestPadInput2;
        packet.payload.pad.buttons = i;
        packet.payload.pad.sticks[0] = 100 + i;
        packet.payload.pad.r2 = 200 + i;
        ARMGT_CHECK(ReverseRingTryPush(session, packet));
    }
    // Delay the daemon reply. Even with triple buffering, the old label must stay locked.
    ARMGT_CHECK(port->flip_status.count == 0 && port->flip_status.flip_pending_num == 1);
    ARMGT_CHECK(port->buffer_labels[0] == 1);
    ARMGT_CHECK(driver.SubmitFlip(port, 2, 42));
    for (int i = 1; i <= 2; ++i) {
        CommandPacket request{};
        ARMGT_CHECK(RingTryPop(session, request) && request.opcode == Opcode::VideoOutSubmitFlip);
        ARMGT_CHECK(request.payload.video_flip.flip_arg == 40 + i);
        ReversePacket result{};
        result.opcode = i == 1 ? ReverseOpcode::VideoOutFlipCompleted : ReverseOpcode::VideoOutFlipRejected;
        result.payload.video_flip = request.payload.video_flip;
        ARMGT_CHECK(ReverseRingTryPush(session, result));
        for (;;) {
            std::unique_lock lock(port->port_mutex);
            if (port->flip_status.flip_pending_num == 2 - i) {
                ARMGT_CHECK(port->flip_status.count == 1 && port->flip_status.current_buffer == 1);
                ARMGT_CHECK(port->flip_status.flip_arg == 41);
                break;
            }
            lock.unlock();
            std::this_thread::yield();
        }
    }
    ARMGT_CHECK(port->buffer_labels[0] == 0);
    using namespace armgt::aot;
    auto invoke = [](const char* nid, uintptr_t a, uintptr_t b = 0, uintptr_t c = 0) {
        ThreadState state{};
        ServiceCall call{state, nid};
        state.gpr[DI] = a;
        state.gpr[SI] = b;
        state.gpr[DX] = c;
        auto fn = find_service(nid);
        ARMGT_CHECK(fn && fn(call));
        return int32_t(state.gpr[AX]);
    };
    const char* mode = getenv("ARMGT_LOCAL_PADS");
    bool separate = mode && !strcmp(mode, "independent");
    bool two = separate || (mode && !strcmp(mode, "mirror"));
    int32_t users[4]{}, event[2]{};
    ARMGT_CHECK(invoke("'fPhymKNvK-A'", uintptr_t(users)) == 0);
    ARMGT_CHECK(users[0] == 1 && users[1] == (two ? 2 : -1) && users[2] == -1 && users[3] == -1);
    for (int user = 1; user <= (two ? 2 : 1); ++user) {
        ARMGT_CHECK(invoke("'yH17Q6NWtVg'", uintptr_t(event)) == 0 && !event[0] && event[1] == user);
        char name[17]{};
        ARMGT_CHECK(invoke("'1xxcMiGu2fo'", user, uintptr_t(name), sizeof(name)) == 0);
        ARMGT_CHECK(!strcmp(name, user == 1 ? "First" : "Second"));
        ARMGT_CHECK(invoke("'xk0AcarP3V4'", user) == user);
        ARMGT_CHECK(invoke("'u1GRHp+oWoY'", user) == user);
        if (two) ARMGT_CHECK(invoke("'WFIiSfXGUq8'", user) == user);
        for (int read = 0; read < 2; ++read) {
            alignas(16) uint8_t bytes[256]{};
            ARMGT_CHECK(invoke(read ? "'q1cHNfGycLI'" : "'YndgXqQVV7c'", user, uintptr_t(bytes), 1) == read);
            int source = separate ? user : 1;
            ARMGT_CHECK(bytes[0] == source && bytes[4] == 100 + source && bytes[9] == 200 + source);
        }
    }
    ARMGT_CHECK(invoke("'yH17Q6NWtVg'", uintptr_t(event)) < 0);
    // The staged runtime's reverse reader lives until process exit.
    std::_Exit(0);
}
