// Link against the staged arm64 runtime with the graphics translation unit's include flags.
#include "armgt/shm_ring.hpp"
#include "core/libraries/videoout/driver.h"
#include "test_check.hpp"
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

using namespace armgt;
using namespace Libraries::VideoOut;

int main() {
    // Create a private port first, then connect it to a controlled daemon on submit.
    unsetenv("ARMGT_SHM_PATH");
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
    // The staged runtime's reverse reader lives until process exit.
    std::_Exit(0);
}
