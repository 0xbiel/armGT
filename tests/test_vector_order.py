"""Two threads pass messages through generated vector code. x86 never shows the flag before the data.

    test_vector_order.py [SECONDS]   needs capstone, like the rest of the stage tools
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from capstone import CS_ARCH_X86, CS_MODE_64, Cs

CPU = Path(__file__).resolve().parent.parent / "cpu-arm64"
sys.path.insert(0, str(CPU))
from aot_vectors import lower_vector  # noqa: E402

CODE = {
    0x1000: bytes.fromhex("c5fc1107"),    # vmovups [rdi], ymm0
    0x1010: bytes.fromhex("c5f9d60e"),    # vmovq   [rsi], xmm1
    0x1020: bytes.fromhex("c5fa7e0e"),    # vmovq   xmm1, [rsi]
    0x1030: bytes.fromhex("c5fc1007"),    # vmovups ymm0, [rdi]
}
MAIN = r"""
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
alignas(128) static uint64_t data_words[4 * 64 * 16], flags[64 * 16];
int main(int, char** argv) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::atoi(argv[1]));
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        ThreadState s{};
        for (uint64_t n = 1; !stop.load(std::memory_order_relaxed); ++n) {
            const auto k = n * 7 % 64;
            s.gpr[DI] = Address(&data_words[k * 64]);
            s.gpr[SI] = Address(&flags[(k * 5 % 64) * 16]);
            s.xmm[0] = s.ymm_high[0] = vreinterpretq_u32_u64(vdupq_n_u64(n));
            s.xmm[1] = s.xmm[0];
            armgt_guest_1000(&s);
            armgt_guest_1010(&s);
        }
    });
    ThreadState s{};
    unsigned long long wrong = 0, reads = 0;
    for (uint64_t n = 1; (n & 1023) || std::chrono::steady_clock::now() < until; ++n) {
        const auto k = n * 7 % 64;
        s.gpr[DI] = Address(&data_words[k * 64]);
        s.gpr[SI] = Address(&flags[(k * 5 % 64) * 16]);
        armgt_guest_1020(&s);
        armgt_guest_1030(&s);
        const auto flag = vgetq_lane_u64(vreinterpretq_u64_u32(s.xmm[1]), 0);
        const auto data = vgetq_lane_u64(vreinterpretq_u64_u32(s.ymm_high[0]), 1);
        wrong += data < flag;
        ++reads;
    }
    stop = true;
    writer.join();
    std::printf("%llu %llu\n", wrong, reads);
}
"""


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 2
    decoder = Cs(CS_ARCH_X86, CS_MODE_64)
    decoder.detail = True
    source = '#include "aot_state.hpp"\n#include "aot_x87.hpp"\n#include <cstdlib>\n#include <cstring>\n'
    for address, code in CODE.items():
        source += lower_vector(next(decoder.disasm(code, address))).replace('extern "C" void', 'extern "C" __attribute__((noinline)) void')
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "order.cpp").write_text(source + MAIN)
        results = {}
        for name, flags in (("without ordering", ["-DARMGT_UNORDERED_VECTORS"]), ("generated code", [])):
            binary = str(Path(tmp) / name.replace(" ", "-"))
            subprocess.run(["xcrun", "clang++", "-std=c++20", "-O2", "-arch", "arm64", "-I", str(CPU), *flags,
                            str(Path(tmp) / "order.cpp"), "-o", binary], check=True)
            wrong, reads = map(int, subprocess.check_output([binary, str(int(seconds * 1000))], text=True).split())
            results[name] = wrong
            print(f"{name}: {wrong} of {reads} messages arrived before their data")
    if results["generated code"]:
        sys.exit("vector memory accesses are out of order")


if __name__ == "__main__":
    main()
