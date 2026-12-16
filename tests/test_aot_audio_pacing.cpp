#include "aot_audio_pacing.hpp"
#include "test_check.hpp"

using armgt::aot::AudioOutputPacing;

// A 512-frame guest packet feeds a 128-frame device callback. Delay the
// producer for fourteen callbacks once per second, then let it catch up.
static unsigned CountUnderruns(bool adaptive) {
    AudioOutputPacing pacing;
    unsigned underruns = 0;
    std::size_t queued = 0;
    std::size_t produced = 0;
    std::size_t consumed = 0;
    for (unsigned tick = 0; tick < 375 * 6; ++tick) {
        const auto phase = tick % 375;
        if (phase < 100 || phase >= 114) {
            const auto limit = adaptive ? pacing.QueueLimit(512) : 1024;
            while (queued <= limit) {
                queued += 512;
                produced += 512;
            }
        }
        ARMGT_CHECK(queued <= 2048);
        pacing.Rendered(queued, 128);
        if (queued < 128) ++underruns;
        const auto count = std::min<std::size_t>(queued, 128);
        consumed += count;
        queued -= count;
        ARMGT_CHECK(consumed + queued == produced);
    }
    return underruns;
}

int main() {
    AudioOutputPacing port, other;
    ARMGT_CHECK(port.QueueLimit(512) == 1024);
    port.Rendered(128, 128);
    ARMGT_CHECK(port.QueueLimit(512) == 1024);
    port.Rendered(127, 128);
    ARMGT_CHECK(port.QueueLimit(512) == 1536);
    ARMGT_CHECK(port.QueueLimit(256) == 768);
    ARMGT_CHECK(port.QueueLimit(2048) == 4608);
    ARMGT_CHECK(other.QueueLimit(512) == 1024);
    for (unsigned i = 0; i < 375 * 7; ++i) port.Rendered(1024, 128);
    ARMGT_CHECK(port.QueueLimit(512) > 1024 && port.QueueLimit(512) < 1536);
    port.Rendered(0, 128);
    ARMGT_CHECK(port.QueueLimit(512) == 1536);
    for (unsigned i = 0; i < 375 * 8; ++i) port.Rendered(512, 128);
    ARMGT_CHECK(port.QueueLimit(512) == 1024);
    ARMGT_CHECK(CountUnderruns(true) < CountUnderruns(false));
}
