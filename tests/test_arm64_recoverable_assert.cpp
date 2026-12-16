// A shadGT assertion whose message cannot be formatted must still fail recoverably.
// Regression: an ASSERT_MSG naming an invalid DataFormat made NameOf() hit UNREACHABLE while
// the noexcept report_fatal_assertion formatted the message, terminating the daemon.
#include "test_check.hpp"

#include "common/assert.h"
#include "common/recoverable.h"
#include "video_core/amdgpu/pixel_format.h"

#include <cstdio>

int main() {
    bool recovered = false;
    try {
        const Common::RecoverableScope recoverable;
        const auto invalid = static_cast<AmdGpu::DataFormat>(0x3f);
        ASSERT_MSG(false, "bad image format {}", invalid);
    } catch (const Common::RecoverableFailure&) {
        recovered = true;
    }
    ARMGT_CHECK(recovered);
    std::puts("recoverable assertion with unformattable message: ok");
    return 0;
}
