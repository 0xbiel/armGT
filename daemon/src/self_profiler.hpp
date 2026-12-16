#pragma once

// In-process sampling profiler for when task_for_pid tools (sample, lldb, Instruments) are
// unavailable. ARMGT_SELF_PROFILE=<trigger path>: when that file appears it is removed and every
// other thread is sampled at ~1 kHz for N seconds (N = first number in the file, default 5).
// Stacks come from the frame-pointer chain. The result goes to <trigger path>.out:
//   slide <hex>                      (main image ASLR slide, for atos -l)
//   T <thread name> <samples>
//   S <count> <pc> <ret1> <ret2> ...  (one line per distinct stack, under its thread)
// Threads are suspended only while their registers and stack words are copied into
// preallocated buffers, so the sampler never allocates while another thread is stopped.

#include <cstdint>

namespace armgt {
void StartSelfProfilerFromEnv();
}
