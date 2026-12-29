#pragma once

// PK8 - CpuFirst=1: the threads the neural card waits for run on the fast cores, first in line and at full clock (off by default).
//
// WHAT THIS IS FOR
//
// Between two evaluates the neural card has nothing to do but wait for one thread of ours to wake up and record the next frame,
// about 1.3 ms (R386's recording hold). That thread sleeps most of the time, which is what Windows takes for background work: it
// may put it on an efficiency core, behind the game's own threads, at a low clock. Three threads matter: the bridge thread, the
// one that presents, and the one that times arrivals for FrameCapAuto.
//
// THE CONTRACT
//   - Key CpuFirst=1 in mgpu.ini, read once. Absent or 0: nothing is set; the measurement below still runs.
//   - Each thread sets itself: priority HIGHEST within the process's class, no execution-speed throttling, and - only on a processor
//     with two kinds of cores - the fast ones as its CPU set. A CPU set is a preference Windows keeps, not a hard mask. The
//     game's threads and the process are not touched.
//   - A refusal is logged and is not an error.
//   - One line every 1200 frames either way: the time to record a frame, until its evaluate was submitted and in all, and
//     how often that ran on a fast core. Bridge thread only.

namespace mgpu::cpu
{
void here(const char *who);                      // the calling thread, once; later calls are one thread-local load
void recorded(double first_ms, double all_ms);   // one frame: until the evaluate was on its way, until everything was
}
