#pragma once

// MGPU Bridge - PK11 LiveTrace=1: every frame's times, for a program that draws them while the game runs (off by default)
//
// The log has one line every 1200 frames. That says how a run was, and not which frame came late. This writes one event of 32
// bytes per thing that happens to a frame (live_layout.hpp) into shared memory of its own.
//
// THE CONTRACT
//   - LiveTrace=1 in mgpu.ini, read where the stream arms. Without it every call below is one relaxed load.
//   - A call costs a counter, a clock reading and 32 bytes. No lock, no wait, no file, no graphics card.
//   - Any thread may call. The memory stays until the game ends.

namespace mgpu::tiny { struct facts; }
namespace mgpu::live
{
void arm(bool on);
void mark(unsigned what, unsigned long long frame, unsigned arg = 0u);
void mark_at(unsigned what, unsigned long long frame, double t_ms, unsigned arg = 0u);   // t_ms: the performance counter in ms
void tell(const mgpu::tiny::facts &f);                                // PK16: what TinyAI=1 has done, one writer
unsigned long long finished();                                        // the frame the model finished last
}
