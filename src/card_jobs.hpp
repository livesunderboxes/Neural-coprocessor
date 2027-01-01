#pragma once

// MGPU Bridge - PK18 CardTimes=1: where the neural card's time goes, job by job (read-only, off by default)
//
// The log said how long a frame keeps the neural card, and how long the list with the model in it runs. Between the two were 4 ms per frame
// nobody could name (5120x2160, 2026-12-29: 24.3 ms in all; the model's list 12.1, frame generation 6.0, the picture shown ahead 2.0) - in
// a menu as well as in play, less at a lower resolution. This puts a GPU timestamp between all jobs of a frame and says, every 1200
// frames, what every part of the way from "handed to the card" to "seen done" was.
// The two clocks: the processor cannot see the end of a frame before it has ended, and in the quickest of the last 64 frames it saw it at once.
// That sets one clock against the other, to the time such a wake-up takes at best (some tens of us), and follows their drift.
// The presents run on a queue of their own, beside the frame's jobs; what they take is told apart.
//
// THE CONTRACT: CardTimes=1 in mgpu.ini, read where the stream arms. Without it every call is one load. A timestamp costs the card
// well under a microsecond. Nothing waits, nothing is decided by it. Bridge thread, except show_*: whichever thread presents.

#include <windows.h>
#include <d3d12.h>

namespace mgpu::jobs
{
enum mark : unsigned
{
    UNPACK0, UNPACK1,          // the list of unpack_first.hpp
    AHEAD0, AHEAD1, FRAMES1,   // the list of ahead.hpp: its start, the picture is there, the generated one is there
    LIST0, MODEL0, MODEL1,     // the model's list: its start, the model begins, is done
    LIST1,                     // the end of what follows it
    MARKS
};
struct shares { float all, wait, copy, unpack, between, ahead, frames, before, model, after, seen, present, presents; unsigned frames_n; };   // ms per frame, see card_jobs.cpp

void arm(ID3D12CommandQueue *neural, bool on);
void frame();                                                    // a new frame's jobs begin to be recorded
void at(ID3D12GraphicsCommandList *cl, mark m);
void resolve(ID3D12GraphicsCommandList *cl);                     // in the frame's last list, after every at()
void unmade(mark a, mark b);                                     // the list they were in never ran
void handed(ID3D12Fence *copied, unsigned long long value);      // a list of the frame goes to the card now; the first one counts. It waits for `copied` to reach `value`
void seen();                                                     // the processor sees that all of it has run
void done();                                                     // after that: read, add, and tell every 1200 frames
bool shows();                                                    // one load
void show_begin(ID3D12GraphicsCommandList *cl, ID3D12Device *dev, ID3D12CommandQueue *queue);
void show_end(ID3D12GraphicsCommandList *cl);
void release();                                                  // after the last list has run
bool latest(double &all, double &wait, bool &frames);             // PK23: the frame done() read last, once; false: none since
bool last(shares &s);                                            // the last window; false: none yet
}
