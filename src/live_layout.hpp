#pragma once

// MGPU Bridge - PK11 LiveTrace=1: the shared memory another program can read while the game runs. No Windows header in here: the
// reader includes this file as it is.
//
//   name    Local\MGPU-LiveTrace       one page of facts, then CAP events, the newest over the oldest
//   an event = something happened to the game's frame number `frame` at `t` (the performance counter; `hz` of it a second)
//   to read one: seq == its number + 1 before and after copying it. Anything else: it is being written, or gone already.
//
// It carries times and frame numbers. Nothing of any picture.

#include <atomic>
#include <cstdint>

namespace mgpu::live
{
constexpr std::uint32_t MAGIC = 0x544C474Du;      // "MGLT"
constexpr std::uint32_t VERSION = 1u;
constexpr std::uint32_t CAP = 8192u;              // about 25 s at 50 frames a second

enum kind : std::uint32_t
{
    STARTED = 1u,      // the game began this frame's step: it reads the input now (only with FrameCapTick=1 and a game with Reflex)
    HANDED = 2u,       // the game's own thread is done with it
    AHEAD = 3u,        // ShowAhead=1: the picture with the moved change exists
    DONE = 4u,         // the model has finished it
    SHOWN_BETWEEN = 5u,   // a generated picture on the way to it was presented; arg = 0, 1, 2 within the pair
    SHOWN = 6u,        // it was presented; arg = 1 when that was the picture with the moved change
    ARMED = 7u,        // the stream started: frame numbers begin again
    MATCHED = 8u,      // AheadCheck=1: how much of the model's change to this frame the picture with the moved change had right. arg: that share in
                       // thousandths, and above bit 16 the share it would have had without the map (AheadTrust)
};

struct event
{
    std::atomic<std::uint64_t> seq;
    std::uint64_t frame;
    std::int64_t t;
    std::uint32_t what, arg;
};

struct page
{
    std::uint32_t magic, version, pid, cap;
    std::int64_t hz;
    std::atomic<std::uint64_t> head;              // events written so far
    std::uint8_t rest[4096 - 32];
    event at[CAP];
};
static_assert(sizeof(event) == 32 && sizeof(page) == 4096 + 32 * CAP);

inline void put(page &p, std::uint32_t what, std::uint64_t frame, std::int64_t t, std::uint32_t arg)
{
    const std::uint64_t n = p.head.fetch_add(1u, std::memory_order_relaxed);
    event &e = p.at[n % CAP];
    e.seq.store(0u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    e.frame = frame; e.t = t; e.what = what; e.arg = arg;
    e.seq.store(n + 1u, std::memory_order_release);
}

struct copy { std::uint64_t frame; std::int64_t t; std::uint32_t what, arg; };

// Event number n. false: not written yet, being written, or already overwritten.
inline bool get(const page &p, std::uint64_t n, copy &c)
{
    const event &e = p.at[n % CAP];
    if (e.seq.load(std::memory_order_acquire) != n + 1u) return false;
    c.frame = e.frame; c.t = e.t; c.what = e.what; c.arg = e.arg;
    std::atomic_thread_fence(std::memory_order_acquire);
    return e.seq.load(std::memory_order_relaxed) == n + 1u;
}
}
