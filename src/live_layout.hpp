#pragma once

// MGPU Bridge - PK11 LiveTrace=1: the shared memory another program can read while the game runs. No Windows header in here: the
// reader includes this file as it is.
//
//   name    Local\MGPU-LiveTrace       one page of facts (with TinyAI=1 also what it has learned and done: tiny_ai.hpp), then CAP events, the newest over the oldest
//   an event = something happened to the game's frame number `frame` at `t` (the performance counter; `hz` of it a second)
//   to read one: seq == its number + 1 before and after copying it. Anything else: it is being written, or gone already.
//
// It carries times and frame numbers. Nothing of any picture.

#include <atomic>
#include <cstdint>
#include <cstring>

#include "tiny_ai.hpp"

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
    ARRIVED = 9u,      // TinyAI=1: it is across the link. arg: how long the rule had guessed that would take from STARTED on, in fiftieths of a ms, and above
                       // bit 16 the forecast's guess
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
    std::atomic<std::uint32_t> tiny_n;            // PK16: odd while `tiny` is being written, 0 as long as there is nothing
    std::uint32_t tiny_size;                      // of `tiny`: another size, another build
    tiny::facts tiny;
    std::uint8_t rest[4096 - 40 - sizeof(tiny::facts)];
    event at[CAP];
};
static_assert(sizeof(event) == 32 && sizeof(page) == 4096 + 32 * CAP);

inline void tell(page &p, const tiny::facts &f)   // one writer
{
    const std::uint32_t n = p.tiny_n.load(std::memory_order_relaxed);
    p.tiny_n.store(n | 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    p.tiny_size = (std::uint32_t)sizeof(tiny::facts); std::memcpy(&p.tiny, &f, sizeof f);
    p.tiny_n.store((n | 1u) + 1u, std::memory_order_release);
}

// false: nothing there, another build, or it was being written (ask again)
inline bool told(const page &p, tiny::facts &f)
{
    const std::uint32_t n = p.tiny_n.load(std::memory_order_acquire);
    if (n == 0u || (n & 1u) != 0u || p.tiny_size != sizeof(tiny::facts)) return false;
    std::memcpy(&f, &p.tiny, sizeof f);
    std::atomic_thread_fence(std::memory_order_acquire);
    return p.tiny_n.load(std::memory_order_relaxed) == n;
}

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
