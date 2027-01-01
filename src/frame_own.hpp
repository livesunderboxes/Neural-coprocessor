#pragma once
// PK21 (MVecOwn=1): which frame does a DLSS call belong to?
//
// The game hands its vectors to DLSS while it records a frame, and hands the frame over later, from another thread. Until 2.0-t16 the bridge copied the vectors when
// the frame was handed over (R315b, TAIL). That is the same buffer, and the same bytes as long as the game has not begun to draw the next frame into it. When Present
// had made the game wait, it had: the run of 2026-12-30 11:54 has 59 frames that were handed over more than 22 ms after the step of the next one had begun, and in
// 22 of them the picture shown ahead had 0 to 25 % of the model's change right, against 80 % in the frames beside them - half drawn vectors. (0.2 % of all others.)
// In 4 of them even the DLSS call of the next frame had been made. The bridge counts calls between two frames: it saw two and then none, took the second frame for
// one without DLSS, and had the model forget what it knew. On the screen both are a flash, one picture long.
//
// So the vectors are copied at the DLSS call, into the place of the frame that call is for. The calls come in the order of the frames: the first one after frame n
// was called for is for frame n + 1, whether n has been handed over or not.
//
// Two things can break that. A game that calls DLSS twice for a frame, and a frame that is never handed over. Both leave the calls ahead for good, while a game that
// had to wait catches up at once: after DRIFT frames in a row it starts again from the frames, and the bridge copies as it did before when a
// game turns out to call twice, for good, or after GIVE_UP new starts within SOON frames, for SOON frames. (It was three starts and for good at first. In the run of
// 2027-01-01 17:15 the game made its swap chain again, lost three frames in four seconds over it, and went without this for the rest of the run.)
// If the game was only late for that long, the count is one behind until it has caught up; the first frame without a call puts that right (one frame goes without).
#include <atomic>

namespace mgpu::own
{
struct owner
{
    static const unsigned MOST = 2u, DRIFT = 16u, GIVE_UP = 8u; static constexpr unsigned long long SOON = 3600ull;
    std::atomic<unsigned long long> newest{0};              // the frame the last call was for
    std::atomic<bool> off{false};
    unsigned long long calls = 0ull, early = 0ull, refused = 0ull;      // written by the calling thread; read for the log
    unsigned long long frames = 0ull, drifted_at = 0ull; unsigned long long refused_then = 0ull; unsigned run = 0u, drifts = 0u, doubles = 0u; bool twice = false;       // written by the thread that hands over

    void reset() { newest.store(0ull); off.store(false); calls = early = refused = frames = drifted_at = refused_then = 0ull; run = drifts = doubles = 0u; twice = false; }

    // A call. sealed: the last frame handed over. Returns the frame it is for; 0: none (too far ahead)
    unsigned long long called(unsigned long long sealed)
    {
        if (off.load(std::memory_order_relaxed)) return 0ull;
        const unsigned long long n = newest.load(std::memory_order_acquire), f = (n > sealed ? n : sealed) + 1ull;
        ++calls;
        if (f > sealed + MOST) { ++refused; return 0ull; }
        if (f > sealed + 1ull) ++early;
        newest.store(f, std::memory_order_release);
        return f;
    }
    bool has(unsigned long long frame) const { return newest.load(std::memory_order_acquire) >= frame; }     // has there been a call for it?

    // Frame f was handed over. Returns true when it had to start again
    bool handed(unsigned long long f)
    {
        ++frames;
        unsigned long long n = newest.load(std::memory_order_acquire);
        if (off.load(std::memory_order_relaxed))
        {   // it was only a bad stretch: try again after a while
            if (twice || frames - drifted_at <= SOON) return false;
            drifts = 0u; run = 0u; newest.store(f); off.store(false); return false;
        }
        run = n > f ? run + 1u : 0u;
        if (run < DRIFT) return false;
        run = 0u; drifts = drifted_at != 0ull && frames - drifted_at > SOON ? 1u : drifts + 1u; drifted_at = frames;
        if (refused - refused_then >= DRIFT / 2u) ++doubles; else doubles = 0u;
        refused_then = refused; twice = doubles >= 2u;
        if (twice || drifts >= GIVE_UP) off.store(true);
        newest.compare_exchange_strong(n, f);
        return true;
    }
};
}
