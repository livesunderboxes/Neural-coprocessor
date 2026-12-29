#pragma once

// PK3 - FrameCapAuto=1: the game starts a frame only when the neural card is nearly ready for it (off by default).
//
// WHAT THIS IS FOR
//
// The game and the neural stage run at different speeds, and whichever is slower collects a queue in front of it. Every
// frame in a queue is delay, and when the neural card is the slower one the frames it has no time for are dropped, at
// uneven moments. A fixed FrameCap cures both, but the right number moves with the scene, the resolution and the
// quality setting, and one that is a little too high does nothing. This finds the number, frame by frame.
//
// HOW IT DECIDES (controller, below; no Windows, no D3D - tests/auto_cap_test.cpp runs it against a simulated game)
//
//   lead   how long a frame takes from the moment the game may start it until it has crossed the link
//   work   how long the neural card holds a frame; turn: how long it then needs to pick up the next
//   copy   the neural card's own copy, which overlaps the frame before it when the picture arrives in time (LateLatch)
//
// After each present it works out when the neural card will be free for the NEXT frame - what it is doing now, then
// everything already on its way - and lets the game go so that this frame lands just before that. Landing `copy` early
// costs no delay, because the copy has to happen anyway, and it is what keeps the card busy.
//
// The second rule needs no estimate and covers the opposite case, the game's card being the slower one: the game may
// not start frame f+1 while frame f-1 is still on its card. That is "one frame ahead", and it holds back only a queue.

#include <cmath>

namespace mgpu::autocap
{
struct controller
{
    static const unsigned N = 64u;
    static const unsigned WARM = 12u;        // samples of each kind before it holds anything back
    static constexpr double TURN_MAX = 4.0;  // ms

    // estimates, ms
    double lead = 0.0, work = 0.0, turn = 1.0, copy = 0.0, miss = 1.0;   // miss: how far off `lead` usually is
    unsigned lead_n = 0u, work_n = 0u;

    struct mark { unsigned long long f = 0ull; double t = 0.0, lead = 0.0; };
    mark rel[N], arr[N];
    unsigned long long cur = 0ull;           // the frame the neural card has or had last
    bool   busy = false;
    double began_at = 0.0, ended_at = 0.0, last_event = 0.0;

    void reset() { *this = controller{}; }

    static bool has(const mark *a, unsigned long long f) { return f != 0ull && a[f % N].f == f; }

    // the game may start frame f from t on
    void released(unsigned long long f, double t) { mark &m = rel[f % N]; m.f = f; m.t = t; m.lead = lead; }

    // frame f is across the link
    void arrived(unsigned long long f, double t)
    {
        mark &m = arr[f % N]; m.f = f; m.t = t;
        if (!has(rel, f)) return;
        const double l = t - rel[f % N].t;
        if (l <= 0.0 || l > 250.0) return;   // a loading screen, an alt-tab
        if (lead_n == 0u) lead = l;
        else
        {
            miss += 0.08 * (std::fabs(l - rel[f % N].lead) - miss);
            lead += (lead_n < WARM ? 0.3 : 0.12) * (l - lead);
        }
        if (lead_n < 1000000u) ++lead_n;
    }

    void began(unsigned long long f, double t, double copy_ms)
    {
        if (copy_ms > 0.0 && copy_ms < 50.0) copy = (copy == 0.0) ? copy_ms : copy + 0.1 * (copy_ms - copy);
        // Only when a frame was waiting is the gap the card's own; otherwise it waited for the game. That makes this the one estimate
        // that can shut itself off: too large, it lets every frame come late, and a late frame does not measure it. So a gap
        // no working card needs (a level loading, a hitch) is not taken in, and while nothing measures it, it goes back to 1.
        const double g = t - ended_at;
        if (ended_at != 0.0 && has(arr, f) && arr[f % N].t <= ended_at && g >= 0.0 && g < TURN_MAX) turn += 0.1 * (g - turn);
        else if (turn > 1.0) turn += 0.05 * (1.0 - turn);
        cur = f; busy = true; began_at = last_event = t;
    }

    void ended(unsigned long long f, double t)
    {
        if (busy && cur == f)
        {
            const double w = t - began_at;
            if (w > 0.0 && w < 200.0) { work = (work_n == 0u) ? w : work + (work_n < WARM ? 0.3 : 0.12) * (w - work); if (work_n < 1000000u) ++work_n; }
        }
        busy = false; ended_at = last_event = t;
    }

    double slack() const { const double s = 1.25 * miss; return s < 1.0 ? 1.0 : s > 5.0 ? 5.0 : s; }

    // Frame f was announced last and it is t now: when may the game start frame f+1? A time <= t means now.
    double due(unsigned long long f, double t) const
    {
        if (lead_n < WARM || work_n < WARM || f == 0ull) return t;
        if (t - last_event > 400.0 || f < cur) return t;        // the neural stage is not running: never hold the game for it
        double free = busy ? began_at + work : ended_at;
        if (free < t && busy) free = t;                         // it is running late
        unsigned long long j = cur + 1ull;
        if (f >= 2ull && j < f - 1ull) j = f - 1ull;            // more than two on the way: the older ones will be passed over
        for (; j <= f; ++j)
        {
            double a = has(arr, j) ? arr[j % N].t : has(rel, j) ? rel[j % N].t + lead : t;
            if (!has(arr, j) && a < t) a = t;
            free = (free + turn > a ? free + turn : a) + work;
        }
        const double at = free + turn - copy - 1.5 - slack() - lead;   // 1.5: the latch's own margin (R343)
        const double top = t + 1.5 * (work + turn);             // whatever the estimates say, never longer than this
        return at < t ? t : at > top ? top : at;
    }
};

}

#if defined(_WIN32)
struct ID3D12Fence;
namespace mgpu::autocap
{
// THE CONTRACT
//   - FrameCapAuto=1 in mgpu.ini. Absent or 0: every call below is one relaxed load. FrameCap, when set, stays the ceiling.
//   - Needs SignalAt=2 (the shipped default): the frame has been presented and announced before the game is held, so the
//     hold never ages a frame that exists.
//   - It holds the game's present thread and nothing else, with no lock of the bridge taken, for at most 1.5 neural
//     frames - and not at all while the neural stage is not running.
void arm();                                                      // where the stream arms
void announced(unsigned long long f, ID3D12Fence *produced);     // the game's thread: frame f was handed over; `produced` reaches f when it has arrived
void hold();                                                     // the game's thread, right after: returns when the game may start its next frame
void began(unsigned long long f, double copy_ms);                // bridge thread: frame f was submitted to the neural card
void ended(unsigned long long f);                                // bridge thread: and is finished
void release();                                                  // where the stream is torn down
}
#endif
