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

#include "tiny_ai.hpp"   // PK16

namespace mgpu::autocap
{
struct controller
{
    static const unsigned N = 64u;
    static const unsigned WARM = 12u;        // samples of each kind before it holds anything back
    static constexpr double TURN_MAX = 4.0;  // ms

    // estimates, ms
    double lead = 0.0, work = 0.0, turn = 1.0, copy = 0.0, miss = 1.0, last_work = 0.0;   // miss: how far off `lead` usually is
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
            if (w > 0.0 && w < 200.0) { last_work = w; work = (work_n == 0u) ? w : work + (work_n < WARM ? 0.3 : 0.12) * (w - work); if (work_n < 1000000u) ++work_n; }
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

// PK9 - FrameCapTick=1: the same decision, taken where the game starts a STEP and not where it shows a frame.
//
// A frame passes through three threads: the step that reads the input and moves the world, the one that records it, the one
// that shows it. A game held in Present has read the input of the next two frames already; they wait behind the held one,
// and the hold is added to their age. Measured 2026-12-29 (5120x2160, the neural card the limit): 65 ms from input to the
// game's card being done, against 42 - 47 ms when nothing waits. A game with Reflex announces each step to NVIDIA's driver,
// with a number that its present carries too (tick_hook.cpp). That call is the place to hold it.
struct tick_gate
{
    static const unsigned N = 64u;
    static const unsigned WARM = 12u;        // frames in a row whose step is known before it takes over
    static constexpr double GRACE = 8.0;     // ms, rule 2 below

    struct step { unsigned long long id = 0ull, seq = 0ull; double t = 0.0; };
    struct born { unsigned long long f = 0ull; double t = 0.0; unsigned long long seq = 0ull; };
    step steps[N]; born of[N];
    unsigned long long seq = 0ull, newest = 0ull;          // steps so far; the number of the last one
    unsigned long long F = 0ull, shown_seq = 0ull;         // the frame announced last, and which step it was
    double lead = 0.0, miss = 1.0;                         // from the start of a step to its frame being across the link
    unsigned lead_n = 0u, row = 0u;                        // row: frames in a row with a known step
    // PK12 - StepEven=1. Both rules below look two frames back, so the odd steps and the even ones each keep their own time and nothing
    // ties the two together. Measured 2026-12-29 16:26 (5120x2160, the game's card the limit): 40 and 15 ms in turn from step to step, while
    // the pictures went out every 26 ms. The world moved far, then little, at an even beat on screen. So a step that may begin early
    // is drawn halfway to where the rhythm of the steps before it would have it.
    static constexpr double DRAW = 0.5, FOLLOW = 0.1;       // DRAW and GRACE are style 0 of tiny_ai.hpp
    bool even = false; double pace = 0.0;                  // pace: from one step to the next, followed slowly

    // PK16 - TinyAI=1 (tiny_ai.hpp). `lead` follows the last frames slowly and knows nothing else: for the frames under way the forecast takes its
    // place while it is closer. The margin before the neural card is free is learned as well, and DRAW and GRACE are what was found best while playing. The limits stay.
    mgpu::tiny::ai *own = nullptr;

    void reset() { const bool e = even; mgpu::tiny::ai *const o = own; *this = tick_gate{}; even = e; own = o; }

    bool again(unsigned long long id) const { return seq != 0ull && id == newest; }
    const step *find(unsigned long long id) const { const step &s = steps[id % N]; return s.seq != 0ull && s.id == id ? &s : nullptr; }

    void look(const controller &c, double t, float *x) const { own->look(t, lead, pace, c.work, c.last_work, c.busy ? t - c.began_at : c.ended_at - t, x); }

    // the game may start step `id` from t on, after a hold. d: how much later the rule alone would have let it
    void released(unsigned long long id, double t, const controller *c = nullptr, double hold = 0.0, double d = 0.0, bool bound = false)
    {
        if (own != nullptr && own->on && c != nullptr)
        {
            float x[mgpu::tiny::INPUTS]; look(*c, t, x);
            own->began(seq + 1ull, t, hold, lead_n >= WARM && c->work_n >= controller::WARM ? lead : 0.0, x, d, bound);
        }
        const double gap = seq != 0ull ? t - steps[newest % N].t : 0.0;
        if (gap <= 0.0 || gap > 100.0) pace = 0.0;                 // a stall: the rhythm begins again
        else pace = pace <= 0.0 ? gap : pace + FOLLOW * (gap - pace);
        step &s = steps[id % N]; s.id = id; s.seq = ++seq; s.t = t; newest = id;
    }

    // frame f was announced; the present before it carried step `id`
    void announced(unsigned long long f, unsigned long long id, double t = 0.0)
    {
        const step *s = find(id);
        if (f == F && s != nullptr) { if (s->seq > shown_seq) shown_seq = s->seq; return; }   // shown again without a new frame
        if (s == nullptr || s->seq <= shown_seq) { row = 0u; F = f; return; }     // a present without a step of its own
        born &b = of[f % N]; b.f = f; b.t = s->t; b.seq = s->seq; F = f; shown_seq = s->seq; if (own != nullptr && t > 0.0) own->announced(s->seq, t); if (row < 1000000u) ++row;
    }

    static_assert(mgpu::tiny::LADDER[0].slack == 1.25 && mgpu::tiny::LADDER[0].draw == DRAW && mgpu::tiny::LADDER[0].grace == GRACE);
    void taken(unsigned long long f, double t, double idle, double copy) { const born &b = of[f % N]; if (own != nullptr && f != 0ull && b.f == f) own->taken(b.seq, t, idle, copy); }
    void pictured(unsigned long long f, double t) { const born &b = of[f % N]; if (own != nullptr && f != 0ull && b.f == f) own->pictured(b.seq, t); }

    double age(unsigned long long f, double t) const { const born &b = of[f % N]; return f != 0ull && b.f == f ? t - b.t : -1.0; }

    unsigned long long seq_of(unsigned long long f) const { const born &b = of[f % N]; return f != 0ull && b.f == f ? b.seq : 0ull; }

    double start(unsigned long long f) const { const born &b = of[f % N]; return f != 0ull && b.f == f ? b.t : -1.0; }

    void arrived(unsigned long long f, double t)
    {
        const double l = age(f, t);
        if (l <= 0.0 || l > 300.0) return;
        if (own != nullptr) own->arrived(of[f % N].seq, t);
        if (lead_n == 0u) lead = l;
        else { miss += 0.08 * (std::fabs(l - lead) - miss); lead += (lead_n < WARM ? 0.3 : 0.12) * (l - lead); }
        if (lead_n < 1000000u) ++lead_n;
    }

    // It decides, and Present no longer holds: the steps are known, and the last one is not older than a stall.
    bool ready(double t) const { return row >= WARM && lead_n >= WARM && seq != 0ull && t - steps[newest % N].t < 500.0; }

    double slack() const { const double s = 1.25 * miss; return s < 1.0 ? 1.0 : s > 5.0 ? 5.0 : s; }

    // It is t now: when may the game start its next step? A time <= t means now.
    // bound: set when it is TinyAI's margin that says so
    double due(const controller &c, double t, bool rule_only = false, bool *bound = nullptr) const
    {
        if (bound != nullptr) *bound = false;
        const bool mine = !rule_only && own != nullptr && own->asked();
        const mgpu::tiny::style &how = mgpu::tiny::LADDER[!rule_only && own != nullptr && own->on ? own->tune.now % mgpu::tiny::FORE : 0u];   // PK16; 0: the numbers of this file
        auto needs = [&](unsigned long long s) { const mgpu::tiny::ai::way *const w = mine ? own->find(s) : nullptr; return w != nullptr && w->ok ? w->own : lead; };
        if (c.work_n < controller::WARM || F == 0ull || t - c.last_event > 400.0) return t;
        const unsigned long long k = F + (seq - shown_seq) + 1ull;                       // the frame this step will become
        auto when = [&](unsigned long long j) -> double                                  // frame j across the link: known, or expected
        {
            if (controller::has(c.arr, j)) return c.arr[j % controller::N].t;
            double a = t;
            if (j <= F) { if (of[j % N].f == j) a = of[j % N].t + needs(of[j % N].seq); }
            else for (unsigned i = 0u; i < N; ++i) if (steps[i].seq == shown_seq + (j - F)) { a = steps[i].t + needs(steps[i].seq); break; }
            return a < t ? t : a;
        };
        auto began_of = [&](unsigned long long j) -> double                              // when its step began; 0: not known
        {
            if (j <= F) return of[j % N].f == j ? of[j % N].t : 0.0;
            for (unsigned i = 0u; i < N; ++i) if (steps[i].seq == shown_seq + (j - F)) return steps[i].t;
            return 0.0;
        };
        // Rule 1, the neural card is the limit: land just before it is free.
        double free = c.busy ? c.began_at + c.work : c.ended_at;
        if (free < t && c.busy) free = t;
        unsigned long long j = c.cur + 1ull;
        if (k >= 3ull && j < k - 2ull) j = k - 2ull;                                     // the older ones will be passed over
        for (; j < k; ++j) { const double a = when(j); free = (free + c.turn > a ? free + c.turn : a) + c.work; }
        const double usual = c.copy + 1.5 + slack(); if (own != nullptr) own->f.margin_rule = (float)usual;
        double at = free + c.turn - (how.slack > 0.0 ? usual : own->margin) - lead;        // PK16: the learned margin in its place
        const double held = at;
        // Rule 2, the game's card is the limit: never more than two frames under way. Reflex does better where it can;
        // GRACE leaves it room, so that the card is not left without work.
        if (k >= 3ull) { const double b = when(k - 2ull) - how.grace; if (b > at) at = b; }
        // Rule 3, PK19/20 - the queue nobody sees: a step that begins too long before the frame before it is across the link gains nothing, its frame waits for
        // the game's card. When that frame comes is guessed twice where the one before it is there already, and the mean is closer than either.
        if (how.price > 0.0 && own->later.known() && own->queue.known() && k >= 3ull)
        {
            double last = when(k - 1ull);
            if (!controller::has(c.arr, k - 1ull) && controller::has(c.arr, k - 2ull))
            {
                const double there = c.arr[(k - 2ull) % controller::N].t, since = began_of(k - 1ull);
                if (since > 0.0) { double b = there + own->queue.next(since - there); if (b < t) b = t; last = mine ? 0.5 * (last + b) : b; }
            }
            const double b = last + own->later.room; if (b > at) at = b;
        }
        if (even && pace > 0.0) { const double beat = steps[newest % N].t + pace; if (at < beat) at += how.draw * (beat - at); }   // PK12
        const double top = t + 2.0 * (c.work + c.turn);
        if (bound != nullptr) *bound = how.slack <= 0.0 && held > t;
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
void pictured(unsigned long long f);                             // PK10, the pacing thread: its picture was ready before that
void release();                                                  // where the stream is torn down
double started(unsigned long long f);                            // PK17: when the step of frame f began, counter ms; 0 or less: not known
void paced(const mgpu::tiny::pacing &p);                         // PK17, the presenting thread: for what TinyAI=1 tells
// PK9 (FrameCapTick=1 beside FrameCapAuto=1). Called by tick_hook.cpp on the game's threads, from the game's own Reflex
// markers. tick() returns when the game may start that step; from the moment twelve frames in a row are matched to their
// steps, hold() no longer holds. Where the game sends no markers nothing changes.
void tick(unsigned long long id);                                // the game's step thread: step `id` is about to start
void presenting(unsigned long long id);                          // the game's present thread: the present that follows carries step `id`
}
#endif
