// MGPU Bridge - PK3 FrameCapAuto=1. See auto_cap.hpp: the decision is made there, this is the clock, the fence and the wait.

#include <windows.h>
#include <d3d12.h>

#include "auto_cap.hpp"
#include "live_line.hpp"   // PK11
#include "live_layout.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

#include "cpu_place.hpp"
#include "diag.hpp"
#include "t119_keys.hpp"

namespace mgpu::autocap
{
namespace
{
std::atomic<bool> g_on{false}, g_stop{false};
std::mutex g_m;                        // guards g_c, g_seen and the window below; never held across a wait or a call
std::condition_variable g_cv;          // a frame arrived, or stop
controller g_c;
tick_gate g_t;                         // PK9, guarded by g_m as well
std::atomic<unsigned long long> g_carries{0ull};   // PK9: the step the next present carries
unsigned long long g_seen = 0ull;      // newest frame known to be across the link
unsigned long long g_announced = 0ull, g_held_for = 0ull;   // the game's thread only
ID3D12Fence *g_fence = nullptr;        // our own reference
std::thread *g_watch = nullptr;
HANDLE g_stop_ev = nullptr;

// the window for the log line
double g_wait_sum = 0.0, g_wait_max = 0.0, g_back_sum = 0.0;
unsigned long long g_n = 0ull, g_held_n = 0ull, g_back_n = 0ull;
double g_win_t = 0.0;
double g_tk_sum = 0.0, g_tk_max = 0.0, g_age_sum = 0.0;                      // PK9
unsigned long long g_pictured = 0ull;                                        // PK10
double g_sp_last = 0.0, g_sp_prev = 0.0, g_sp_sum = 0.0, g_sp_sq = 0.0, g_sp_turn = 0.0; unsigned long long g_sp_n = 0ull;   // PK12: from step to step, this window
unsigned long long g_tk_n = 0ull, g_tk_held = 0ull, g_tk_frames = 0ull, g_age_n = 0ull;
std::atomic<bool> g_tk_on{false}; unsigned g_tk_said = 0u;

double now_ms()
{
    static const double k = [] { LARGE_INTEGER f{}; QueryPerformanceFrequency(&f); return f.QuadPart > 0 ? 1000.0 / (double)f.QuadPart : 0.0; }();
    LARGE_INTEGER q{}; QueryPerformanceCounter(&q);
    return (double)q.QuadPart * k;
}

// The time each frame arrives, whatever the bridge thread is busy with.
void watch(ID3D12Fence *fence)
{
    mgpu::cpu::here("the arrival watch");   // PK8
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (ev == nullptr) return;
    unsigned long long next = (unsigned long long)fence->GetCompletedValue() + 1ull;
    while (!g_stop.load(std::memory_order_acquire))
    {
        if (FAILED(fence->SetEventOnCompletion((UINT64)next, ev))) break;
        HANDLE hs[2] = { ev, g_stop_ev };
        const DWORD w = WaitForMultipleObjects(2, hs, FALSE, 500);
        if (w == WAIT_OBJECT_0 + 1) break;
        if (w != WAIT_OBJECT_0 && w != WAIT_TIMEOUT) break;
        const unsigned long long done = (unsigned long long)fence->GetCompletedValue();
        if (done == ~0ull) break;                                  // the device is gone
        if (done < next) continue;                                 // nothing yet (a menu, a pause)
        const double t = now_ms();
        {
            std::lock_guard<std::mutex> lk(g_m);
            if (done - next > 8ull) next = done;                   // a jump: only the newest has a time worth keeping
            for (; next <= done; ++next) { g_c.arrived(next, t); g_t.arrived(next, t); }
            g_seen = done;
        }
        g_cv.notify_all();
    }
    CloseHandle(ev);
}

// Sleep, without spinning. One timer per thread: the thread that shows and the one that steps can both be held.
void nap(double ms)
{
    thread_local HANDLE tm = [] {
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* high resolution */, TIMER_ALL_ACCESS);
        return h != nullptr ? h : CreateWaitableTimerW(nullptr, TRUE, nullptr); }();
    if (ms <= 0.3) return;
    LARGE_INTEGER d{}; d.QuadPart = -(LONGLONG)(ms * 10000.0);
    if (tm != nullptr && SetWaitableTimer(tm, &d, 0, nullptr, nullptr, FALSE)) (void)WaitForSingleObject(tm, (DWORD)(ms + 5.0));
    else Sleep((DWORD)ms);
}

// Sleep, then spin the last bit: the scheduler alone is up to a millisecond late.
void until(double due)
{
    nap(due - now_ms() - 0.6);
    while (now_ms() < due) YieldProcessor();
}

void report(double t)   // g_m held
{
    char l[640];
    const double span = t - g_win_t;
    snprintf(l, sizeof l, "[MGPU][PK3] FrameCapAuto, last %llu frames: the game ran at %.1f fps | started %llu of them later than it wanted to, by %.2f ms "
             "on average over all (longest %.2f) | %llu waited for the game's own card, %.2f ms on average over all | a frame needs %.2f ms to reach the neural card "
             "(usually off by %.2f), %.2f ms there and %.2f ms until the next, its copy %.2f ms | aimed to land %.2f ms early",
             g_n, span > 0.0 ? (double)g_n * 1000.0 / span : 0.0, g_held_n, g_wait_sum / (double)g_n, g_wait_max, g_back_n, g_back_sum / (double)g_n,
             g_c.lead, g_c.miss, g_c.work, g_c.turn, g_c.copy, g_c.copy + 1.5 + g_c.slack());
    mgpu::diag::info(l);
    g_wait_sum = g_wait_max = g_back_sum = 0.0; g_n = g_held_n = g_back_n = 0ull; g_win_t = t;
    if (g_t.seq == 0ull) return;
    snprintf(l, sizeof l, "[MGPU][PK9] FrameCapTick, same window: %llu steps, %llu of them held before they read the input, by %.2f ms on average over all (longest %.2f) | "
             "it decided for %llu frames, Present for the others | from the start of a step to its frame on the neural card %.2f ms (usually off by %.2f), "
             "to the finished picture %.2f ms",
             g_tk_n, g_tk_held, g_tk_n != 0ull ? g_tk_sum / (double)g_tk_n : 0.0, g_tk_max, g_tk_frames, g_t.lead, g_t.miss,
             g_age_n != 0ull ? g_age_sum / (double)g_age_n : 0.0);
    mgpu::diag::info(l);
    g_tk_sum = g_tk_max = g_age_sum = 0.0; g_tk_n = g_tk_held = g_tk_frames = g_age_n = 0ull;
    if (g_sp_n < 100ull) return;
    const double m = g_sp_sum / (double)g_sp_n, v = g_sp_sq / (double)g_sp_n - m * m;
    snprintf(l, sizeof l, "[MGPU][PK12] StepEven=%d, same window: the game's steps are %.2f ms apart, varying by %.2f, and one differs from the next by %.2f on average "
             "(about 1.1 times the variation when it is chance, twice it when they take turns)", g_t.even ? 1 : 0, m, v > 0.0 ? std::sqrt(v) : 0.0, g_sp_turn / (double)g_sp_n);
    mgpu::diag::info(l);
    g_sp_sum = g_sp_sq = g_sp_turn = 0.0; g_sp_n = 0ull;
}
}

void arm()
{
    release();
    if (!mgpu::t119::frame_cap_auto()) return;
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_c.reset(); g_seen = 0ull; g_t.even = mgpu::t119::step_even();   // PK12
        g_sp_last = g_sp_prev = g_sp_sum = g_sp_sq = g_sp_turn = 0.0; g_sp_n = 0ull;
        g_t.reset(); g_carries.store(0ull); g_tk_sum = g_tk_max = g_age_sum = 0.0; g_tk_n = g_tk_held = g_tk_frames = g_age_n = 0ull; g_tk_on = false; g_tk_said = 0u;
        g_wait_sum = g_wait_max = g_back_sum = 0.0; g_n = g_held_n = g_back_n = 0ull; g_win_t = now_ms();
    }
    g_stop.store(false);
    g_on.store(true, std::memory_order_release);
    mgpu::diag::info("[MGPU][PK3] FrameCapAuto=1: the game starts each frame so that it reaches the neural card just before the card is free. "
                     "One line every 1200 frames.");
}

void announced(unsigned long long f, ID3D12Fence *produced)
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    if (g_fence == nullptr && produced != nullptr)
    {   // the first frame of this arm: the watcher starts here, with a reference of its own
        g_stop_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (g_stop_ev == nullptr) { g_on.store(false, std::memory_order_release); return; }
        produced->AddRef(); g_fence = produced;
        g_announced = g_held_for = 0ull;
        g_watch = new std::thread(watch, produced);
    }
    g_announced = f;
    if (const unsigned long long id = g_carries.exchange(0ull, std::memory_order_relaxed))   // PK9
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_t.announced(f, id);
        if (const double b = g_t.start(f); b > 0.0) mgpu::live::mark_at(mgpu::live::STARTED, f, b);   // PK11
    }
    else if (g_tk_on) { std::lock_guard<std::mutex> lk(g_m); g_t.row = 0u; g_t.F = f; }
}

void presenting(unsigned long long id) { if (g_on.load(std::memory_order_relaxed)) g_carries.store(id, std::memory_order_relaxed); }

void tick(unsigned long long id)
{
    if (id == 0ull || !g_on.load(std::memory_order_relaxed)) return;
    const double t0 = now_ms();
    double t = t0;
    std::unique_lock<std::mutex> lk(g_m);
    if (g_t.again(id)) return;                                  // announced twice
    const bool mine = g_t.ready(t0);
    if (mine)
    {
        double stop = t0 + 2.0 * (g_c.work + g_c.turn);         // whatever the estimates say
        if (stop > t0 + 80.0) stop = t0 + 80.0;
        for (;;)                                                // looked at again as frames arrive
        {
            double due = g_t.due(g_c, t);
            if (due > stop) due = stop;
            if (due <= t + 0.05 || g_stop.load(std::memory_order_relaxed)) break;
            lk.unlock();
            if (due - t > 5.0) nap(4.0); else until(due);
            t = now_ms();
            lk.lock();
        }
    }
    t = now_ms();
    g_t.released(id, t);
    {   // PK12: how even the steps are, whatever holds them
        const double d = g_sp_last > 0.0 ? t - g_sp_last : 0.0;
        g_sp_last = t;
        if (d > 0.0 && d < 100.0) { ++g_sp_n; g_sp_sum += d; g_sp_sq += d * d; if (g_sp_prev > 0.0) g_sp_turn += std::fabs(d - g_sp_prev); g_sp_prev = d; } else g_sp_prev = 0.0;
    }
    ++g_tk_n;
    if (t - t0 > 0.1) { ++g_tk_held; g_tk_sum += t - t0; if (t - t0 > g_tk_max) g_tk_max = t - t0; }
    if (mine != g_tk_on)
    {
        g_tk_on = mine;
        if (g_tk_said < 6u)
        {
            ++g_tk_said;
            mgpu::diag::info(mine ? "[MGPU][PK9] the hold is now where the game starts a step, before it reads the input; Present is free again."
                                  : "[MGPU][PK9] steps and frames no longer match: the hold is back in Present.");
        }
    }
}

void hold()
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    const unsigned long long f = g_announced;
    if (f == 0ull || f == g_held_for) return;       // this present brought no new frame (a menu, a loading screen)
    g_held_for = f;
    const double t0 = now_ms();
    double t = t0, due = t0;
    {
        std::unique_lock<std::mutex> lk(g_m);
        if (g_t.ready(t0))                                      // PK9: the step was held, and that is enough
        {
            g_c.released(f + 1ull, t0); ++g_tk_frames;
            if (++g_n >= 1200ull) report(t0);
            return;
        }
        // Rule 2: frame f-1 is still on the game's card - starting f+1 now would only queue it. The cap on the wait is
        // for a card that stopped answering, not for a slow frame.
        if (f >= 2ull && g_seen != 0ull && g_seen < f - 1ull)
        {
            (void)g_cv.wait_for(lk, std::chrono::milliseconds(60), [f] { return g_seen >= f - 1ull || g_stop.load(std::memory_order_relaxed); });
            t = now_ms(); g_back_sum += t - t0; ++g_back_n;
        }
        due = g_c.due(f, t);
    }
    if (due > t) until(due);
    const double t1 = now_ms();
    std::lock_guard<std::mutex> lk(g_m);
    g_c.released(f + 1ull, t1);
    const double w = t1 - t;
    if (due > t) { g_wait_sum += w; if (w > g_wait_max) g_wait_max = w; ++g_held_n; }
    if (++g_n >= 1200ull) report(t1);
}

void began(unsigned long long f, double copy_ms)
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    const double t = now_ms();
    std::lock_guard<std::mutex> lk(g_m);
    g_c.began(f, t, copy_ms);
}

void ended(unsigned long long f)
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    const double t = now_ms();
    std::lock_guard<std::mutex> lk(g_m);
    g_c.ended(f, t);
    if (f == g_pictured) return;                                // PK10: it was on its way to the screen long before
    const double age = g_t.age(f, t);
    if (age > 0.0 && age < 500.0) { g_age_sum += age; ++g_age_n; }
}

void pictured(unsigned long long f)
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    const double t = now_ms();
    std::lock_guard<std::mutex> lk(g_m);
    g_pictured = f;
    const double age = g_t.age(f, t);
    if (age > 0.0 && age < 500.0) { g_age_sum += age; ++g_age_n; }
}

void release()
{
    g_on.store(false, std::memory_order_release);
    g_stop.store(true, std::memory_order_release);
    g_cv.notify_all();
    if (g_stop_ev != nullptr) SetEvent(g_stop_ev);
    if (g_watch != nullptr) { g_watch->join(); delete g_watch; g_watch = nullptr; }
    if (g_stop_ev != nullptr) { CloseHandle(g_stop_ev); g_stop_ev = nullptr; }
    if (g_fence != nullptr) { g_fence->Release(); g_fence = nullptr; }
}
}
