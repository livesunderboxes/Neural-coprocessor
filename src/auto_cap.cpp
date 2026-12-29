// MGPU Bridge - PK3 FrameCapAuto=1. See auto_cap.hpp: the decision is made there, this is the clock, the fence and the wait.

#include <windows.h>
#include <d3d12.h>

#include "auto_cap.hpp"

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
unsigned long long g_seen = 0ull;      // newest frame known to be across the link
unsigned long long g_announced = 0ull, g_held_for = 0ull;   // the game's thread only
ID3D12Fence *g_fence = nullptr;        // our own reference
std::thread *g_watch = nullptr;
HANDLE g_stop_ev = nullptr;

// the window for the log line
double g_wait_sum = 0.0, g_wait_max = 0.0, g_back_sum = 0.0;
unsigned long long g_n = 0ull, g_held_n = 0ull, g_back_n = 0ull;
double g_win_t = 0.0;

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
            for (; next <= done; ++next) g_c.arrived(next, t);
            g_seen = done;
        }
        g_cv.notify_all();
    }
    CloseHandle(ev);
}

// Sleep, then spin the last bit: the scheduler alone is up to a millisecond late.
void until(double due)
{
    static HANDLE tm = [] {
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* high resolution */, TIMER_ALL_ACCESS);
        return h != nullptr ? h : CreateWaitableTimerW(nullptr, TRUE, nullptr); }();
    const double left = due - now_ms() - 0.6;
    if (left > 0.3)
    {
        LARGE_INTEGER d{}; d.QuadPart = -(LONGLONG)(left * 10000.0);
        if (tm != nullptr && SetWaitableTimer(tm, &d, 0, nullptr, nullptr, FALSE)) (void)WaitForSingleObject(tm, (DWORD)(left + 5.0));
        else Sleep((DWORD)left);
    }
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
}
}

void arm()
{
    release();
    if (!mgpu::t119::frame_cap_auto()) return;
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_c.reset(); g_seen = 0ull;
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
