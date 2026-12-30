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
mgpu::tiny::ai g_own;                  // PK16, guarded by g_m as well
bool g_own_read = false; unsigned g_own_since = 0u, g_own_told = 0u; unsigned long long g_own_asked = 0ull, g_own_seen = 0ull;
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

// PK16: what was learned lies beside mgpu.ini, 2 KB, and is read again at the next run of this game. Damaged or of another build: it starts anew.
bool own_file(wchar_t *path, const wchar_t *name)
{
    static const int here = 0; HMODULE hm = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&here), &hm)) return false;
    wchar_t mod[MAX_PATH]; const DWORD n = GetModuleFileNameW(hm, mod, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return false;
    wchar_t *const s = wcsrchr(mod, L'\\'); if (s == nullptr) return false;
    s[1] = L'\0'; return _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%ls%ls", mod, name) > 0;
}

void own_write(const mgpu::tiny::memory &m)
{
    wchar_t to[MAX_PATH], tmp[MAX_PATH]; if (!own_file(to, L"mgpu_tinyai.bin") || !own_file(tmp, L"mgpu_tinyai.tmp")) return;
    const HANDLE h = CreateFileW(tmp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr); if (h == INVALID_HANDLE_VALUE) return;
    DWORD n = 0; const BOOL ok = WriteFile(h, &m, (DWORD)sizeof m, &n, nullptr); CloseHandle(h);
    if (!ok || n != (DWORD)sizeof m || !MoveFileExW(tmp, to, MOVEFILE_REPLACE_EXISTING)) DeleteFileW(tmp);
}

bool own_read(mgpu::tiny::memory &m)
{
    wchar_t p[MAX_PATH]; if (!own_file(p, L"mgpu_tinyai.bin")) return false;
    const HANDLE h = CreateFileW(p, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr); if (h == INVALID_HANDLE_VALUE) return false;
    DWORD n = 0; const BOOL ok = ReadFile(h, &m, (DWORD)sizeof m, &n, nullptr); CloseHandle(h);
    return ok && n == (DWORD)sizeof m;
}

const char *own_name(unsigned s) { static const char *const N[mgpu::tiny::STYLES] = { "0", "1", "2", "3", "0 with the forecast", "1 with the forecast", "2 with the forecast", "3 with the forecast" }; return N[s % mgpu::tiny::STYLES]; }

void own_says()   // g_m held: a line for every change, when it happens
{
    const mgpu::tiny::facts &f = g_own.f;
    for (; g_own_told < f.changes; ++g_own_told)
    {
        if (f.changes - g_own_told > 12u) continue;
        const mgpu::tiny::change &c = f.log[g_own_told % 12u]; char l[420];
        if (c.what == mgpu::tiny::PASSED || c.what == mgpu::tiny::FAILED)
            snprintf(l, sizeof l, "[MGPU][PK16] TinyAI, minute %.1f: the forecast is off by %.2f ms, the rule by %.2f - %s", c.minute, c.d.idle, c.d.delay, c.what == mgpu::tiny::PASSED ? "it may be tried now" : "it is not used until it is the better one again");
        else
            snprintf(l, sizeof l, "[MGPU][PK16] TinyAI, minute %.1f: %s %s against %s, %s is the limit: %s | per picture: input to picture %+.2f ms, neural card idle %+.2f, steps against pictures %+.2f, pictures uneven %+.2f", c.minute,
                     c.what == mgpu::tiny::UNDONE ? "compared, timing" : "tried timing", own_name(c.b), own_name(c.a), c.kase == mgpu::tiny::NEURAL_LIMIT ? "the neural card" : "the game", c.what == mgpu::tiny::KEPT ? "KEPT" : c.what == mgpu::tiny::DROPPED ? "dropped" : "WORSE, back to the rule",
                     c.d.delay, c.d.idle, c.d.off, c.d.uneven);
        mgpu::diag::info(l);
    }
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
        static mgpu::tiny::facts own; static mgpu::tiny::memory kept; bool tell = false, write = false;   // PK16; this thread only
        {
            std::lock_guard<std::mutex> lk(g_m);
            if (done - next > 8ull) next = done;                   // a jump: only the newest has a time worth keeping
            for (; next <= done; ++next)
            {
                g_c.arrived(next, t); g_t.arrived(next, t);
                if (!g_own.on) continue;
                const mgpu::tiny::ai::way *const w = g_own.find(g_t.seq_of(next)); tell = true;
                if (w != nullptr && w->ok)
                {
                    auto part = [](double v) { return (unsigned)(v <= 0.0 ? 0.0 : v > 1300.0 ? 65000.0 : v * 50.0); };
                    mgpu::live::mark_at(mgpu::live::ARRIVED, next, t, part(w->rule) | part(w->own) << 16);
                }
                if (++g_own_since >= 2400u) { g_own_since = 0u; g_own.keep(kept); write = true; }
            }
            if (tell) { own_says(); own = g_own.f; }
            g_seen = done;
        }
        g_cv.notify_all();
        if (tell) mgpu::live::tell(own);
        if (write) own_write(kept);                                // right after an arrival: the next one is a frame away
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
    if (!g_own.on) return;
    const mgpu::tiny::facts &f = g_own.f; const unsigned long long seen = f.seen - g_own_seen, asked = f.asked - g_own_asked; g_own_seen = f.seen; g_own_asked = f.asked;   // PK16
    snprintf(l, sizeof l, "[MGPU][PK16] TinyAI: learned from %llu frames, %llu before that in %u runs | the forecast is off by %.2f ms, the rule by %.2f | it went into %.0f%% of this window's steps | timing %s, %s is the limit | "
             "tests %u, kept %u | against the rule alone, %u comparisons: input to picture %+.2f ms, from picture to picture %+.2f, idle %+.2f, steps %+.2f, uneven %+.2f",
             (unsigned long long)f.seen, (unsigned long long)f.before, f.runs, f.off_own, f.off_rule, seen != 0ull ? 100.0 * (double)(asked < seen ? asked : seen) / (double)seen : 0.0, own_name(f.best[f.kase]),
             f.kase == mgpu::tiny::NEURAL_LIMIT ? "the neural card" : "the game", f.tests, f.kept, f.pairs, f.brings.delay, f.brings.every, f.brings.idle, f.brings.off, f.brings.uneven);
    mgpu::diag::info(l);
    snprintf(l, sizeof l, "[MGPU][PK19] TinyAI: a frame should be across the link %.1f ms before the neural card is free (the rule says %.1f), %.0f%% came too late for their copy | a step begins %.0f ms before the frame before it is there, and 1 ms later would cost %.2f ms%s",
             f.margin, f.margin_rule, 100.0 * f.too_late, -f.room, f.price < 0.0f ? 0.0 : f.price, f.price < 0.0f ? " (not known yet)" : "");
    mgpu::diag::info(l);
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
    {   // PK16. Only where the hold is at the step: with FrameCapTick=0 there are no steps to learn from
        static mgpu::tiny::memory m;
        const bool want = mgpu::t119::tiny_ai() && mgpu::t119::frame_cap_tick(), first = want && !g_own_read, there = first && own_read(m);
        std::lock_guard<std::mutex> lk(g_m);
        const bool known = there && g_own.recall(m); if (first) g_own_read = true;
        g_own.on = want; g_own.reset(); g_t.own = want ? &g_own : nullptr;
        g_own_since = g_own_told = 0u; g_own_asked = g_own_seen = 0ull;
        if (want)
        {
            char l[300];
            snprintf(l, sizeof l, "[MGPU][PK16] TinyAI=1: it learns from every frame beside the rule, times the steps by what it finds and compares that with the rule in short turns%s", g_own.f.before == 0ull ? (there && !known ? ". What was kept of earlier runs is of another build, so it starts anew." : ". Nothing is known of this game yet.") : ".");
            mgpu::diag::info(l);
            if (g_own.f.before != 0ull) { snprintf(l, sizeof l, "[MGPU][PK16] TinyAI remembers %llu frames of %u runs; it begins with timing %s (the neural card is the limit) and %s (the game is), and a margin of %.1f ms.", (unsigned long long)g_own.f.before, g_own.f.runs, own_name(g_own.tune.of[0].best), own_name(g_own.tune.of[1].best), g_own.margin); mgpu::diag::info(l); }
        }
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
        g_t.announced(f, id, now_ms());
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
    double apart = 0.0; bool bound = false;                     // PK16: how much later the rule alone would have let it; it is the learned margin that holds it
    if (mine)
    {
        if (g_own.on) apart = g_t.due(g_c, t0, true) - g_t.due(g_c, t0, false, &bound);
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
    g_t.released(id, t, &g_c, t - t0, apart, bound);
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
    if (g_c.ended_at > 0.0) g_t.taken(f, t, t - g_c.ended_at, g_c.copy);   // PK16
    g_c.began(f, t, copy_ms);
}

void ended(unsigned long long f)
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    const double t = now_ms();
    std::lock_guard<std::mutex> lk(g_m);
    g_c.ended(f, t);
    if (f == g_pictured) return;                                // PK10: it was on its way to the screen long before
    g_t.pictured(f, t);                                         // PK16
    const double age = g_t.age(f, t);
    if (age > 0.0 && age < 500.0) { g_age_sum += age; ++g_age_n; }
}

void pictured(unsigned long long f)
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    const double t = now_ms();
    std::lock_guard<std::mutex> lk(g_m);
    g_pictured = f;
    g_t.pictured(f, t);                                         // PK16
    const double age = g_t.age(f, t);
    if (age > 0.0 && age < 500.0) { g_age_sum += age; ++g_age_n; }
}

double started(unsigned long long f)
{
    if (!g_on.load(std::memory_order_relaxed)) return 0.0;
    std::lock_guard<std::mutex> lk(g_m);
    return g_t.start(f);
}

void paced(const mgpu::tiny::pacing &p)
{
    if (!g_on.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lk(g_m);
    if (g_own.on) g_own.f.show = p;
}

void release()
{
    g_on.store(false, std::memory_order_release);
    g_stop.store(true, std::memory_order_release);
    g_cv.notify_all();
    if (g_stop_ev != nullptr) SetEvent(g_stop_ev);
    if (g_watch != nullptr)
    {
        g_watch->join(); delete g_watch; g_watch = nullptr;
        static mgpu::tiny::memory m; bool write = false;        // PK16
        { std::lock_guard<std::mutex> lk(g_m); if (g_own.on && g_own.f.seen > 300ull) { g_own.keep(m); write = true; } }
        if (write) own_write(m);
    }
    if (g_stop_ev != nullptr) { CloseHandle(g_stop_ev); g_stop_ev = nullptr; }
    if (g_fence != nullptr) { g_fence->Release(); g_fence = nullptr; }
}
}
