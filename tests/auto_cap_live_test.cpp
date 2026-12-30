// PK3: auto_cap.cpp in real time, with threads, a stand-in fence and no graphics card: a game thread, its card, a neural
// thread. Checks that the game is paced, that a stopped neural stage never holds it, and that a teardown lets a held game go.
//   cl /std:c++17 /EHsc /O2 /I src tests\auto_cap_live_test.cpp src\auto_cap.cpp
#include <windows.h>
#include <d3d12.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>
#include "auto_cap.hpp"
#include "diag.hpp"
#include "t119_keys.hpp"
namespace mgpu::diag { void info(const char *l) { printf("  %s\n", l); } void warn(const char *l) { info(l); } void error(const char *l) { info(l); } }
namespace mgpu::t119 { bool frame_cap_auto() { return true; } bool step_even() { return true; } bool tiny_ai() { return true; } bool frame_cap_tick() { return true; } }

struct fake_fence : ID3D12Fence
{
    std::mutex m; UINT64 v = 0; std::vector<std::pair<UINT64, HANDLE>> w; std::atomic<ULONG> refs{1};
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void **) override { return E_NOINTERFACE; }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs; }
    ULONG STDMETHODCALLTYPE Release() override { return --refs; }
    HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT *, void *) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void *) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown *) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void **) override { return E_NOTIMPL; }
    UINT64 STDMETHODCALLTYPE GetCompletedValue() override { std::lock_guard<std::mutex> l(m); return v; }
    HRESULT STDMETHODCALLTYPE SetEventOnCompletion(UINT64 x, HANDLE h) override { std::lock_guard<std::mutex> l(m); if (v >= x) SetEvent(h); else w.push_back({ x, h }); return S_OK; }
    HRESULT STDMETHODCALLTYPE Signal(UINT64 x) override { std::lock_guard<std::mutex> l(m); v = x; for (size_t i = 0; i < w.size();) if (w[i].first <= v) { SetEvent(w[i].second); w.erase(w.begin() + (long long)i); } else ++i; return S_OK; }
};
using clk = std::chrono::steady_clock;
static double ms() { static const clk::time_point z = clk::now(); return std::chrono::duration<double, std::milli>(clk::now() - z).count(); }
static void wait(double t) { while (ms() < t) std::this_thread::sleep_for(std::chrono::microseconds(300)); }
static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++bad; }

int main()
{
    timeBeginPeriod(1);
    fake_fence fence; std::atomic<bool> stop{false}, neural{true}, live{true}; std::atomic<unsigned long long> frames{0}, done{0}; std::atomic<double> worst{0.0};
    std::mutex qm; std::vector<std::pair<unsigned long long, double>> gpu;   // frame, when the card has it across
    mgpu::autocap::arm();
    std::thread game([&] {
        unsigned long long f = 0; double free = 0;
        while (!stop) { const double a = ms(); wait(a + 5); ++f; const double s = free > a + 2 ? free : a + 2; free = (s + 16 > ms()) ? s + 16 : ms(); { std::lock_guard<std::mutex> l(qm); gpu.push_back({ f, free + 3 }); }
            if (live) mgpu::autocap::announced(f, &fence); const double h = ms(); mgpu::autocap::hold(); const double d = ms() - h; if (d > worst) worst = d; ++frames; } });
    std::thread card([&] { while (!stop) { std::pair<unsigned long long, double> n{ 0, 0 }; { std::lock_guard<std::mutex> l(qm); if (!gpu.empty()) { n = gpu.front(); gpu.erase(gpu.begin()); } } if (n.first) { wait(n.second); fence.Signal(n.first); } else Sleep(0); } });
    std::thread nr([&] { unsigned long long last = 0; while (!stop) { const unsigned long long a = fence.GetCompletedValue(); if (!neural || a <= last) { std::this_thread::sleep_for(std::chrono::microseconds(300)); continue; } last = a; mgpu::autocap::began(a, 4.0); wait(ms() + 30); mgpu::autocap::ended(a); ++done; } });
    Sleep(2500); unsigned long long f0 = frames, d0 = done; double t0 = ms(); Sleep(5000); double el = ms() - t0; const double gf = (double)(frames - f0) * 1000 / el, nf = (double)(done - d0) * 1000 / el;
    printf("  paced: game %.1f fps, neural %.1f fps\n", gf, nf);
    check(gf < nf * 1.06 && gf > nf * 0.94, "the game runs at the neural card's rate"); check(nf > 26.0, "and the neural card stays busy");
    neural = false; Sleep(900); worst = 0.0; f0 = frames; t0 = ms(); Sleep(2000); el = ms() - t0; const double off = (double)(frames - f0) * 1000 / el;
    printf("  neural stage off: game %.1f fps, longest hold %.1f ms\n", off, worst.load()); check(off > 40.0, "a stopped neural stage does not hold the game");
    neural = true; Sleep(2500); live = false; t0 = ms(); mgpu::autocap::release(); check(ms() - t0 < 700, "teardown returns while the game is running"); check(fence.refs == 1u, "and gives the fence back");
    live = true; mgpu::autocap::arm(); Sleep(2500); f0 = frames; Sleep(1500); check(frames - f0 > 20u, "a second start works");
    stop = true; game.join(); card.join(); nr.join(); mgpu::autocap::release();

    {   // PK9: the same game with a thread that steps the world. The markers move the hold there, a present without a number moves it back,
        // and a teardown lets a held step go.
        fake_fence fe; std::atomic<bool> end{false}, marks{true}; std::atomic<unsigned long long> shown{0}, made{0}; std::atomic<double> pres{0.0}, stepw{0.0}; gpu.clear(); stop = false;
        std::mutex hm; std::condition_variable hc; unsigned long long ready = 0, taken = 0; bool full = false;
        mgpu::autocap::arm();
        std::thread step([&] { unsigned long long id = 1000; while (!end) { ++id; const double a = ms(); if (marks) mgpu::autocap::tick(id); const double w = ms() - a; if (w > stepw) stepw = w; wait(ms() + 14); std::unique_lock<std::mutex> l(hm); hc.wait(l, [&] { return !full || end; }); ready = id; full = true; hc.notify_all(); } });
        std::thread show([&] { unsigned long long f = 0; double free = 0; while (!end) { { std::unique_lock<std::mutex> l(hm); hc.wait(l, [&] { return full || end; }); taken = ready; full = false; hc.notify_all(); } const double a = ms(); free = free > a ? free + 16 : a + 16; ++f; wait(a + 1); { std::lock_guard<std::mutex> l(qm); gpu.push_back({ f, free + 2 }); }
            if (marks) mgpu::autocap::presenting(taken); mgpu::autocap::announced(f, &fe); const double h = ms(); mgpu::autocap::hold(); const double w = ms() - h; if (w > pres) pres = w; ++shown; } });
        std::thread card2([&] { while (!end) { std::pair<unsigned long long, double> n{ 0, 0 }; { std::lock_guard<std::mutex> l(qm); if (!gpu.empty()) { n = gpu.front(); gpu.erase(gpu.begin()); } } if (n.first) { wait(n.second); fe.Signal(n.first); } else std::this_thread::sleep_for(std::chrono::microseconds(300)); } });
        std::thread nr2([&] { unsigned long long last = 0; while (!end) { const unsigned long long a = fe.GetCompletedValue(); if (a <= last) { std::this_thread::sleep_for(std::chrono::microseconds(300)); continue; } last = a; mgpu::autocap::began(a, 3.0); wait(ms() + 25); mgpu::autocap::ended(a); ++made; } });
        Sleep(3000); pres = 0.0; stepw = 0.0; unsigned long long s0 = shown, m0 = made; double b0 = ms(); Sleep(4000); double e = ms() - b0; const double sf = (double)(shown - s0) * 1000 / e, mf = (double)(made - m0) * 1000 / e;
        printf("  held at the step: game %.1f fps, neural %.1f fps, longest hold at the step %.1f ms, in Present %.1f ms\n", sf, mf, stepw.load(), pres.load());
        check(sf < mf * 1.06 && sf > mf * 0.94 && mf > 33.0, "the steps run at the neural card's rate"); check(stepw > 4.0 && pres < 3.0, "the hold is at the step, not in Present");
        marks = false; Sleep(1500); pres = 0.0; Sleep(1500); printf("  no markers: longest hold in Present %.1f ms\n", pres.load()); check(pres > 3.0, "without markers the hold goes back to Present");
        marks = true; Sleep(1500); b0 = ms(); mgpu::autocap::release(); check(ms() - b0 < 700, "teardown returns while a step is held");
        end = true; hc.notify_all(); step.join(); show.join(); card2.join(); nr2.join(); mgpu::autocap::release();
    }
    printf(bad ? "%d FAILED\n" : "RESULT: all good\n", bad); return bad != 0;
}
