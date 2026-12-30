// MGPU Bridge - PK11 LiveTrace. See live_line.hpp.
#include <windows.h>
#include <cstdio>
#include "live_line.hpp"
#include "live_layout.hpp"
#include "diag.hpp"

namespace mgpu::live
{
namespace
{
std::atomic<page *> g_p{nullptr};
std::atomic<bool> g_on{false};
std::atomic<unsigned long long> g_done{0ull};
double g_per_ms = 0.0;
}

void arm(bool on)
{
    if (!on) { g_on.store(false, std::memory_order_release); return; }
    page *p = g_p.load(std::memory_order_acquire);
    if (p == nullptr)
    {
        const HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0u, (DWORD)sizeof(page), L"Local\\MGPU-LiveTrace");
        if (h != nullptr) p = static_cast<page *>(MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0u, 0u, sizeof(page)));
        if (p == nullptr)
        {
            char l[160];
            snprintf(l, sizeof l, "[MGPU][PK11] LiveTrace=1, but its shared memory could not be made (error %lu). Nothing else changes.", GetLastError());
            mgpu::diag::warn(l);
            if (h != nullptr) CloseHandle(h);
            return;
        }
        LARGE_INTEGER f{}; QueryPerformanceFrequency(&f);
        g_per_ms = (double)f.QuadPart / 1000.0;
        p->version = VERSION; p->cap = CAP; p->hz = f.QuadPart; p->pid = GetCurrentProcessId();
        std::atomic_thread_fence(std::memory_order_release);
        p->magic = MAGIC;
        g_p.store(p, std::memory_order_release);
        mgpu::diag::info("[MGPU][PK11] LiveTrace=1: the times of every frame are in shared memory (Local\\MGPU-LiveTrace), for a program that draws them.");
    }
    g_done.store(0ull, std::memory_order_relaxed);
    g_on.store(true, std::memory_order_release);
    mark(ARMED, 0ull);
}

void mark(unsigned what, unsigned long long frame, unsigned arg)
{
    if (!g_on.load(std::memory_order_acquire)) return;
    if (what == DONE) g_done.store(frame, std::memory_order_relaxed);
    LARGE_INTEGER q{}; QueryPerformanceCounter(&q);
    put(*g_p.load(std::memory_order_relaxed), what, frame, q.QuadPart, arg);
}

void mark_at(unsigned what, unsigned long long frame, double t_ms, unsigned arg)
{
    if (!g_on.load(std::memory_order_acquire)) return;
    put(*g_p.load(std::memory_order_relaxed), what, frame, (long long)(t_ms * g_per_ms), arg);
}

void tell(const mgpu::tiny::facts &f)
{
    if (g_on.load(std::memory_order_acquire)) tell(*g_p.load(std::memory_order_relaxed), f);
}

unsigned long long finished() { return g_done.load(std::memory_order_relaxed); }
}
