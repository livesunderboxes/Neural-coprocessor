// MGPU Bridge - PK8 CpuFirst. See cpu_place.hpp.

#include "cpu_place.hpp"

#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <vector>

#include "diag.hpp"
#include "mgpu_ini_parser.hpp"

namespace mgpu::cpu
{
namespace
{
// Looked up by name: SetThreadSelectedCpuSets and the power throttling class need Windows 10 1709, and the bridge loads without them.
typedef BOOL (WINAPI *pfn_sets)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
typedef BOOL (WINAPI *pfn_select)(HANDLE, const ULONG *, ULONG);
typedef BOOL (WINAPI *pfn_info)(HANDLE, int, LPVOID, DWORD);
struct throttling { ULONG version, control, state; };   // THREAD_POWER_THROTTLING_STATE
const int THREAD_POWER_THROTTLING = 3;

struct machine
{
    bool on = false;                    // CpuFirst=1
    bool hybrid = false;
    std::vector<ULONG> fast;            // CPU set ids of the fastest kind
    std::vector<unsigned char> kind;    // by group * 64 + number: 1 = one of them
};

bool key()
{
    static const int anchor = 0;
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&anchor), &hm)) return false;
    wchar_t mod[MAX_PATH], path[MAX_PATH];
    const DWORD len = GetModuleFileNameW(hm, mod, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return false;
    wchar_t *slash = wcsrchr(mod, L'\\');
    if (slash == nullptr) return false;
    slash[1] = L'\0';
    _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%lsmgpu.ini", mod);
    FILE *f = nullptr;
    if (_wfopen_s(&f, path, L"rb") != 0 || f == nullptr) return false;
    std::vector<char> buf(mgpu::config::MAX_BYTES + 2u, '\0');
    const size_t got = fread(buf.data(), 1, mgpu::config::MAX_BYTES + 1u, f);
    fclose(f);
    if (got > mgpu::config::MAX_BYTES) return false;
    buf[got] = '\0';
    const char *v = mgpu::config::find(buf.data(), got, "CpuFirst");
    return v != nullptr && atoi(v) == 1;
}

const machine &pc()
{
    static machine m;
    static std::once_flag once;
    std::call_once(once, []
    {
        m.on = key();
        const HMODULE k = GetModuleHandleW(L"kernel32.dll");
        const pfn_sets sets = (k != nullptr) ? (pfn_sets)(void *)GetProcAddress(k, "GetSystemCpuSetInformation") : nullptr;
        if (sets == nullptr) return;
        ULONG need = 0;
        (void)sets(nullptr, 0, &need, GetCurrentProcess(), 0);
        if (need == 0) return;
        std::vector<unsigned char> buf(need);
        if (!sets((PSYSTEM_CPU_SET_INFORMATION)buf.data(), need, &need, GetCurrentProcess(), 0)) return;
        BYTE top = 0, low = 255;
        for (int pass = 0; pass < 2; ++pass)
            for (ULONG at = 0; at + sizeof(SYSTEM_CPU_SET_INFORMATION) <= need; )
            {
                const auto *i = (const SYSTEM_CPU_SET_INFORMATION *)(buf.data() + at);
                if (i->Size == 0) break;
                at += i->Size;
                if (i->Type != CpuSetInformation) continue;
                const BYTE e = i->CpuSet.EfficiencyClass;   // the higher, the faster
                if (pass == 0) { if (e > top) top = e; if (e < low) low = e; continue; }
                if (e != top) continue;
                m.fast.push_back(i->CpuSet.Id);
                const size_t n = (size_t)i->CpuSet.Group * 64u + i->CpuSet.LogicalProcessorIndex;
                if (m.kind.size() <= n) m.kind.resize(n + 1u, 0u);
                m.kind[n] = 1u;
            }
        m.hybrid = top > low;
    });
    return m;
}

bool on_fast_core()
{
    PROCESSOR_NUMBER p{};
    GetCurrentProcessorNumberEx(&p);
    const size_t n = (size_t)p.Group * 64u + p.Number;
    return n < pc().kind.size() && pc().kind[n] != 0u;
}
} // namespace

void here(const char *who)
{
    static thread_local bool done = false;
    if (done) return;
    done = true;
    const machine &m = pc();
    if (!m.on) return;
    const HANDLE t = GetCurrentThread();
    const HMODULE k = GetModuleHandleW(L"kernel32.dll");
    const pfn_info info = (k != nullptr) ? (pfn_info)(void *)GetProcAddress(k, "SetThreadInformation") : nullptr;
    const pfn_select select = (k != nullptr) ? (pfn_select)(void *)GetProcAddress(k, "SetThreadSelectedCpuSets") : nullptr;
    const bool first = SetThreadPriority(t, THREAD_PRIORITY_HIGHEST) != FALSE;
    throttling th{ 1u, 1u, 0u };   // version 1; execution speed: ours to decide; not throttled
    const bool speed = info != nullptr && info(t, THREAD_POWER_THROTTLING, &th, sizeof th) != FALSE;
    const bool cores = m.hybrid && select != nullptr && select(t, m.fast.data(), (ULONG)m.fast.size()) != FALSE;
    char l[300];
    snprintf(l, sizeof l, "[MGPU][PK8] CpuFirst=1, %s: priority %s, full clock %s, fast cores %s (%u of them).", who, first ? "highest" : "REFUSED",
             speed ? "yes" : "REFUSED", !m.hybrid ? "not needed, there is one kind" : cores ? "yes" : "REFUSED", (unsigned)m.fast.size());
    mgpu::diag::info(l);
}

void recorded(double first_ms, double all_ms)
{
    static double fs = 0.0, fm = 0.0, as = 0.0, am = 0.0;
    static unsigned n = 0u, fast = 0u;
    if (first_ms < 0.0 || all_ms < first_ms || all_ms > 1000.0) return;
    fs += first_ms; as += all_ms;
    if (first_ms > fm) fm = first_ms;
    if (all_ms > am) am = all_ms;
    if (on_fast_core()) ++fast;
    if (++n < 1200u) return;
    char l[400];
    snprintf(l, sizeof l, "[MGPU][PK8] CpuFirst=%d: recording a frame, last %u: %.3f ms until its evaluate was submitted (max %.2f), %.3f ms in all "
             "(max %.2f) | %.1f%% on a fast core%s. READ-ONLY.", pc().on ? 1 : 0, n, fs / n, fm, as / n, am, 100.0 * fast / n,
             pc().hybrid ? "" : " (this processor has one kind)");
    mgpu::diag::info(l);
    fs = fm = as = am = 0.0; n = fast = 0u;
}
}
