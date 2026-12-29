// PK8: cpu_place.cpp on this machine. The thread that asks gets its priority; without the key nothing is touched; the line comes either way.
//   cl /std:c++17 /EHsc /O2 /I src tests\cpu_place_test.cpp src\cpu_place.cpp      (writes mgpu.ini beside itself; run it with 1 and with 0)
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include "cpu_place.hpp"
#include "diag.hpp"
static std::string g_log;
namespace mgpu::diag { void info(const char *l) { printf("  %s\n", l); g_log += l; g_log += '\n'; } void warn(const char *l) { info(l); } void error(const char *l) { info(l); } }
static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++bad; }
int main(int argc, char **argv)
{
    const bool on = argc > 1 && atoi(argv[1]) == 1;
    wchar_t p[MAX_PATH]; GetModuleFileNameW(nullptr, p, MAX_PATH); *(wcsrchr(p, L'\\') + 1) = 0; wcscat_s(p, L"mgpu.ini");
    FILE *f = nullptr; if (_wfopen_s(&f, p, L"wb") != 0 || f == nullptr) return 2; fputs(on ? "StageCopy=1\r\nCpuFirst=1\r\n" : "StageCopy=1\r\n", f); fclose(f);
    const int before = GetThreadPriority(GetCurrentThread()); int mine = 0, again = 0;
    std::thread t([&] { mgpu::cpu::here("a test thread"); mine = GetThreadPriority(GetCurrentThread()); SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL); mgpu::cpu::here("a test thread"); again = GetThreadPriority(GetCurrentThread()); }); t.join();
    check(mine == (on ? THREAD_PRIORITY_HIGHEST : THREAD_PRIORITY_NORMAL), on ? "the thread that asks is first in line" : "without the key nothing is set");
    check(again == THREAD_PRIORITY_NORMAL, "and it is set once, not every frame");
    check(GetThreadPriority(GetCurrentThread()) == before, "other threads are left alone");
    check((g_log.find("CpuFirst=1, a test thread") != std::string::npos) == on && g_log.find("REFUSED") == std::string::npos, "and nothing was refused");
    for (int i = 0; i < 1200; ++i) mgpu::cpu::recorded(i == 5 ? 3.0 : 0.7, i == 5 ? 4.0 : 1.3);
    check(g_log.find("0.702 ms until its evaluate was submitted (max 3.00), 1.302 ms in all (max 4.00)") != std::string::npos, "the line adds up");
    check(g_log.find(on ? "CpuFirst=1: recording" : "CpuFirst=0: recording") != std::string::npos, "and says what was set");
    printf(bad ? "%d FAILED\n" : "RESULT: all good\n", bad); return bad != 0;
}
