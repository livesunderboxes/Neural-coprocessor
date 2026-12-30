// PK11 LiveTrace: four threads write as the bridge does, and a reader that knows only the name of the memory follows them. Every event
// must arrive once, whole and in order; a reader that comes late must see that events are gone, and never half of one.
#include <windows.h>
#include <cstdio>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>
#include "live_line.hpp"
#include "live_layout.hpp"
#include "diag.hpp"
namespace mgpu::diag { void info(const char *l) { printf("%s\n", l); } void warn(const char *l) { printf("W %s\n", l); } void error(const char *l) { printf("E %s\n", l); } }
using namespace mgpu;
static int bad = 0;
#define CHECK(x) do { if (!(x)) { ++bad; printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)

int main()
{
    live::mark(live::DONE, 5ull);                                   // off: nothing, and no memory
    CHECK(OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\MGPU-LiveTrace") == nullptr);
    live::arm(false); live::arm(true);
    const HANDLE h = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\MGPU-LiveTrace");
    CHECK(h != nullptr); if (h == nullptr) return 1;
    const live::page *p = static_cast<const live::page *>(MapViewOfFile(h, FILE_MAP_READ, 0, 0, sizeof(live::page)));
    CHECK(p != nullptr); if (p == nullptr) return 1;
    CHECK(p->magic == live::MAGIC && p->version == 1u && p->cap == live::CAP && p->pid == GetCurrentProcessId() && p->hz > 0);

    static constexpr unsigned EACH = 100000u; static constexpr unsigned WRITERS = 4u;
    std::vector<unsigned long long> next(WRITERS, 1ull);
    unsigned long long at = 0ull, read = 0ull, lost = 0ull, torn = 0ull; std::atomic<bool> ended{false};
    std::thread reader([&] {
        while (true)
        {
            const bool last = ended;
            const unsigned long long head = p->head.load(std::memory_order_acquire);
            if (head - at > live::CAP / 2u) { lost += head - live::CAP / 2u - at; at = head - live::CAP / 2u; for (auto &n : next) n = 0ull; }   // fell behind
            live::copy c;
            while (at < head)
            {
                if (!live::get(*p, at, c)) { if (p->head.load() - at >= live::CAP) { ++lost; ++at; for (auto &n : next) n = 0ull; continue; } break; }
                ++at; ++read;
                if (c.what == live::ARMED) continue;
                const unsigned w = c.what - 1u;
                if (w >= WRITERS || c.arg != (unsigned)(c.frame * 7ull + w) || c.t <= 0) { ++torn; continue; }
                if (next[w] != 0ull && c.frame != next[w]) ++torn;
                next[w] = c.frame + 1ull;
            }
            if (last && at >= p->head.load()) break;
            SwitchToThread();
        }
    });
    LARGE_INTEGER a{}, b{}, f{}; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&a);
    std::vector<std::thread> ws;
    for (unsigned w = 0; w < WRITERS; ++w) ws.emplace_back([w] { for (unsigned i = 1; i <= EACH; ++i) { live::mark(w + 1u, i, (unsigned)(i * 7ull + w)); if (i % 64u == 0u) Sleep(0); } });
    for (auto &t : ws) t.join();
    QueryPerformanceCounter(&b); ended = true; reader.join();
    CHECK(torn == 0ull); CHECK(read + lost == p->head.load()); CHECK(read > EACH);
    printf("%llu events read, %llu overwritten before they were read, %llu torn; a call takes %.0f ns with four threads writing at once\n", read, lost, torn,
           (double)(b.QuadPart - a.QuadPart) * 1e9 / (double)f.QuadPart / EACH);

    live::mark_at(live::STARTED, 42ull, 1234.5);
    live::copy c; CHECK(live::get(*p, p->head.load() - 1ull, c) && c.frame == 42ull && c.what == live::STARTED && std::abs((double)c.t * 1000.0 / (double)p->hz - 1234.5) < 0.01);
    CHECK(!live::get(*p, p->head.load(), c)); CHECK(!live::get(*p, 0ull, c));
    live::mark(live::DONE, 77ull); CHECK(live::finished() == 77ull);
    live::arm(true); CHECK(live::finished() == 0ull && live::get(*p, p->head.load() - 1ull, c) && c.what == live::ARMED);
    { static mgpu::tiny::facts x, y; CHECK(!live::told(*p, y)); x.seen = 1234; x.log[11].minute = 7.5f; live::tell(x); CHECK(live::told(*p, y) && y.seen == 1234 && y.log[11].minute == 7.5f); x.seen = 1235; live::tell(x); CHECK(live::told(*p, y) && y.seen == 1235);   // PK16
      auto w = std::make_unique<live::page>(); live::tell(*w, x); CHECK(live::told(*w, y)); w->tiny_n.fetch_add(1u); CHECK(!live::told(*w, y)); w->tiny_n.fetch_add(1u); w->tiny_size -= 8u; CHECK(!live::told(*w, y)); }
    live::arm(false); const auto n = p->head.load(); live::mark(live::DONE, 1ull); CHECK(p->head.load() == n);
    printf(bad ? "%d FAILED\n" : "live line: ok\n", bad);
    return bad ? 1 : 0;
}
