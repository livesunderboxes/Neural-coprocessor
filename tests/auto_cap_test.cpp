// PK3: auto_cap.hpp against a simulated game and neural card. Not part of the add-on build.
//   g++ -std=c++17 -O2 -I src tests/auto_cap_test.cpp -o auto_cap_test && ./auto_cap_test
// Per scene: no useful cap, a fixed cap, FrameCapAuto. "delay" runs from the moment the game starts a frame until the
// neural card has finished it, game's own work included.
#include "auto_cap.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
using mgpu::autocap::controller;

struct scene { const char *name; std::function<double(double)> cpu, gpu, nr; double copy, link, noise; std::function<bool(double)> neural_on; };
struct result { double game, neural, missed, delay, p95, gap_sd, idle; };

static result run(const scene &sc, int mode, double cap, double seconds, unsigned seed = 7)
{
    std::mt19937 rng(seed); std::normal_distribution<double> nd(0.0, 1.0);
    const double DT = 0.05, END = seconds * 1000.0;
    controller c;
    struct fr { double start = 0, sig = 0, gpu = 0, arr = 1e18; };
    std::vector<fr> F(1);
    unsigned long long made = 0, rendered = 0, arrived = 0, taken = 0, evaluated = 0, passed = 0;
    int gs = 0; double g_until = 0; unsigned long long f = 0;                 // game thread: 0 may start, 1 recording, 2 present blocked, 3 held
    double gpu_free = 0, next_cap = 0, hold_to = 0;
    bool nbusy = false; double n_end = 0, latch_at = 0, nr_est = 25, n_last_end = 0; unsigned long long nf = 0, latched = 0;
    std::vector<double> delays, ends; double idle = 0;
    auto jit = [&](double v, double rel) { const double k = 1.0 + rel * nd(rng); return v * (k < 0.6 ? 0.6 : k > 1.8 ? 1.8 : k); };
    (void)n_last_end;
    for (double t = 0; t < END; t += DT)
    {
        // the game's thread
        if (gs == 3 && t >= hold_to) gs = 0;
        if (gs == 4 && (f < 2 || F[f - 1].arr <= t || t >= hold_to)) { gs = 5; }
        if (gs == 5) { const double d = c.due(f, t); hold_to = d; gs = 3; if (t >= d) gs = 0; }
        if (gs == 0) { ++f; F.push_back(fr{}); F[f].start = t; c.released(f, t); g_until = t + jit(sc.cpu(t), sc.noise); gs = 1; }
        if (gs == 1 && t >= g_until) gs = 2;
        if (gs == 2 && (f < 3 || F[f - 2].gpu <= t))                          // the swap chain lets it run two frames ahead
        {
            const double st = std::max(F[f].start + (t - F[f].start) * 0.4, gpu_free);   // the card starts on it while it is being recorded
            gpu_free = std::max(st + jit(sc.gpu(t), sc.noise), t); F[f].gpu = gpu_free; F[f].arr = gpu_free + sc.link; F[f].sig = t; made = f; ++rendered;
            if (mode == 1) { next_cap = std::max(next_cap, t - 1000.0 / cap) + 1000.0 / cap; hold_to = next_cap; gs = 3; }
            else if (mode == 2) { hold_to = t + 60.0; gs = 4; }
            else gs = 0;
        }
        while (arrived < made && F[arrived + 1].arr <= t) { ++arrived; c.arrived(arrived, t); }
        // the neural card: newest frame wins; a frame that is in by the latch point is copied while the last one is still worked on
        if (nbusy && latched == 0 && t >= latch_at && arrived > nf) latched = arrived;
        if (nbusy && t >= n_end)
        {
            nbusy = false; n_last_end = t; c.ended(nf, t); if (t > 2000.0) { delays.push_back(t - F[nf].start); ends.push_back(t); } ++evaluated;
        }
        if (!nbusy && sc.neural_on(t))
        {
            unsigned long long p = 0; double extra = sc.copy;
            if (latched > taken && arrived - latched <= 1) { p = latched; extra = 0; }
            else if (arrived > taken) p = arrived;
            latched = 0;
            if (p)
            {
                if (taken && t > 2000.0) passed += p - taken - 1;
                taken = nf = p; nbusy = true; const double w = jit(sc.nr(t), sc.noise * 0.6); n_end = t + 0.8 + extra + w; nr_est = w; latch_at = t + extra + std::max(0.0, nr_est - sc.copy - 1.5);
                c.began(p, t + 0.8, sc.copy);
            }
            else if (t > 2000.0) idle += DT;
        }
    }
    result r{}; const double span = (END - 2000.0) / 1000.0; double m = 0; for (double d : delays) m += d; r.delay = delays.empty() ? 0 : m / (double)delays.size();
    std::vector<double> s = delays; std::sort(s.begin(), s.end()); r.p95 = s.empty() ? 0 : s[s.size() * 95 / 100];
    double gm = 0, gv = 0; for (size_t i = 1; i < ends.size(); ++i) gm += ends[i] - ends[i - 1]; gm /= std::max<size_t>(1, ends.size() - 1); for (size_t i = 1; i < ends.size(); ++i) gv += (ends[i] - ends[i - 1] - gm) * (ends[i] - ends[i - 1] - gm);
    r.gap_sd = std::sqrt(gv / std::max<size_t>(1, ends.size() - 1)); r.game = (double)rendered / seconds; r.neural = (double)delays.size() / span; r.missed = 100.0 * (double)passed / std::max(1.0, (double)(passed + delays.size())); r.idle = 100.0 * idle / (END - 2000.0); return r;
}

static int bad = 0;
static void check(bool ok, const char *what) { if (!ok) { ++bad; printf("   FAIL: %s\n", what); } }

int main()
{
    auto k = [](double v) { return [v](double) { return v; }; }; auto on = [](double) { return true; };
    auto wave = [](double v, double a) { return [v, a](double t) { return v * (1.0 + a * std::sin(t / 2300.0) + 0.5 * a * std::sin(t / 710.0)); }; };
    const scene S[] = {
        { "5120x2160, last night", k(6), wave(22, .08), k(24), 7.5, 3.6, .08, on },
        { "3840x1600 Performance", k(6), wave(17.5, .08), k(16.5), 4.8, 2.4, .08, on },
        { "3840x1600 Balanced", k(6), wave(17.5, .08), k(22), 4.8, 2.4, .08, on },
        { "the game's card is slower", k(6), wave(30, .06), k(16), 4.8, 2.4, .06, on },
        { "the CPU is slower", k(27), k(14), k(16), 4.8, 2.4, .06, on },
        { "heavy and light scenes in turn", k(6), [](double t) { return ((int)(t / 6000) & 1) ? 30.0 : 16.0; }, k(20), 5, 2.4, .08, on },
        { "a light game", k(3), k(6), k(11), 2.5, 1.2, .08, on },
        { "neural stage off half the time", k(6), k(18), k(22), 5, 2.4, .08, [](double t) { return ((int)(t / 5000) & 1) == 0; } },
    };
    int i = 0;
    for (const scene &sc : S)
    {
        printf("%s\n", sc.name); result r[4]; const char *n[4] = { "no useful cap", "fixed 40", "fixed 30", "automatic" };
        for (int m = 0; m < 4; ++m)
        {
            r[m] = run(sc, m == 0 ? 0 : m == 3 ? 2 : 1, m == 1 ? 40 : 30, 60.0);
            printf("  %-14s game %5.1f  neural %5.1f fps | missed %5.1f%% | delay %5.1f ms, 95%% %5.1f | uneven %4.1f ms | neural card idle %4.1f%%\n", n[m], r[m].game, r[m].neural, r[m].missed, r[m].delay, r[m].p95, r[m].gap_sd, r[m].idle);
        }
        const result &a = r[3], &z = r[0];
        if (i < 3) { check(a.missed < 1.0, "frames are still missed"); check(a.delay < z.delay - 10.0, "the delay did not come down"); check(a.neural > z.neural * 0.93, "the neural card is starved"); }
        if (i == 3) { check(a.delay < z.delay - 10.0, "the queue on the game's card is still there"); check(a.neural > z.neural * 0.97, "it costs frame rate when the game's card is the limit"); }
        if (i == 4) check(a.neural > z.neural * 0.98, "it costs frame rate when the CPU is the limit");
        if (i == 5) { check(a.missed < 2.0, "scene changes make it miss frames"); check(a.delay < z.delay, "scene changes make it slower than no cap"); }
        if (i == 6) { check(a.missed < 2.0, "a light game still floods the neural card"); check(a.neural > z.neural * 0.9, "a light game starves"); }
        if (i == 7) check(a.game > 30.0, "the game is held although the neural stage is off");
        ++i;
    }
    controller c; check(c.due(5, 100.0) == 100.0, "it holds before it has measured anything");
    printf(bad ? "\n%d FAILED\n" : "\nall good\n", bad); return bad != 0;
}
