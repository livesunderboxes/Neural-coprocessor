// PK17: steady_age.hpp against made-up frames. Not part of the add-on build.
//   g++ -std=c++17 -O2 -I src tests/steady_age_test.cpp -o steady_age_test && ./steady_age_test
#include "steady_age.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
using namespace mgpu::steady;
static int bad = 0;
static void check(bool ok, const char *what) { if (!ok) { ++bad; printf("FAIL: %s\n", what); } }

struct pair_ { double start, ready; };
// The game steps every `every` ms, wobbling; a frame needs `way` until its pictures exist, which wobbles by itself, now and then by much. Pairs come out in order.
static std::vector<pair_> made(unsigned n, double every, double way, double wobble, double slip, unsigned seed, double heavier = 0.0)
{
    std::mt19937 r(seed); std::normal_distribution<double> g; std::vector<pair_> v; double s = 1000.0, a = 0.0, last = 0.0;
    for (unsigned i = 0; i < n; ++i)
    {
        const bool late = i > n / 2u; const double e = every + (late ? heavier * 0.5 : 0.0); s += std::max(6.0, e + 0.7 * wobble * g(r)); a = 0.85 * a + 0.53 * wobble * g(r);
        double w = way + (late ? heavier : 0.0) + a + 0.6 * wobble * g(r); if (slip > 0.0 && r() % 90u == 0u) w += slip;
        const double t = std::max(last + 12.0, s + w); last = t; v.push_back({ s, t });
    }
    return v;
}
struct result { double off, delay, off_before, delay_before; unsigned pick, changes; bool sound; };
static result play(const std::vector<pair_> &v, double goal, unsigned gen = 1u, unsigned skip = 600u)
{
    pacer p; p.goal = goal; lane mine, was; result q{}; q.sound = true; double shown = 0.0; const unsigned m = gen + 1u;
    for (unsigned i = 0; i < v.size(); ++i)
    {
        double t[MOST]; const bool stepped = p.plan(v[i].ready, v[i].start, gen, t);
        for (unsigned k = 0; k < m; ++k) { if (t[k] < v[i].ready - 1e-9 || t[k] < shown + GAP - 1e-9 || t[k] > std::max(v[i].ready + 60.0, shown + 3 * GAP)) q.sound = false; shown = t[k]; }
        if (i < skip || !stepped) continue;
        const double b = v[i].start - v[i - 1u].start;
        for (unsigned k = 0; k < m; ++k) { const double shows = v[i].start - b + b * (k + 1.0) / m; mine.add(t[k], shows, v[i].ready); was.add(v[i].ready + (gen == 1u ? .25 * k : (double)k / m) * p.every, shows, v[i].ready); }
    }
    q.off = mine.now().off; q.delay = mine.now().delay; q.off_before = was.now().off; q.delay_before = was.now().delay; q.pick = p.pick; q.changes = p.changes; return q;
}

int main()
{
    {   // like the recorded runs: steps vary by 2 - 3 ms, a slip now and then
        result a[5]{}; const double G[5] = { 0, 25, 50, 75, 100 };
        for (unsigned s = 0; s < 8; ++s) { const auto v = made(6000, 25.6, 66.0, 2.6, 14.0, 10 + s); for (int g = 0; g < 5; ++g) { const result r = play(v, G[g]); a[g].off += r.off / 8; a[g].delay += (r.delay - r.delay_before) / 8; a[g].off_before += r.off_before / 8; a[g].changes += r.changes; check(r.sound, "a picture too early, too late or out of order"); } }
        for (int g = 0; g < 5; ++g) printf("goal %3.0f: pictures are %.2f ms from their place (FGPhase=75: %.2f), %+.2f ms later | %.1f changes a run\n", G[g], a[g].off, a[g].off_before, a[g].delay, a[g].changes / 8.0);
        check(a[0].off < 0.88 * a[0].off_before && a[0].delay < 0.6, "quick: it should be steadier for next to nothing"); check(a[2].off < 0.62 * a[2].off_before && a[2].delay < 4.0, "the middle: it should be much steadier");
        check(a[4].off < 0.42 * a[4].off_before && a[4].delay < 6.5, "smooth: it should be steadiest"); for (int g = 1; g < 5; ++g) check(a[g].off <= a[g - 1].off + .03 && a[g].delay >= a[g - 1].delay - .05, "more of the goal has to be smoother");
        check(a[2].changes < 8u * 8u, "it goes back and forth");
    }
    { const auto v = made(3000, 25.0, 60.0, 0.0, 0.0, 1); const result r = play(v, 50); printf("nothing wobbles: %.3f ms from their place, %.2f ms after they are ready on average\n", r.off, r.delay); check(r.off < .02 && r.delay < 12.6, "an even game has to be shown evenly"); }
    { const auto v = made(4000, 25.6, 60.0, 2.4, 0.0, 4, 14.0); const result r = play(v, 50, 1u, 3000u); check(r.sound && r.off < 0.7 * r.off_before, "a scene that got heavier is not followed"); }
    for (unsigned gen = 2u; gen < 4u; ++gen) { const auto v = made(5000, 25.6, 66.0, 2.6, 10.0, 21 + gen); const result r = play(v, 50, gen); printf("%ux: %.2f ms from their place, evenly spread %.2f\n", gen + 1u, r.off, r.off_before); check(r.sound && r.off < 0.8 * r.off_before, "3x and 4x"); }
    {   // no steps to go by (no Reflex), a pause, a frame that was dropped, and a step that comes back
        pacer p; p.goal = 50; double t[MOST], shown = 0.0; bool order = true, even = false; for (unsigned i = 1; i < 400u; ++i) { const double r = 1000.0 + 25.0 * i + (i > 200u ? 5000.0 : 0.0); const double s = i < 100u ? 0.0 : r - 70.0 - (i % 37u == 0u ? 30.0 : 0.0); const bool k = p.plan(r, s, 1u, t); if (i == 90u) even = !k && std::fabs(t[1] - t[0] - 12.5) < .1; order = order && t[0] >= r - 1e-9 && t[0] >= shown + GAP - 1e-9 && t[1] >= t[0] + GAP - 1e-9 && t[1] < r + 40.0; shown = t[1]; }
        check(even, "without steps the pictures have to be spread evenly"); check(order, "a pause or a dropped frame breaks the order");
    }
    printf(bad ? "%d FAILED\n" : "all good\n", bad); return bad != 0;
}
