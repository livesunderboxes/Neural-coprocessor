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
struct result { double off, delay, off_before, delay_before, hold = 0.0, moment = 0.0; unsigned pick, changes; bool sound; };
// choice: the pacer picks the moment, and the generator makes it two pairs later. refuse: the generator only knows the middle
static result play(const std::vector<pair_> &v, double goal, unsigned gen = 1u, unsigned skip = 600u, bool choice = false, bool refuse = false)
{
    pacer p; p.goal = goal; p.choice = choice; p.reset(); double ask[2] = { .5, .5 }; lane mine, was; result q{}; q.sound = true; double shown = 0.0; const unsigned m = gen + 1u;
    for (unsigned i = 0; i < v.size(); ++i)
    {
        double t[MOST]; const double moment = choice && !refuse ? ask[1] : .5; const bool stepped = p.plan(v[i].ready, v[i].start, gen, t, choice ? moment : 0.0); ask[1] = ask[0]; ask[0] = p.asked() > 0.0 ? p.asked() : .5;
        for (unsigned k = 0; k < m; ++k) { if (t[k] < v[i].ready - 1e-9 || t[k] < shown + GAP - 1e-9 || t[k] > std::max(v[i].ready + 60.0, shown + 3 * GAP)) q.sound = false; shown = t[k]; }
        if (i < skip || !stepped) continue;
        const double b = v[i].start - v[i - 1u].start, fresh = v[i].ready - v[i].start;
        for (unsigned k = 0; k < m; ++k) { const double shows = v[i].start - b + b * (gen == 1u && k == 0u ? moment : (k + 1.0) / m); mine.add(t[k], shows, fresh); was.add(v[i].ready + (gen == 1u ? .25 * k : (double)k / m) * p.every, gen == 1u && k == 0u ? v[i].start - .25 * b : shows, fresh); }
    }
    q.off = mine.now().off; q.delay = mine.now().delay; q.off_before = was.now().off; q.delay_before = was.now().delay; q.pick = p.pick; q.changes = p.changes; q.hold = mine.now().hold; q.moment = p.asked(); return q;
}

int main()
{
    {   // like the recorded runs: steps vary by 2 - 3 ms, a slip now and then
        result a[5]{}; const double G[5] = { 0, 25, 50, 75, 100 };
        for (unsigned s = 0; s < 8; ++s) { const auto v = made(6000, 25.6, 66.0, 2.6, 14.0, 10 + s); for (int g = 0; g < 5; ++g) { const result r = play(v, G[g]); a[g].off += r.off / 8; a[g].delay += (r.delay - r.delay_before) / 8; a[g].off_before += r.off_before / 8; a[g].changes += r.changes; check(r.sound, "a picture too early, too late or out of order"); } }
        for (int g = 0; g < 5; ++g) printf("goal %3.0f: pictures are %.2f ms from their place (FGPhase=75: %.2f), %+.2f ms later | %.1f changes a run\n", G[g], a[g].off, a[g].off_before, a[g].delay, a[g].changes / 8.0);
        check(a[0].delay < a[2].delay - 1.5, "quick: it should be quicker"); check(a[2].off < 0.72 * a[2].off_before && a[2].delay < 7.5, "the middle: it should be much steadier");
        check(a[4].off < 0.5 * a[4].off_before && a[4].delay < 10.0, "smooth: it should be steadiest"); for (int g = 1; g < 5; ++g) check(a[g].off <= a[g - 1].off + .03 && a[g].delay >= a[g - 1].delay - .05, "more of the goal has to be smoother");
        check(a[2].changes < 8u * 8u, "it goes back and forth");
    }
    {   // PK20: the moment is chosen too. Quick: no later than FGPhase=75 and steadier. From the middle on: evenly far apart
        result a[3]{}; const double G[3] = { 0, 25, 50 }; unsigned moments[3] = {};
        for (unsigned s = 0; s < 8; ++s) { const auto v = made(9000, 27.0, 66.0, 2.6, 14.0, 40 + s); for (int g = 0; g < 3; ++g) { const result r = play(v, G[g], 1u, 1500u, true); a[g].off += r.off / 8; a[g].delay += (r.delay - r.delay_before) / 8; a[g].off_before += r.off_before / 8; a[g].hold += r.hold / 8; a[g].changes += r.changes; check(r.sound, "a picture too early, too late or out of order"); moments[g] += r.moment > (g == 0 ? .7 : g == 1 ? .6 : .4) && r.moment < (g == 0 ? .8 : g == 1 ? .7 : .6); } }
        for (int g = 0; g < 3; ++g) printf("goal %3.0f, the moment chosen too: %.2f ms from their place (FGPhase=75: %.2f), %+.2f ms later, seen for %.1f ms | as expected in %u of 8 runs, %.1f changes a run\n", G[g], a[g].off, a[g].off_before, a[g].delay, a[g].hold, moments[g], a[g].changes / 8.0);
        check(a[0].delay < .8 && a[0].off < .85 * a[0].off_before, "quick: no later than before, and steadier"); check(a[1].delay < 5.0 && a[1].off < .85 * a[1].off_before, "quicker"); check(a[2].hold < 14.8 && a[2].off < .75 * a[2].off_before && a[2].delay < 8.5, "the middle: evenly far apart"); check(moments[0] >= 7 && moments[1] >= 6 && moments[2] >= 7, "it picks another moment than the goal asks for"); check(a[1].changes < 8u * 8u, "it goes back and forth");
        const auto v = made(6000, 27.0, 66.0, 2.6, 14.0, 60); const result n = play(v, 25, 1u, 1500u, true, true), o = play(v, 25, 1u, 1500u); printf("a generator that only knows the middle: %.2f ms from their place, %.2f without a choice\n", n.off, o.off); check(n.sound && n.moment == 0.0 && n.off < o.off + .4, "it doesn't notice that the generator refuses");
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
