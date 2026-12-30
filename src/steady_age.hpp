#pragma once

// MGPU Bridge - PK17 FGPace=4: every picture is shown the same time after the moment it shows
//
// A picture of the game shows the world at one moment: where its step began (auto_cap.hpp, PK9). A generated one shows the moment between two
// steps. Motion looks even when every picture reaches the screen equally long after its own moment. The rules in fg_pace.hpp go by when a pair was
// ready, and hand every wobble of that on to the screen; and with FGPhase=75 the two pictures of a pair are 19 and 6 ms apart by design.
// Replayed with 4130 recorded frames (5120x2160, 2x, 2026-12-29), how far pictures are from their place, and what it costs on average:
//     FGPhase=75   4.5 ms    -           this, goal 0    3.5 ms    0.0 ms       this, goal 50    1.8 ms   +2.6 ms       this, goal 100   1.1 ms   +4.7 ms
//
// WAIT is that time. It follows what pairs need, slowly, plus or minus a part of how much they differ (LEVEL). More of it: fewer pictures come
// after their place, and all come later. How much is right depends on the game and on taste, so all levels are played through on every pair at
// once - what a level would have done is arithmetic, the pictures themselves are not changed by when they are shown - and the one with the
// lowest cost is used: delay + weight * how far pictures are from their place. The weight is the user's (goal, 0 quick to 100 smooth).
//
// Milliseconds on the caller's clock. No Windows and no graphics card in here (tests/steady_age_test.cpp).

#include <cmath>

namespace mgpu::steady
{
constexpr unsigned LEVELS = 6u, MOST = 4u;                 // MOST: pictures in a pair, the real one with it
constexpr double LEVEL[LEVELS] = { -2.4, -1.6, -0.9, -0.3, 0.3, 1.0 };
constexpr unsigned FIXED = 3u;                             // without a goal (TinyAI=0)
constexpr double GAP = 2.0;                                // two presents are at least this far apart
constexpr double LONGEST = 0.85;                           // of the time between two pairs: later than this the real picture is never held

struct score { double off = 0.0, delay = 0.0; };           // ms: how far pictures are from their place (as a standard deviation); how long after being ready they are shown

// what a rule does to the pictures' ages
struct lane
{
    double last = 0.0, usual = 0.0, sq = 0.0, delay = 0.0; unsigned long long n = 0ull;
    void add(double shown, double shows, double ready)
    {
        const double age = shown - shows; ++n;
        if (n == 1ull) usual = age;
        const double d = age - usual; usual += 0.04 * d;   // slow changes are not seen, the scene got heavier or lighter
        const double k = n < 600ull ? 1.0 / (double)n : 1.0 / 600.0;
        sq += k * (d * d - sq); delay += k * (shown - ready - delay);
        last = shown;
    }
    score now() const { return { std::sqrt(sq), delay }; }
};

struct pacer
{
    double mean = 0.0, dev = 3.0, every = 25.0, level = LEVEL[FIXED];
    double start0 = 0.0, ready0 = 0.0, shown0 = 0.0;       // of the pair before
    unsigned pick = FIXED; unsigned long long pairs = 0ull, follow = 0ull; unsigned since = 0u, changes = 0u;
    lane at[LEVELS], before, own;                          // before: FGPhase=75, to compare; own: what was really planned
    double goal = -1.0;                                    // 0 to 100; below 0: the level is fixed

    void reset() { const double g = goal; *this = pacer{}; goal = g; }
    static double weight(double g) { g = g < 0.0 ? 0.0 : g > 100.0 ? 100.0 : g; return 1.1 * std::pow(8.0, g / 100.0); }   // 1.1 to 8.8

    static void place(double wait, const double *shows, unsigned m, double ready, double limit, double after, double *t)
    {
        for (unsigned i = 0u; i < m; ++i)
        {
            double p = shows[i] + wait; const double least = i == 0u ? (ready > after + GAP ? ready : after + GAP) : t[i - 1u] + GAP;
            if (p > limit) p = limit;
            t[i] = p < least ? least : p;
        }
    }

    // A pair is ready at `ready`: gen generated pictures and the real one, whose step began at `start` (0 or less: not known). When each is to be shown.
    // false: there is no step to go by - the pictures are spread evenly.
    bool plan(double ready, double start, unsigned gen, double *t)
    {
        const unsigned m = (gen < MOST - 1u ? gen : MOST - 1u) + 1u;
        const double d = ready - ready0, b = start - start0; const bool goes = ready0 > 0.0 && d > 1.0 && d < 100.0;
        if (goes) every += (pairs < 30ull ? 0.2 : 0.06) * (d - every);
        ready0 = ready; ++pairs;
        const bool known = start > 0.0 && start < ready && ready - start < 400.0; const bool step = known && start0 > 0.0 && b > 1.0 && b < 100.0;
        if (known) start0 = start; else start0 = 0.0;
        if (!step || !goes)
        {
            follow = 0ull;
            for (unsigned i = 0u; i < m; ++i) { t[i] = ready + every * (double)i / (double)m; if (i == 0u && t[0] < shown0 + GAP) t[0] = shown0 + GAP; if (i != 0u && t[i] < t[i - 1u] + GAP) t[i] = t[i - 1u] + GAP; }
            shown0 = t[m - 1u];
            return false;
        }
        double shows[MOST]; for (unsigned i = 0u; i < m; ++i) shows[i] = start - b + b * (double)(i + 1u) / (double)m;
        const double need = ready - shows[0];
        if (follow == 0ull) mean = need;
        else { const double e = need - mean, k = follow < 20ull ? 0.15 : 0.07; mean += k * e; dev += 0.03 * (std::fabs(e) - dev); }
        ++follow;
        const double limit = ready + LONGEST * every, want = LEVEL[pick];
        level += want > level + 0.015 ? 0.015 : want < level - 0.015 ? -0.015 : want - level;             // from one level to the next in a second or two
        for (unsigned l = 0u; l < LEVELS; ++l)
        {
            double p[MOST]; place(mean + LEVEL[l] * dev, shows, m, ready, limit, at[l].last, p);
            for (unsigned i = 0u; i < m; ++i) at[l].add(p[i], shows[i], ready);
        }
        for (unsigned i = 0u; i < m; ++i) before.add(ready + (m == 2u ? 0.25 : (double)i / (double)m) * every * (i == 0u ? 0.0 : 1.0), shows[i], ready);
        place(mean + level * dev, shows, m, ready, limit, shown0, t);
        for (unsigned i = 0u; i < m; ++i) own.add(t[i], shows[i], ready);
        shown0 = t[m - 1u];
        if (goal >= 0.0 && ++since >= 60u) { since = 0u; choose(); }
        return true;
    }

    double cost(unsigned l) const { const score s = at[l].now(); return s.delay + weight(goal) * s.off; }

    void choose()
    {
        if (at[pick].n < 400ull) return;
        unsigned to = pick; for (unsigned l = 0u; l < LEVELS; ++l) if (cost(l) < cost(to)) to = l;
        if (to != pick && cost(to) < 0.97 * cost(pick)) { pick = to; ++changes; }                         // not back and forth between two that are alike
    }
};
}
