#pragma once

// MGPU Bridge - PK17 FGPace=4: every picture is shown the same time after the moment it shows
//
// A picture of the game shows the world at one moment: where its step began (auto_cap.hpp, PK9). A generated one shows the moment between two
// steps. Motion looks even when every picture reaches the screen equally long after its own moment. The rules in fg_pace.hpp go by when a pair was
// ready, and hand every wobble of that on to the screen; and with FGPhase=75 the two pictures of a pair are 19 and 6 ms apart by design.
// Replayed with 4130 recorded frames (5120x2160, 2x, 2026-12-29), how far pictures are from their place, and what it costs on average:
//     FGPhase=75   3.3 ms    -           this, goal 0    3.5 ms   +3.8 ms       this, goal 50    2.2 ms   +6.8 ms       this, goal 100   1.7 ms   +9.4 ms
// (Corrected 2026-12-30: the first replay took the generated picture of FGPhase=75 for one of the middle, and counted the delay from when pictures were ready.)
//
// WAIT is that time. It follows what pairs need, slowly, plus or minus a part of how much they differ (LEVEL). More of it: fewer pictures come
// after their place, and all come later. How much is right depends on the game and on taste, so all levels are played through on every pair at
// once - what a level would have done is arithmetic, the pictures themselves are not changed by when they are shown - and the one with the
// lowest cost is used: delay + weight * how far pictures are from their place. The weight is the user's (goal, 0 quick to 100 smooth).
//
// PK20, 2x only: WHICH MOMENT the generated picture shows is chosen the same way. In the middle of the two steps, the pictures are evenly far apart, but the
// middle is half a step old when it is ready, and with it everything waits half a step. At two thirds it is a third of a step old, at three quarters a
// quarter - and one picture then stays up longer than the other, which looks like fewer pictures. So a third thing counts: how long a picture is seen
// (hold). At 37 frames a second, for the same evenness: the middle +13.5 ms, 13.5 ms seen; two thirds +9 and 15; three quarters +7 and 17.
// Replayed (23000 frames, 2026-12-29) against FGPhase=75 by the old rule, 3.3 ms from their place: the middle 2.25 ms and +6.8; two thirds 2.24 and +2.3; three quarters 2.26 and +0.2.
// What is asked for: three quarters at goal 0, two thirds at 25, the middle from 50 on.
//
// Milliseconds on the caller's clock. No Windows and no graphics card in here (tests/steady_age_test.cpp).

#include <cmath>

namespace mgpu::steady
{
constexpr unsigned LEVELS = 6u, MOST = 4u, PHASES = 3u;                 // MOST: pictures in a pair, the real one with it
constexpr double LEVEL[LEVELS] = { -2.4, -1.6, -0.9, -0.3, 0.3, 1.0 };
constexpr double PHASE[PHASES] = { 1.0 / 2.0, 2.0 / 3.0, 3.0 / 4.0 };                     // where between two steps the generated picture is
constexpr unsigned FIXED = 3u;                             // without a goal (TinyAI=0)
constexpr double GAP = 2.0;                                // two presents are at least this far apart
constexpr double LONGEST = 0.85;                           // of the time between two pairs: later than this the real picture is never held

struct score { double off = 0.0, delay = 0.0, hold = 0.0; };   // ms: how far pictures are from their place (as a standard deviation); how much older they are on the screen than the newest step was when its picture was ready; how long one is seen

// what a rule does to the pictures' ages
struct lane
{
    double last = 0.0, usual = 0.0, sq = 0.0, delay = 0.0, g1 = 0.0, g2 = 0.0; unsigned long long n = 0ull;
    void add(double shown, double shows, double fresh)          // fresh: ready less the start of the newest step
    {
        const double age = shown - shows; ++n;
        if (n == 1ull) usual = age;
        const double d = age - usual; usual += 0.04 * d;   // slow changes are not seen, the scene got heavier or lighter
        const double k = n < 600ull ? 1.0 / (double)n : 1.0 / 600.0;
        sq += k * (d * d - sq); delay += k * (age - fresh - delay);
        if (const double g = shown - last; last > 0.0 && g > 0.0 && g < 100.0) { g1 += k * (g - g1); g2 += k * (g * g - g2); }
        last = shown;
    }
    score now() const { return { std::sqrt(sq), delay, g1 > 0.0 ? g2 / g1 : 0.0 }; }
};

struct pacer
{
    double mean[PHASES] = {}, dev = 3.0, every = 25.0, level = LEVEL[FIXED], glide = 0.0;       // glide: what is left of the last change of the moment
    double start0 = 0.0, ready0 = 0.0, shown0 = 0.0;       // of the pair before
    unsigned pick = FIXED; unsigned long long pairs = 0ull, follow = 0ull; unsigned since = 0u, changes = 0u;
    unsigned ph = 0u, other = 0u; bool choice = false; unsigned long long moved = 0ull;     // the moment to ask for; pairs in a row that came with another one; may it be chosen
    lane at[PHASES][LEVELS], before, own;                          // before: FGPhase=75, to compare; own: what was really planned
    double goal = -1.0;                                    // 0 to 100; below 0: the level is fixed

    void reset() { const double g = goal; const bool c = choice; *this = pacer{}; goal = g; choice = c && g >= 0.0; if (choice) { double b = 1e9; for (unsigned i = 0u; i < PHASES; ++i) { const double e = 27.0, p = PHASE[i], v = (1.0 - p) * e + seen(g) * e * (p * p + (1.0 - p) * (1.0 - p)); if (v < b) { b = v; ph = i; } } } }
    static double seen(double g) { g = g < 0.0 ? 0.0 : g > 100.0 ? 100.0 : g; return 0.5 + 0.04 * g + 0.00025 * g * g; }          // what a ms longer on the screen costs: 0.5 to 7. The run of 2026-12-30 11:54 had two thirds at the middle goal, 19 ms and 9 ms on the screen in turn, and that was seen: from there on it is halfway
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
    // false: there is no step to go by - the pictures are spread evenly. phase: which moment the one generated picture shows, 0 to 1 (0: the middle)
    bool plan(double ready, double start, unsigned gen, double *t, double phase = 0.0)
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
        const bool two = m == 2u; if (two && phase > 0.0 && phase < 1.0) shows[0] = start - b + b * phase;
        const double fresh = ready - start; const unsigned P = two && choice ? PHASES : 1u;
        for (unsigned q = 0u; q < P; ++q)
        {
            const double need = ready - (P > 1u ? start - b + b * PHASE[q] : shows[0]);
            if (follow == 0ull) mean[q] = need;
            else { const double e = need - mean[q], k = follow < 20ull ? 0.15 : 0.07; mean[q] += k * e; if (q == (P > 1u ? ph : 0u)) dev += 0.03 * (std::fabs(e) - dev); }
        }
        const unsigned now = P > 1u ? ph : 0u;
        ++follow;
        const double limit = ready + LONGEST * every, want = LEVEL[pick];
        level += want > level + 0.015 ? 0.015 : want < level - 0.015 ? -0.015 : want - level;             // from one level to the next in a second or two
        glide += glide > 0.12 ? -0.12 : glide < -0.12 ? 0.12 : -glide;
        for (unsigned q = 0u; q < P; ++q) for (unsigned l = 0u; l < LEVELS; ++l)
        {
            double p[MOST], s[MOST]; for (unsigned i = 0u; i < m; ++i) s[i] = shows[i];
            if (P > 1u) s[0] = start - b + b * PHASE[q];
            place(mean[q] + LEVEL[l] * dev, s, m, ready, limit, at[q][l].last, p);
            for (unsigned i = 0u; i < m; ++i) at[q][l].add(p[i], s[i], fresh);
        }
        for (unsigned i = 0u; i < m; ++i) before.add(ready + (two ? 0.25 : (double)i / (double)m) * every * (i == 0u ? 0.0 : 1.0), two && i == 0u ? start - 0.25 * b : shows[i], fresh);
        place(mean[now] + level * dev + glide, shows, m, ready, limit, shown0, t);
        for (unsigned i = 0u; i < m; ++i) own.add(t[i], shows[i], fresh);
        if (P > 1u)
        {   // the generator may refuse another moment: what comes is what there is
            const double is = phase > 0.0 && phase < 1.0 ? phase : 0.5; other = std::fabs(is - PHASE[ph]) > 0.01 ? other + 1u : 0u;
            if (other > 90u) { choice = false; mean[0] = mean[is < 0.6 ? 0u : is < 0.7 ? 1u : 2u]; ph = 0u; other = 0u; for (lane &x : at[0]) x = lane{}; }
        }
        shown0 = t[m - 1u];
        if (goal >= 0.0 && ++since >= 60u) { since = 0u; choose(); }
        return true;
    }

    double cost(unsigned q, unsigned l) const { const score s = at[q][l].now(); return s.delay + (choice ? 0.25 * weight(goal) * s.off + seen(goal) * (s.hold - 0.5 * every) : weight(goal) * s.off); }
    double asked() const { return choice ? PHASE[ph] : 0.0; }                      // the moment to ask the generator for; 0: not up to this

    void choose()
    {
        if (at[choice ? ph : 0u][pick].n < 400ull) return;
        const unsigned from = choice ? ph : 0u; unsigned to = pick, q = from;
        for (unsigned l = 0u; l < LEVELS; ++l) if (cost(from, l) < cost(from, to)) to = l;
        if (to != pick && cost(from, to) < 0.97 * cost(from, pick)) { pick = to; ++changes; }             // not back and forth between two that are alike
        if (!choice || pairs < moved + 1200ull) return;
        to = pick; for (unsigned p = 0u; p < PHASES; ++p) for (unsigned l = 0u; l < LEVELS; ++l) if (cost(p, l) < cost(q, to)) { q = p; to = l; }
        if (q == from || cost(q, to) > 0.95 * cost(from, pick)) return;
        glide += (mean[from] + level * dev) - (mean[q] + level * dev); ph = q; pick = to; moved = pairs; ++changes;
    }
};
}
