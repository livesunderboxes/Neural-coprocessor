#pragma once

// MGPU Bridge - PK16 TinyAI=1: what learns, while the game runs, when the game should start its next frame (off by default)
//
// The hold in auto_cap.hpp goes by a few estimates and three fixed numbers. Two things in it can be learned:
//
// THE FORECAST. How long a frame will be under way until it is across the link. The rule follows the last frames slowly (12 % of each new
// one). That is right in a steady scene and late in every other: it does not see that a frame is overdue, that the game's processor just
// needed longer, or that a queue is building up. A small network does.
//   inputs   22 times of the last frames, in ms, against what is usual (KIND says what each of them is)
//   net      22 -> 16 -> 8 -> 1, 513 numbers. What comes out is ADDED to the rule's guess, and starts at nothing
//   learns   from every frame that arrives: that one, and seven earlier ones again
//   judged   on every frame, before it has learned from it, beside the rule. It can be used only while it is measurably the better of the
//            two, and it never moves the rule's guess by more than LIMIT
//   used     for the frames under way, not for the one about to start. Tried 2026-12-30 in the simulator: a start that follows every guess
//            saves a tenth of a millisecond and makes the game's steps take turns, which is seen as jitter
//
// THE TIMING. How tight the hold is: LADDER, from the fixed numbers of the rule (0) to the tightest. Which one is best depends on the game,
// the scene and the cards, and the simulator is too kind to say. So it is tried. One change at a time - a step tighter, a step looser, the
// forecast used or not - takes turns with what is in use, in blocks of 30 pictures, there and back, and is kept only when the difference
// is clear. What counts is `cost` below. Learned apart for two cases: the neural card is the limit, or the game is. Afterwards one block in
// twelve still runs with the rule alone, so what all this brings is measured for as long as the game runs - and when it is worse, the rule
// alone is what stays.
//
// It also keeps what a person needs to see what it does (facts, below). Those are measured, not told.
//
// No clock, no Windows and no graphics card in here (tests/auto_cap_test.cpp). Cost: about 10 us of one processor core per frame.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace mgpu::tiny
{
constexpr unsigned INPUTS = 22u, H1 = 16u, H2 = 8u, KINDS = 6u, NUMBERS = H1 * (INPUTS + 1u) + H2 * (H1 + 1u) + H2 + 1u;
constexpr float UNIT = 8.0f;          // ms: one of the net's units
constexpr double LIMIT = 12.0;        // ms: the most it may move the rule's guess
constexpr float NUDGE = 5.0f;         // ms: how much longer something took, in the question behind facts::answer

// what an input is about
enum : unsigned { LAST = 0u, WAITING = 1u, PROCESSOR = 2u, CARD = 3u, RHYTHM = 4u, NEURAL = 5u };
constexpr unsigned char KIND[INPUTS] = { LAST, LAST, LAST, LAST, WAITING, WAITING, WAITING, WAITING, PROCESSOR, PROCESSOR, PROCESSOR, PROCESSOR,
                                     CARD, CARD, CARD, CARD, RHYTHM, RHYTHM, RHYTHM, RHYTHM, NEURAL, NEURAL };
constexpr unsigned PROBE[KINDS] = { 0u, 6u, 8u, 12u, 17u, 20u };      // the input that is nudged to see how it answers (6: one frame more under way)

struct net
{
    float w[NUMBERS] = {};

    void fresh(unsigned seed = 1u)
    {
        auto f = [&seed] { seed = seed * 1664525u + 1013904223u; return (float)(seed >> 16) / 65536.0f - 0.5f; };
        for (unsigned i = 0u; i < NUMBERS; ++i) w[i] = 0.0f;
        for (unsigned i = 0u; i < H1; ++i) for (unsigned j = 0u; j < INPUTS; ++j) w[i * (INPUTS + 1u) + j] = 0.6f * f();
        float *b = w + H1 * (INPUTS + 1u);
        for (unsigned i = 0u; i < H2; ++i) for (unsigned j = 0u; j < H1; ++j) b[i * (H1 + 1u) + j] = 0.8f * f();
    }                                                                     // the last layer stays 0: it begins by agreeing with the rule

    static float bend(float s) { return s > 0.0f ? s : 0.1f * s; }

    // `up`: what the answer changes by per input (INPUTS numbers); `g`: the gradient of (answer times `pull`) is added there
    float run(const float *x, float *g = nullptr, float pull = 0.0f, float *up = nullptr) const
    {
        float a[H1], b[H2]; const float *const l2 = w + H1 * (INPUTS + 1u), *const l3 = l2 + H2 * (H1 + 1u);
        for (unsigned i = 0u; i < H1; ++i) { const float *r = w + i * (INPUTS + 1u); float s = r[INPUTS]; for (unsigned j = 0u; j < INPUTS; ++j) s += r[j] * x[j]; a[i] = s; }
        for (unsigned i = 0u; i < H2; ++i) { const float *r = l2 + i * (H1 + 1u); float s = r[H1]; for (unsigned j = 0u; j < H1; ++j) s += r[j] * bend(a[j]); b[i] = s; }
        float o = l3[H2]; for (unsigned i = 0u; i < H2; ++i) o += l3[i] * bend(b[i]);
        if (g == nullptr && up == nullptr) return o;
        float db[H2], da[H1];
        for (unsigned i = 0u; i < H2; ++i) db[i] = l3[i] * (b[i] > 0.0f ? 1.0f : 0.1f);
        for (unsigned j = 0u; j < H1; ++j) { float s = 0.0f; for (unsigned i = 0u; i < H2; ++i) s += db[i] * l2[i * (H1 + 1u) + j]; da[j] = s * (a[j] > 0.0f ? 1.0f : 0.1f); }
        if (up != nullptr) for (unsigned j = 0u; j < INPUTS; ++j) { float s = 0.0f; for (unsigned i = 0u; i < H1; ++i) s += da[i] * w[i * (INPUTS + 1u) + j]; up[j] = s; }
        if (g != nullptr)
        {
            for (unsigned i = 0u; i < H1; ++i) { float *r = g + i * (INPUTS + 1u); const float d = pull * da[i]; for (unsigned j = 0u; j < INPUTS; ++j) r[j] += d * x[j]; r[INPUTS] += d; }
            float *g2 = g + H1 * (INPUTS + 1u), *g3 = g2 + H2 * (H1 + 1u);
            for (unsigned i = 0u; i < H2; ++i) { float *r = g2 + i * (H1 + 1u); const float d = pull * db[i]; for (unsigned j = 0u; j < H1; ++j) r[j] += d * bend(a[j]); r[H1] += d; }
            for (unsigned i = 0u; i < H2; ++i) g3[i] += pull * bend(b[i]);
            g3[H2] += pull;
        }
        return o;
    }
};

// What it has done, for a person. A copy of this lies in the page of live_layout.hpp.
enum : std::uint32_t { WATCHING = 0u, BETTER_ONE = 1u, RESTING = 2u };  // the forecast: learning beside the rule; closer than the rule, so it may be used; it was worse and waits
struct style { double slack, draw, grace; };                             // auto_cap.hpp: SLACK of the usual miss, DRAW, GRACE
constexpr unsigned STEPS = 4u, FORE = 4u, STYLES = 8u, CASES = 2u;        // style: a step of the ladder, + FORE when the forecast is used
constexpr style LADDER[STEPS] = { { 1.25, .5, 8 }, { .9, .7, 6 }, { .6, .85, 4 }, { .35, .94, 4 } };
enum : unsigned { NEURAL_LIMIT = 0u, GAME_LIMIT = 1u };
// What a style is judged by, ms per picture. Not the whole delay and not the frame rate: both follow the scene, by 3 to 5 ms from one second to the
// next (measured 2026-12-29), and half a millisecond would take twenty minutes to see. These are the parts the hold decides.
struct sums { float waits, idle, off, uneven; };     // how long a frame stood in a queue, on the game's card and before the neural card; how long the neural card
                                                     // had nothing to do; how far the world's step is from the picture's; one picture's time from the next one's
inline float cost(const sums &s) { return s.waits + 2.0f * s.idle + 1.5f * s.off + 1.5f * s.uneven; }   // at 40 fps one frame a second is worth 1.3 ms of delay
enum : std::uint32_t { PASSED = 0u, FAILED = 1u, KEPT = 2u, DROPPED = 3u, UNDONE = 4u };
struct pacing                                    // FGPace=4 (steady_age.hpp): when pictures are shown
{
    std::uint32_t on, goal, level, levels, changes;   // goal: 0 quick to 100 smooth; level: how much it waits, of `levels`
    float off, delay, off_before, delay_before;       // ms: how far pictures are from their place and how long after being ready they are shown; the same with FGPhase=75
    std::uint32_t rest;
};
struct change { std::uint32_t what, a, b, kase; float minute; sums d; };   // PASSED, FAILED: the forecast against the rule; d.waits, d.idle = how far off the rule and it were. KEPT, DROPPED, UNDONE: style b was tried against a; d = b less a
struct facts
{
    std::uint32_t state, changes;               // changes: how many there were in all; the last twelve are kept, number n at log[n % 12]
    std::uint32_t kase, using_now, trying, best[CASES];  // what is the limit now; the style of the next step; 1 + the style on trial (0: none); the style that stays
    std::uint32_t tests, kept, pairs, control;  // tests ended, and how many of them changed something; pairs of blocks behind `brings`; 1: a block with the rule alone runs, to compare
    sums brings;                                // the style in use less the rule alone, measured in this run
    std::uint64_t seen, before, asked;          // frames it learned from in this run, in earlier ones, and steps that went by its guess
    std::uint32_t runs;                         // earlier runs of this game it remembers
    float off_rule, off_own;                    // how far off the two usually are, ms (about the last 400 frames)
    float share[KINDS];                         // what its guesses lean on, together 1
    float answer[KINDS];                        // it expects the next frame this much later (ms) when that took NUDGE longer (WAITING: with one frame more under way)
    float earlier, later, earlier_ms, later_ms; // of the last 400 or so steps: the share that began earlier or later than the rule alone would have had them, and by how much
    float last_rule, last_own, last_real;       // the frame that arrived last: both guesses, and what it took
    std::uint32_t last_kind; float last_pull;   // what moved that guess most, and by how much, ms
    change log[12];
    pacing show;
};

struct memory { std::uint32_t magic, numbers; std::uint64_t seen; std::uint32_t runs, sum, best[CASES]; float w[NUMBERS]; };   // what is kept from one run to the next
constexpr std::uint32_t MAGIC = 0x31414954u;    // "TIA1": other inputs or styles, another number

// THE TIMING, see above. One number comes out: the style for the next step.
struct tuner
{
    static const unsigned BLOCK = 30u, SETTLE = 7u;        // pictures in a block; the first of them still belong to the one before
    static const unsigned FEW = 12u, MANY = 90u;           // pairs before there can be an answer, and after which there has to be one
    static const unsigned CONTROL = 12u;                   // one block in so many runs with the rule alone
    static constexpr double CLEAR = 2.6, WORTH = 0.3;      // how many standard errors; and how much it has to be worth (cost)
    enum : unsigned { TIGHTER = 0u, FORECAST = 1u, LOOSER = 2u, MOVES = 3u };

    unsigned best[CASES] = {}, kase = NEURAL_LIMIT, now = 0u, trial = 0u, other = 0u;      // trial: 1 + style; other: what it is held against
    unsigned move[CASES] = {}, vain[CASES] = {}, quiet[CASES] = {};      // what to try next; how many tries in a row brought nothing; blocks since the last one
    bool able = false;                                     // the forecast is the better one just now
    // the block that runs
    unsigned n = 0u, m = 0u; double last_t = 0.0, last_start = 0.0, last_d = 0.0, s_wait = 0.0, s_every = 0.0, s_off = 0.0, s_un = 0.0, s_idle = 0.0; bool spoilt = false;
    unsigned turn = 0u;                                    // where in there-back-back-there
    sums first{}; bool have = false;
    double dn = 0.0, dm = 0.0, dv = 0.0, sd[4] = {};       // the differences so far
    unsigned blocks = 0u; bool control = false, have_usual = false; sums usual{}; double gn = 0.0, gm = 0.0, gv = 0.0, gs[4] = {};
    double idle_usual = 0.0;

    void drop_test() { trial = 0u; turn = 0u; have = false; dn = dm = dv = 0.0; for (double &v : sd) v = 0.0; }
    void drop_control() { control = have_usual = false; gn = gm = gv = 0.0; for (double &v : gs) v = 0.0; }
    void reset() { const tuner o = *this; *this = tuner{}; for (unsigned i = 0u; i < CASES; ++i) best[i] = o.best[i]; choose(); }

    static void add(double x, double &c, double &mean, double &var) { c += 1.0; const double d = x - mean; mean += d / c; var += d * (x - mean); }
    static double sure(double c, double mean, double var) { return c < 2.0 ? 0.0 : mean / std::sqrt(var / (c - 1.0) / c + 1e-6); }

    unsigned plain(unsigned s) const { return able ? s : s % FORE; }
    void choose() { now = plain(control ? 0u : trial != 0u ? ((turn == 1u || turn == 2u) ? trial - 1u : other) : best[kase]); }

    // the forecast became better than the rule, or worse
    void forecast(bool better)
    {
        if (better == able) return;
        able = better; drop_test(); drop_control(); if (better) for (unsigned i = 0u; i < CASES; ++i) { move[i] = FORECAST; vain[i] = 0u; }
        choose();
    }

    // a picture is there: when, when its step began, how long its frame stood in a queue, and how long the neural card had nothing to do before it
    // answers with 1 + what happened (a change is in `out`), or 0
    unsigned picture(double t, double start, double waits, double idle, change &out)
    {
        const double d = t - last_t, b = start - last_start, age = t - start;
        const bool follows = last_t != 0.0;
        last_t = t; last_start = start; ++n;
        if (follows && (d > 100.0 || d <= 0.0 || b > 100.0 || b <= 0.0 || age <= 0.0 || age > 300.0)) spoilt = true;   // a hitch, a menu: this block says nothing
        else if (follows && n > SETTLE) { ++m; s_wait += waits; s_every += d; s_off += std::fabs(d - b); s_un += std::fabs(d - last_d); s_idle += idle; }
        last_d = follows ? d : 0.0;
        if (n < BLOCK) return 0u;
        const bool good = !spoilt && m != 0u; const double k = m != 0u ? 1.0 / m : 0.0;
        const sums s = { (float)(s_wait * k), (float)(s_idle * k), (float)(s_off * k), (float)(s_un * k) }; const double every = s_every * k;
        n = m = 0u; s_wait = s_every = s_off = s_un = s_idle = 0.0; spoilt = false;
        if (good) return ended(s, (double)s.idle / every, out);
        have = have_usual = control = false; turn &= 2u; choose(); return 0u;                    // the pair begins again
    }

    unsigned ended(const sums &s, double idle, change &out)
    {
        unsigned said = 0u;
        idle_usual += 0.2 * (idle - idle_usual);
        const unsigned is = kase == NEURAL_LIMIT ? (idle_usual > 0.16 ? GAME_LIMIT : NEURAL_LIMIT) : (idle_usual < 0.08 ? NEURAL_LIMIT : GAME_LIMIT);
        if (is != kase) { kase = is; drop_test(); drop_control(); choose(); return 0u; }
        if (control)
        {   // the block with the rule alone is over: held against the one before it
            control = false;
            if (have_usual)
            {
                add(cost(usual) - cost(s), gn, gm, gv); const float a[4] = { usual.waits - s.waits, usual.idle - s.idle, usual.off - s.off, usual.uneven - s.uneven };
                for (unsigned i = 0u; i < 4u; ++i) gs[i] += a[i];
                if (gn >= (double)FEW && gm > WORTH && sure(gn, gm, gv) > CLEAR)
                {   // it is worse than what it started from
                    out = { UNDONE, 0u, best[kase], kase, 0.0f, brings() }; best[kase] = 0u; vain[kase] = 0u; drop_control(); said = 1u + UNDONE;
                }
            }
        }
        else if (trial != 0u)
        {   // there, back, back, there: what drifts cancels
            const bool tried = turn == 1u || turn == 2u;
            if (!have) { first = s; have = true; }
            else
            {
                const sums &x = tried ? s : first, &y = tried ? first : s; const float a[4] = { x.waits - y.waits, x.idle - y.idle, x.off - y.off, x.uneven - y.uneven };
                add(cost(x) - cost(y), dn, dm, dv); for (unsigned i = 0u; i < 4u; ++i) sd[i] += a[i];
                have = false;
                const double z = sure(dn, dm, dv); const bool yes = dn >= (double)FEW && dm < -WORTH && z < -CLEAR, no = dn >= (double)FEW && dm > 0.0 && z > 0.7;
                if (yes || no || dn >= (double)MANY)
                {
                    const float k = (float)(1.0 / dn); out = { yes ? KEPT : DROPPED, other, trial - 1u, kase, 0.0f, { (float)sd[0] * k, (float)sd[1] * k, (float)sd[2] * k, (float)sd[3] * k } };
                    if (yes) { best[kase] = trial - 1u; vain[kase] = 0u; drop_control(); if (move[kase] == FORECAST) move[kase] = TIGHTER; }
                    else { move[kase] = (move[kase] + 1u) % MOVES; if (vain[kase] < 9u) ++vain[kase]; }
                    quiet[kase] = 0u; drop_test(); choose(); return 1u + out.what;
                }
            }
            turn = (turn + 1u) & 3u;
        }
        else
        {
            usual = s; have_usual = true; ++quiet[kase];
            if (best[kase] != 0u && ++blocks % (CONTROL - 1u) == 0u) control = true;
            else if (quiet[kase] >= (vain[kase] < MOVES ? 2u : 24u << (vain[kase] - MOVES > 4u ? 4u : vain[kase] - MOVES)))      // everything tried in vain: ever more rarely
            {
                const unsigned b = best[kase]; quiet[kase] = 0u;
                for (unsigned i = 0u; i < MOVES; ++i, move[kase] = (move[kase] + 1u) % MOVES)
                {
                    const unsigned to = move[kase] == FORECAST ? (able ? b ^ FORE : b) : move[kase] == TIGHTER ? (b % FORE + 1u < STEPS ? b + 1u : b) : (b % FORE > 0u ? b - 1u : b);
                    if (to == b) continue;
                    drop_test(); other = b; trial = 1u + to; break;
                }
            }
        }
        choose(); return said;
    }

    sums brings() const { const double k = gn > 0.0 ? 1.0 / gn : 0.0; return { (float)(gs[0] * k), (float)(gs[1] * k), (float)(gs[2] * k), (float)(gs[3] * k) }; }
};

struct ai
{
    static const unsigned N = 64u, KEEP = 1024u, AGAIN = 7u;
    static const unsigned FIRST = 900u, KNOWN = 400u;       // frames before it can be asked: at the first run of a game, and later
    static const unsigned REST = 1500u;                     // and after it was worse
    static constexpr double BETTER = 0.92, WORSE = 1.02;    // its miss against the rule's: it may be used below, and no longer above

    bool on = false;
    net mind; facts f{};
    float m1[NUMBERS] = {}, m2[NUMBERS] = {}; double b1 = 1.0, b2 = 1.0;                       // Adam
    float kx[KEEP][INPUTS] = {}, ky[KEEP] = {}; unsigned kept = 0u; unsigned dice = 12345u;
    struct way { unsigned long long seq = 0ull; double t = 0.0, said = 0.0, in = 0.0, hold = 0.0, rule = 0.0, own = 0.0, waits = -1.0, idle = 0.0; float x[INPUTS] = {}; bool asked = false, ok = false; };
    way at[N];
    unsigned long long newest = 0ull, got = 0ull;           // steps begun, and the newest of them across the link
    double processor = 0.0, held = 0.0, miss = 1.0, off0 = 0.0, off1 = 0.0, t0 = 0.0; float share[KINDS] = {};
    unsigned judged = 0u, wait = FIRST; tuner tune; double clock = 0.0;

    void reset()                                            // a new stream: the times are void, what was learned is not
    {
        const bool o = on; const unsigned long long before = f.before + f.seen; const unsigned runs = f.runs;
        for (way &w : at) w = way{};
        newest = got = 0ull; processor = held = off0 = off1 = t0 = 0.0; miss = 1.0; judged = 0u; kept = 0u;
        tune.reset(); clock = 0.0; const pacing keep = f.show; f = facts{}; f.show = keep; show(); f.before = before; f.runs = runs; on = o; wait = before != 0ull ? KNOWN : FIRST;
        if (before == 0ull) { mind.fresh(); for (unsigned i = 0u; i < NUMBERS; ++i) m1[i] = m2[i] = 0.0f; b1 = b2 = 1.0; }
    }

    bool asked() const { return on && f.state == BETTER_ONE && tune.now >= FORE; }
    const way *find(unsigned long long s) const { const way &w = at[s % N]; return s != 0ull && w.seq == s ? &w : nullptr; }

    void note(const change &c) { change &l = f.log[f.changes % 12u]; ++f.changes; l = c; l.minute = (float)((clock - t0) / 60000.0); }
    void show() { f.kase = tune.kase; f.using_now = tune.now; f.trying = tune.trial; f.control = tune.control ? 1u : 0u; for (unsigned i = 0u; i < CASES; ++i) f.best[i] = tune.best[i]; f.brings = tune.brings(); f.pairs = (std::uint32_t)tune.gn; }

    // the neural card begins with step s at t, after it had nothing to do for `idle`. A frame that is not in `copy` ms before that keeps it waiting for its copy
    void taken(unsigned long long s, double t, double idle, double copy)
    {
        if (!on || s == 0ull || at[s % N].seq != s) return;
        way &w = at[s % N]; const way *const b = find(s - 1ull); if (w.in <= 0.0 || w.said <= 0.0) return;
        const double behind = b != nullptr && b->in > w.said ? b->in - w.said : 0.0;                 // the frame before it was still on the game's card
        w.waits = (t > w.in ? t - w.in : 0.0) + behind; w.idle = (idle > 0.0 ? idle : 0.0) + (w.in + copy > t ? (w.in + copy > t + copy ? copy : w.in + copy - t) : 0.0);
    }

    // the picture of step s is on its way to the screen
    void pictured(unsigned long long s, double t)
    {
        const way *const w = on ? find(s) : nullptr; if (w == nullptr || w->waits < 0.0) return;
        clock = t; change c{};
        if (const unsigned what = tune.picture(t, w->t, w->waits, w->idle, c)) { note(c); if (what != 1u + UNDONE) ++f.tests; if (what == 1u + KEPT) ++f.kept; }
        show();
    }

    // The inputs for a step that would begin at t. lead, pace: what the rule goes by. work, card: the neural card's usual time, the last one,
    // and how long it has been busy (below 0: free).
    void look(double t, double lead, double pace, double work, double last_work, double busy, float *x) const
    {
        for (unsigned i = 0u; i < INPUTS; ++i) x[i] = 0.0f;
        auto put = [x](unsigned i, double v) { v /= UNIT; x[i] = (float)(v > 3.0 ? 3.0 : v < -3.0 ? -3.0 : v); };
        const way *const p[4] = { find(got), got > 1ull ? find(got - 1ull) : nullptr, got > 2ull ? find(got - 2ull) : nullptr, got > 3ull ? find(got - 3ull) : nullptr };
        for (unsigned i = 0u; i < 4u; ++i) if (p[i] != nullptr && p[i]->in > 0.0) put(i, p[i]->in - p[i]->t - lead);
        const unsigned long long under = newest - got;
        if (const way *w = under >= 1ull ? find(got + 1ull) : nullptr) put(4u, t - w->t - lead);
        if (const way *w = under >= 2ull ? find(got + 2ull) : nullptr) put(5u, t - w->t - 0.5 * lead);
        put(6u, 0.5 * UNIT * ((double)(under > 6ull ? 6ull : under) - 2.0));
        if (p[0] != nullptr) put(7u, t - p[0]->in - pace);
        unsigned long long s = newest; unsigned n = 0u; const way *open = nullptr;
        for (; s != 0ull && s + 8ull > newest && n < 3u; --s) { const way *w = find(s); if (w == nullptr) break; if (w->said > 0.0) put(8u + n++, w->said - w->t - processor); else open = w; }
        if (open != nullptr) put(11u, t - open->t - processor);
        for (unsigned i = 0u; i < 2u; ++i) if (p[i] != nullptr && p[i]->in > 0.0 && p[i]->said > 0.0) put(12u + i, p[i]->in - p[i]->said - (lead - processor));
        for (unsigned i = 0u; i < 2u; ++i) if (p[i] != nullptr && p[i + 1u] != nullptr && p[i + 1u]->in > 0.0) put(14u + i, p[i]->in - p[i + 1u]->in - pace);
        const way *const a = find(newest), *const b = newest > 1ull ? find(newest - 1ull) : nullptr, *const c = newest > 2ull ? find(newest - 2ull) : nullptr;
        if (a != nullptr) { put(16u, t - a->t - pace); put(19u, a->hold - held); }
        if (a != nullptr && b != nullptr) put(17u, a->t - b->t - pace);
        if (b != nullptr && c != nullptr) put(18u, b->t - c->t - pace);
        put(20u, last_work - work); put(21u, busy - 0.5 * work);
    }

    double guess(const float *x, double lead) const { double d = (double)mind.run(x) * UNIT; return lead + (d > LIMIT ? LIMIT : d < -LIMIT ? -LIMIT : d); }

    // step number s began at t after a hold. d: how much earlier it began than the rule alone would have had it
    void began(unsigned long long s, double t, double hold, double rule, const float *x, double d)
    {
        if (!on) return;
        if (t0 == 0.0) t0 = t;
        const way *const l = find(newest);
        way &w = at[s % N]; w = way{}; w.seq = s; w.t = t; w.hold = hold; w.rule = rule; w.asked = asked();
        w.ok = rule > 0.0 && got + 6ull > s && got > 3ull && l != nullptr && t - l->t < 100.0;       // not after a stall
        std::memcpy(w.x, x, sizeof w.x); w.own = guess(x, rule);
        held += 0.05 * (hold - held); newest = s;
        if (w.asked) ++f.asked;
        if (tune.now == 0u) return;
        const float k = 1.0f / 400.0f, e = d > 0.3 ? 1.0f : 0.0f, la = d < -0.3 ? 1.0f : 0.0f;
        f.earlier += k * (e - f.earlier); f.later += k * (la - f.later);
        if (e > 0.0f) f.earlier_ms = f.earlier_ms == 0.0f ? (float)d : f.earlier_ms + 0.02f * ((float)d - f.earlier_ms);
        if (la > 0.0f) f.later_ms = f.later_ms == 0.0f ? (float)-d : f.later_ms + 0.02f * ((float)-d - f.later_ms);
    }

    void announced(unsigned long long s, double t)
    {
        if (!on || s == 0ull || at[s % N].seq != s) return;
        way &w = at[s % N]; if (w.said > 0.0) return;
        w.said = t; const double p = t - w.t;
        if (p > 0.0 && p < 200.0) processor = processor == 0.0 ? p : processor + 0.05 * (p - processor);
    }

    // it is across the link: what was guessed is held against what it was, and only then learned from
    void arrived(unsigned long long s, double t)
    {
        if (!on || s == 0ull || at[s % N].seq != s) return;
        way &w = at[s % N]; w.in = t; if (s > got) got = s;
        const double l = t - w.t;
        if (!w.ok || l <= 0.0 || l > 250.0 || std::fabs(l - w.rule) > 60.0) return;               // a hitch teaches nothing
        const double e0 = std::fabs(l - w.rule), e1 = std::fabs(l - w.own);
        ++judged; const double k = judged < 400u ? 1.0 / judged : 1.0 / 400.0;
        off0 += k * (e0 - off0); off1 += k * (e1 - off1); miss += 0.08 * (e1 - miss);
        f.last_rule = (float)w.rule; f.last_own = (float)w.own; f.last_real = (float)l; f.off_rule = (float)off0; f.off_own = (float)off1;
        lean(w.x); judge(t);
        ++f.seen; learn(w.x, (float)((l - w.rule) / UNIT));
    }

    void go(std::uint32_t to, double t)
    {
        f.state = to; clock = t; change c{}; c.what = to == BETTER_ONE ? PASSED : FAILED; c.d.waits = (float)off0; c.d.idle = (float)off1; note(c); tune.forecast(to == BETTER_ONE);
    }

    void judge(double t)
    {
        if (f.state != BETTER_ONE)
        {
            if (wait != 0u) { --wait; return; }
            if (off1 < BETTER * off0) { go(BETTER_ONE, t); }
        }
        else if (off1 > WORSE * off0) { go(RESTING, t); wait = REST; }
    }

    void lean(const float *x)
    {
        float up[INPUTS], s[KINDS] = {}, all = 0.0f; const float o = mind.run(x, nullptr, 0.0f, up);
        for (unsigned i = 0u; i < INPUTS; ++i) s[KIND[i]] += up[i] * x[i];
        unsigned top = 0u; for (unsigned i = 0u; i < KINDS; ++i) { all += std::fabs(s[i]); if (std::fabs(s[i]) > std::fabs(s[top])) top = i; }
        f.last_kind = top; f.last_pull = s[top] * UNIT;
        float sum = 0.0f; for (unsigned i = 0u; i < KINDS; ++i) { share[i] += (std::fabs(s[i]) - share[i]) / 400.0f; sum += share[i]; }
        for (unsigned i = 0u; i < KINDS; ++i) f.share[i] = sum > 0.0f ? share[i] / sum : 0.0f;
        const unsigned q = (unsigned)(judged % KINDS); float y[INPUTS]; std::memcpy(y, x, sizeof y);       // one question a frame
        y[PROBE[q]] += q == WAITING ? 0.5f : NUDGE / UNIT;
        f.answer[q] += ((mind.run(y) - o) * UNIT - f.answer[q]) / 60.0f;
    }

    void learn(const float *x, float y)
    {
        float g[NUMBERS] = {}; const float each = 1.0f / (float)(AGAIN + 1u);
        auto one = [&](const float *a, float want) { const float e = mind.run(a) - want, p = e > 0.5f ? 0.5f : e < -0.5f ? -0.5f : e; (void)mind.run(a, g, p * each); };
        y = y > 3.0f ? 3.0f : y < -3.0f ? -3.0f : y;
        one(x, y);
        const unsigned have = kept < KEEP ? kept : KEEP;
        for (unsigned i = 0u; i < AGAIN && have != 0u; ++i) { dice = dice * 1664525u + 1013904223u; const unsigned r = (dice >> 12) % have; one(kx[r], ky[r]); }
        std::memcpy(kx[kept % KEEP], x, sizeof kx[0]); ky[kept % KEEP] = y; ++kept;
        const double n = (double)(f.seen + f.before); const float rate = (float)(0.003 / (1.0 + n / 8000.0) + 0.0004);
        b1 *= 0.9; b2 *= 0.999; const float c1 = (float)(1.0 / (1.0 - b1)), c2 = (float)(1.0 / (1.0 - b2));
        for (unsigned i = 0u; i < NUMBERS; ++i)
        {
            m1[i] = 0.9f * m1[i] + 0.1f * g[i]; m2[i] = 0.999f * m2[i] + 0.001f * g[i] * g[i];
            mind.w[i] -= rate * (m1[i] * c1 / (std::sqrt(m2[i] * c2) + 1e-6f) + 0.0005f * mind.w[i]);
        }
    }

    static std::uint32_t sum_of(const memory &m) { std::uint32_t h = 2166136261u; const unsigned char *p = reinterpret_cast<const unsigned char *>(m.w); for (std::size_t i = 0; i < sizeof m.w; ++i) h = (h ^ p[i]) * 16777619u; for (std::uint32_t b : m.best) h = (h ^ b) * 16777619u; return h ^ (std::uint32_t)m.seen; }
    void keep(memory &m) const { m.magic = MAGIC; m.numbers = NUMBERS; m.seen = f.seen + f.before; m.runs = f.runs + 1u; std::memcpy(m.w, mind.w, sizeof m.w); for (unsigned i = 0u; i < CASES; ++i) m.best[i] = tune.best[i]; m.sum = sum_of(m); }
    // before reset(). false: not its own, or damaged - it starts from nothing
    bool recall(const memory &m)
    {
        if (m.magic != MAGIC || m.numbers != NUMBERS || m.seen == 0ull || m.sum != sum_of(m)) return false;
        for (float v : m.w) if (!(std::fabs(v) < 50.0f)) return false;
        for (std::uint32_t b : m.best) if (b >= STYLES) return false;
        for (unsigned i = 0u; i < CASES; ++i) tune.best[i] = m.best[i];
        std::memcpy(mind.w, m.w, sizeof mind.w); f = facts{}; f.before = m.seen; f.runs = m.runs;
        for (unsigned i = 0u; i < NUMBERS; ++i) m1[i] = m2[i] = 0.0f;
        b1 = b2 = 1.0;
        return true;
    }
};
}
