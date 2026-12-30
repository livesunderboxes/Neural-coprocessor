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
// THE MARGIN. How long before the neural card is free a frame should be across the link. Early enough and its copy costs nothing, because the
// card is still busy with the frame before; earlier than that and it only stands in line. The rule adds up what it knows (copy, 1.5 ms, the usual
// miss). This asks what became of it: every frame that came too late makes the margin longer, every one that did not makes it shorter, by a third
// as much, so that one in LATE comes late. There is nothing to try and nothing to compare, and it is there within seconds of a new scene.
//
// THE QUEUE on the game's own card. Nobody sees it: the card begins with a frame while the game still records it, and the rule counts the wait as
// part of what a frame needs, so it starts the next one early too and the queue stays. What it does show is a price: how much later a frame is across the link when
// its step begins 1 ms later. 0 while there is a queue, 1 when there is none. The first try (PK19, 2.0-t15) looked for the one point where that changes and stayed
// close to it. There is no such point: in 13 minutes of play the price went from 0.15 to 0.96 and back within a minute, and where it was high the first try gave
// 1.4 ms per picture for 2.2 ms of delay. So now the price itself is measured (`price`, PK20), and steps begin where it is a quarter: rule 3 in auto_cap.hpp.
//
// THE TIMING. How much room both of these are left: LADDER. Which one is best depends on the game, the scene and the cards, and the simulator is too
// kind to say. So it is tried. One change at a time - closer, more room, the forecast used or not - takes turns with what is in use, in blocks of
// 30 pictures, there and back, and is kept only when the difference is clear. What counts is `cost` below. Learned apart for two cases, the neural card
// is the limit or the game is, and what is known of the one waits while the other is on (until 2026-12-30 it was thrown away: 181 pairs in eleven
// minutes of play). All the while a block now and then runs with the rule alone, one in four until it is clear what all this brings and one in
// twelve after - and when it is worse, the rule alone is what stays.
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
struct style { double slack, draw, grace, price, spare; };                             // auto_cap.hpp: SLACK of the usual miss (0: the learned margin instead), DRAW, GRACE; the price a later start may have (0: that is not looked at);
                                                                         // and ms a frame should be there before its copy has to begin
constexpr unsigned STEPS = 4u, FORE = 4u, STYLES = 8u, CASES = 2u;        // style: a step of the ladder, + FORE when the forecast is used
constexpr style LADDER[STEPS] = { { 1.25, .5, 8, 0, 0 }, { 0, .7, 12, .12, 4 }, { 0, .7, 12, .25, 2 }, { 0, .7, 12, .4, 0 } };      // 0: the rule alone
constexpr unsigned START = 6u;                                           // what a game begins with
enum : unsigned { NEURAL_LIMIT = 0u, GAME_LIMIT = 1u };
// What a style is judged by, ms per picture: the whole delay, from the start of a step to its picture being ready, and what is given for it. Until 2026-12-30 it was
// the time a frame is seen to stand in a queue. That is quieter (3.8 ms from one pair to the next against 5.3), but the queue on the game's own card is not seen
// by anybody: the card begins with a frame while the game still records it. Now that most of what can be won is there, only the whole delay is honest.
struct sums { float delay, idle, off, uneven, every; };     // from the step to the picture; how long the neural card had nothing to do; how far the world's step is from
                                                            // the picture's; one picture's time from the next one's; and from picture to picture (told, not judged: idle says it more quietly)
inline float cost(const sums &s) { return s.delay + 2.0f * s.idle + 1.5f * s.off + 1.5f * s.uneven; }   // at 40 fps one frame a second is worth 1.3 ms of delay
enum : std::uint32_t { PASSED = 0u, FAILED = 1u, KEPT = 2u, DROPPED = 3u, UNDONE = 4u };
struct pacing                                    // FGPace=4 (steady_age.hpp): when pictures are shown
{
    std::uint32_t on, goal, level, levels, changes;   // goal: 0 quick to 100 smooth; level: how much it waits, of `levels`
    float off, delay, off_before, delay_before;       // ms: how far pictures are from their place, and how much older than the newest step was when its picture was ready; the same with FGPhase=75
    std::uint32_t moment;                             // PK20: where between two steps the generated picture is, in percent (0: not chosen)
};
struct change { std::uint32_t what, a, b, kase; float minute; sums d; };   // PASSED, FAILED: the forecast against the rule; d.delay, d.idle = how far off the rule and it were. KEPT, DROPPED, UNDONE: style b was tried against a; d = b less a
struct facts
{
    std::uint32_t state, changes;               // changes: how many there were in all; the last twelve are kept, number n at log[n % 12]
    std::uint32_t kase, using_now, trying, best[CASES];  // what is the limit now; the style of the next step; 1 + the style on trial (0: none); the style that stays
    std::uint32_t tests, kept, pairs, control;  // tests ended, and how many of them changed something; comparisons behind `brings`; 1: a block with the rule alone runs, to compare
    sums brings;                                // what was in use less the rule alone, over the whole run and both cases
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
    float margin, margin_rule, too_late, room, price;        // ms: how long before the neural card is free a frame should be there, as learned and as the rule adds it up; the share of the last 400 or so that came too late; where a step should begin, seen from the moment the frame before it is there (below 0: before it), and how many ms 1 ms later costs there (below 0: not known yet)
};

struct memory { std::uint32_t magic, numbers; std::uint64_t seen; std::uint32_t runs, sum, best[CASES]; float w[NUMBERS]; };   // what is kept from one run to the next. best: the style, and
                                                // above bit 8 the margin in tenths of a ms (0: written before 2026-12-30, when the steps of the ladder meant something else)
constexpr std::uint32_t MAGIC = 0x31414954u;    // "TIA1": other inputs, another number

// THE QUEUE on the game's card, see above. y: from one frame being across the link to the next; x: when that next one's step began, seen from the first
// moment (below 0: before it). While the card has a queue, y does not depend on x; past a certain x it grows with it, 1 for 1. Where that is, `at`,
// is the best of a row of guesses: each says y = its own usual + what x is past it, and the one that was least off lately wins.
struct bend
{
    static const unsigned N = 27u, FEW = 200u, LONG = 500u; static constexpr double FROM = -36.0, STEP = 1.0, ODD = 6.0, ALIKE = 0.06;     // ms; frames before it is asked, and that it remembers
    double usual[N] = {}, off[N] = {}; unsigned n = 0u, best = 0u;
    void learn(double x, double y)
    {
        if (y <= 0.0 || y > 60.0 || x > 0.0 || x < -80.0) return;                          // a hitch
        ++n; const double a = 1.0 / (n < LONG ? n : LONG);
        for (unsigned i = 0u; i < N; ++i)
        {
            const double past = x - (FROM + STEP * i), v = y - (past > 0.0 ? past : 0.0);
            if (n <= 10u) { usual[i] += (v - usual[i]) / n; continue; }
            double e = v - usual[i]; e = e > ODD ? ODD : e < -ODD ? -ODD : e;
            usual[i] += 2.0 * a * e; off[i] += a * (e * e - off[i]);
        }
        best = 0u; for (unsigned i = 1u; i < N; ++i) if (off[i] < off[best]) best = i;
        for (unsigned i = 0u; i < best; ++i) if (off[i] <= off[best] * (1.0 + ALIKE)) { best = i; break; }      // of those about as good, the earliest: where nothing was seen past it, nothing is known
    }
    bool known() const { return n >= FEW; }
    double at() const { return FROM + STEP * best; }
    double next(double x) const { const double past = x - at(); return usual[best] + (past > 0.0 ? past : 0.0); }       // from one frame's arrival to the next one's, whose step began at x
};

// THE PRICE of a later start, see above: how many ms later a frame is across the link when its step begins 1 ms later. 0: it only stood in a queue, so a later
// start is free. 1: every ms is lost. It is measured all the time - from how much x and y differ from the last few frames, by least squares that forget
// within some ten seconds - because it changes from scene to scene, from 0 to 0.9 within a minute. `room` is where a step should begin, seen from the moment
// the frame before it is across the link; it moves slowly to where the price is the one that is asked for.
struct price
{
    static const unsigned M = 5u, FEW = 150u; static constexpr double KEEP = 1.0 - 1.0 / 300.0, QUICK = 0.12, SLOW = 0.02, MOVE = 0.03, EARLIER = 6.0, LATER = 3.0;
    double a[M][M] = {}, b[M] = {}, mx = 0.0, my = 0.0, mc = 0.0, usual = 0.0, px = 0.0, py = 0.0, slope = 0.5, room = 0.0; unsigned n = 0u;
    static double held(double v, double most) { return v > most ? most : v < -most ? -most : v; }
    void gap() { px = py = 0.0; }                          // a frame is missing: nothing to compare the next one with
    void learn(double x, double y, double cpu, double goal)     // cpu: how long the frame before it took from its step to being handed over
    {
        if (y <= 0.0 || y > 60.0 || x > 0.0 || x < -80.0) { gap(); return; }
        if (n++ == 0u) { mx = usual = room = x; my = y; mc = cpu; for (unsigned i = 0u; i < M; ++i) a[i][i] = 5.0; return; }
        const double dx = held(x - mx, 15.0), dy = held(y - my, 8.0), f[M] = { 1.0, dx, px, py, held(cpu - mc, 10.0) };
        for (unsigned i = 0u; i < M; ++i) { for (unsigned j = 0u; j < M; ++j) a[i][j] = a[i][j] * KEEP + f[i] * f[j]; a[i][i] += 0.01; b[i] = b[i] * KEEP + f[i] * dy; }
        mx += QUICK * (x - mx); my += QUICK * (y - my); mc += QUICK * (cpu - mc); usual += SLOW * (x - usual); px = dx; py = dy;
        double m[M][M + 1u]; for (unsigned i = 0u; i < M; ++i) { for (unsigned j = 0u; j < M; ++j) m[i][j] = a[i][j]; m[i][M] = b[i]; }
        for (unsigned i = 0u; i < M; ++i) for (unsigned r = 0u; r < M; ++r) if (r != i) { const double q = m[r][i] / m[i][i]; for (unsigned j = i; j <= M; ++j) m[r][j] -= q * m[i][j]; }       // a is positive definite, so there is no need to swap rows
        slope = m[1][M] / m[1][1]; slope = slope < 0.0 ? 0.0 : slope > 1.0 ? 1.0 : slope;
        if (n < FEW) { room = usual; return; }
        room += MOVE * (goal - slope); room = room < usual - EARLIER ? usual - EARLIER : room > usual + LATER ? usual + LATER : room;
    }
    bool known() const { return n >= FEW; }
};

// THE TIMING, see above. One number comes out: the style for the next step.
struct tuner
{
    static const unsigned BLOCK = 30u, SETTLE = 7u;        // pictures in a block; the first of them still belong to the one before
    static const unsigned FEW = 16u, MANY = 120u;          // pairs before there can be an answer, and after which there has to be one
    static const unsigned OFTEN = 3u, RARELY = 11u;        // blocks between two with the rule alone: until it is clear what this brings, and after
    static constexpr double CLEAR = 2.8, WORTH = 0.3;      // how many standard errors; and how much it has to be worth (cost)
    static constexpr double ODD_AGE = 130.0, ODD_IDLE = 12.0, ODD_STEP = 10.0;     // ms: one picture does not count for more, or a single hitch decides a pair
    enum : unsigned { CLOSER = 0u, FORECAST = 1u, LOOSER = 2u, MOVES = 3u };

    struct tally                                           // differences so far: how many, their mean and spread as `cost`, and what they are made of
    {
        double n = 0.0, mean = 0.0, var = 0.0, part[5] = {};
        void add(const sums &a, const sums &b)
        {
            const double x = (double)cost(a) - (double)cost(b), d = x - mean; n += 1.0; mean += d / n; var += d * (x - mean);
            part[0] += a.delay - b.delay; part[1] += a.idle - b.idle; part[2] += a.off - b.off; part[3] += a.uneven - b.uneven; part[4] += a.every - b.every;
        }
        double sure() const { return n < 2.0 ? 0.0 : mean / std::sqrt(var / (n - 1.0) / n + 1e-6); }
        double bar() const { return CLEAR * std::sqrt(1.0 + 30.0 / (n + 1.0)); }      // it is asked after every pair, so chance has many tries: more is wanted of the early ones
        sums each() const { const double k = n > 0.0 ? 1.0 / n : 0.0; return { (float)(part[0] * k), (float)(part[1] * k), (float)(part[2] * k), (float)(part[3] * k), (float)(part[4] * k) }; }
    };
    struct scene                                           // what is known of one case. It waits while the other one is on
    {
        unsigned best = START, trial = 0u, other = 0u, turn = 0u;     // trial: 1 + style; other: what it is held against; turn: where in there-back-back-there
        unsigned move = CLOSER, vain = 0u, quiet = 0u, since = 0u;  // what to try next; how many tries in a row brought nothing; blocks since the last one, and since the rule ran alone
        bool have = false; sums first{}; tally test, alone;           // alone: `best` less the rule
    };
    scene of[CASES]; tally whole;
    unsigned kase = NEURAL_LIMIT, now = START;
    bool able = false;                                     // the forecast is the better one just now
    // the block that runs
    unsigned n = 0u, m = 0u; double last_t = 0.0, last_start = 0.0, last_d = 0.0, s_age = 0.0, s_off = 0.0, s_un = 0.0, s_idle = 0.0, s_every = 0.0; bool spoilt = false;
    bool control = false, have_usual = false, waiting = false; sums usual{}, rule{};       // the rule alone is held against the blocks on both sides of it. waiting: for the second one
    double idle_usual = 0.0;

    void reset() { const tuner o = *this; *this = tuner{}; for (unsigned i = 0u; i < CASES; ++i) of[i].best = o.of[i].best; choose(); }

    unsigned plain(unsigned s) const { return able ? s : s % FORE; }
    void choose() { const scene &k = of[kase]; now = plain(control ? 0u : k.trial != 0u ? ((k.turn == 1u || k.turn == 2u) ? k.trial - 1u : k.other) : k.best); }
    void broken() { scene &k = of[kase]; k.have = false; k.turn &= 2u; have_usual = control = waiting = false; choose(); }       // the pair begins again
    static void drop(scene &k) { k.trial = k.turn = 0u; k.have = false; k.test = tally{}; }

    // the forecast became better than the rule, or worse
    void forecast(bool better)
    {
        if (better == able) return;
        able = better;
        for (scene &k : of) { if (k.trial != 0u && ((k.trial - 1u) | k.other) >= FORE) drop(k); if (k.best >= FORE) k.alone = tally{}; }
        broken();
    }

    // a picture is there: when, when its step began, and how long the neural card had nothing to do before it
    // answers with 1 + what happened (a change is in `out`), or 0
    unsigned picture(double t, double start, double idle, change &out)
    {
        const double d = t - last_t, b = start - last_start, age = t - start;
        const bool follows = last_t != 0.0; auto most = [](double v, double top) { return v < top ? v : top; };
        last_t = t; last_start = start; ++n;
        if (follows && (d > 100.0 || d <= 0.0 || b > 100.0 || b <= 0.0 || age <= 0.0 || age > 300.0)) spoilt = true;   // a hitch, a menu: this block says nothing
        else if (follows && n > SETTLE) { ++m; s_age += most(age, ODD_AGE); s_every += d; s_off += most(std::fabs(d - b), ODD_STEP); s_un += most(std::fabs(d - last_d), ODD_STEP); s_idle += most(idle, ODD_IDLE); }
        last_d = follows ? d : 0.0;
        if (n < BLOCK) return 0u;
        const bool good = !spoilt && m != 0u; const double k = m != 0u ? 1.0 / m : 0.0;
        const sums s = { (float)(s_age * k), (float)(s_idle * k), (float)(s_off * k), (float)(s_un * k), (float)(s_every * k) };
        n = m = 0u; s_age = s_every = s_off = s_un = s_idle = 0.0; spoilt = false;
        if (good) return ended(s, (double)s.idle / (double)s.every, out);
        broken(); return 0u;
    }

    unsigned ended(const sums &s, double idle, change &out)
    {
        unsigned said = 0u;
        idle_usual += 0.2 * (idle - idle_usual);
        const unsigned is = kase == NEURAL_LIMIT ? (idle_usual > 0.16 ? GAME_LIMIT : NEURAL_LIMIT) : (idle_usual < 0.08 ? NEURAL_LIMIT : GAME_LIMIT);
        if (is != kase) { broken(); kase = is; broken(); return 0u; }                             // what is known of this case waits for it to come back
        scene &k = of[kase];
        if (control) { control = false; rule = s; waiting = have_usual; have_usual = false; choose(); return 0u; }
        const bool best = now == plain(k.best); ++k.since;
        if (best && waiting)
        {
            const sums both = { .5f * (usual.delay + s.delay), .5f * (usual.idle + s.idle), .5f * (usual.off + s.off), .5f * (usual.uneven + s.uneven), .5f * (usual.every + s.every) };
            k.alone.add(both, rule); whole.add(both, rule);
            if (k.alone.n >= (double)FEW && k.alone.mean > WORTH && k.alone.sure() > k.alone.bar())
            {   // it is worse than the rule alone
                out = { UNDONE, 0u, k.best, kase, 0.0f, k.alone.each() }; k.best = 0u; k.vain = 0u; k.move = CLOSER; k.alone = tally{}; drop(k); said = 1u + UNDONE;
            }
        }
        waiting = false; have_usual = best; usual = s;
        if (k.trial != 0u)
        {   // there, back, back, there: what drifts cancels
            const bool tried = k.turn == 1u || k.turn == 2u;
            if (!k.have) { k.first = s; k.have = true; }
            else
            {
                k.test.add(tried ? s : k.first, tried ? k.first : s); k.have = false;
                const tally &d = k.test; const double z = d.sure(); const bool yes = d.n >= (double)FEW && d.mean < -WORTH && z < -d.bar(), no = d.n >= (double)FEW && d.mean > 0.0 && z > 1.0;
                if (yes || no || d.n >= (double)MANY)
                {
                    out = { yes ? KEPT : DROPPED, k.other, k.trial - 1u, kase, 0.0f, d.each() };
                    if (yes) { k.best = k.trial - 1u; k.vain = 0u; k.alone = tally{}; have_usual = false; if (k.move == FORECAST) k.move = CLOSER; }
                    else { k.move = (k.move + 1u) % MOVES; if (k.vain < 9u) ++k.vain; }
                    k.quiet = 0u; drop(k); choose(); return 1u + out.what;
                }
            }
            k.turn = (k.turn + 1u) & 3u;
        }
        else if (++k.quiet >= (k.vain < MOVES ? 8u : 24u << (k.vain - MOVES > 4u ? 4u : k.vain - MOVES)))                          // everything tried in vain: ever more rarely
        {
            const unsigned b = k.best; k.quiet = 0u;
            for (unsigned i = 0u; i < MOVES; ++i, k.move = (k.move + 1u) % MOVES)
            {
                const unsigned to = k.move == FORECAST ? (able ? b ^ FORE : b) : k.move == CLOSER ? (b % FORE + 1u < STEPS ? b + 1u : b) : (b % FORE > 1u ? b - 1u : b);
                if (to == b) continue;
                drop(k); k.other = b; k.trial = 1u + to; break;
            }
        }
        const bool clear = k.alone.n >= (double)FEW && std::fabs(k.alone.sure()) > k.alone.bar();
        if (have_usual && plain(k.best) != 0u && (k.trial == 0u || (k.turn == 0u && !k.have)) && k.since >= (clear || k.alone.n > (double)MANY ? RARELY : OFTEN)) { k.since = 0u; control = true; }
        choose(); return said;
    }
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
    struct way { unsigned long long seq = 0ull; double t = 0.0, said = 0.0, in = 0.0, hold = 0.0, rule = 0.0, own = 0.0, idle = 0.0; float x[INPUTS] = {}; bool asked = false, ok = false, bound = false, taken = false; };
    way at[N];
    unsigned long long newest = 0ull, got = 0ull;           // steps begun, and the newest of them across the link
    double processor = 0.0, held = 0.0, miss = 1.0, off0 = 0.0, off1 = 0.0, t0 = 0.0; float share[KINDS] = {};
    unsigned judged = 0u, wait = FIRST; tuner tune; double clock = 0.0;

    static constexpr double LATE = 4.0, PUSH = 0.1, LEAST = -8.0, MOST = 16.0, USUAL = 8.0;        // one frame in LATE may come too late; ms the margin moves for one that did not; its limits, and where it begins
    double margin = USUAL, late = 0.0; bend queue; price later;

    void reset()                                            // a new stream: the times are void, what was learned is not
    {
        const bool o = on; const unsigned long long before = f.before + f.seen; const unsigned runs = f.runs;
        for (way &w : at) w = way{};
        newest = got = 0ull; processor = held = off0 = off1 = t0 = 0.0; miss = 1.0; judged = 0u; kept = 0u;
        tune.reset(); clock = 0.0; const pacing keep = f.show; f = facts{}; f.show = keep; show(); f.before = before; f.runs = runs; on = o; if (margin < LEAST || margin > MOST) margin = USUAL; late = 0.0; queue = bend{}; later = price{}; wait = before != 0ull ? KNOWN : FIRST;
        if (before == 0ull) { mind.fresh(); for (unsigned i = 0u; i < NUMBERS; ++i) m1[i] = m2[i] = 0.0f; b1 = b2 = 1.0; }
    }

    bool asked() const { return on && f.state == BETTER_ONE && tune.now >= FORE; }
    const way *find(unsigned long long s) const { const way &w = at[s % N]; return s != 0ull && w.seq == s ? &w : nullptr; }

    void note(const change &c) { change &l = f.log[f.changes % 12u]; ++f.changes; l = c; l.minute = (float)((clock - t0) / 60000.0); }
    void show() { f.kase = tune.kase; f.using_now = tune.now; f.trying = tune.of[tune.kase].trial; f.control = tune.control ? 1u : 0u; for (unsigned i = 0u; i < CASES; ++i) f.best[i] = tune.of[i].best; f.brings = tune.whole.each(); f.pairs = (std::uint32_t)tune.whole.n; f.margin = (float)margin; f.too_late = (float)late; f.room = later.known() ? (float)later.room : 0.0f; f.price = later.known() ? (float)later.slope : -1.0f; }

    // the neural card begins with step s at t, after it had nothing to do for `idle`. A frame that is not in `copy` ms before that keeps it waiting for its copy
    void taken(unsigned long long s, double t, double idle, double copy)
    {
        if (!on || s == 0ull || at[s % N].seq != s) return;
        way &w = at[s % N]; if (w.in <= 0.0 || w.said <= 0.0) return;
        const double early = t - (idle > 0.0 ? idle : 0.0) - w.in; late += ((early < copy ? 1.0 : 0.0) - late) / 400.0;
        const double need = copy + LADDER[tune.now % FORE].spare;
        if (tune.now % FORE == 0u) {} else if (w.bound && early < need) margin += PUSH * (LATE - 1.0); else if (early >= need) margin -= PUSH;       // too late: only where it was this margin that said when to begin
        margin = margin < LEAST ? LEAST : margin > MOST ? MOST : margin;
        w.taken = true; w.idle = (idle > 0.0 ? idle : 0.0) + (w.in + copy > t ? (w.in + copy > t + copy ? copy : w.in + copy - t) : 0.0);
    }

    // the picture of step s is on its way to the screen
    void pictured(unsigned long long s, double t)
    {
        const way *const w = on ? find(s) : nullptr; if (w == nullptr || !w->taken) return;
        clock = t; change c{};
        if (const unsigned what = tune.picture(t, w->t, w->idle, c)) { note(c); if (what != 1u + UNDONE) ++f.tests; if (what == 1u + KEPT) ++f.kept; }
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
    // bound: it was the margin that held it, and nothing else would have
    void began(unsigned long long s, double t, double hold, double rule, const float *x, double d, bool bound = false)
    {
        if (!on) return;
        if (t0 == 0.0) t0 = t;
        const way *const l = find(newest);
        way &w = at[s % N]; w = way{}; w.seq = s; w.t = t; w.hold = hold; w.rule = rule; w.asked = asked(); w.bound = bound;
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
        if (const way *const b = find(s - 1ull); b != nullptr && b->in > 0.0 && w.said > 0.0 && b->said > 0.0 && b->t > 0.0 && w.t - b->t < 100.0)
        {
            const double goal = LADDER[tune.now % FORE].price; queue.learn(w.t - b->in, t - b->in); later.learn(w.t - b->in, t - b->in, b->said - b->t, goal > 0.0 ? goal : later.slope);
        }
        else later.gap();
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
        f.state = to; clock = t; change c{}; c.what = to == BETTER_ONE ? PASSED : FAILED; c.d.delay = (float)off0; c.d.idle = (float)off1; note(c); tune.forecast(to == BETTER_ONE);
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
    void keep(memory &m) const { m.magic = MAGIC; m.numbers = NUMBERS; m.seen = f.seen + f.before; m.runs = f.runs + 1u; std::memcpy(m.w, mind.w, sizeof m.w); for (unsigned i = 0u; i < CASES; ++i) m.best[i] = tune.of[i].best | (std::uint32_t)(margin * 10.0 + 0.5) << 8; m.sum = sum_of(m); }
    // before reset(). false: not its own, or damaged - it starts from nothing
    bool recall(const memory &m)
    {
        if (m.magic != MAGIC || m.numbers != NUMBERS || m.seen == 0ull || m.sum != sum_of(m)) return false;
        for (float v : m.w) if (!(std::fabs(v) < 50.0f)) return false;
        for (std::uint32_t b : m.best) if ((b & 255u) >= STYLES || (b >> 8) > (std::uint32_t)(MOST * 10.0)) return false;
        for (unsigned i = 0u; i < CASES; ++i) tune.of[i].best = (m.best[i] >> 8) != 0u ? m.best[i] & 255u : START;
        margin = (m.best[0] >> 8) != 0u ? 0.1 * (m.best[0] >> 8) : USUAL;
        std::memcpy(mind.w, m.w, sizeof mind.w); f = facts{}; f.before = m.seen; f.runs = m.runs;
        for (unsigned i = 0u; i < NUMBERS; ++i) m1[i] = m2[i] = 0.0f;
        b1 = b2 = 1.0;
        return true;
    }
};
}
