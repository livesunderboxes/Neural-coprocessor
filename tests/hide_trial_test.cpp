// PK23: hide_trial.hpp. Not part of the add-on build.
//   g++ -std=c++17 -O2 -I src tests/hide_trial_test.cpp -o hide_trial_test && ./hide_trial_test
#include "hide_trial.hpp"
#include <cstdio>
#include <random>
using namespace mgpu::hidetrial;
static int bad = 0;
static void is(const char *w, bool ok) { if (!ok) ++bad; printf("%s %s\n", ok ? "ok  " : "FAIL", w); }
struct run { trial t; unsigned frames = 0u, per[WAYS] = {}; };
// a game: a frame takes `base` ms, a slow wave on it (the scene), noise, now and then a long one; a bit saves save[b]; menu(frame) true: no generated picture
template <class M> static run play(unsigned seed, unsigned may, unsigned on, double s0, double s1, double wave, M menu, unsigned most = 60000u)
{
    run r; r.t.begin(may, on); std::mt19937 g(seed); std::normal_distribution<double> n(0.0, 1.2); std::uniform_real_distribution<double> u;
    while (!r.t.done && r.frames < most)
    {
        const bool m = menu(r.frames); const unsigned b = r.t.bits(); ++r.per[b];
        double ms = (m ? 18.7 : 25.0) + wave * std::sin(r.frames / 900.0) + wave * r.frames / 6000.0 + n(g); if (u(g) < 0.02) ms += 20.0;
        if (b & 1u) ms -= s0; if (b & 2u) ms -= s1;
        (void)r.t.frame(ms, !m); ++r.frames;
    }
    return r;
}
int main()
{
    auto never = [](unsigned) { return false; };
    { trial t; is("nothing until it is begun", t.done && t.bits() == 0u); t.begin(0u, 2u); is("on without asking", t.done && t.bits() == 2u); t.begin(3u, 1u); is("one on, one tried", !t.done && t.may == 2u && t.bits() == 1u); }
    for (unsigned r = 0; r < 4u; ++r) { unsigned m = 0u; for (unsigned p = 0; p < WAYS; ++p) m |= 1u << trial::order(r, p); is("every way once in a round", m == 15u); }
    { run r = play(1, 3u, 0u, 2.5, 0.0, 1.0, never); printf("     %u frames, gain %.2f +- %.2f, %.2f +- %.2f\n", r.frames, r.t.gain[0], r.t.err[0], r.t.gain[1], r.t.err[1]);
      is("what helps is kept, what does not is dropped", r.t.done && r.t.bits() == 1u && r.t.gain[0] < -2.0 && r.t.gain[0] > -3.0); is("about two minutes at 38 a second", r.frames > 4000u && r.frames < 6000u); }
    is("both", play(2, 3u, 0u, 1.5, 1.0, 1.0, never).t.bits() == 3u);
    is("the other one alone", play(3, 3u, 0u, 0.0, 1.0, 1.0, never).t.bits() == 2u);
    is("what makes it worse is dropped", play(4, 3u, 0u, -2.0, -1.0, 1.0, never).t.bits() == 0u);
    { unsigned wrong = 0u; for (unsigned s = 10; s < 410u; ++s) wrong += play(s, 3u, 0u, 0.0, 0.0, 2.0, never).t.bits() != 0u; printf("     kept for nothing: %u of 400\n", wrong); is("nothing to gain: rarely kept", wrong <= 8u); }
    { unsigned miss = 0u; for (unsigned s = 10; s < 210u; ++s) miss += play(s, 3u, 0u, 1.5, 0.0, 2.0, never).t.bits() != 1u; printf("     1.5 ms not found: %u of 200\n", miss); is("1.5 ms is found", miss <= 6u); }
    { run r = play(5, 1u, 0u, 2.0, 0.0, 1.0, never); is("one alone", r.t.bits() == 1u && r.per[2] == 0u && r.per[3] == 0u); }
    { run r = play(6, 2u, 1u, 2.0, 1.5, 1.0, never); is("one on, one tried and kept", r.t.bits() == 3u && r.per[0] == 0u && r.per[2] == 0u); }
    { auto menu = [](unsigned f) { return f < 3000u || (f / 700u) % 3u == 1u; }; run r = play(7, 3u, 0u, 2.0, 0.0, 1.0, menu); printf("     with menus: %u frames, gain %.2f\n", r.frames, r.t.gain[0]); is("menus do not count", r.t.done && r.t.bits() == 1u && r.t.gain[0] > -2.6 && r.t.gain[0] < -1.4); }
    { auto all = [](unsigned) { return true; }; is("without frame generation every frame counts", play(8, 3u, 0u, 2.0, 0.0, 1.0, all).t.bits() == 1u); }
    { trial t; t.begin(3u, 0u); for (int i = 0; i < 9000; ++i) (void)t.frame(0.0, true); is("no times, no trial", !t.done && !t.running() && t.bits() == 0u); }
    printf(bad ? "%d FAILED\n" : "all good\n", bad); return bad != 0;
}
