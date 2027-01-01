#pragma once
// PK23: does it help? Four ways of running, taken in turns while the game is played, and a verdict.
//
// A frame keeps the neural card for 25 ms (5120x2160, run of 2027-01-01 18:09), and 4 of them pass between the moment its first list is handed to the card and the
// moment that list starts - 3 of them even when its copy is there already. Something else has the card. Two things can be done about it, and whether they help
// depends on Windows, the driver and what is plugged in where. So they are tried out, each against the other and against nothing:
//   bit 0  the game's own picture is kept back (hide_game.hpp)
//   bit 1  the frame's lists run on a queue of high priority, ahead of other programs' work on that card
// A round has a block of every way, in an order that changes from round to round, so that what drifts with the scene falls on all of them. Of a block counts the
// median. Something is kept when it saves at least WORTH and the rounds agree on it.
//
// Plain numbers in, plain numbers out: tests/hide_trial_test.cpp.
#include <algorithm>
#include <cmath>
#include <vector>

namespace mgpu::hidetrial
{
const unsigned WAYS = 4u, ROUNDS = 6u, SETTLE = 24u, COUNT = 168u, LEAD_IN = 600u;     // frames; about two minutes of play at 38 a second
const double WORTH = 0.3, SURE = 2.5;                                                  // ms; standard errors

struct trial
{
    unsigned may = 0u, always = 0u;              // the bits that are tried, and those that are simply on
    unsigned round = 0u, place = 0u, settle = 0u, seen = 0u, kept = 0u; bool done = true, generated_once = false;
    std::vector<double> block; double med[ROUNDS][WAYS] = {}, gain[2] = {}, err[2] = {}, mean[WAYS] = {};

    void begin(unsigned try_bits, unsigned on_bits)
    {
        *this = trial{}; may = try_bits & 3u & ~on_bits; always = on_bits & 3u; done = may == 0u; block.reserve(COUNT);
    }
    // the way this block runs. With one bit to try a round still has four blocks, two of each way
    static unsigned order(unsigned r, unsigned p)
    {
        static const unsigned o[4][WAYS] = { {0u, 1u, 3u, 2u}, {2u, 3u, 1u, 0u}, {1u, 2u, 0u, 3u}, {3u, 0u, 2u, 1u} };
        return o[r % 4u][p % WAYS];
    }
    bool running() const { return !done && seen >= LEAD_IN; }
    unsigned bits() const { return always | (done ? kept : running() ? order(round, place) & may : 0u); }

    enum what { NOTHING, BEGUN, BLOCK, ROUND, DONE };
    // One frame is through: how long it had the card, and whether a generated picture was made with it. In a menu none is, and a frame takes a quarter less:
    // such a frame does not count, and the block waits for the game.
    what frame(double ms, bool generated)
    {
        if (done || !(ms > 0.0)) return NOTHING;
        if (seen < LEAD_IN) { generated_once |= generated; return ++seen == LEAD_IN ? (settle = SETTLE, BEGUN) : NOTHING; }
        if (generated && !generated_once) { generated_once = true; round = place = 0u; block.clear(); settle = SETTLE; return BEGUN; }       // it was a menu until now
        if (generated_once && !generated) { settle = std::max(settle, SETTLE / 2u); return NOTHING; }
        if (settle != 0u) { --settle; return NOTHING; }
        block.push_back(ms);
        if (block.size() < COUNT) return NOTHING;
        std::nth_element(block.begin(), block.begin() + COUNT / 2u, block.end());
        last = block[COUNT / 2u]; last_way = order(round, place); med[round][last_way] = last;
        block.clear(); settle = SETTLE;
        if (++place < WAYS) return BLOCK;
        place = 0u;
        if (++round < ROUNDS) return ROUND;
        judge(); return DONE;
    }
    double last = 0.0; unsigned last_way = 0u;

private:
    void judge()
    {
        done = true; kept = 0u;
        for (unsigned w = 0u; w < WAYS; ++w) { mean[w] = 0.0; for (unsigned r = 0u; r < ROUNDS; ++r) mean[w] += med[r][w] / ROUNDS; }
        for (unsigned b = 0u; b < 2u; ++b)
        {
            if ((may & (1u << b)) == 0u) continue;
            double v[ROUNDS], m = 0.0, q = 0.0;
            for (unsigned r = 0u; r < ROUNDS; ++r)
            {
                v[r] = 0.0; for (unsigned w = 0u; w < WAYS; ++w) v[r] += ((w >> b) & 1u) != 0u ? med[r][w] / 2.0 : -med[r][w] / 2.0;
                m += v[r] / ROUNDS;
            }
            for (double x : v) q += (x - m) * (x - m);
            gain[b] = m; err[b] = std::sqrt(q / (ROUNDS - 1u) / ROUNDS);
            if (m < -WORTH && m + SURE * err[b] < 0.0) kept |= 1u << b;
        }
    }
};
}
