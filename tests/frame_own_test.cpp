// PK21: frame_own.hpp against a game whose frames are recorded by one thread and handed over by another. Not part of the add-on build.
//   g++ -std=c++17 -O2 -I src tests/frame_own_test.cpp -o frame_own_test && ./frame_own_test
#include "frame_own.hpp"
#include <cstdio>
#include <random>
#include <vector>
using mgpu::own::owner;
static int bad = 0;
static void check(bool ok, const char *what) { if (!ok) { ++bad; printf("FAIL: %s\n", what); } }

struct count { unsigned right = 0, wrong = 0, none = 0, menu = 0, menu_wrong = 0; };
// calls: how many DLSS calls a frame has (0: a menu). ahead: how many frames the recording is ahead when a frame is handed over (0 or 1). lost: a frame that is never handed over.
struct frame { unsigned calls = 1u, ahead = 0u; bool lost = false; };
static count play(const std::vector<frame> &v, owner &o)
{
    static const unsigned RING = 6u; count c; long slot[RING]; for (long &s : slot) s = -1; unsigned long long tag[RING] = {}, sealed = 0ull; size_t recorded = 0;
    auto record = [&](size_t k) { for (unsigned i = 0; i < v[k].calls; ++i) { const unsigned long long f = o.called(sealed); if (f != 0ull) { tag[(f - 1) % RING] = f; slot[(f - 1) % RING] = (long)k; } } };
    for (size_t k = 0; k < v.size(); ++k)
    {
        while (recorded < v.size() && recorded <= k + v[k].ahead) record(recorded++);
        if (v[k].lost) continue;
        const unsigned long long f = sealed + 1ull; const unsigned s = (unsigned)((f - 1) % RING); const bool has = o.newest.load() != 0ull && o.has(f), there = tag[s] == f;
        if (v[k].calls == 0u) { ++c.menu; c.menu_wrong += has; }
        else if (!has || !there) ++c.none; else if (slot[s] == (long)k) ++c.right; else ++c.wrong;
        sealed = f; o.handed(f);
    }
    return c;
}

int main()
{
    std::mt19937 rng(4);
    { owner o; const count c = play(std::vector<frame>(5000), o); printf("one call a frame: %u right, %u wrong, %u none\n", c.right, c.wrong, c.none); check(c.right == 5000 && !o.off, "the plain case"); }
    {   // what happened on 2026-12-30: now and then the next frame's call comes before this one is handed over
        std::vector<frame> v(20000); for (frame &f : v) f.ahead = rng() % 40 == 0; owner o; const count c = play(v, o); printf("late now and then: %u right, %u wrong, %u none | %llu calls came early, %u drifts\n", c.right, c.wrong, c.none, o.early, o.drifts);
        check(c.right == 20000 && o.early > 300 && o.drifts == 0, "a frame that is late loses its vectors or gets another's");
    }
    {   // late for a few frames in a row
        std::vector<frame> v(20000); for (size_t i = 100; i + 10 < v.size(); i += 200) for (size_t j = 0; j < 1 + rng() % 6; ++j) v[i + j].ahead = 1; owner o; const count c = play(v, o); printf("late a few times in a row: %u right, %u wrong, %u none | %u drifts\n", c.right, c.wrong, c.none, o.drifts); check(c.right == 20000 && !o.off, "a few late ones in a row");
    }
    {   // menus: frames without a call, and frames that are late beside them
        std::vector<frame> v(20000); for (size_t i = 0; i < v.size(); ++i) { v[i].calls = (i / 700) % 3 == 2 ? 0u : 1u; v[i].ahead = rng() % 50 == 0; } owner o; const count c = play(v, o);
        printf("with menus: %u right, %u wrong, %u none | %u in a menu, %u of them taken for play\n", c.right, c.wrong, c.none, c.menu, c.menu_wrong); check(c.wrong + c.none <= 30 && c.menu_wrong <= 30 && !o.off, "a menu upsets it");
    }
    {   // a frame that is never handed over: the ones after it are one off, for DRIFT frames and no longer
        std::vector<frame> v(30000); for (size_t i = 3000; i < v.size(); i += 5000) v[i].lost = true; owner o; const count c = play(v, o); printf("six frames lost: %u right, %u wrong, %u none | %u drifts\n", c.right, c.wrong, c.none, o.drifts); check(c.wrong + c.none <= 6 * (owner::DRIFT + 1) && !o.off, "a lost frame shifts the ones after it for good");
    }
    {   // a swap chain made again: three frames lost within four seconds, and none after that
        std::vector<frame> v(20000); v[3000].lost = v[3080].lost = v[3160].lost = true; owner o; const count c = play(v, o); printf("three lost in a row: %u right, %u wrong, %u none | %u drifts\n", c.right, c.wrong, c.none, o.drifts); check(c.wrong + c.none <= 3 * (owner::DRIFT + 1) && !o.off, "three lost frames turn it off");
        std::vector<frame> w(20000); for (size_t i = 3000; i < 5000; i += 60) w[i].lost = true; owner p; const count d = play(w, p); printf("a bad stretch: %u right, %u wrong, %u none | %s at the end\n", d.right, d.wrong, d.none, p.off ? "off" : "on"); check(!p.off && d.right > 15000, "it never comes back after a bad stretch");
    }
    {   // two calls for every frame: it finds out and leaves it to the old way
        std::vector<frame> v(2000); for (frame &f : v) f.calls = 2; owner o; const count c = play(v, o); printf("two calls a frame: %s\n", o.off ? "off" : "still on"); check(o.off, "two calls a frame must turn it off"); (void)c;
        owner p; std::vector<frame> w(200); for (frame &f : w) f.calls = 2; play(w, p); check(p.off, "it takes too long to find out");
    }
    {   // late for longer than DRIFT frames: taken for a lost frame, and put right as soon as the game has caught up
        std::vector<frame> v(3000); for (size_t i = 1000; i < 1040; ++i) v[i].ahead = 1; owner o; const count c = play(v, o); printf("late for 40 frames: %u right, %u wrong, %u none | %u drifts\n", c.right, c.wrong, c.none, o.drifts); check(c.wrong + c.none <= 42 - owner::DRIFT + 2 && !o.off, "it stays one off");
        o.reset(); check(!o.off && o.called(41) == 42, "reset");
    }
    printf(bad ? "%d FAILED\n" : "all good\n", bad); return bad != 0;
}
