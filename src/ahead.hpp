#pragma once

// MGPU Bridge - PK10 ShowAhead=1: a frame is shown before its own evaluate has run (off by default)
//
// WHAT THIS IS FOR
//
// A game frame waits for DLSS-NR, 16 ms and more at 5120x2160, before anything of it is on screen. But what the model does to a
// frame is a CHANGE laid over it (residual.cpp: picture + up(small_out - small_in)), and from one frame to the next that change
// hardly differs: it moves with the surfaces it belongs to. So when frame B is picked up, the change the model made to frame A is
// moved along B's own motion vectors and laid over B. That is shown at once, and B's evaluate runs behind it, to have its change
// ready for C. The picture is always the game's newest; only the model's part in it is one frame old.
//
// HOW IT IS DONE (record, one list on the neural queue in front of B's evaluate)
//
//   small_now  = B at the work extent (the residual's own downsample)
//   moved      = small_now + the change of A at the place this surface had in A
//   out        = the residual's own resolve, with small_now and moved for its pair
//
// Where nothing in A looks like what is there now - something uncovered, a light switched - the change is taken from places close
// by that do look like it, and where there are none the game's own pixel stays as it is. That is the whole guard: it needs no depth.
//
// WAS IT RIGHT? (PK13, AheadCheck=1)
//
// By the time the next frame is picked up the model has worked on this one, and both lie in the card's memory: what was shown and
// what it should have been. They are compared in blocks, which gives two things. A number per frame, for the log and for LiveTrace: which
// share of the model's change the moved one got right. And, with AheadTrust=1, a map: where the moved change keeps missing - an edge the
// vectors do not follow, light that flickers - only that share of it is laid on the next frame. The check also works out what the
// frame would have scored without the map, so a run says by itself whether the map helps. Where it does not, it is switched off.
//
// THE CONTRACT
//   - ShowAhead=1 in mgpu.ini, read at the arm. Needs the residual on pass 1 (NRS=1), one pass, frame generation (FrameGen=3 or 4)
//     and the copy queue. Anything missing: the frame goes the usual way, and one line says why.
//   - kit is borrowed for the call. create() / record() / release() on the bridge thread.

#include <windows.h>
#include <d3d12.h>

namespace mgpu::ahead
{
struct kit
{
    ID3D12Device *dev = nullptr;
    ID3D12RootSignature *rs = nullptr;                 // the residual's: 10 constants, then a table of 4 SRVs and 1 UAV
    ID3D12PipelineState *down = nullptr, *resolve = nullptr;
    ID3D12Resource *before = nullptr, *after = nullptr;  // the small picture the model was given last, and what it made of it
    D3D12_RESOURCE_STATES before_state = D3D12_RESOURCE_STATE_COMMON, after_state = D3D12_RESOURCE_STATE_COMMON;
    unsigned ww = 0, wh = 0, nw = 0, nh = 0;           // the work extent, the native one
    DXGI_FORMAT raw = DXGI_FORMAT_UNKNOWN, view = DXGI_FORMAT_UNKNOWN;
    float gain = 1.0f, sharp = 0.0f, color = 0.9f;
    unsigned long long evals = 0ull;                   // PK13: evaluates of the pass so far, the frame's own among them
    // PK15, each may be missing. All in NON_PIXEL_SHADER_RESOURCE for the call; one over the distance, or one less that (inverted = false)
    ID3D12Resource *depth = nullptr, *depth_was = nullptr;   // this frame's, and that of the frame the change belongs to
    ID3D12Resource *mvec_was = nullptr;                      // the vectors that frame was given, one game frame long as this frame's are
    bool inverted = true;
};

bool up();
bool create(const kit &k, char *why, size_t n);        // textures of its own, one kernel, one heap; false + why

// `now` (and `mvec`, when there is one) in NON_PIXEL_SHADER_RESOURCE. One vector unit is uv_x / uv_y of the picture, sign included,
// so that place + vector is where the surface was in the frame before. mvec == nullptr: nothing moved.
bool record(ID3D12GraphicsCommandList *cl, const kit &k, ID3D12Resource *now, ID3D12Resource *mvec, float uv_x, float uv_y,
            unsigned parity);
ID3D12Resource *out();                                 // the picture, UNORDERED_ACCESS before and after
void release();

// ---- PK13 ----
struct match { unsigned long long frame = 0ull; float shown = 0.0f, plain = 0.0f, change = 0.0f, poor = 0.0f, stale = 0.0f; float moved = 0.0f, lag = 0.0f, lag_size = 0.0f; };
// shown: the share of the model's change that was on screen right, 0 to 1. plain: the same had the map not been used.
// change: the change itself, a mean of 0 to 1. poor: the share of the picture where less than half was right.
// moved, lag, lag_size (PK15): the share of the picture that moved, and the two sums of the test for a memory that lags (ahead_kernel.hpp).
// stale (PK14): how far the picture shown ahead was from the one the model was given, before any change. 0, or it was another frame.

void check(bool on, bool trust);                       // before create()
void sent(unsigned long long frame, unsigned long long value);         // the list record() went into was submitted; it is done when `value` is
bool collect(bool (*done)(unsigned long long), match &m);              // the newest check that has run since the last call

// Over a run: the means for the log, and whether the map earns its place. No graphics card in here (tests/ahead_test.cpp).
struct tally
{
    static const unsigned WINDOW = 1200u;
    double shown = 0.0, plain = 0.0, change = 0.0, poor = 0.0, low = 1.0; unsigned n = 0u;
    // a frame the model hardly changed says nothing. true: a window is full, read it and clear() it
    bool add(const match &m)
    {
        if (m.change < 0.002f) return false;
        shown += m.shown; plain += m.plain; change += m.change; poor += m.poor; if (m.shown < low) low = m.shown;
        return ++n >= WINDOW;
    }
    bool helps() const { return shown >= plain; }
    void clear() { *this = tally{}; }
};

// PK15 - NrMvTrial=1. Vectors come in pixels of the size the game renders at; the model works on a larger picture. Whether its own scale means
// pixels of the vectors or of the picture is written nowhere, and with the wrong one its memory lands short by the ratio of the two. So both
// are tried in turn, and the test above says with which the memory lags less. Without a clear answer the game's own number stays.
struct scale_trial
{
    static const unsigned TURN = 240u, SETTLE = 40u, ENOUGH = 900u;
    double lag[2] = {}, size[2] = {}; unsigned n[2] = {}, frame = 0u, arm = 0u; bool over = false, pick = false;
    // why there is nothing to try in this run, or null
    static const char *not_here(bool check, unsigned w, unsigned h, unsigned vw, unsigned vh)
    {
        return !check ? "it is judged by AheadCheck=1, which is off" : (vw == 0u || vh == 0u) ? "there are no vectors" : (w <= vw + vw / 20u || h <= vh + vh / 20u) ? "the vectors are as large as the picture, so both scales are the same" : nullptr;
    }
    unsigned next() { if (!over && ++frame >= TURN) { frame = 0u; arm ^= 1u; } return over ? (pick ? 1u : 0u) : arm; }   // for the evaluate about to be recorded
    bool settled() const { return frame >= SETTLE; }
    double of(unsigned a) const { return size[a] > 0.0 ? lag[a] / size[a] : 0.0; }
    // true once: the answer is there
    bool add(unsigned a, const match &m)
    {
        if (over || m.moved < 0.25f) return false;
        lag[a & 1u] += m.lag; size[a & 1u] += m.lag_size; ++n[a & 1u];
        if (n[0] < ENOUGH || n[1] < ENOUGH) return false;
        const double x = of(0) < 0 ? -of(0) : of(0), y = of(1) < 0 ? -of(1) : of(1);
        over = true; pick = x > 0.01 && y < 0.6 * x;
        return true;
    }
};
}
