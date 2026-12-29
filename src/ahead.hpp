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
};

bool up();
bool create(const kit &k, char *why, size_t n);        // textures of its own, one kernel, one heap; false + why

// `now` (and `mvec`, when there is one) in NON_PIXEL_SHADER_RESOURCE. One vector unit is uv_x / uv_y of the picture, sign included,
// so that place + vector is where the surface was in the frame before. mvec == nullptr: nothing moved.
bool record(ID3D12GraphicsCommandList *cl, const kit &k, ID3D12Resource *now, ID3D12Resource *mvec, float uv_x, float uv_y,
            unsigned parity);
ID3D12Resource *out();                                 // the picture, UNORDERED_ACCESS before and after
void release();
}
