#pragma once

// PK1 - PackColor: the picture crosses the bus at a quarter of its size (off by default).
//
// WHAT THIS IS FOR
//
// The colour frame is the largest thing in a slot, and the neural card's link is often the narrowest part of the
// machine (x4 through the chipset is common). With PackColor=1 the picture is packed on the game's card after
// StageCopy has staged it, only the packed bytes are moved, and it is unpacked on the neural card just before the
// neural stage reads it. Every 8x8 block becomes exactly 64 bytes whatever is in it, so the volume never changes.
//
// THE CONTRACT
//   - Key PackColor=1 in mgpu.ini, read at arm. Needs StageCopy=1 and CopyQueue=1 or 2. Absent or 0: nothing is
//     built and every copy is the one it was.
//   - NOTHING IS ADDED TO THE GAME'S COMMAND LIST. The packing runs on a compute queue of ours between the game's
//     hand-over and the staging copy queue; the game's list still makes the same VRAM copy.
//   - The slot layout does not change. The packed picture sits at the start of the colour region; the rest of the
//     region is not copied. Depth, vectors and the seal are exactly where they were.
//   - NEVER FATAL. If either half does not come up, both are off for the run and the raw picture is copied.
//   - LOSSY. Alpha is not carried: the unpacked picture has alpha 1.
//   - Threads: as gpu0_stage (arm / release on the bridge thread, enc_run on the game thread under s.cs), and the
//     dec_ calls on the bridge thread under s.cs.
//
// The block format is described in pack_codec.hpp.

#include <windows.h>
#include <d3d12.h>

namespace mgpu::pack
{
struct geom
{
    unsigned w = 0, h = 0;               // the picture
    unsigned pitch = 0;                  // bytes a row in the raw colour region
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    unsigned long long color_off = 0;    // colour region inside a slot
    unsigned long long tail_off = 0;     // first byte of the slot after the colour region
};

bool wanted();                           // PackColor=1 in mgpu.ini
bool format_ok(DXGI_FORMAT f);           // the 32-bit back buffer formats this can read
unsigned long long packed_bytes(unsigned w, unsigned h);

// ---- the game's card ----
bool enc_arm(ID3D12Device *gdev, const geom &g, ID3D12Resource *stage, unsigned long long slot_bytes, unsigned ring);
bool enc_active();
// Records the moves of slot k: seal, packed picture, everything after the raw picture - up to `end` when something else moves
// the rest (PK5), 0 = the slot's end. Copy or direct list.
void enc_record_copy(ID3D12GraphicsCommandList *cl, unsigned k, ID3D12Resource *gxfer, ID3D12Resource *stage, unsigned long long end = 0ull);
// Packs slots of frames from..to once `after` reaches `to`. Returns the fence the copy queue has to wait for (at
// value `to`), or nullptr when nothing could be submitted.
ID3D12Fence *enc_run(ID3D12Fence *after, unsigned long long from, unsigned long long to);
void enc_release();                      // after the staging copy queue has drained

// ---- the neural card ----
bool dec_arm(ID3D12Device *ndev, const geom &g, DXGI_FORMAT tex_fmt);
bool dec_active();
void dec_bind(unsigned ii, ID3D12Resource *tex);                       // tex needs ALLOW_UNORDERED_ACCESS
void dec_copy(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *nxfer, unsigned long long slot_off, bool same_list);
// COMMON -> written -> NON_PIXEL_SHADER_RESOURCE. Leaves its own descriptor heap bound.
void dec_record(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *tex, unsigned long long f, unsigned long long ts_freq);
void dec_release();                      // after both neural-card queues have drained
}
