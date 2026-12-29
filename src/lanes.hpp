#pragma once

// PK5 - PackLanes: depth and motion vectors cross the bus at a quarter of their size (off by default).
//
// WHAT THIS IS FOR
//
// With the picture packed (PK1) these two are what is left: at 5120x2160 with the game's DLSS at 4096x1728 they are 57 of
// the 68 MB a frame, and at PCIe x4 the neural card spends as long copying as it spends on the evaluate. With PackLanes=1
// both are packed together on the game's card once StageCopy has staged them, only the packed bytes are moved, and the
// neural card unpacks them into the textures the neural stage reads.
//
// THE CONTRACT (PK1's, and the two are independent of each other)
//   - Key PackLanes=1 in mgpu.ini, read at arm. Needs StageCopy=1, CopyQueue=1 or 2, depth and vectors of one size, 32-bit float
//     depth and 16-bit float vectors. Absent or 0, or anything else: nothing is built and every copy is the one it was.
//   - NOTHING IS ADDED TO THE GAME'S COMMAND LIST: the packing runs on a compute queue of ours.
//   - The slot layout and the seal do not change. The packed frame sits at the start of the depth region.
//   - The volume is constant. What gives in a hard frame is the accuracy; the log says how much (motion step in pixels).
//   - NEVER FATAL. If either half does not come up, both are off for the run and the raw regions are copied.
//   - Not with NRVectors=chain, SRVectors=chain or a vector latch offset: they read raw vectors of other frames out of the ring.
//   - MVecBarrierSource=2 (the shipped default) compares two raw copies of a frame's vectors now and then. gpu0_stage moves both
//     beside the packed frame while it does (PK6).
//   - Threads: as pack.hpp.
//
// The format is described in lane_codec.hpp.

#include <windows.h>
#include <d3d12.h>

namespace mgpu::lanes
{
struct geom
{
    unsigned w = 0, h = 0;                       // both regions
    unsigned depth_pitch = 0, mvec_pitch = 0;    // bytes a row
    DXGI_FORMAT depth_fmt = DXGI_FORMAT_UNKNOWN, mvec_fmt = DXGI_FORMAT_UNKNOWN;
    unsigned long long depth_off = 0, mvec_off = 0;   // inside a slot
    unsigned long long end = 0;                  // first byte after both
    bool away = false;                           // depth grows with distance (DepthInverted=0)
};

bool wanted();                                   // PackLanes=1 in mgpu.ini
bool fits(const geom &g);                        // sizes, formats and layout this can work with
unsigned long long packed_bytes(unsigned w, unsigned h);

// ---- the game's card ----
bool enc_arm(ID3D12Device *gdev, const geom &g, ID3D12Resource *stage, unsigned long long slot_bytes, unsigned ring);
bool enc_active();
unsigned long long enc_from();                   // the slot's bytes from here on are this module's to move
void enc_record_copy(ID3D12GraphicsCommandList *cl, unsigned k, ID3D12Resource *gxfer);
// Packs slots of frames from..to once `after` reaches `to`. The fence the copy queue has to wait for (at value `to`), or nullptr.
ID3D12Fence *enc_run(ID3D12Fence *after, unsigned long long from, unsigned long long to);
void enc_release();                              // after the staging copy queue has drained

// ---- the neural card ----
bool dec_arm(ID3D12Device *ndev, const geom &g);
bool dec_active();
void dec_bind(unsigned ii, ID3D12Resource *depth, ID3D12Resource *mvec);   // both need ALLOW_UNORDERED_ACCESS
void dec_copy(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *nxfer, unsigned long long slot_off, bool same_list);
// Writes the ones that are not null: COMMON -> written -> NON_PIXEL_SHADER_RESOURCE. Leaves its own descriptor heap bound.
void dec_record(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *depth, ID3D12Resource *mvec, unsigned long long f, unsigned long long ts_freq);
void dec_release();                              // after both neural-card queues have drained
}
