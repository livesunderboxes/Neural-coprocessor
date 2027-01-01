#pragma once

// MGPU Bridge - PK14: with ShowAhead=1 a frame is unpacked by a list of its own, before anything else of it runs
//
// The picture (PackColor=1), depth and vectors (PackLanes=1) cross the link packed, and the kernels that unpack them were recorded
// into the list that carries the evaluate. ShowAhead's list goes in front of that one - so it read what the textures still
// held: a picture two frames old, with vectors as old. The run of 2026-12-29 17:14 showed it (AheadCheck: right at rest, 0 % right
// in motion). Every picture shown ahead from the first build with ShowAhead to that run was two frames late.
//
// Now the unpacking is submitted by itself as soon as it is recorded. The queue runs it first, then the picture shown ahead, then the
// evaluate. begin() returning null: the frame is unpacked where it always was, and is not shown ahead.
//
// Bridge thread only.

#include <windows.h>
#include <d3d12.h>

namespace mgpu::unpackfirst
{
ID3D12GraphicsCommandList *begin(ID3D12CommandQueue *queue);     // open list on the queue's own device; null when that cannot be
bool submit(ID3D12Fence *copied, unsigned long long value);      // behind `copied` reaching `value`. false: nothing was run
void use(ID3D12CommandQueue *queue);                              // PK23: another queue of the same device from the next list on. Only when all lists before have run
void release();                                                  // waits (bounded) for the last list
}
