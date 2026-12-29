#pragma once

// PK4 - LaneDump=N (1..16): N samples of what the depth and vector lanes carry, for working on a way to pack them.
// Off by default; it is a development aid and changes nothing that is shown.
//
//   - Every 300th evaluated frame from 600 on that has fresh vectors, until N are written: the middle 2048 x 1024 of both
//     lanes, copied on the neural card's list (about 17 MB, 3 ms on that one frame) and written by a thread of its own.
//   - To %LOCALAPPDATA%\DualGPU-DLSS5\lanes, never to the game's folder. Nothing leaves the computer.
//   - Bridge thread only, except the writer, which touches nothing but the mapped copy.

#include <windows.h>
#include <d3d12.h>

namespace mgpu::lanedump
{
struct lane { unsigned long long off = 0; unsigned w = 0, h = 0, pitch = 0; DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN; };   // offset inside a slot
void arm(ID3D12Device *ndev, unsigned samples, const lane &depth, const lane &vectors);
void record(ID3D12GraphicsCommandList *cl, ID3D12Resource *nxfer, unsigned long long slot_off, unsigned long long f, bool fresh);
void finished(unsigned long long f);   // the list that recorded frame f is done
void release();
}
