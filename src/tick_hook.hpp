#pragma once

// MGPU Bridge - PK9 FrameCapTick=1: where the game starts a step (off by default; needs FrameCapAuto=1)
//
// A game with Reflex tells NVIDIA's driver about every frame it makes: NvAPI_D3D_SetLatencyMarker with a frame number, at
// the start of the step that reads the input (type 0) and at the present that shows it (type 4). This puts one inline hook
// on that function and passes the two on to auto_cap.cpp, which may keep the game waiting in the first. The call then goes
// on to the driver as it was, so what the game and the driver measure stays true.
//
// THE CONTRACT
//   - Without the key: nothing is looked up and nothing is patched.
//   - Needs SafetyHook in the build (as NgxHook does). Without it, or when the hook cannot be made, one line says so and the
//     automatic cap holds in Present as before.
//   - try_install() on the game's present thread, once per present until it is settled. uninstall() where the other hooks go.
namespace mgpu::tickhook
{
void try_install();
void uninstall();
}
