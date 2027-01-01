// PK23: hide_game.cpp against a real flip-model swap chain on a software device: a corner while the neural picture is on screen, all of it whenever it is not,
// again after the buffers were made anew, Present works in between, and what was drawn stays whole in the buffer.
//   cl /std:c++17 /EHsc /O2 /DNOMINMAX /I src tests\hide_game_test.cpp src\hide_game.cpp /link d3d12.lib dxgi.lib user32.lib
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include "hide_game.hpp"
#include "hide_trial.hpp"
namespace mgpu::diag { void info(const char *l) { printf("  %s\n", l); } void warn(const char *l) { info(l); } void error(const char *l) { info(l); } }
static bool g_rooted = false;
namespace mgpu::gpu1 { bool dcomp_visual_rooted() { return g_rooted; } }
static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++bad; }
int main()
{
    IDXGIFactory4 *fac = nullptr; IDXGIAdapter *warp = nullptr; CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)); fac->EnumWarpAdapter(IID_PPV_ARGS(&warp)); ID3D12Device *dev = nullptr;
    if (FAILED(D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) { printf("no software device\n"); return 1; }
    D3D12_COMMAND_QUEUE_DESC qd{}; ID3D12CommandQueue *q = nullptr, *hi = nullptr; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)); qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    check(SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&hi))), "a queue of high priority");
    WNDCLASSW wc{}; wc.lpfnWndProc = DefWindowProcW; wc.hInstance = GetModuleHandleW(nullptr); wc.lpszClassName = L"t"; RegisterClassW(&wc);
    HWND w = CreateWindowExW(0, L"t", L"t", WS_POPUP | WS_VISIBLE, 0, 0, 640, 270, nullptr, nullptr, wc.hInstance, nullptr);
    DXGI_SWAP_CHAIN_DESC1 d{}; d.Width = 1280; d.Height = 540; d.Format = DXGI_FORMAT_R10G10B10A2_UNORM; d.SampleDesc.Count = 1; d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; d.BufferCount = 3; d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    IDXGISwapChain1 *c1 = nullptr; HRESULT hr = fac->CreateSwapChainForHwnd(q, w, &d, nullptr, nullptr, &c1); if (FAILED(hr)) { printf("no swap chain here (0x%08X): nothing to test\n", (unsigned)hr); return 0; }
    IDXGISwapChain3 *c = nullptr; c1->QueryInterface(IID_PPV_ARGS(&c)); ID3D12Fence *f = nullptr; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f)); UINT64 n = 0;
    auto shows = [&](UINT x, UINT y) { UINT a = 0, b = 0; c->GetSourceSize(&a, &b); return a == x && b == y; };
    unsigned presents = 0, turns = 0; auto present = [&] { mgpu::hidegame::present(static_cast<IDXGISwapChain *>(c1)); const UINT was = c->GetCurrentBackBufferIndex(); if (SUCCEEDED(c->Present(0, 0))) ++presents; turns += c->GetCurrentBackBufferIndex() != was; q->Signal(f, ++n); while (f->GetCompletedValue() < n) Sleep(0); };
    present(); check(shows(1280, 540), "off: nothing is touched");
    mgpu::hidegame::arm(2, 0, false, false); present(); check(shows(1280, 540), "the neural picture is not on screen: all of it");
    g_rooted = true; present(); check(shows(40, 16), "it is: a corner"); for (int i = 0; i < 20; ++i) present(); check(shows(40, 16), "and stays one");
    g_rooted = false; present(); check(shows(1280, 540), "taken off the screen: all of it at the next Present");
    g_rooted = true; present(); ID3D12Resource *b = nullptr; c->GetBuffer(0, IID_PPV_ARGS(&b)); const auto bd = b->GetDesc(); b->Release(); check(bd.Width == 1280 && bd.Height == 540, "the game's buffers are what they were");
    hr = c->ResizeBuffers(3, 1600, 680, DXGI_FORMAT_R10G10B10A2_UNORM, 0); check(SUCCEEDED(hr), "the game makes its buffers anew"); mgpu::hidegame::chain_changed(); present(); check(shows(50, 21), "a corner of the new ones");
    mgpu::hidegame::disarm(); present(); check(shows(1600, 680), "the stream ended: all of it");
    check(presents == turns && presents > 25u, "every Present was one, and the buffers took turns");
    // the trial, as the bridge drives it
    mgpu::hidegame::arm(1, 1, true, true); unsigned small = 0, ahead = 0, all = 0; unsigned r = 12345u;
    for (int i = 0; i < 6200; ++i) { const bool first = mgpu::hidegame::first(); if (i % 50 == 0) present(); const bool s = shows(50, 21); small += s; ahead += first; ++all; r = r * 1103515245u + 12345u; mgpu::hidegame::frame(25.0 + (r >> 16) % 100 * 0.01 - (first ? 1.0 : 0.0), 4.0, true); }
    check(small > 1000u && ahead > 1000u, "both were tried"); check(mgpu::hidegame::first(), "our work first was kept"); present(); check(shows(1600, 680), "keeping the picture back saved nothing here, so it is shown again");
    mgpu::hidegame::arm(1, 1, true, false); check(!mgpu::hidegame::first(), "without times nothing is tried");
    printf(bad ? "%d FAILED\n" : "RESULT: all good\n", bad); return bad != 0;
}
