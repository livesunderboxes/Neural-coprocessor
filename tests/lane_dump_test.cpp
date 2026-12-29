// PK4: lane_dump.cpp on WARP. A slot with known depth and vectors goes in, the files must hold the middle of both.
//   cl /std:c++17 /EHsc /O2 /I src tests\lane_dump_test.cpp src\lane_dump.cpp d3d12.lib dxgi.lib
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_4.h>
#include <cstdio>
#include <vector>
#include "lane_dump.hpp"
#include "diag.hpp"
namespace mgpu::diag { void info(const char *l) { printf("  %s\n", l); } void warn(const char *l) { info(l); } void error(const char *l) { info(l); } }
static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++bad; }
template <class T> static T *need(HRESULT h, T *const &p, const char *what) { if (FAILED(h) || p == nullptr) { printf("FAIL %s 0x%08X\n", what, (unsigned)h); exit(1); } return p; }
int main()
{
    ID3D12Debug *dbg = nullptr; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    IDXGIFactory4 *fa = nullptr; need(CreateDXGIFactory1(IID_PPV_ARGS(&fa)), fa, "factory"); IDXGIAdapter *ad = nullptr; need(fa->EnumWarpAdapter(IID_PPV_ARGS(&ad)), ad, "WARP");
    ID3D12Device *dev = nullptr; need(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)), dev, "device");
    ID3D12InfoQueue *iq = nullptr; dev->QueryInterface(IID_PPV_ARGS(&iq));
    ID3D12CommandQueue *q = nullptr; D3D12_COMMAND_QUEUE_DESC qd{}; need(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), q, "queue");
    ID3D12CommandAllocator *a = nullptr; need(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)), a, "allocator");
    ID3D12GraphicsCommandList *cl = nullptr; need(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a, nullptr, IID_PPV_ARGS(&cl)), cl, "list");
    ID3D12Fence *f = nullptr; need(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f)), f, "fence"); HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    const unsigned W = 2560, H = 1072, P = 10240; const UINT64 slot = 1ull << 26, D = 512 * 40, V = D + (UINT64)P * H;
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_UPLOAD; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = slot * 2; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource *src = nullptr; need(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&src)), src, "buffer");
    unsigned char *m = nullptr; src->Map(0, nullptr, (void **)&m); for (unsigned y = 0; y < H; ++y) for (unsigned x = 0; x < W; ++x) { *(unsigned *)(m + slot + D + (UINT64)y * P + x * 4u) = y << 16 | x; *(unsigned *)(m + slot + V + (UINT64)y * P + x * 4u) = ~(y << 16 | x); }
    wchar_t tmp[MAX_PATH]; GetTempPathW(MAX_PATH, tmp); SetEnvironmentVariableW(L"LOCALAPPDATA", tmp);
    mgpu::lanedump::lane ld{ D, W, H, P, DXGI_FORMAT_R32_FLOAT }, lv{ V, W, H, P, DXGI_FORMAT_R16G16_FLOAT };
    mgpu::lanedump::arm(dev, 2, ld, lv); UINT64 n = 0;
    for (unsigned long long k = 1; k <= 1500; ++k)
    {
        mgpu::lanedump::record(cl, src, slot, k, k != 600);   // 600 has no vectors: the next one is taken
        if (k == 601 || k == 901 || k == 1201) { cl->Close(); ID3D12CommandList *l[1] = { cl }; q->ExecuteCommandLists(1, l); q->Signal(f, ++n); f->SetEventOnCompletion(n, ev); WaitForSingleObject(ev, 20000); }
        mgpu::lanedump::finished(k);
        if (k == 601 || k == 901 || k == 1201) { Sleep(500); a->Reset(); cl->Reset(a, nullptr); }
    }
    mgpu::lanedump::release();
    for (int s = 1; s <= 3; ++s)
    {
        wchar_t p[MAX_PATH]; swprintf_s(p, L"%lsDualGPU-DLSS5\\lanes\\sample-%02d.bin", tmp, s); FILE *o = nullptr; const bool there = _wfopen_s(&o, p, L"rb") == 0 && o != nullptr; check(there == (s < 3), s < 3 ? "a sample was written" : "and no more than asked for"); if (!there) continue;
        unsigned h[16]; std::vector<unsigned> v(2048u * 1024u * 2u); bool ok = fread(h, 4, 16, o) == 16 && fread(v.data(), 4, v.size(), o) == v.size() && fgetc(o) == EOF; fclose(o); DeleteFileW(p); check(ok && h[0] == 0x314C4B50u && h[1] == 2048 && h[2] == 1024 && h[9] == (s == 1 ? 601u : 901u), "its head is right");
        size_t wrong = 0; for (unsigned y = 0; y < 1024; ++y) for (unsigned x = 0; x < 2048; ++x) { const unsigned want = (y + h[8]) << 16 | (x + h[7]); if (v[y * 2048u + x] != want || v[2048u * 1024u + y * 2048u + x] != ~want) ++wrong; } check(wrong == 0, "every value is where it was");
    }
    if (iq != nullptr) check(iq->GetNumStoredMessages() == 0, "nothing to say from the debug layer");
    printf(bad ? "%d FAILED\n" : "RESULT: all good\n", bad); return bad != 0;
}
