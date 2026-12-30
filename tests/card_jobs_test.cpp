// PK18: card_jobs.cpp on a software device, with lists as the bridge submits them. The parts have to add up to the whole, a job that takes longer
// has to show where it is, and the debug layer has to have nothing to say.
//   cl /std:c++17 /EHsc /O2 /DNOMINMAX /I src tests\card_jobs_test.cpp src\card_jobs.cpp /link d3d12.lib dxgi.lib
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "card_jobs.hpp"
#include "diag.hpp"
namespace mgpu::diag { void info(const char *l) { printf("  %s\n", l); } void warn(const char *l) { info(l); } void error(const char *l) { info(l); } }
static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++bad; }
namespace J = mgpu::jobs;

int main()
{
    ID3D12Debug *dbg = nullptr; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    IDXGIFactory4 *fac = nullptr; IDXGIAdapter *warp = nullptr; CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)); fac->EnumWarpAdapter(IID_PPV_ARGS(&warp)); ID3D12Device *dev = nullptr;
    if (FAILED(D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) { printf("no software device\n"); return 1; }
    ID3D12InfoQueue *iq = nullptr; dev->QueryInterface(IID_PPV_ARGS(&iq));
    D3D12_COMMAND_QUEUE_DESC qd{}; ID3D12CommandQueue *q = nullptr, *show = nullptr; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)); dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&show)); ID3D12Fence *done = nullptr; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&done));
    const UINT64 BYTES = 32ull << 20;
    auto buffer = [&](D3D12_RESOURCE_STATES s) { D3D12_HEAP_PROPERTIES h{}; h.Type = D3D12_HEAP_TYPE_DEFAULT; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = BYTES; d.Height = d.DepthOrArraySize = d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; ID3D12Resource *r = nullptr; dev->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, s, nullptr, IID_PPV_ARGS(&r)); return r; };
    ID3D12Resource *const a = buffer(D3D12_RESOURCE_STATE_COMMON), *const b = buffer(D3D12_RESOURCE_STATE_COMMON);
    struct list { ID3D12CommandAllocator *al = nullptr; ID3D12GraphicsCommandList *l = nullptr; } L[5];
    for (list &x : L) { dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&x.al)); dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, x.al, nullptr, IID_PPV_ARGS(&x.l)); x.l->Close(); }
    auto open = [&](int i) { L[i].al->Reset(); L[i].l->Reset(L[i].al, nullptr); return L[i].l; };
    auto work = [&](ID3D12GraphicsCommandList *c, unsigned mb) { if (mb != 0u) c->CopyBufferRegion(b, 0, a, 0, (UINT64)mb << 20); };
    auto run = [&](ID3D12CommandQueue *x, ID3D12GraphicsCommandList *c) { c->Close(); ID3D12CommandList *const l[1] = { c }; x->ExecuteCommandLists(1, l); };
    UINT64 v = 0; const HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    J::shares s[2]{};
    for (int mode = 0; mode < 2; ++mode)
    {   // 0: every job. 1: no unpacking and nothing shown ahead, the model by itself - and frame() without its other lists
        J::arm(q, true);
        for (unsigned f = 0; f < 1330u; ++f)
        {
            J::frame();
            if (mode == 0)
            {
                ID3D12GraphicsCommandList *u = open(0); J::at(u, J::UNPACK0); work(u, 1); J::at(u, J::UNPACK1); J::handed(nullptr, 0); run(q, u);
                ID3D12GraphicsCommandList *h = open(1); J::at(h, J::AHEAD0); work(h, 2); J::at(h, J::AHEAD1); work(h, 8); J::at(h, J::FRAMES1); run(q, h);
            }
            ID3D12GraphicsCommandList *m = open(2); J::at(m, J::LIST0); J::at(m, J::MODEL0); work(m, 4); J::at(m, J::MODEL1); J::handed(nullptr, 0); run(q, m);
            ID3D12GraphicsCommandList *r = open(3); work(r, 1); J::at(r, J::LIST1); J::resolve(r); run(q, r);
            if (mode == 0 && f % 40u == 7u) { J::frame(); }                      // an odd one: nothing may come of it
            q->Signal(done, ++v); done->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 10000); J::seen(); J::done();
            ID3D12GraphicsCommandList *p = open(4); if (J::shows()) J::show_begin(p, dev, show); work(p, 1); J::show_end(p); run(show, p); show->Signal(done, ++v); done->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 10000);
        }
        J::release();
        J::shares x{}; const bool have = J::last(x); s[mode] = x; if (!have) { printf("  this device has no clock to read: not tested\n"); return bad; }
        const float sum = x.wait + x.unpack + x.ahead + x.frames + x.before + x.model + x.after + x.between + x.seen;
        printf("  mode %d: %u frames, %.3f ms in all, the parts %.3f; presents %.2f a frame, %.3f ms\n", mode, x.frames_n, x.all, sum, x.presents, x.present);
        check(x.all > 0.0f && std::fabs(sum - x.all) < 0.02f + 0.02f * x.all, "the parts add up to the whole");
    }
    check(s[0].frames > s[0].ahead * 1.5f && s[0].frames > s[0].unpack * 2.0f, "the job that takes longest is seen to"); check(s[1].unpack == 0.0f && s[1].ahead == 0.0f && s[1].frames == 0.0f && s[1].model > 0.0f, "a job a frame does not have takes nothing");
    check(s[0].presents > 0.8f, "the presents are timed as well");
    J::arm(q, false); J::frame(); check(!J::shows(), "without the key nothing is done");
    if (iq != nullptr) { const UINT64 n = iq->GetNumStoredMessages(); unsigned e = 0; for (UINT64 i = 0; i < n; ++i) { SIZE_T z = 0; iq->GetMessage(i, nullptr, &z); std::vector<char> m(z); auto *p = (D3D12_MESSAGE *)m.data(); iq->GetMessage(i, p, &z); if (p->Severity <= D3D12_MESSAGE_SEVERITY_WARNING) { if (e++ < 5) printf("  debug layer: %s\n", p->pDescription); } } check(e == 0, "the debug layer has nothing to say"); } else printf("  no debug layer here\n");
    printf(bad ? "%d FAILED\n" : "RESULT: all good\n", bad); return bad != 0;
}
