// PK14: three lists a frame as the bridge submits them, on a software device: the unpacking, what is shown ahead, the evaluate. What is shown
// ahead must read this frame's data, although the copy arrives late, and not what the frames before left behind.
//   cl /std:c++17 /EHsc /O2 /DNOMINMAX /I src tests\unpack_first_test.cpp src\unpack_first.cpp /link d3d12.lib dxgi.lib
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <vector>
#include "unpack_first.hpp"
#include "diag.hpp"
namespace mgpu::diag { void info(const char *l) { printf("  %s\n", l); } void warn(const char *l) { info(l); } void error(const char *l) { info(l); } }
static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++bad; }

int main()
{
    ID3D12Debug *dbg = nullptr; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    IDXGIFactory4 *fac = nullptr; IDXGIAdapter *warp = nullptr; CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)); fac->EnumWarpAdapter(IID_PPV_ARGS(&warp)); ID3D12Device *dev = nullptr;
    if (FAILED(D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) { printf("no software device\n"); return 1; }
    ID3D12InfoQueue *iq = nullptr; dev->QueryInterface(IID_PPV_ARGS(&iq));
    D3D12_COMMAND_QUEUE_DESC qd{}; ID3D12CommandQueue *q = nullptr; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)); ID3D12Fence *copied = nullptr, *done = nullptr; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&copied)); dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&done));
    auto buffer = [&](D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES s) { D3D12_HEAP_PROPERTIES h{}; h.Type = t; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = 65536; d.Height = d.DepthOrArraySize = d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; ID3D12Resource *r = nullptr; dev->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, s, nullptr, IID_PPV_ARGS(&r)); return r; };
    // packed[ii] is what the copy queue writes, unpacked[ii] the texture; one pair per parity, as in the bridge
    ID3D12Resource *packed[2], *unpacked[2], *seen[2]; unsigned *in[2] = {}, *out[2] = {};
    for (int i = 0; i < 2; ++i) { packed[i] = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ); unpacked[i] = buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON); seen[i] = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST); packed[i]->Map(0, nullptr, (void **)&in[i]); seen[i]->Map(0, nullptr, (void **)&out[i]); }
    ID3D12CommandAllocator *a[2]; ID3D12GraphicsCommandList *l[2]; for (int i = 0; i < 2; ++i) { dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a[i])); dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a[i], nullptr, IID_PPV_ARGS(&l[i])); l[i]->Close(); }
    auto turn = [&](ID3D12GraphicsCommandList *c, ID3D12Resource *r, D3D12_RESOURCE_STATES x, D3D12_RESOURCE_STATES y) { D3D12_RESOURCE_BARRIER b{}; b.Transition.pResource = r; b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES; b.Transition.StateBefore = x; b.Transition.StateAfter = y; c->ResourceBarrier(1, &b); };
    int run[2] = {}, right[2] = {};
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH; ID3D12CommandQueue *other = nullptr; check(SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&other))), "a second queue, of high priority"); int switched = 0;
    for (int mode = 0; mode < 2; ++mode) for (unsigned long long f = 1; f <= 40; ++f)
    {   // mode 0: unpacked with the evaluate, as it was. mode 1: first
        if (mode == 1 && f % 6 == 0) { ID3D12CommandQueue *x = q; q = other; other = x; mgpu::unpackfirst::use(q); ++switched; }   // PK23: between two frames the frame's queue changes
        const unsigned ii = (unsigned)(f & 1u); const unsigned long long v = mode * 40ull + f; const unsigned stamp = (unsigned)(1000 * mode + f);
        auto unpack = [&](ID3D12GraphicsCommandList *c) { turn(c, unpacked[ii], D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST); c->CopyBufferRegion(unpacked[ii], 0, packed[ii], 0, 65536); turn(c, unpacked[ii], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON); };
        bool first = false; if (mode == 1) { ID3D12GraphicsCommandList *const c = mgpu::unpackfirst::begin(q); if (c != nullptr) { check(mgpu::unpackfirst::begin(q) == nullptr || f > 1, "one list at a time"); unpack(c); first = mgpu::unpackfirst::submit(copied, v); } }
        a[0]->Reset(); l[0]->Reset(a[0], nullptr); turn(l[0], unpacked[ii], D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE); l[0]->CopyBufferRegion(seen[ii], 0, unpacked[ii], 0, 65536); turn(l[0], unpacked[ii], D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON); l[0]->Close();
        a[1]->Reset(); l[1]->Reset(a[1], nullptr); if (!first) unpack(l[1]); l[1]->Close();
        q->Wait(copied, v); ID3D12CommandList *x[1] = { l[0] }; q->ExecuteCommandLists(1, x); x[0] = l[1]; q->ExecuteCommandLists(1, x); q->Signal(done, v);
        if (f % 5 == 0) Sleep(3);                                    // the copy comes late now and then
        for (unsigned i = 0; i < 16384; ++i) in[ii][i] = stamp;      // it arrives
        copied->Signal(v); while (done->GetCompletedValue() < v) Sleep(0);
        ++run[mode]; right[mode] += out[ii][0] == stamp && out[ii][16383] == stamp; if (mode == 0 && f > 2 && out[ii][0] != stamp - 2) ++bad;
    }
    printf("  shown ahead was this frame: unpacked with the evaluate %d of %d, unpacked first %d of %d\n", right[0], run[0], right[1], run[1]);
    check(right[0] == 0, "with the evaluate it is always the frame two before"); check(right[1] == run[1], "first, it is always this frame"); check(switched == 6, "also when the queue changes between frames");
    mgpu::unpackfirst::release(); check(mgpu::unpackfirst::begin(q) != nullptr, "it can be made again"); mgpu::unpackfirst::release();
    if (iq != nullptr) { const UINT64 n = iq->GetNumStoredMessages(); unsigned e = 0; for (UINT64 i = 0; i < n; ++i) { SIZE_T z = 0; iq->GetMessage(i, nullptr, &z); std::vector<char> m(z); auto *p = (D3D12_MESSAGE *)m.data(); iq->GetMessage(i, p, &z); if (p->Severity <= D3D12_MESSAGE_SEVERITY_ERROR) { ++e; if (e < 6) printf("  %s\n", p->pDescription); } } check(e == 0, "the debug layer has no complaint"); }
    printf(bad ? "%d FAILED\n" : "RESULT: all good\n", bad); return bad != 0;
}
