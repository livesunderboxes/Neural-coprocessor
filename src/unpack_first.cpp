// MGPU Bridge - PK14. See unpack_first.hpp.
#include "unpack_first.hpp"
#include "diag.hpp"
#include <cstdio>

namespace mgpu::unpackfirst
{
namespace
{
const unsigned TURNS = 3u;
ID3D12CommandQueue *g_q = nullptr;              // AddRef'd
ID3D12CommandAllocator *g_a[TURNS] = {};
UINT64 g_v[TURNS] = {};
ID3D12GraphicsCommandList *g_l = nullptr;
ID3D12Fence *g_f = nullptr;
UINT64 g_n = 0ull;
unsigned g_t = 0u;
bool g_open = false, g_failed = false;
}

ID3D12GraphicsCommandList *begin(ID3D12CommandQueue *queue)
{
    if (queue == nullptr || g_failed || g_open) return nullptr;
    if (g_q != queue)
    {
        release();
        ID3D12Device *dev = nullptr;
        HRESULT h = queue->GetDevice(IID_PPV_ARGS(&dev));
        const D3D12_COMMAND_LIST_TYPE type = queue->GetDesc().Type;
        for (unsigned i = 0; SUCCEEDED(h) && i < TURNS; ++i) h = dev->CreateCommandAllocator(type, IID_PPV_ARGS(&g_a[i]));
        if (SUCCEEDED(h)) h = dev->CreateCommandList(0, type, g_a[0], nullptr, IID_PPV_ARGS(&g_l));
        if (SUCCEEDED(h)) h = g_l->Close();
        if (SUCCEEDED(h)) h = dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_f));
        if (dev != nullptr) dev->Release();
        if (FAILED(h))
        {
            char l[160];
            snprintf(l, sizeof l, "[MGPU][PK14] the list that unpacks a frame first could not be made (0x%08X): frames are not shown ahead.", (unsigned)h);
            mgpu::diag::warn(l);
            release(); g_failed = true;
            return nullptr;
        }
        queue->AddRef(); g_q = queue;
    }
    const unsigned t = g_t % TURNS;
    if (g_f->GetCompletedValue() < g_v[t]) return nullptr;       // three frames behind: not today
    if (FAILED(g_a[t]->Reset()) || FAILED(g_l->Reset(g_a[t], nullptr))) return nullptr;
    g_open = true;
    return g_l;
}

bool submit(ID3D12Fence *copied, unsigned long long value)
{
    if (!g_open) return false;
    g_open = false;
    if (FAILED(g_l->Close())) return false;
    if (copied != nullptr && copied->GetCompletedValue() < (UINT64)value) (void)g_q->Wait(copied, (UINT64)value);
    ID3D12CommandList *const ls[1] = { g_l };
    g_q->ExecuteCommandLists(1, ls);
    (void)g_q->Signal(g_f, ++g_n);
    g_v[g_t % TURNS] = g_n;
    ++g_t;
    return true;
}

void use(ID3D12CommandQueue *queue) { if (g_q == nullptr || queue == nullptr || g_q == queue) return; queue->AddRef(); g_q->Release(); g_q = queue; }

void release()
{
    if (g_f != nullptr && g_n != 0ull && g_f->GetCompletedValue() < g_n)
    {
        const HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (ev != nullptr) { if (SUCCEEDED(g_f->SetEventOnCompletion(g_n, ev))) (void)WaitForSingleObject(ev, 2000); CloseHandle(ev); }
    }
    g_open = g_failed = false; g_n = 0ull; g_t = 0u;
    if (g_l != nullptr) { g_l->Release(); g_l = nullptr; }
    for (unsigned i = 0; i < TURNS; ++i) { if (g_a[i] != nullptr) { g_a[i]->Release(); g_a[i] = nullptr; } g_v[i] = 0ull; }
    if (g_f != nullptr) { g_f->Release(); g_f = nullptr; }
    if (g_q != nullptr) { g_q->Release(); g_q = nullptr; }
}
}
