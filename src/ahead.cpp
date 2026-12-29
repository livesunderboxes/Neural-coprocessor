// MGPU Bridge - PK10 ShowAhead. See ahead.hpp.
#include "ahead.hpp"
#include "ahead_kernel.hpp"

#include <cstdio>
#include <cstring>

namespace mgpu::ahead
{
namespace
{
typedef HRESULT (WINAPI *pfn_d3dcompile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);

ID3D12Device *g_dev = nullptr;                 // borrowed
ID3D12RootSignature *g_rs = nullptr;           // borrowed; the kernel was made for this one
ID3D12PipelineState *g_move = nullptr;
ID3D12DescriptorHeap *g_heap = nullptr;
ID3D12Resource *g_now = nullptr, *g_moved = nullptr, *g_out = nullptr;   // all rest UNORDERED_ACCESS
UINT g_inc = 0;
unsigned g_ww = 0, g_wh = 0;
const UINT SLOTS = 15u;                        // per parity: downsample 0..4, move 5..9, resolve 10..14

struct consts { unsigned a[4]; float f[2]; unsigned b; float c; unsigned d[2]; };   // ten values, as residual.cpp's consts_t lays them out
static_assert(sizeof(consts) == 40, "ten 32-bit values");

HRESULT texture(ID3D12Device *dev, unsigned w, unsigned h, DXGI_FORMAT fmt, ID3D12Resource **o)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt; d.SampleDesc.Count = 1; d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(o));
}
D3D12_CPU_DESCRIPTOR_HANDLE cpu(unsigned parity, unsigned slot) { D3D12_CPU_DESCRIPTOR_HANDLE h = g_heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += ((SIZE_T)(parity & 1u) * SLOTS + slot) * g_inc; return h; }
D3D12_GPU_DESCRIPTOR_HANDLE gpu(unsigned parity, unsigned slot) { D3D12_GPU_DESCRIPTOR_HANDLE h = g_heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += ((UINT64)(parity & 1u) * SLOTS + slot) * g_inc; return h; }
void srv(unsigned parity, unsigned slot, ID3D12Resource *r, DXGI_FORMAT f)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.Format = f; d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Texture2D.MipLevels = 1;
    g_dev->CreateShaderResourceView(r, &d, cpu(parity, slot));
}
void uav(unsigned parity, unsigned slot, ID3D12Resource *r, DXGI_FORMAT f)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.Format = f; d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    g_dev->CreateUnorderedAccessView(r, nullptr, &d, cpu(parity, slot));
}
struct moves   // transitions gathered into one call
{
    D3D12_RESOURCE_BARRIER b[4]; UINT n = 0;
    void add(ID3D12Resource *r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
    {
        if (from == to) return;
        D3D12_RESOURCE_BARRIER &x = b[n++]; x = {}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; x.Transition.pResource = r;
        x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES; x.Transition.StateBefore = from; x.Transition.StateAfter = to;
    }
    void go(ID3D12GraphicsCommandList *cl) { if (n != 0u) cl->ResourceBarrier(n, b); n = 0u; }
};
}

bool up() { return g_out != nullptr; }
ID3D12Resource *out() { return g_out; }

bool create(const kit &k, char *why, size_t n)
{
    release();
    if (k.dev == nullptr || k.rs == nullptr || k.ww == 0u || k.nw == 0u) { snprintf(why, n, "nothing to build on"); return false; }
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    const pfn_d3dcompile compile = dc != nullptr ? (pfn_d3dcompile)(void *)GetProcAddress(dc, "D3DCompile") : nullptr;
    if (compile == nullptr) { snprintf(why, n, "d3dcompiler_47.dll is not there"); return false; }
    ID3DBlob *cs = nullptr, *err = nullptr;
    HRESULT h = compile(kMove, strlen(kMove), "ahead", nullptr, nullptr, "CS_Move", "cs_5_0", 0, 0, &cs, &err);
    if (FAILED(h) || cs == nullptr)
    {
        snprintf(why, n, "the kernel did not compile: 0x%08X %.200s", (unsigned)h, err != nullptr ? (const char *)err->GetBufferPointer() : "");
        if (err != nullptr) err->Release();
        return false;
    }
    if (err != nullptr) err->Release();
    g_dev = k.dev; g_rs = k.rs; g_ww = k.ww; g_wh = k.wh;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = k.rs; pd.CS.pShaderBytecode = cs->GetBufferPointer(); pd.CS.BytecodeLength = cs->GetBufferSize();
    h = k.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g_move));
    cs->Release();
    D3D12_DESCRIPTOR_HEAP_DESC hd{}; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 2u * SLOTS; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (SUCCEEDED(h)) h = k.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_heap));
    if (SUCCEEDED(h)) h = texture(k.dev, k.ww, k.wh, k.raw, &g_now);
    if (SUCCEEDED(h)) h = texture(k.dev, k.ww, k.wh, k.raw, &g_moved);
    if (SUCCEEDED(h)) h = texture(k.dev, k.nw, k.nh, k.raw, &g_out);
    if (FAILED(h)) { snprintf(why, n, "a texture, the heap or the kernel's state could not be made (0x%08X)", (unsigned)h); release(); return false; }
    g_inc = k.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return true;
}

bool record(ID3D12GraphicsCommandList *cl, const kit &k, ID3D12Resource *now, ID3D12Resource *mvec, float uv_x, float uv_y, unsigned parity)
{
    if (!up() || cl == nullptr || now == nullptr || k.before == nullptr || k.after == nullptr || k.rs != g_rs || k.ww != g_ww || k.wh != g_wh) return false;
    unsigned mw = 0u, mh = 0u; DXGI_FORMAT mf = DXGI_FORMAT_UNKNOWN;
    if (mvec != nullptr)
    {
        const D3D12_RESOURCE_DESC d = mvec->GetDesc();
        mf = d.Format == DXGI_FORMAT_R16G16_TYPELESS ? DXGI_FORMAT_R16G16_FLOAT : d.Format;
        if (mf == DXGI_FORMAT_R16G16_FLOAT || mf == DXGI_FORMAT_R32G32_FLOAT || mf == DXGI_FORMAT_R16G16B16A16_FLOAT) { mw = (unsigned)d.Width; mh = d.Height; }
        else return false;                                       // vectors it cannot read are not the same as none
    }
    const D3D12_RESOURCE_STATES U = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, R = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    for (unsigned s = 0u; s < 4u; ++s) srv(parity, s, now, k.view);
    uav(parity, 4u, g_now, k.view);
    srv(parity, 5u, k.before, k.view); srv(parity, 6u, k.after, k.view); srv(parity, 7u, g_now, k.view);
    if (mw != 0u) srv(parity, 8u, mvec, mf); else srv(parity, 8u, k.before, k.view);
    uav(parity, 9u, g_moved, k.view);
    srv(parity, 10u, g_now, k.view); srv(parity, 11u, g_moved, k.view); srv(parity, 12u, now, k.view); srv(parity, 13u, g_now, k.view);
    uav(parity, 14u, g_out, k.view);
    ID3D12DescriptorHeap *const heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_rs);
    moves m;

    consts c{};
    c.a[0] = k.nw; c.a[1] = k.nh; c.a[2] = k.ww; c.a[3] = k.wh;                                          // the downsample
    cl->SetPipelineState(k.down); cl->SetComputeRoot32BitConstants(0, 10, &c, 0); cl->SetComputeRootDescriptorTable(1, gpu(parity, 0u));
    cl->Dispatch((k.ww + 7u) / 8u, (k.wh + 7u) / 8u, 1u);
    m.add(g_now, U, R); m.add(k.before, k.before_state, R); m.add(k.after, k.after_state, R); m.go(cl);

    c = {}; c.a[0] = k.ww; c.a[1] = k.wh; c.a[2] = mw; c.a[3] = mh; c.f[0] = uv_x; c.f[1] = uv_y; c.b = mw != 0u ? 1u : 0u;   // the move
    cl->SetPipelineState(g_move); cl->SetComputeRoot32BitConstants(0, 10, &c, 0); cl->SetComputeRootDescriptorTable(1, gpu(parity, 5u));
    cl->Dispatch((k.ww + 7u) / 8u, (k.wh + 7u) / 8u, 1u);
    m.add(g_moved, U, R); m.add(k.before, R, k.before_state); m.add(k.after, R, k.after_state); m.go(cl);

    c = {}; c.a[0] = k.nw; c.a[1] = k.nh; c.a[2] = k.nw; c.a[3] = k.nh; c.f[0] = k.gain; c.f[1] = k.sharp; c.b = 1u; c.c = k.color;   // the resolve, mode 1, no depth
    cl->SetPipelineState(k.resolve); cl->SetComputeRoot32BitConstants(0, 10, &c, 0); cl->SetComputeRootDescriptorTable(1, gpu(parity, 10u));
    cl->Dispatch((k.nw + 7u) / 8u, (k.nh + 7u) / 8u, 1u);
    D3D12_RESOURCE_BARRIER u{}; u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; u.UAV.pResource = g_out; cl->ResourceBarrier(1, &u);
    m.add(g_now, R, U); m.add(g_moved, R, U); m.go(cl);
    return true;
}

void release()
{
    ID3D12Resource **t[3] = { &g_now, &g_moved, &g_out };
    for (auto **r : t) if (*r != nullptr) { (*r)->Release(); *r = nullptr; }
    if (g_heap != nullptr) { g_heap->Release(); g_heap = nullptr; }
    if (g_move != nullptr) { g_move->Release(); g_move = nullptr; }
    g_dev = nullptr; g_rs = nullptr; g_ww = g_wh = 0u;
}
}
