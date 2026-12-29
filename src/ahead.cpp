// MGPU Bridge - PK10 ShowAhead. See ahead.hpp.
#include "ahead.hpp"
#include "ahead_kernel.hpp"

#include <algorithm>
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
const UINT SLOTS = 34u;                        // per parity: downsample 0..4, resolve 5..9, then with a signature of their own the move 10..21 and the check 22..33
const UINT MOVE = 10u, CHECK = 22u, UAVS = 9u;  // nine SRVs, then at +UAVS three UAVs
ID3D12RootSignature *g_rs2 = nullptr;          // twelve constants, a table of 9 SRVs and 3 UAVs
// PK13
ID3D12PipelineState *g_checker = nullptr;
ID3D12Resource *g_used = nullptr, *g_trust = nullptr, *g_tiles = nullptr;   // rest UNORDERED_ACCESS
const unsigned BACK = 4u;
ID3D12Resource *g_back[BACK] = {};
struct ticket { unsigned long long frame = 0ull, value = 0ull; bool open = false; } g_ticket[BACK];
struct tile { float same, size, off, offAll, change, n, stale, moved, lag, lagSize, advance, depth; };
float g_advance = 0.0f;                        // PK15: how far the camera came forward from one frame to the next, in one over depth
unsigned g_tw = 0, g_th = 0, g_turn = 0, g_slot = BACK;            // g_slot: the read-back this record() wrote to, BACK = none
unsigned long long g_for = 0ull, g_for_evals = 0ull, g_last_evals = 0ull;   // the frame in g_moved, and the pass's count when it was made
bool g_want_check = false, g_want_trust = false, g_checking = false, g_map = false;

struct consts { unsigned a[4]; float f[2]; unsigned b; float c; unsigned d[2]; };   // ten values, as residual.cpp's consts_t lays them out
static_assert(sizeof(consts) == 40, "ten 32-bit values");
struct consts2 { unsigned a[4]; float f[4]; unsigned b[4]; };
DXGI_FORMAT depth_view(ID3D12Resource *r)
{
    switch (r != nullptr ? r->GetDesc().Format : DXGI_FORMAT_UNKNOWN)
    {
    case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}
DXGI_FORMAT mvec_view(ID3D12Resource *r)
{
    const DXGI_FORMAT f = r != nullptr ? r->GetDesc().Format : DXGI_FORMAT_UNKNOWN;
    return f == DXGI_FORMAT_R16G16_TYPELESS || f == DXGI_FORMAT_R16G16_FLOAT ? DXGI_FORMAT_R16G16_FLOAT : f == DXGI_FORMAT_R32G32_FLOAT || f == DXGI_FORMAT_R16G16B16A16_FLOAT ? f : DXGI_FORMAT_UNKNOWN;
}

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
void check(bool on, bool trust) { g_want_check = on; g_want_trust = on && trust; }

void sent(unsigned long long frame, unsigned long long value)
{
    g_for = frame; g_for_evals = g_last_evals;
    if (g_slot < BACK) { if (value == 0ull) g_ticket[g_slot].open = false; else g_ticket[g_slot].value = value; }
    g_slot = BACK;
}

bool collect(bool (*done)(unsigned long long), match &m)
{
    unsigned best = BACK;
    for (unsigned i = 0; i < BACK; ++i)
        if (g_ticket[i].open && g_ticket[i].value != 0ull && done(g_ticket[i].value))
        {
            if (best < BACK && g_ticket[best].frame > g_ticket[i].frame) { g_ticket[i].open = false; continue; }
            if (best < BACK) g_ticket[best].open = false;
            best = i;
        }
    if (best == BACK) return false;
    g_ticket[best].open = false;
    const tile *t = nullptr; const D3D12_RANGE rd{ 0, (SIZE_T)g_tw * g_th * sizeof(tile) }, none{ 0, 0 };
    if (FAILED(g_back[best]->Map(0, &rd, (void **)&t)) || t == nullptr) return false;
    double off = 0.0, all = 0.0, ch = 0.0, n = 0.0, st = 0.0; unsigned poor = 0u, counted = 0u; double mo = 0.0, la = 0.0, ls = 0.0; static float step[4096]; unsigned steps = 0u;
    for (unsigned i = 0; i < g_tw * g_th; ++i)
    {
        off += t[i].off; all += t[i].offAll; ch += t[i].change; n += t[i].n; st += t[i].stale; mo += t[i].moved; la += t[i].lag; ls += t[i].lagSize;
        if (t[i].depth > 0.0f && steps < 4096u && t[i].advance == t[i].advance) step[steps++] = t[i].advance;
        if (t[i].change > 0.004f * t[i].n) { ++counted; if (t[i].off > 0.5f * t[i].change) ++poor; }
    }
    g_back[best]->Unmap(0, &none);
    auto share = [&](double e) { const double s = ch > 0.0 ? 1.0 - e / ch : 0.0; return (float)(s < 0.0 ? 0.0 : s); };
    m.frame = g_ticket[best].frame; m.shown = share(off); m.plain = share(all); m.change = n > 0.0 ? (float)(ch / n) : 0.0f; m.poor = counted != 0u ? (float)poor / (float)counted : 0.0f;
    m.stale = n > 0.0 ? (float)(st / n) : 0.0f; m.moved = n > 0.0 ? (float)(3.0 * mo / n) : 0.0f; m.lag = (float)la; m.lag_size = (float)ls;
    if (steps >= 64u) { std::nth_element(step, step + steps / 2u, step + steps); g_advance = step[steps / 2u]; } else g_advance = 0.0f;   // the middle one: things that move by themselves do not count
    return m.change == m.change;
}

bool create(const kit &k, char *why, size_t n)
{
    release();
    if (k.dev == nullptr || k.rs == nullptr || k.ww == 0u || k.nw == 0u) { snprintf(why, n, "nothing to build on"); return false; }
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    const pfn_d3dcompile compile = dc != nullptr ? (pfn_d3dcompile)(void *)GetProcAddress(dc, "D3DCompile") : nullptr;
    if (compile == nullptr) { snprintf(why, n, "d3dcompiler_47.dll is not there"); return false; }
    HMODULE dx = GetModuleHandleW(L"d3d12.dll");
    typedef HRESULT (WINAPI *pfn_sign)(const D3D12_ROOT_SIGNATURE_DESC *, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob **, ID3DBlob **);
    const pfn_sign sign = dx != nullptr ? (pfn_sign)(void *)GetProcAddress(dx, "D3D12SerializeRootSignature") : nullptr;
    if (sign == nullptr) { snprintf(why, n, "d3d12.dll has no D3D12SerializeRootSignature"); return false; }
    g_dev = k.dev; g_rs = k.rs; g_ww = k.ww; g_wh = k.wh;
    HRESULT h = S_OK;
    {
        D3D12_DESCRIPTOR_RANGE rg[2] = {}; rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = UAVS; rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 3; rg[1].OffsetInDescriptorsFromTableStart = UAVS;
        D3D12_ROOT_PARAMETER rp[2] = {}; rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants.Num32BitValues = 12;
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable.NumDescriptorRanges = 2; rp[1].DescriptorTable.pDescriptorRanges = rg;
        D3D12_STATIC_SAMPLER_DESC ss{}; ss.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR; ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP; ss.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER; ss.MaxLOD = D3D12_FLOAT32_MAX;
        D3D12_ROOT_SIGNATURE_DESC rd{}; rd.NumParameters = 2; rd.pParameters = rp; rd.NumStaticSamplers = 1; rd.pStaticSamplers = &ss;
        ID3DBlob *sig = nullptr, *er = nullptr; h = sign(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er);
        if (SUCCEEDED(h)) h = k.dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_rs2));
        if (sig != nullptr) sig->Release();
        if (er != nullptr) er->Release();
        if (FAILED(h)) { snprintf(why, n, "the kernels' signature could not be made (0x%08X)", (unsigned)h); release(); return false; }
    }
    auto kernel = [&](const char *src, const char *entry, ID3D12PipelineState **pso) -> bool
    {
        ID3DBlob *cs = nullptr, *err = nullptr;
        h = compile(src, strlen(src), "ahead", nullptr, nullptr, entry, "cs_5_0", 0, 0, &cs, &err);
        if (FAILED(h) || cs == nullptr) snprintf(why, n, "%s did not compile: 0x%08X %.200s", entry, (unsigned)h, err != nullptr ? (const char *)err->GetBufferPointer() : "");
        if (err != nullptr) err->Release();
        if (FAILED(h) || cs == nullptr) return false;
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = g_rs2; pd.CS.pShaderBytecode = cs->GetBufferPointer(); pd.CS.BytecodeLength = cs->GetBufferSize();
        h = k.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(pso));
        cs->Release();
        if (FAILED(h)) snprintf(why, n, "%s: no pipeline state (0x%08X)", entry, (unsigned)h);
        return SUCCEEDED(h);
    };
    if (!kernel(kMove, "CS_Move", &g_move)) { release(); return false; }
    D3D12_DESCRIPTOR_HEAP_DESC hd{}; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 2u * SLOTS; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (SUCCEEDED(h)) h = k.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_heap));
    if (SUCCEEDED(h)) h = texture(k.dev, k.ww, k.wh, k.raw, &g_now);
    if (SUCCEEDED(h)) h = texture(k.dev, k.ww, k.wh, k.raw, &g_moved);
    if (SUCCEEDED(h)) h = texture(k.dev, k.ww, k.wh, DXGI_FORMAT_R8_UNORM, &g_used);
    g_tw = (k.ww + 31u) / 32u; g_th = (k.wh + 31u) / 32u;
    if (SUCCEEDED(h)) h = texture(k.dev, g_tw, g_th, DXGI_FORMAT_R8_UNORM, &g_trust);
    if (SUCCEEDED(h)) h = texture(k.dev, k.nw, k.nh, k.raw, &g_out);
    if (FAILED(h)) { snprintf(why, n, "a texture, the heap or the kernel's state could not be made (0x%08X)", (unsigned)h); release(); return false; }
    g_inc = k.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    if (g_want_check)
    {   // without it the pictures are shown ahead all the same: `why` says it, and that is all
        char w[240] = {}; bool ok = kernel(kCheck, "CS_Check", &g_checker);
        if (!ok) { snprintf(w, sizeof w, "%s", why); }
        D3D12_HEAP_PROPERTIES hp{}; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = (UINT64)g_tw * g_th * sizeof(tile); d.Height = d.DepthOrArraySize = d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        for (unsigned i = 0; ok && i < BACK; ++i) ok = SUCCEEDED(k.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_back[i])));
        hp.Type = D3D12_HEAP_TYPE_DEFAULT; d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (ok) ok = SUCCEEDED(k.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_tiles)));   // a buffer rises from COMMON by itself
        g_checking = ok; why[0] = 0;
        if (!ok) snprintf(why, n, "the check: %s", w[0] != 0 ? w : "its buffers could not be made");
    }
    return true;
}

bool record(ID3D12GraphicsCommandList *cl, const kit &k, ID3D12Resource *now, ID3D12Resource *mvec, float uv_x, float uv_y, unsigned parity)
{
    if (g_slot < BACK) { g_ticket[g_slot].open = false; g_slot = BACK; }   // recorded, and never sent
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
    srv(parity, 5u, g_now, k.view); srv(parity, 6u, g_moved, k.view); srv(parity, 7u, now, k.view); srv(parity, 8u, g_now, k.view);
    uav(parity, 9u, g_out, k.view);
    // PK15: what is missing is looked at nowhere, but every place in a table needs a view
    const DXGI_FORMAT df = depth_view(k.depth), dw = depth_view(k.depth_was), mp = mvec_view(k.mvec_was);
    const unsigned deep = df != DXGI_FORMAT_UNKNOWN && dw != DXGI_FORMAT_UNKNOWN ? (k.inverted ? 1u : 2u) : 0u;
    auto view = [&](unsigned slot, ID3D12Resource *r, DXGI_FORMAT f, bool there) { if (there) srv(parity, slot, r, f); else srv(parity, slot, k.before, k.view); };
    srv(parity, MOVE + 0u, k.before, k.view); srv(parity, MOVE + 1u, k.after, k.view); srv(parity, MOVE + 2u, g_now, k.view);
    view(MOVE + 3u, mvec, mf, mw != 0u); srv(parity, MOVE + 4u, g_trust, DXGI_FORMAT_R8_UNORM);
    view(MOVE + 5u, k.depth, df, deep != 0u); view(MOVE + 6u, k.depth_was, dw, deep != 0u); view(MOVE + 7u, nullptr, k.view, false); view(MOVE + 8u, nullptr, k.view, false);
    uav(parity, MOVE + UAVS, g_moved, k.view); uav(parity, MOVE + UAVS + 1u, g_used, DXGI_FORMAT_R8_UNORM); uav(parity, MOVE + UAVS + 2u, g_used, DXGI_FORMAT_R8_UNORM);
    ID3D12DescriptorHeap *const heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    moves m;
    consts c{};
    // PK13: the frame that was shown ahead last, if the model's last evaluate was on that one
    if (g_checking && g_for != 0ull && g_for_evals + 1ull == k.evals)
    {
        unsigned back = BACK;                                    // none free: the map learns all the same, only the numbers are not read
        for (unsigned i = 0; i < BACK && back == BACK; ++i) if (!g_ticket[(g_turn + i) % BACK].open) back = (g_turn + i) % BACK;
        srv(parity, CHECK + 0u, k.before, k.view); srv(parity, CHECK + 1u, k.after, k.view); srv(parity, CHECK + 2u, g_moved, k.view); srv(parity, CHECK + 3u, g_used, DXGI_FORMAT_R8_UNORM); srv(parity, CHECK + 4u, g_now, k.view);
        view(CHECK + 5u, k.mvec_was, mp, mp != DXGI_FORMAT_UNKNOWN); view(CHECK + 6u, mvec, mf, mw != 0u); view(CHECK + 7u, k.depth, df, deep != 0u); view(CHECK + 8u, k.depth_was, dw, deep != 0u);
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER; d.Buffer.NumElements = g_tw * g_th; d.Buffer.StructureByteStride = sizeof(tile); g_dev->CreateUnorderedAccessView(g_tiles, nullptr, &d, cpu(parity, CHECK + UAVS));
        uav(parity, CHECK + UAVS + 1u, g_trust, DXGI_FORMAT_R8_UNORM); uav(parity, CHECK + UAVS + 2u, g_trust, DXGI_FORMAT_R8_UNORM);
        m.add(k.before, k.before_state, R); m.add(k.after, k.after_state, R); m.add(g_moved, U, R); m.add(g_used, U, R); m.go(cl); m.add(g_now, U, R); m.go(cl);
        consts2 e{}; e.a[0] = k.ww; e.a[1] = k.wh; e.a[2] = g_tw; e.a[3] = g_th; e.f[0] = uv_x; e.f[1] = uv_y; e.f[2] = 0.6f; e.f[3] = 0.33f;
        e.b[0] = g_turn & 3u; e.b[1] = mp != DXGI_FORMAT_UNKNOWN ? 1u : 0u; e.b[2] = deep; e.b[3] = mw != 0u ? 1u : 0u;
        cl->SetComputeRootSignature(g_rs2); cl->SetPipelineState(g_checker); cl->SetComputeRoot32BitConstants(0, 12, &e, 0); cl->SetComputeRootDescriptorTable(1, gpu(parity, CHECK));
        cl->Dispatch(g_tw, g_th, 1u);
        m.add(k.before, R, k.before_state); m.add(k.after, R, k.after_state); m.add(g_moved, R, U); m.add(g_used, R, U); m.go(cl); m.add(g_now, R, U); m.go(cl);
        if (back < BACK)
        {
            m.add(g_tiles, U, D3D12_RESOURCE_STATE_COPY_SOURCE); m.go(cl);
            cl->CopyBufferRegion(g_back[back], 0, g_tiles, 0, (UINT64)g_tw * g_th * sizeof(tile));
            m.add(g_tiles, D3D12_RESOURCE_STATE_COPY_SOURCE, U); m.go(cl);
            g_ticket[back].frame = g_for; g_ticket[back].value = 0ull; g_ticket[back].open = true; g_slot = back;
        }
        ++g_turn; g_map = true;
    }
    const bool lean = g_want_trust && g_map;
    g_last_evals = k.evals;

    c = {}; c.a[0] = k.nw; c.a[1] = k.nh; c.a[2] = k.ww; c.a[3] = k.wh;                                  // the downsample
    cl->SetComputeRootSignature(g_rs);
    cl->SetPipelineState(k.down); cl->SetComputeRoot32BitConstants(0, 10, &c, 0); cl->SetComputeRootDescriptorTable(1, gpu(parity, 0u));
    cl->Dispatch((k.ww + 7u) / 8u, (k.wh + 7u) / 8u, 1u);
    m.add(g_now, U, R); m.add(k.before, k.before_state, R); m.add(k.after, k.after_state, R); m.add(g_trust, U, R); m.go(cl);

    consts2 v{}; v.a[0] = k.ww; v.a[1] = k.wh; v.a[2] = mw; v.a[3] = mh; v.f[0] = uv_x; v.f[1] = uv_y; v.f[2] = g_advance; v.b[0] = mw != 0u ? 1u : 0u; v.b[1] = lean ? 1u : 0u; v.b[2] = deep;   // the move
    cl->SetComputeRootSignature(g_rs2);
    cl->SetPipelineState(g_move); cl->SetComputeRoot32BitConstants(0, 12, &v, 0); cl->SetComputeRootDescriptorTable(1, gpu(parity, MOVE));
    cl->Dispatch((k.ww + 7u) / 8u, (k.wh + 7u) / 8u, 1u);
    m.add(g_moved, U, R); m.add(k.before, R, k.before_state); m.add(k.after, R, k.after_state); m.add(g_trust, R, U); m.go(cl);

    c = {}; c.a[0] = k.nw; c.a[1] = k.nh; c.a[2] = k.nw; c.a[3] = k.nh; c.f[0] = k.gain; c.f[1] = k.sharp; c.b = 1u; c.c = k.color;   // the resolve, mode 1, no depth
    cl->SetComputeRootSignature(g_rs); cl->SetPipelineState(k.resolve); cl->SetComputeRoot32BitConstants(0, 10, &c, 0); cl->SetComputeRootDescriptorTable(1, gpu(parity, 5u));
    cl->Dispatch((k.nw + 7u) / 8u, (k.nh + 7u) / 8u, 1u);
    D3D12_RESOURCE_BARRIER u{}; u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; u.UAV.pResource = g_out; cl->ResourceBarrier(1, &u);
    m.add(g_now, R, U); m.add(g_moved, R, U); m.go(cl);
    return true;
}

void release()
{
    ID3D12Resource **t[6] = { &g_now, &g_moved, &g_out, &g_used, &g_trust, &g_tiles };
    for (unsigned i = 0; i < BACK; ++i) { if (g_back[i] != nullptr) { g_back[i]->Release(); g_back[i] = nullptr; } g_ticket[i] = ticket{}; }
    g_checking = g_map = false; g_slot = BACK; g_turn = 0u; g_advance = 0.0f; g_for = g_for_evals = g_last_evals = 0ull;
    if (g_checker != nullptr) { g_checker->Release(); g_checker = nullptr; }
    if (g_rs2 != nullptr) { g_rs2->Release(); g_rs2 = nullptr; }
    for (auto **r : t) if (*r != nullptr) { (*r)->Release(); *r = nullptr; }
    if (g_heap != nullptr) { g_heap->Release(); g_heap = nullptr; }
    if (g_move != nullptr) { g_move->Release(); g_move = nullptr; }
    g_dev = nullptr; g_rs = nullptr; g_ww = g_wh = 0u;
}
}
