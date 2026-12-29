// MGPU Bridge - PK1 PackColor. See pack.hpp for what it is for and the contract it keeps, and pack_codec.hpp for the
// block format. No gpu1_context type in here: D3D12 objects and plain values are handed in.

#include "pack.hpp"
#include "pack_codec.hpp"

#include <d3dcompiler.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <vector>

#include "diag.hpp"
#include "mgpu_ini_parser.hpp"

namespace mgpu::pack
{
namespace
{
const unsigned MAX_RING = 16u;
typedef HRESULT (WINAPI *pfn_compile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *, LPCSTR, LPCSTR,
                                      UINT, UINT, ID3DBlob **, ID3DBlob **);
typedef HRESULT (WINAPI *pfn_serialize)(const D3D12_ROOT_SIGNATURE_DESC *, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob **, ID3DBlob **);

template <class T> void drop(T *&p) { if (p != nullptr) { p->Release(); p = nullptr; } }

struct timing   // two timestamps per slot, read when the slot comes round again
{
    ID3D12QueryHeap *heap = nullptr;
    ID3D12Resource *rb = nullptr;
    const UINT64 *cpu = nullptr;
    double sum = 0.0, top = 0.0;
    unsigned n = 0u;

    bool up(ID3D12Device *dev, unsigned slots)
    {
        D3D12_QUERY_HEAP_DESC q{};
        q.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; q.Count = slots * 2u;
        if (FAILED(dev->CreateQueryHeap(&q, IID_PPV_ARGS(&heap)))) return false;
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = (UINT64)slots * 16ull; d.Height = 1; d.DepthOrArraySize = 1;
        d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        void *p = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))) ||
            FAILED(rb->Map(0, nullptr, &p)) || p == nullptr) { down(); return false; }
        memset(p, 0, (size_t)slots * 16u);
        cpu = (const UINT64 *)p;
        return true;
    }
    void begin(ID3D12GraphicsCommandList *cl, unsigned k) { if (cpu != nullptr) cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, k * 2u); }
    void end(ID3D12GraphicsCommandList *cl, unsigned k)
    {
        if (cpu == nullptr) return;
        cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
        cl->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, k * 2u, 2, rb, (UINT64)k * 16ull);
    }
    void sample(unsigned k, unsigned long long freq)
    {
        if (cpu == nullptr || freq == 0ull) return;
        const UINT64 a = cpu[k * 2u], b = cpu[k * 2u + 1u];
        if (a == 0ull || b <= a) return;
        const double ms = (double)(b - a) * 1000.0 / (double)freq;
        if (ms > 100.0) return;
        sum += ms; ++n; if (ms > top) top = ms;
    }
    double mean() const { return n != 0u ? sum / (double)n : -1.0; }
    void clear() { sum = top = 0.0; n = 0u; }
    void down()
    {
        if (rb != nullptr && cpu != nullptr) rb->Unmap(0, nullptr);
        cpu = nullptr; drop(rb); drop(heap); clear();
    }
};

struct half   // one kernel on one device
{
    ID3D12RootSignature *rs = nullptr;
    ID3D12PipelineState *pso = nullptr;
    void down() { drop(pso); drop(rs); }
};

struct enc_state
{
    std::atomic<bool> up{false};
    geom g;
    half k;
    unsigned ring = 0u;
    unsigned long long slot_bytes = 0ull, bytes = 0ull, stride = 0ull;
    ID3D12CommandQueue *q = nullptr;
    ID3D12CommandAllocator *a = nullptr;
    ID3D12GraphicsCommandList *cl[MAX_RING] = {};   // prerecorded, as gpu0_stage's are
    ID3D12Fence *f = nullptr;
    ID3D12Resource *out = nullptr;                  // ring x stride, VRAM
    timing t;
    UINT64 freq = 0ull;
    unsigned long long runs = 0ull, fails = 0ull;
} e;

struct dec_state
{
    bool up = false;
    geom g;
    half k;
    unsigned long long bytes = 0ull, runs = 0ull, report_at = 1200ull;
    ID3D12Device *dev = nullptr;                    // borrowed
    ID3D12Resource *in[2] = {};                     // the packed picture in this card's own memory
    ID3D12DescriptorHeap *heap = nullptr;
    UINT inc = 0u;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    timing t;
} d;

unsigned kind_of(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:      return 0u;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:    return 1u;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM:
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:    return 2u;
    default:                                 return ~0u;
    }
}

void constants(ID3D12GraphicsCommandList *cl, const geom &g)
{
    const unsigned c[4] = { g.w, g.h, g.pitch, kind_of(g.fmt) };
    cl->SetComputeRoot32BitConstants(0, 4, c, 0);
}

// Root layout of both kernels: 4 constants, the source buffer as a root SRV, and the destination - a root UAV for the
// packer (a buffer), a one-entry table for the unpacker (a texture).
bool build(ID3D12Device *dev, bool encode, half &out, const char *side)
{
    char line[900];
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll"), d3 = GetModuleHandleW(L"d3d12.dll");
    pfn_compile compile = (dc != nullptr) ? (pfn_compile)GetProcAddress(dc, "D3DCompile") : nullptr;
    pfn_serialize serialize = (d3 != nullptr) ? (pfn_serialize)GetProcAddress(d3, "D3D12SerializeRootSignature") : nullptr;
    if (compile == nullptr || serialize == nullptr)
    {
        mgpu::diag::error("[MGPU][PK1] D3DCompile or D3D12SerializeRootSignature not available - PackColor OFF.");
        return false;
    }
    const D3D_SHADER_MACRO defs[2] = { { encode ? "ENCODE" : "DECODE", "1" }, { nullptr, nullptr } };
    ID3DBlob *cs = nullptr, *err = nullptr;
    HRESULT h = compile(kCodecHLSL, strlen(kCodecHLSL), "pack", defs, nullptr, "main", "cs_5_0", 0, 0, &cs, &err);
    if (FAILED(h) || cs == nullptr)
    {
        snprintf(line, sizeof line, "[MGPU][PK1] the %s kernel failed to compile: 0x%08X %.700s", side, (unsigned)h,
                 (err != nullptr) ? (const char *)err->GetBufferPointer() : "");
        mgpu::diag::error(line);
        drop(err); drop(cs);
        return false;
    }
    drop(err);

    D3D12_DESCRIPTOR_RANGE rng{};
    rng.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rng.NumDescriptors = 1;
    D3D12_ROOT_PARAMETER p[3] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants.Num32BitValues = 4;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    if (encode) p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    else
    {
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[2].DescriptorTable.NumDescriptorRanges = 1; p[2].DescriptorTable.pDescriptorRanges = &rng;
    }
    D3D12_ROOT_SIGNATURE_DESC rd{};
    rd.NumParameters = 3; rd.pParameters = p;
    ID3DBlob *sig = nullptr;
    h = serialize(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (SUCCEEDED(h)) h = dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&out.rs));
    if (SUCCEEDED(h))
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = out.rs;
        pd.CS.pShaderBytecode = cs->GetBufferPointer(); pd.CS.BytecodeLength = cs->GetBufferSize();
        h = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out.pso));
    }
    drop(sig); drop(err); drop(cs);
    if (FAILED(h))
    {
        snprintf(line, sizeof line, "[MGPU][PK1] the %s pipeline failed: 0x%08X - PackColor OFF.", side, (unsigned)h);
        mgpu::diag::error(line);
        out.down();
        return false;
    }
    return true;
}

HRESULT vram(ID3D12Device *dev, UINT64 bytes, bool uav, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC b{};
    b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; b.Width = bytes; b.Height = 1; b.DepthOrArraySize = 1; b.MipLevels = 1;
    b.SampleDesc.Count = 1; b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    b.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(out));
}

void move(ID3D12GraphicsCommandList *cl, ID3D12Resource *r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r; b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from; b.Transition.StateAfter = to;
    cl->ResourceBarrier(1, &b);
}
} // namespace

bool wanted()   // the residual reader's rules
{
    static const int anchor = 0;
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&anchor), &hm)) return false;
    wchar_t mod[MAX_PATH], path[MAX_PATH];
    const DWORD len = GetModuleFileNameW(hm, mod, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return false;
    wchar_t *slash = wcsrchr(mod, L'\\');
    if (slash == nullptr) return false;
    slash[1] = L'\0';
    _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%lsmgpu.ini", mod);
    FILE *f = nullptr;
    if (_wfopen_s(&f, path, L"rb") != 0 || f == nullptr) return false;
    std::vector<char> buf(mgpu::config::MAX_BYTES + 2u, '\0');
    const size_t got = fread(buf.data(), 1, mgpu::config::MAX_BYTES + 1u, f);
    fclose(f);
    if (got > mgpu::config::MAX_BYTES) return false;
    buf[got] = '\0';
    const char *v = mgpu::config::find(buf.data(), got, "PackColor");
    return v != nullptr && atoi(v) == 1;
}

bool format_ok(DXGI_FORMAT f) { return kind_of(f) != ~0u; }

unsigned long long packed_bytes(unsigned w, unsigned h)
{
    return (unsigned long long)((w + 7u) / 8u) * (unsigned long long)((h + 7u) / 8u) * 64ull;
}

// ---- the game's card ----

bool enc_arm(ID3D12Device *gdev, const geom &g, ID3D12Resource *stage, unsigned long long slot_bytes, unsigned ring)
{
    enc_release();
    char line[600];
    e.g = g; e.ring = ring; e.slot_bytes = slot_bytes;
    e.bytes = packed_bytes(g.w, g.h);
    e.stride = (e.bytes + 511ull) / 512ull * 512ull;
    if (gdev == nullptr || stage == nullptr || ring == 0u || ring > MAX_RING || g.w == 0u || g.h == 0u || !format_ok(g.fmt) ||
        g.tail_off < g.color_off || e.bytes > g.tail_off - g.color_off || g.tail_off > slot_bytes)
    {
        snprintf(line, sizeof line, "[MGPU][PK1] PackColor=1 but this picture cannot be packed (%ux%u fmt=%d) - OFF, the raw "
                 "picture is copied.", g.w, g.h, (int)g.fmt);
        mgpu::diag::warn(line);
        return false;
    }
    if (!build(gdev, true, e.k, "packing")) { enc_release(); return false; }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;   // a fraction of a millisecond the neural card is waiting for
    HRESULT h = gdev->CreateCommandQueue(&qd, IID_PPV_ARGS(&e.q));
    if (SUCCEEDED(h)) h = gdev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&e.a));
    if (SUCCEEDED(h)) h = gdev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&e.f));
    if (SUCCEEDED(h)) h = vram(gdev, e.stride * ring, true, &e.out);
    if (SUCCEEDED(h) && (!e.t.up(gdev, ring) || FAILED(e.q->GetTimestampFrequency(&e.freq)))) e.freq = 0ull;   // only the ms are lost
    for (unsigned k = 0; k < ring && SUCCEEDED(h); ++k)
    {
        h = gdev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, e.a, nullptr, IID_PPV_ARGS(&e.cl[k]));
        if (FAILED(h)) break;
        ID3D12GraphicsCommandList *const cl = e.cl[k];
        e.t.begin(cl, k);
        cl->SetComputeRootSignature(e.k.rs);
        cl->SetPipelineState(e.k.pso);
        constants(cl, g);
        // buffers: promoted from COMMON by this use, back to COMMON when the submission completes
        cl->SetComputeRootShaderResourceView(1, stage->GetGPUVirtualAddress() + (UINT64)k * slot_bytes + g.color_off);
        cl->SetComputeRootUnorderedAccessView(2, e.out->GetGPUVirtualAddress() + (UINT64)k * e.stride);
        cl->Dispatch((g.w + 7u) / 8u, (g.h + 7u) / 8u, 1u);
        e.t.end(cl, k);
        h = cl->Close();
    }
    if (FAILED(h))
    {
        snprintf(line, sizeof line, "[MGPU][PK1] the packing half failed to come up hr=0x%08X - PackColor OFF, the raw picture "
                 "is copied.", (unsigned)h);
        mgpu::diag::error(line);
        enc_release();
        return false;
    }
    snprintf(line, sizeof line, "[MGPU][PK1] PackColor=1: the picture %ux%u fmt=%d is packed on the game's card, %llu -> %llu "
             "bytes a frame, on a compute queue of ours between the staging ring and the copy queue.", g.w, g.h, (int)g.fmt,
             (unsigned long long)g.pitch * g.h, e.bytes);
    mgpu::diag::info(line);
    e.up.store(true, std::memory_order_release);
    return true;
}

bool enc_active() { return e.up.load(std::memory_order_relaxed); }

void enc_record_copy(ID3D12GraphicsCommandList *cl, unsigned k, ID3D12Resource *gxfer, ID3D12Resource *stage, unsigned long long end)
{
    if (end == 0ull) end = e.slot_bytes;
    const UINT64 off = (UINT64)k * e.slot_bytes;
    if (e.g.color_off != 0ull) cl->CopyBufferRegion(gxfer, off, stage, off, e.g.color_off);
    cl->CopyBufferRegion(gxfer, off + e.g.color_off, e.out, (UINT64)k * e.stride, e.bytes);
    if (e.g.tail_off < end)
        cl->CopyBufferRegion(gxfer, off + e.g.tail_off, stage, off + e.g.tail_off, end - e.g.tail_off);
}

ID3D12Fence *enc_run(ID3D12Fence *after, unsigned long long from, unsigned long long to)
{
    if (!enc_active() || e.q == nullptr || to < from) return nullptr;
    const unsigned long long done = (unsigned long long)e.f->GetCompletedValue();
    if (done != 0ull) e.t.sample((unsigned)((done - 1ull) % e.ring), e.freq);
    ID3D12CommandList *ls[MAX_RING];
    UINT n = 0;
    for (unsigned long long k = from; k <= to && n < MAX_RING; ++k) ls[n++] = e.cl[(unsigned)((k - 1ull) % e.ring)];
    if (FAILED(e.q->Wait(after, to))) ++e.fails;
    e.q->ExecuteCommandLists(n, ls);
    e.runs += n;
    if (FAILED(e.q->Signal(e.f, to))) { ++e.fails; return nullptr; }
    return e.f;
}

void enc_release()
{
    e.up.store(false, std::memory_order_relaxed);
    for (unsigned k = 0; k < MAX_RING; ++k) drop(e.cl[k]);
    e.t.down();
    drop(e.out); drop(e.f); drop(e.a); drop(e.q);
    e.k.down();
    e.g = geom{}; e.ring = 0u; e.slot_bytes = e.bytes = e.stride = 0ull; e.freq = 0ull; e.runs = e.fails = 0ull;
}

// ---- the neural card ----

bool dec_arm(ID3D12Device *ndev, const geom &g, DXGI_FORMAT tex_fmt)
{
    dec_release();
    if (ndev == nullptr || !format_ok(g.fmt)) return false;
    char line[400];
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{};
    fs.Format = tex_fmt;
    if (FAILED(ndev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) ||
        (fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) == 0)
    {
        snprintf(line, sizeof line, "[MGPU][PK1] the neural card cannot write DXGI %d from a shader - PackColor OFF.", (int)tex_fmt);
        mgpu::diag::warn(line);
        return false;
    }
    if (!build(ndev, false, d.k, "unpacking")) { dec_release(); return false; }
    d.g = g; d.dev = ndev; d.fmt = tex_fmt; d.bytes = packed_bytes(g.w, g.h);
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 2; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    HRESULT h = ndev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&d.heap));
    for (unsigned i = 0; i < 2u && SUCCEEDED(h); ++i) h = vram(ndev, d.bytes, false, &d.in[i]);
    if (FAILED(h))
    {
        snprintf(line, sizeof line, "[MGPU][PK1] the unpacking half failed to come up hr=0x%08X - PackColor OFF.", (unsigned)h);
        mgpu::diag::error(line);
        dec_release();
        return false;
    }
    d.inc = ndev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    (void)d.t.up(ndev, 2u);
    d.up = true;
    mgpu::diag::info("[MGPU][PK1] the neural card unpacks the picture before the neural stage reads it.");
    return true;
}

bool dec_active() { return d.up; }

void dec_bind(unsigned ii, ID3D12Resource *tex)
{
    if (!d.up || ii > 1u || tex == nullptr) return;
    D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
    u.Format = d.fmt; u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    D3D12_CPU_DESCRIPTOR_HANDLE c = d.heap->GetCPUDescriptorHandleForHeapStart();
    c.ptr += (SIZE_T)ii * d.inc;
    d.dev->CreateUnorderedAccessView(tex, nullptr, &u, c);
}

void dec_copy(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *nxfer, unsigned long long slot_off, bool same_list)
{
    cl->CopyBufferRegion(d.in[ii], 0, nxfer, slot_off + d.g.color_off, d.bytes);
    // The copy queue's submission takes the buffer back to COMMON by itself. In the list that also reads it, it has to be said.
    if (same_list) move(cl, d.in[ii], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

void dec_record(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *tex, unsigned long long f, unsigned long long ts_freq)
{
    d.t.sample(ii, ts_freq);   // the pair this half wrote last time; its list has finished, or this allocator could not be open
    move(cl, tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    d.t.begin(cl, ii);
    cl->SetDescriptorHeaps(1, &d.heap);
    cl->SetComputeRootSignature(d.k.rs);
    cl->SetPipelineState(d.k.pso);
    constants(cl, d.g);
    cl->SetComputeRootShaderResourceView(1, d.in[ii]->GetGPUVirtualAddress());
    D3D12_GPU_DESCRIPTOR_HANDLE t = d.heap->GetGPUDescriptorHandleForHeapStart();
    t.ptr += (UINT64)ii * d.inc;
    cl->SetComputeRootDescriptorTable(2, t);
    cl->Dispatch((d.g.w + 7u) / 8u, (d.g.h + 7u) / 8u, 1u);
    move(cl, tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    d.t.end(cl, ii);
    ++d.runs;
    if (f >= d.report_at)
    {
        d.report_at = f + 1200ull;
        char line[400];
        snprintf(line, sizeof line, "[MGPU][PK1] f=%llu: packed %llu, unpacked %llu, failures %llu | %llu bytes a frame instead of "
                 "%llu | GPU ms: packing %.2f mean %.2f max (game's card), unpacking %.2f mean %.2f max (neural card)", f, e.runs,
                 d.runs, e.fails, d.bytes, (unsigned long long)d.g.pitch * d.g.h, e.t.mean(), e.t.top, d.t.mean(), d.t.top);
        mgpu::diag::info(line);
        e.t.clear(); d.t.clear();
    }
}

void dec_release()
{
    d.up = false;
    d.t.down();
    drop(d.in[0]); drop(d.in[1]); drop(d.heap);
    d.k.down();
    d.g = geom{}; d.dev = nullptr; d.bytes = d.runs = 0ull; d.report_at = 1200ull; d.inc = 0u; d.fmt = DXGI_FORMAT_UNKNOWN;
}
}
