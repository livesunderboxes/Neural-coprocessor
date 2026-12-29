// MGPU Bridge - PK5 PackLanes. See lanes.hpp for what it is for and the contract it keeps, and lane_codec.hpp for the format.
// No gpu1_context type in here: D3D12 objects and plain values are handed in.

#include "lanes.hpp"
#include "lane_codec.hpp"

#include <d3dcompiler.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <vector>

#include "diag.hpp"
#include "mgpu_ini_parser.hpp"

namespace mgpu::lanes
{
namespace
{
const unsigned MAX_RING = 16u;
const unsigned HEAD_WORDS = 4u, TILE_WORDS = 17u, LEVELS = 16u;   // lane_codec.hpp
enum pass { MEASURE, PLAN, WRITE, DECODE, PASSES };
const char *const kPass[PASSES] = { "MEASURE", "PLAN", "WRITE", "DECODE" };

typedef HRESULT (WINAPI *pfn_compile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *, LPCSTR, LPCSTR,
                                      UINT, UINT, ID3DBlob **, ID3DBlob **);
typedef HRESULT (WINAPI *pfn_serialize)(const D3D12_ROOT_SIGNATURE_DESC *, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob **, ID3DBlob **);

template <class T> void drop(T *&p) { if (p != nullptr) { p->Release(); p = nullptr; } }

HRESULT buffer(ID3D12Device *dev, UINT64 bytes, D3D12_HEAP_TYPE type, bool uav, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = type;
    D3D12_RESOURCE_DESC b{};
    b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; b.Width = bytes; b.Height = 1; b.DepthOrArraySize = 1; b.MipLevels = 1;
    b.SampleDesc.Count = 1; b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    b.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &b, type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST
                                        : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(out));
}

struct readback   // a mapped readback buffer
{
    ID3D12Resource *r = nullptr;
    const void *cpu = nullptr;
    bool up(ID3D12Device *dev, UINT64 bytes)
    {
        void *p = nullptr;
        if (FAILED(buffer(dev, bytes, D3D12_HEAP_TYPE_READBACK, false, &r)) || FAILED(r->Map(0, nullptr, &p)) || p == nullptr) { down(); return false; }
        memset(p, 0, (size_t)bytes);
        cpu = p;
        return true;
    }
    void down() { if (r != nullptr && cpu != nullptr) r->Unmap(0, nullptr); cpu = nullptr; drop(r); }
};

struct timing   // two timestamps per slot, read when the slot comes round again
{
    ID3D12QueryHeap *heap = nullptr;
    readback rb;
    double sum = 0.0, top = 0.0;
    unsigned n = 0u;

    bool up(ID3D12Device *dev, unsigned slots)
    {
        D3D12_QUERY_HEAP_DESC q{};
        q.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; q.Count = slots * 2u;
        if (FAILED(dev->CreateQueryHeap(&q, IID_PPV_ARGS(&heap))) || !rb.up(dev, (UINT64)slots * 16ull)) { down(); return false; }
        return true;
    }
    void begin(ID3D12GraphicsCommandList *cl, unsigned k) { if (heap != nullptr) cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, k * 2u); }
    void end(ID3D12GraphicsCommandList *cl, unsigned k)
    {
        if (heap == nullptr) return;
        cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
        cl->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, k * 2u, 2, rb.r, (UINT64)k * 16ull);
    }
    void sample(unsigned k, unsigned long long freq)
    {
        if (rb.cpu == nullptr || freq == 0ull) return;
        const UINT64 *t = (const UINT64 *)rb.cpu + k * 2u;
        const UINT64 a = t[0], b = t[1];
        if (a == 0ull || b <= a) return;
        const double ms = (double)(b - a) * 1000.0 / (double)freq;
        if (ms > 100.0) return;
        sum += ms; ++n; if (ms > top) top = ms;
    }
    double mean() const { return n != 0u ? sum / (double)n : -1.0; }
    void clear() { sum = top = 0.0; n = 0u; }
    void down() { rb.down(); drop(heap); clear(); }
};

struct layout   // what the kernels are told, in the order of their constant buffer
{
    unsigned w = 0, h = 0, dpitch = 0, mpitch = 0, room = 0, flags = 0, tiles = 0, tiles_x = 0;
    unsigned tiles_y() const { return tiles_x != 0u ? tiles / tiles_x : 0u; }
};

unsigned long long total_words(unsigned w, unsigned h) { return packed_bytes(w, h) / 4ull; }

layout layout_of(const geom &g)
{
    layout l;
    l.w = g.w; l.h = g.h; l.dpitch = g.depth_pitch; l.mpitch = g.mvec_pitch;
    l.tiles_x = (g.w + 63u) / 64u; l.tiles = l.tiles_x * ((g.h + 63u) / 64u);
    l.room = (unsigned)(total_words(g.w, g.h) - HEAD_WORDS - (unsigned long long)l.tiles * TILE_WORDS);
    l.flags = g.away ? 1u : 0u;
    return l;
}

struct enc_state
{
    std::atomic<bool> up{false};
    geom g;
    ID3D12RootSignature *rs = nullptr;
    ID3D12PipelineState *pso[3] = {};
    unsigned ring = 0u;
    unsigned long long slot_bytes = 0ull, bytes = 0ull, stride = 0ull;
    ID3D12CommandQueue *q = nullptr;
    ID3D12CommandAllocator *a = nullptr;
    ID3D12GraphicsCommandList *cl[MAX_RING] = {};   // prerecorded, as gpu0_stage's are
    ID3D12Fence *f = nullptr;
    ID3D12Resource *out = nullptr;                  // ring x stride, VRAM
    ID3D12Resource *tmp = nullptr;                  // the measuring pass's sizes; one, the lists run one after the other
    timing t;
    UINT64 freq = 0ull;
    unsigned long long runs = 0ull, fails = 0ull;
} e;

struct dec_state
{
    bool up = false;
    geom g;
    ID3D12RootSignature *rs = nullptr;
    ID3D12PipelineState *pso = nullptr;
    unsigned long long bytes = 0ull, runs = 0ull, report_at = 1200ull;
    ID3D12Device *dev = nullptr;                    // borrowed
    ID3D12Resource *in[2] = {};                     // the packed frame in this card's own memory
    ID3D12DescriptorHeap *heap = nullptr;
    UINT inc = 0u;
    timing t;
    readback head;                                  // the first words of each half's last frame: level, words used
    unsigned level_n[LEVELS] = {};
    double fill = 0.0; unsigned fill_n = 0u;
} d;

// The compiled kernels are kept for the life of the process: a re-arm (another resolution) does not compile again.
ID3DBlob *kernel(pass p)
{
    static ID3DBlob *kept[PASSES] = {};
    if (kept[p] != nullptr) return kept[p];
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    pfn_compile compile = (dc != nullptr) ? (pfn_compile)GetProcAddress(dc, "D3DCompile") : nullptr;
    if (compile == nullptr) { mgpu::diag::error("[MGPU][PK5] D3DCompile not available - PackLanes OFF."); return nullptr; }
    const D3D_SHADER_MACRO defs[2] = { { kPass[p], "1" }, { nullptr, nullptr } };
    ID3DBlob *cs = nullptr, *err = nullptr;
    const HRESULT h = compile(kLaneHLSL, strlen(kLaneHLSL), "lanes", defs, nullptr, "main", "cs_5_0", 0, 0, &cs, &err);
    if (FAILED(h) || cs == nullptr)
    {
        char line[900];
        snprintf(line, sizeof line, "[MGPU][PK5] the %s kernel failed to compile: 0x%08X %.700s", kPass[p], (unsigned)h,
                 (err != nullptr) ? (const char *)err->GetBufferPointer() : "");
        mgpu::diag::error(line);
        drop(cs);
    }
    drop(err);
    return kept[p] = cs;
}

// Root layout: 8 constants; the packer has two buffers in and two out as root views, the unpacker one in and a table of two textures.
HRESULT root(ID3D12Device *dev, bool encode, ID3D12RootSignature **out)
{
    HMODULE d3 = GetModuleHandleW(L"d3d12.dll");
    pfn_serialize serialize = (d3 != nullptr) ? (pfn_serialize)GetProcAddress(d3, "D3D12SerializeRootSignature") : nullptr;
    if (serialize == nullptr) return E_NOINTERFACE;
    D3D12_DESCRIPTOR_RANGE rng{};
    rng.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rng.NumDescriptors = 2;
    D3D12_ROOT_PARAMETER p[5] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants.Num32BitValues = 8;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    if (encode)
    {
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[2].Descriptor.ShaderRegister = 1;
        p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[4].Descriptor.ShaderRegister = 1;
    }
    else
    {
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[2].DescriptorTable.NumDescriptorRanges = 1; p[2].DescriptorTable.pDescriptorRanges = &rng;
    }
    D3D12_ROOT_SIGNATURE_DESC rd{};
    rd.NumParameters = encode ? 5u : 3u; rd.pParameters = p;
    ID3DBlob *sig = nullptr, *err = nullptr;
    HRESULT h = serialize(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (SUCCEEDED(h)) h = dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(out));
    drop(sig); drop(err);
    return h;
}

HRESULT pipeline(ID3D12Device *dev, ID3D12RootSignature *rs, pass p, ID3D12PipelineState **out)
{
    ID3DBlob *cs = kernel(p);
    if (cs == nullptr) return E_FAIL;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rs;
    pd.CS.pShaderBytecode = cs->GetBufferPointer(); pd.CS.BytecodeLength = cs->GetBufferSize();
    return dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(out));
}

void move(ID3D12GraphicsCommandList *cl, ID3D12Resource *r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r; b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from; b.Transition.StateAfter = to;
    cl->ResourceBarrier(1, &b);
}

void settle(ID3D12GraphicsCommandList *cl)   // what one pass wrote, the next one reads
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    cl->ResourceBarrier(1, &b);
}

// What the header of a half's last frame says. Its copy has finished: the caller could not be recording this half otherwise.
void note_head(unsigned ii)
{
    if (d.head.cpu == nullptr) return;
    const unsigned *v = (const unsigned *)d.head.cpu + ii * 4u;
    const unsigned level = v[0], used = v[1];
    if (used == 0u || level >= LEVELS) return;
    ++d.level_n[level];
    d.fill += (double)used / (double)layout_of(d.g).room; ++d.fill_n;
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
    const char *v = mgpu::config::find(buf.data(), got, "PackLanes");
    return v != nullptr && atoi(v) == 1;
}

unsigned long long packed_bytes(unsigned w, unsigned h)   // 512 bytes a block of raw depth and vectors, 128 packed
{
    return (unsigned long long)((w + 7u) / 8u) * (unsigned long long)((h + 7u) / 8u) * 128ull;
}

bool fits(const geom &g)
{
    if (g.w < 256u || g.h < 128u || g.w > 16384u || g.h > 16384u) return false;
    if (g.depth_fmt != DXGI_FORMAT_R32_FLOAT || g.mvec_fmt != DXGI_FORMAT_R16G16_FLOAT) return false;
    if (g.depth_pitch < g.w * 4u || g.mvec_pitch < g.w * 4u) return false;
    if (g.mvec_off < g.depth_off + (unsigned long long)g.depth_pitch * (g.h - 1u) + g.w * 4ull) return false;
    if (g.end < g.mvec_off + (unsigned long long)g.mvec_pitch * (g.h - 1u) + g.w * 4ull) return false;
    // every block needs three words at the coarsest level; with this much room for them a frame always fits
    return total_words(g.w, g.h) > HEAD_WORDS + (unsigned long long)((g.w + 63u) / 64u) * ((g.h + 63u) / 64u) * TILE_WORDS
                                   + (unsigned long long)((g.w + 7u) / 8u) * ((g.h + 7u) / 8u) * 8ull;
}

// ---- the game's card ----

bool enc_arm(ID3D12Device *gdev, const geom &g, ID3D12Resource *stage, unsigned long long slot_bytes, unsigned ring)
{
    enc_release();
    char line[700];
    e.g = g; e.ring = ring; e.slot_bytes = slot_bytes;
    e.bytes = packed_bytes(g.w, g.h);
    e.stride = (e.bytes + 511ull) / 512ull * 512ull;
    if (gdev == nullptr || stage == nullptr || ring == 0u || ring > MAX_RING || !fits(g) || g.end > slot_bytes)
    {
        snprintf(line, sizeof line, "[MGPU][PK5] PackLanes=1 but this depth and these vectors cannot be packed (%ux%u, depth fmt=%d, vectors "
                 "fmt=%d) - OFF, they are copied as they are.", g.w, g.h, (int)g.depth_fmt, (int)g.mvec_fmt);
        mgpu::diag::warn(line);
        return false;
    }
    const layout l = layout_of(g);
    HRESULT h = root(gdev, true, &e.rs);
    for (int p = MEASURE; p <= WRITE && SUCCEEDED(h); ++p) h = pipeline(gdev, e.rs, (pass)p, &e.pso[p]);
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;   // a fraction of a millisecond the neural card is waiting for
    if (SUCCEEDED(h)) h = gdev->CreateCommandQueue(&qd, IID_PPV_ARGS(&e.q));
    if (SUCCEEDED(h)) h = gdev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&e.a));
    if (SUCCEEDED(h)) h = gdev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&e.f));
    if (SUCCEEDED(h)) h = buffer(gdev, e.stride * ring, D3D12_HEAP_TYPE_DEFAULT, true, &e.out);
    if (SUCCEEDED(h)) h = buffer(gdev, (UINT64)l.tiles * (1024ull + 64ull), D3D12_HEAP_TYPE_DEFAULT, true, &e.tmp);
    if (SUCCEEDED(h) && (!e.t.up(gdev, ring) || FAILED(e.q->GetTimestampFrequency(&e.freq)))) e.freq = 0ull;   // only the ms are lost
    for (unsigned k = 0; k < ring && SUCCEEDED(h); ++k)
    {
        h = gdev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, e.a, nullptr, IID_PPV_ARGS(&e.cl[k]));
        if (FAILED(h)) break;
        ID3D12GraphicsCommandList *const cl = e.cl[k];
        const D3D12_GPU_VIRTUAL_ADDRESS slot = stage->GetGPUVirtualAddress() + (UINT64)k * slot_bytes;
        settle(cl);   // a catch-up runs several of these in one submission, and they share tmp
        e.t.begin(cl, k);
        cl->SetComputeRootSignature(e.rs);
        cl->SetComputeRoot32BitConstants(0, 8, &l, 0);
        // buffers: promoted from COMMON by this use, back to COMMON when the submission completes
        cl->SetComputeRootShaderResourceView(1, slot + g.depth_off);
        cl->SetComputeRootShaderResourceView(2, slot + g.mvec_off);
        cl->SetComputeRootUnorderedAccessView(3, e.out->GetGPUVirtualAddress() + (UINT64)k * e.stride);
        cl->SetComputeRootUnorderedAccessView(4, e.tmp->GetGPUVirtualAddress());
        cl->SetPipelineState(e.pso[MEASURE]);
        cl->Dispatch(l.tiles_x, l.tiles_y(), 1u);
        settle(cl);
        cl->SetPipelineState(e.pso[PLAN]);
        cl->Dispatch(1u, 1u, 1u);
        settle(cl);
        cl->SetPipelineState(e.pso[WRITE]);
        cl->Dispatch(l.tiles_x, l.tiles_y(), 1u);
        e.t.end(cl, k);
        h = cl->Close();
    }
    if (FAILED(h))
    {
        snprintf(line, sizeof line, "[MGPU][PK5] the packing half failed to come up hr=0x%08X - PackLanes OFF, depth and vectors are copied "
                 "as they are.", (unsigned)h);
        mgpu::diag::error(line);
        enc_release();
        return false;
    }
    snprintf(line, sizeof line, "[MGPU][PK5] PackLanes=1: depth and vectors, %ux%u, are packed on the game's card, %llu -> %llu bytes a frame%s.",
             g.w, g.h, ((unsigned long long)g.depth_pitch + g.mvec_pitch) * g.h, e.bytes, g.away ? " (depth grows with distance)" : "");
    mgpu::diag::info(line);
    e.up.store(true, std::memory_order_release);
    return true;
}

bool enc_active() { return e.up.load(std::memory_order_relaxed); }
unsigned long long enc_from() { return e.g.depth_off; }

void enc_record_copy(ID3D12GraphicsCommandList *cl, unsigned k, ID3D12Resource *gxfer)
{
    cl->CopyBufferRegion(gxfer, (UINT64)k * e.slot_bytes + e.g.depth_off, e.out, (UINT64)k * e.stride, e.bytes);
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
    drop(e.tmp); drop(e.out); drop(e.f); drop(e.a); drop(e.q);
    for (auto &p : e.pso) drop(p);
    drop(e.rs);
    e.g = geom{}; e.ring = 0u; e.slot_bytes = e.bytes = e.stride = 0ull; e.freq = 0ull; e.runs = e.fails = 0ull;
}

// ---- the neural card ----

bool dec_arm(ID3D12Device *ndev, const geom &g)
{
    dec_release();
    if (ndev == nullptr || !fits(g)) return false;
    d.g = g; d.dev = ndev; d.bytes = packed_bytes(g.w, g.h);
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 4; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    HRESULT h = root(ndev, false, &d.rs);
    if (SUCCEEDED(h)) h = pipeline(ndev, d.rs, DECODE, &d.pso);
    if (SUCCEEDED(h)) h = ndev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&d.heap));
    for (unsigned i = 0; i < 2u && SUCCEEDED(h); ++i) h = buffer(ndev, d.bytes, D3D12_HEAP_TYPE_DEFAULT, false, &d.in[i]);
    if (FAILED(h))
    {
        char line[300];
        snprintf(line, sizeof line, "[MGPU][PK5] the unpacking half failed to come up hr=0x%08X - PackLanes OFF.", (unsigned)h);
        mgpu::diag::error(line);
        dec_release();
        return false;
    }
    d.inc = ndev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    (void)d.t.up(ndev, 2u);
    (void)d.head.up(ndev, 32u);
    d.up = true;
    mgpu::diag::info("[MGPU][PK5] the neural card unpacks depth and vectors before the neural stage reads them.");
    return true;
}

bool dec_active() { return d.up; }

void dec_bind(unsigned ii, ID3D12Resource *depth, ID3D12Resource *mvec)
{
    if (!d.up || ii > 1u || depth == nullptr || mvec == nullptr) return;
    D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
    u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    D3D12_CPU_DESCRIPTOR_HANDLE c = d.heap->GetCPUDescriptorHandleForHeapStart();
    c.ptr += (SIZE_T)ii * 2u * d.inc;
    u.Format = d.g.depth_fmt; d.dev->CreateUnorderedAccessView(depth, nullptr, &u, c);
    c.ptr += d.inc;
    u.Format = d.g.mvec_fmt;  d.dev->CreateUnorderedAccessView(mvec, nullptr, &u, c);
}

void dec_copy(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *nxfer, unsigned long long slot_off, bool same_list)
{
    note_head(ii);
    cl->CopyBufferRegion(d.in[ii], 0, nxfer, slot_off + d.g.depth_off, d.bytes);
    if (d.head.r != nullptr) cl->CopyBufferRegion(d.head.r, ii * 16u, nxfer, slot_off + d.g.depth_off, 16);
    // The copy queue's submission takes the buffer back to COMMON by itself. In the list that also reads it, it has to be said.
    if (same_list) move(cl, d.in[ii], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

void dec_record(ID3D12GraphicsCommandList *cl, unsigned ii, ID3D12Resource *depth, ID3D12Resource *mvec, unsigned long long f, unsigned long long ts_freq)
{
    if (depth == nullptr && mvec == nullptr) return;
    d.t.sample(ii, ts_freq);   // the pair this half wrote last time; its list has finished, or this allocator could not be open
    ID3D12Resource *const out[2] = { depth, mvec };
    for (ID3D12Resource *r : out) if (r != nullptr) move(cl, r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    d.t.begin(cl, ii);
    layout l = layout_of(d.g);
    l.flags |= (depth != nullptr ? 2u : 0u) | (mvec != nullptr ? 4u : 0u);
    cl->SetDescriptorHeaps(1, &d.heap);
    cl->SetComputeRootSignature(d.rs);
    cl->SetPipelineState(d.pso);
    cl->SetComputeRoot32BitConstants(0, 8, &l, 0);
    cl->SetComputeRootShaderResourceView(1, d.in[ii]->GetGPUVirtualAddress());
    D3D12_GPU_DESCRIPTOR_HANDLE t = d.heap->GetGPUDescriptorHandleForHeapStart();
    t.ptr += (UINT64)ii * 2u * d.inc;
    cl->SetComputeRootDescriptorTable(2, t);
    cl->Dispatch(l.tiles_x, l.tiles_y(), 1u);
    for (ID3D12Resource *r : out) if (r != nullptr) move(cl, r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    d.t.end(cl, ii);
    ++d.runs;
    if (f < d.report_at) return;
    d.report_at = f + 1200ull;
    unsigned n = 0u, worst = 0u, usual = 0u;
    for (unsigned k = 0; k < LEVELS; ++k) { n += d.level_n[k]; if (d.level_n[k] != 0u) worst = k; if (d.level_n[k] > d.level_n[usual]) usual = k; }
    char line[700];
    snprintf(line, sizeof line, "[MGPU][PK5] f=%llu: packed %llu, unpacked %llu, failures %llu | %llu bytes a frame instead of %llu | GPU ms: "
             "packing %.2f mean %.2f max (game's card), unpacking %.2f mean %.2f max (neural card) | motion step %.5f px in most of %u "
             "frames, %.5f px in the hardest (%u) | room used %.0f%%", f, e.runs, d.runs, e.fails, d.bytes,
             ((unsigned long long)d.g.depth_pitch + d.g.mvec_pitch) * d.g.h, e.t.mean(), e.t.top, d.t.mean(), d.t.top,
             std::ldexp(1.0, (int)usual - 10), n, std::ldexp(1.0, (int)worst - 10), d.level_n[worst], d.fill_n != 0u ? 100.0 * d.fill / d.fill_n : 0.0);
    mgpu::diag::info(line);
    e.t.clear(); d.t.clear(); d.fill = 0.0; d.fill_n = 0u;
    for (unsigned &k : d.level_n) k = 0u;
}

void dec_release()
{
    d.up = false;
    d.t.down(); d.head.down();
    drop(d.in[0]); drop(d.in[1]); drop(d.heap); drop(d.pso); drop(d.rs);
    d.g = geom{}; d.dev = nullptr; d.bytes = d.runs = 0ull; d.report_at = 1200ull; d.inc = 0u; d.fill = 0.0; d.fill_n = 0u;
    for (unsigned &k : d.level_n) k = 0u;
}
}
