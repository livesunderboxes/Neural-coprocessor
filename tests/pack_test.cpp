// PK1: the whole colour path on one software device - staged by "the game's" list, packed on our compute queue, moved by
// the staging copy queue, copied by the neural card's copy queue, unpacked by its direct queue - with the debug layer on
// when the machine has it. Exit code 0 only when every picture comes back close enough and D3D12 has nothing to say.
//
//   cl /std:c++17 /EHsc tests\pack_test.cpp src\pack.cpp src\lanes.cpp src\gpu0_stage.cpp /link d3d12.lib dxgi.lib
//   pack_test.exe            (writes mgpu.ini beside itself)

#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/gpu0_stage.hpp"
#include "../src/pack.hpp"

namespace mgpu::diag { void info(const char *l) { printf("  info  %s\n", l); } void warn(const char *l) { printf("  warn  %s\n", l); } void error(const char *l) { printf("  ERROR %s\n", l); } }
namespace mgpu::latsplit { void sig(unsigned long long, ID3D12Fence *, ID3D12Fence *) {} }

static int g_bad = 0;
#define OK(x) do { const HRESULT h_ = (x); if (FAILED(h_)) { printf("FAILED 0x%08X line %d: %s\n", (unsigned)h_, __LINE__, #x); return false; } } while (0)
#define CHECK(x) do { if (!(x)) { printf("FAIL line %d: %s\n", __LINE__, #x); ++g_bad; } } while (0)

static void ini(const char *text)
{
    wchar_t p[MAX_PATH]; GetModuleFileNameW(nullptr, p, MAX_PATH); *(wcsrchr(p, L'\\') + 1) = 0; wcscat_s(p, L"mgpu.ini");
    FILE *f = nullptr; if (_wfopen_s(&f, p, L"wb") == 0 && f) { fputs(text, f); fclose(f); }
}
static HRESULT buffer(ID3D12Device *d, UINT64 n, D3D12_HEAP_TYPE t, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = t; D3D12_RESOURCE_DESC b{}; b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; b.Width = n; b.Height = 1; b.DepthOrArraySize = 1; b.MipLevels = 1; b.SampleDesc.Count = 1; b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &b, t == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : t == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(out));
}
static void wait(ID3D12Fence *f, UINT64 v) { if (f->GetCompletedValue() < v) { HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr); f->SetEventOnCompletion(v, e); if (WaitForSingleObject(e, 60000) != WAIT_OBJECT_0) { printf("FAIL: the fence never reached %llu\n", (unsigned long long)v); ++g_bad; } CloseHandle(e); } }

// a scene with soft shading, fine texture and some lettering; it moves with f
static void picture(std::vector<unsigned char> &out, unsigned w, unsigned h, unsigned pitch, DXGI_FORMAT fmt, unsigned f)
{
    out.assign((size_t)pitch * h, 0); srand(f + 1);
    for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x)
    {
        const double u = (x + f * 3) * .01, v = y * .013; double c[3];
        for (int i = 0; i < 3; ++i) c[i] = .42 + .2 * sin(u + i * .3) * cos(v) + .05 * sin((x + f) * .9 + i * .1) * sin(y * .7) + (rand() % 100 - 50) * .0002;
        if (y / 40 % 5 == 1 && x % 23 > 6 && (x / 3 + y / 7) % 4 == 0) c[0] = c[1] = .9, c[2] = .75;
        unsigned p; auto q = [&](int i, int m) { const double t = c[i] < 0 ? 0 : c[i] > 1 ? 1 : c[i]; return (unsigned)(t * m + .5); };
        if (fmt == DXGI_FORMAT_R10G10B10A2_UNORM) p = q(0, 1023) | q(1, 1023) << 10 | q(2, 1023) << 20 | 3u << 30;
        else if (fmt == DXGI_FORMAT_R8G8B8A8_UNORM) p = q(0, 255) | q(1, 255) << 8 | q(2, 255) << 16 | 255u << 24;
        else p = q(2, 255) | q(1, 255) << 8 | q(0, 255) << 16 | 255u << 24;
        memcpy(&out[(size_t)y * pitch + x * 4u], &p, 4);
    }
}
static double psnr(const unsigned char *a, const unsigned char *b, unsigned w, unsigned h, unsigned pitch, DXGI_FORMAT fmt, bool &alpha)
{
    double e = 0; const int bits = fmt == DXGI_FORMAT_R10G10B10A2_UNORM ? 10 : 8, m = (1 << bits) - 1; alpha = true;
    for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x) { unsigned p, q; memcpy(&p, a + (size_t)y * pitch + x * 4u, 4); memcpy(&q, b + (size_t)y * pitch + x * 4u, 4); for (int i = 0; i < 3; ++i) { const double t = (double)((int)(p >> bits * i & m) - (int)(q >> bits * i & m)); e += t * t; } if (p >> 3 * bits != q >> 3 * bits) alpha = false; }
    e /= 3. * w * h; return e == 0 ? 999. : 10 * log10((double)m * m / e);
}

static bool run(ID3D12Device *d, unsigned w, unsigned h, DXGI_FORMAT fmt, bool want_pack, unsigned frames, bool judge = false)   // judge: the last half of `extra` is a region that only some frames carry
{
    const unsigned RING = 6; const UINT64 HEAD = 512;
    ID3D12CommandQueue *gq = nullptr, *cq = nullptr, *nq = nullptr; D3D12_COMMAND_QUEUE_DESC qd{}; OK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&gq))); OK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&nq))); qd.Type = D3D12_COMMAND_LIST_TYPE_COPY; OK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq)));
    D3D12_RESOURCE_DESC td{}; td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; td.Width = w; td.Height = h; td.DepthOrArraySize = 1; td.MipLevels = 1; td.Format = fmt; td.SampleDesc.Count = 1; td.Flags = want_pack ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 raw = 0; d->GetCopyableFootprints(&td, 0, 1, 0, &fp, nullptr, nullptr, &raw);
    const UINT64 tail = (HEAD + raw + 511) / 512 * 512, extra = 4096, slot = tail + extra;   // extra: stands for depth and vectors
    ID3D12Resource *shared = nullptr, *up = nullptr, *rb = nullptr, *tail_rb = nullptr, *tex[2] = {}; OK(buffer(d, slot * RING, D3D12_HEAP_TYPE_DEFAULT, &shared)); OK(buffer(d, slot, D3D12_HEAP_TYPE_UPLOAD, &up)); OK(buffer(d, raw + 1024, D3D12_HEAP_TYPE_READBACK, &rb)); OK(buffer(d, slot, D3D12_HEAP_TYPE_READBACK, &tail_rb));
    ID3D12Fence *gf = nullptr, *cf = nullptr, *nf = nullptr; OK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gf))); OK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&cf))); OK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&nf)));
    mgpu::pack::geom g; g.w = w; g.h = h; g.pitch = fp.Footprint.RowPitch; g.fmt = fmt; g.color_off = HEAD; g.tail_off = tail;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(mgpu::stage::arm(d, gq, shared, slot * RING, slot, RING, mgpu::pack::wanted() ? &g : nullptr, nullptr, judge ? tail + extra / 2 : 0)); CHECK(mgpu::pack::enc_active() == want_pack);
    if (want_pack) CHECK(mgpu::pack::dec_arm(d, g, fmt));
    printf("%ux%u fmt=%d pack=%d: arm took %.0f ms\n", w, h, (int)fmt, want_pack, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT; for (unsigned i = 0; i < 2; ++i) { OK(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&tex[i]))); mgpu::pack::dec_bind(i, tex[i]); }
    ID3D12CommandAllocator *ga = nullptr, *ca = nullptr, *na = nullptr; ID3D12GraphicsCommandList *gl = nullptr, *cl = nullptr, *nl = nullptr;
    OK(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ga))); OK(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&ca))); OK(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&na)));
    OK(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ga, nullptr, IID_PPV_ARGS(&gl))); OK(gl->Close()); OK(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, ca, nullptr, IID_PPV_ARGS(&cl))); OK(cl->Close()); OK(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, na, nullptr, IID_PPV_ARGS(&nl))); OK(nl->Close());
    UINT64 freq = 0; nq->GetTimestampFrequency(&freq); std::vector<unsigned char> src; unsigned char *u = nullptr; OK(up->Map(0, nullptr, (void **)&u));
    for (unsigned f = 1; f <= frames; ++f)
    {
        const unsigned k = (f - 1) % RING, ii = f & 1; const UINT64 off = (UINT64)k * slot; const bool same_list = f % 4 == 3;   // now and then the inline path
        picture(src, w, h, fp.Footprint.RowPitch, fmt, f); memset(u, (int)f, HEAD); memcpy(u + HEAD, src.data(), (size_t)raw < src.size() ? (size_t)raw : src.size()); memset(u + tail, 200 - (int)f, extra);
        OK(ga->Reset()); OK(gl->Reset(ga, nullptr)); gl->CopyBufferRegion(mgpu::stage::dst(shared), off, up, 0, slot); OK(gl->Close()); ID3D12CommandList *l = gl; gq->ExecuteCommandLists(1, &l);
        const bool whole = !judge || f % 3 == 0; CHECK(mgpu::stage::signal(gq, gf, f, whole));
        OK(ca->Reset()); OK(cl->Reset(ca, nullptr)); D3D12_TEXTURE_COPY_LOCATION a{}, b{}; a.pResource = shared; a.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; a.PlacedFootprint = fp; a.PlacedFootprint.Offset = off + HEAD; b.pResource = tex[ii]; b.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        if (!same_list || !want_pack) { if (want_pack) mgpu::pack::dec_copy(cl, ii, shared, off, false); else cl->CopyTextureRegion(&b, 0, 0, 0, &a, nullptr); }
        OK(cl->Close()); OK(cq->Wait(gf, f)); l = cl; cq->ExecuteCommandLists(1, &l); OK(cq->Signal(cf, f));
        OK(na->Reset()); OK(nl->Reset(na, nullptr)); if (same_list && want_pack) mgpu::pack::dec_copy(nl, ii, shared, off, true);
        D3D12_RESOURCE_BARRIER t{}; t.Transition.pResource = tex[ii]; t.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES; t.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        if (want_pack) { mgpu::pack::dec_record(nl, ii, tex[ii], f == frames ? 1200 : f, freq); t.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; }
        t.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE; nl->ResourceBarrier(1, &t);
        a.pResource = tex[ii]; a.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; a.SubresourceIndex = 0; b.pResource = rb; b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; b.PlacedFootprint = fp; nl->CopyTextureRegion(&b, 0, 0, 0, &a, nullptr);
        t.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; t.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON; nl->ResourceBarrier(1, &t);
        nl->CopyBufferRegion(tail_rb, 0, shared, off, slot); OK(nl->Close()); OK(nq->Wait(cf, f)); l = nl; nq->ExecuteCommandLists(1, &l); OK(nq->Signal(nf, f)); wait(nf, f);
        unsigned char *p = nullptr, *q = nullptr; bool alpha = false; OK(rb->Map(0, nullptr, (void **)&p)); OK(tail_rb->Map(0, nullptr, (void **)&q)); const double db = psnr(src.data(), p, w, h, fp.Footprint.RowPitch, fmt, alpha);
        CHECK(alpha); CHECK(q[0] == (unsigned char)f && q[HEAD - 1] == (unsigned char)f && q[tail] == (unsigned char)(200 - f) && q[tail + extra / 2 - 1] == (unsigned char)(200 - f)); CHECK((q[slot - 1] == (unsigned char)(200 - f)) == whole);   // seal, depth and vectors untouched
        if (want_pack) CHECK(db > 42.); else CHECK(db == 999.); if (f <= 2 || f == frames) printf("  frame %u%s: PSNR %.1f dB\n", f, same_list ? " (inline)" : "", db);
        D3D12_RANGE none{}; rb->Unmap(0, &none); tail_rb->Unmap(0, &none);
    }
    up->Unmap(0, nullptr); mgpu::stage::release(); mgpu::pack::dec_release(); CHECK(!mgpu::pack::enc_active() && !mgpu::pack::dec_active());
    for (IUnknown *x : { (IUnknown *)gl, (IUnknown *)cl, (IUnknown *)nl, (IUnknown *)ga, (IUnknown *)ca, (IUnknown *)na, (IUnknown *)tex[0], (IUnknown *)tex[1], (IUnknown *)shared, (IUnknown *)up, (IUnknown *)rb, (IUnknown *)tail_rb, (IUnknown *)gf, (IUnknown *)cf, (IUnknown *)nf, (IUnknown *)gq, (IUnknown *)cq, (IUnknown *)nq }) if (x) x->Release();
    return true;
}

int main()
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    ID3D12Debug *dbg = nullptr; const bool layer = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg))) && dbg; if (layer) dbg->EnableDebugLayer(); printf("debug layer: %s\n", layer ? "on" : "NOT AVAILABLE on this machine");
    IDXGIFactory4 *fac = nullptr; IDXGIAdapter *warp = nullptr; ID3D12Device *d = nullptr; if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) || FAILED(fac->EnumWarpAdapter(IID_PPV_ARGS(&warp))) || FAILED(D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) { printf("no software device\n"); return 2; }
    ID3D12InfoQueue *iq = nullptr; if (layer) d->QueryInterface(IID_PPV_ARGS(&iq));
    ini("StageCopy=1\r\nPackColor=1\r\n");
    CHECK(run(d, 1280, 536, DXGI_FORMAT_R10G10B10A2_UNORM, true, 14)); CHECK(run(d, 1001, 563, DXGI_FORMAT_R8G8B8A8_UNORM, true, 5)); CHECK(run(d, 640, 360, DXGI_FORMAT_B8G8R8A8_UNORM, true, 5)); CHECK(run(d, 3840, 1600, DXGI_FORMAT_R10G10B10A2_UNORM, true, 3));
    ini("StageCopy=1\r\nPackColor=0\r\n"); CHECK(run(d, 1280, 536, DXGI_FORMAT_R10G10B10A2_UNORM, false, 8)); CHECK(run(d, 640, 360, DXGI_FORMAT_R8G8B8A8_UNORM, false, 14, true)); ini("StageCopy=1\r\nPackColor=1\r\n"); CHECK(run(d, 640, 360, DXGI_FORMAT_R8G8B8A8_UNORM, true, 14, true));
    if (iq != nullptr)
    {
        const UINT64 n = iq->GetNumStoredMessages(); unsigned shown = 0, bad = 0;
        for (UINT64 i = 0; i < n; ++i) { SIZE_T z = 0; iq->GetMessage(i, nullptr, &z); std::vector<char> m(z); auto *p = (D3D12_MESSAGE *)m.data(); if (FAILED(iq->GetMessage(i, p, &z))) continue; if (p->Severity > D3D12_MESSAGE_SEVERITY_WARNING) continue; ++bad; if (shown++ < 25) printf("D3D12 says (%d): %s\n", (int)p->Severity, p->pDescription); }
        printf("D3D12 debug layer: %u error(s) or warning(s)\n", bad); if (bad) ++g_bad;
    }
    printf(g_bad ? "RESULT: %d problem(s)\n" : "RESULT: all good\n", g_bad); return g_bad ? 1 : 0;
}
