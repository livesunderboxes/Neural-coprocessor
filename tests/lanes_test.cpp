// PK5: the whole depth and vector path on one software device - staged by "the game's" list, packed on our compute queue, moved
// by the staging copy queue, copied by the neural card's copy queue, unpacked by its direct queue - with and without the
// picture's packing beside it, with the debug layer on when the machine has it. Exit code 0 only when every value comes back
// within what the frame's own header promises and D3D12 has nothing to say.
//
//   cl /std:c++17 /EHsc /DNOMINMAX /I src tests\lanes_test.cpp src\lanes.cpp src\pack.cpp src\gpu0_stage.cpp /link d3d12.lib dxgi.lib
//   lanes_test.exe            (writes mgpu.ini beside itself)

#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/gpu0_stage.hpp"
#include "../src/lanes.hpp"
#include "../src/pack.hpp"

static bool g_said = false;   // a report line has come
namespace mgpu::diag { void info(const char *l) { printf("  info  %s\n", l); if (strstr(l, "[PK5] f=") != nullptr) g_said = true; } void warn(const char *l) { printf("  warn  %s\n", l); } void error(const char *l) { printf("  ERROR %s\n", l); } }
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
static void wait(ID3D12Fence *f, UINT64 v) { if (f->GetCompletedValue() < v) { HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr); f->SetEventOnCompletion(v, e); if (WaitForSingleObject(e, 120000) != WAIT_OBJECT_0) { printf("FAIL: the fence never reached %llu\n", (unsigned long long)v); ++g_bad; } CloseHandle(e); } }
static unsigned half_of(float v) { unsigned u; memcpy(&u, &v, 4); const int e = (int)((u >> 23) & 255) - 112; if (e <= 0) return (u >> 16) & 0x8000; return ((u >> 16) & 0x8000) | (unsigned)(e > 30 ? 30 : e) << 10 | ((u >> 13) & 1023); }
static float of_half(unsigned h) { const float s = h & 0x8000 ? -1.f : 1.f; const int e = (h >> 10) & 31; const float m = (float)(h & 1023); return e == 0 ? s * ldexpf(m, -24) : e == 31 ? s * INFINITY : s * ldexpf(1024.f + m, e - 25); }

enum kind { STREET, AWAY, BROKEN, NOISE, METERS };   // reversed depth | depth growing with distance | NaN and infinity here and there | nothing to predict | a title that hands over plain distance
// a floor going to the horizon, a sky, posts and leaves in front, a camera that turns and walks: what the neural stage is really handed
static void scene(std::vector<unsigned> &depth, std::vector<unsigned> &mvec, unsigned w, unsigned h, kind k, unsigned f)
{
    depth.resize((size_t)w * h); mvec.resize((size_t)w * h); srand(f * 7 + 1); const float turn = 40.f * sinf(f * .7f);
    for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x)
    {
        const float hy = (float)y / h - .4f; float inv = hy > 0 ? hy * .7f : 0.f;                                            // 1 / distance: a plane on screen
        if (hy <= 0 && (x / 90 + f) % 4 == 1 && hy > -.25f) inv = .02f + .00002f * (x % 90);                                 // houses
        if ((x + f * 5) % 211 < 6) inv = .25f;                                                                              // posts
        if ((x / 200) % 3 == 1 && y < h / 2 && rand() % 3 == 0) inv = .1f + .01f * (rand() % 8);                            // leaves
        const float cx = (float)x - w * .5f, cy = (float)y - h * .5f; float u = turn + inv * (30.f + .05f * cx) + .002f * cx, v = 3.f + inv * .05f * cy;
        if (x > w / 2 && x < w / 2 + 160 && y > h / 3 && y < h * 4 / 5) { inv = .4f + .0003f * (x % 160) + .0001f * y; u = -8.f + .03f * (y % 97); v = 2.f * sinf(y * .02f); }   // someone walking
        float z = inv * .1f; if (k == NOISE) { z = rand() / (float)RAND_MAX; u = rand() % 200 - 100.f; v = rand() % 200 - 100.f; } if (k == AWAY) z = 1.f - z; if (k == METERS) z = inv > 2e-4f ? 1.f / inv : 5000.f;
        unsigned dz; memcpy(&dz, &z, 4); unsigned m = half_of(u) | half_of(v) << 16; if (k == BROKEN && rand() % 40 == 0) { dz = rand() % 2 ? 0x7FC00000u : 0xBF800000u; m = rand() % 2 ? 0x7E007C00u : 0xFC00FFFFu; }
        depth[(size_t)y * w + x] = dz; mvec[(size_t)y * w + x] = m;
    }
}

static bool run(ID3D12Device *d, unsigned w, unsigned h, kind kd, bool with_picture, unsigned frames, bool judge = false)   // judge: the slot has a second copy of the vectors, as MVecBarrierSource=2 makes it
{
    const unsigned RING = 6; const UINT64 HEAD = 512; const char *const names[] = { "street", "depth grows", "broken values", "noise", "distance in meters" };
    ID3D12CommandQueue *gq = nullptr, *cq = nullptr, *nq = nullptr; D3D12_COMMAND_QUEUE_DESC qd{}; OK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&gq))); OK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&nq))); qd.Type = D3D12_COMMAND_LIST_TYPE_COPY; OK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq)));
    D3D12_RESOURCE_DESC td{}; td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; td.Width = w; td.Height = h; td.DepthOrArraySize = 1; td.MipLevels = 1; td.SampleDesc.Count = 1; td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const DXGI_FORMAT fm[2] = { DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT }; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 raw = 0; td.Format = fm[0]; d->GetCopyableFootprints(&td, 0, 1, 0, &fp, nullptr, nullptr, &raw); const unsigned pitch = fp.Footprint.RowPitch;
    auto up512 = [](UINT64 v) { return (v + 511) / 512 * 512; }; const unsigned pw = 640, ph = 360, ppitch = 2560; const UINT64 pic = (UINT64)ppitch * ph;
    mgpu::pack::geom pg; pg.w = pw; pg.h = ph; pg.pitch = ppitch; pg.fmt = DXGI_FORMAT_R8G8B8A8_UNORM; pg.color_off = HEAD; pg.tail_off = up512(HEAD + pic);
    mgpu::lanes::geom g; g.w = w; g.h = h; g.depth_pitch = g.mvec_pitch = pitch; g.depth_fmt = fm[0]; g.mvec_fmt = fm[1]; g.depth_off = pg.tail_off; g.mvec_off = up512(g.depth_off + raw); g.end = g.mvec_off + raw; g.away = kd == AWAY;
    const UINT64 second = up512(g.end), slot = judge ? up512(second + raw) : second; ID3D12Resource *shared = nullptr, *up = nullptr, *rb = nullptr, *whole = nullptr, *tex[2][2] = {}; OK(buffer(d, slot * RING, D3D12_HEAP_TYPE_DEFAULT, &shared)); OK(buffer(d, slot, D3D12_HEAP_TYPE_UPLOAD, &up)); OK(buffer(d, up512(raw) * 2, D3D12_HEAP_TYPE_READBACK, &rb)); OK(buffer(d, slot, D3D12_HEAP_TYPE_READBACK, &whole));
    ID3D12Fence *gf = nullptr, *cf = nullptr, *nf = nullptr; OK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gf))); OK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&cf))); OK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&nf)));
    CHECK(mgpu::lanes::wanted()); CHECK(mgpu::lanes::fits(g)); CHECK(mgpu::stage::arm(d, gq, shared, slot * RING, slot, RING, with_picture ? &pg : nullptr, &g, judge ? second : 0)); CHECK(mgpu::lanes::enc_active()); CHECK(mgpu::pack::enc_active() == with_picture); CHECK(mgpu::lanes::dec_arm(d, g));
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT; for (unsigned i = 0; i < 2; ++i) { for (unsigned t = 0; t < 2; ++t) { td.Format = fm[t]; OK(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&tex[i][t]))); } mgpu::lanes::dec_bind(i, tex[i][0], tex[i][1]); }
    ID3D12CommandAllocator *ga = nullptr, *ca = nullptr, *na = nullptr; ID3D12GraphicsCommandList *gl = nullptr, *cl = nullptr, *nl = nullptr;
    OK(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ga))); OK(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&ca))); OK(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&na)));
    OK(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ga, nullptr, IID_PPV_ARGS(&gl))); OK(gl->Close()); OK(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, ca, nullptr, IID_PPV_ARGS(&cl))); OK(cl->Close()); OK(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, na, nullptr, IID_PPV_ARGS(&nl))); OK(nl->Close());
    UINT64 freq = 0; nq->GetTimestampFrequency(&freq); std::vector<unsigned> D, M, D0, M0; unsigned char *u = nullptr; OK(up->Map(0, nullptr, (void **)&u)); std::vector<unsigned> keep[2][2]; bool seen[2][2] = {}; g_said = false;
    for (unsigned f = 1; f <= frames; ++f)
    {
        const unsigned k = (f - 1) % RING, ii = f & 1; const UINT64 off = (UINT64)k * slot; const bool same_list = f % 4 == 3;   // now and then the inline path
        const bool want[2] = { f % 7 != 5, f % 7 != 6 };   // now and then a frame that came without one of them
        const bool held = f % 5 == 2 && f != frames;       // and one whose hand-over comes together with the next frame's
        D0.swap(D); M0.swap(M); scene(D, M, w, h, kd, f); memset(u, (int)f, HEAD); memset(u + HEAD, 90, (size_t)pic); for (unsigned y = 0; y < h; ++y) { memcpy(u + g.depth_off + (size_t)y * pitch, &D[(size_t)y * w], w * 4u); memcpy(u + g.mvec_off + (size_t)y * pitch, &M[(size_t)y * w], w * 4u); } if (judge) memset(u + second, (int)(f + 100), (size_t)raw);
        OK(ga->Reset()); OK(gl->Reset(ga, nullptr)); gl->CopyBufferRegion(mgpu::stage::dst(shared), off, up, 0, slot); OK(gl->Close()); ID3D12CommandList *l = gl; gq->ExecuteCommandLists(1, &l);
        if (held) { ID3D12Fence *t = nullptr; OK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&t))); OK(gq->Signal(t, 1)); wait(t, 1); t->Release(); continue; }
        const bool both = judge && f % 4 < 2; CHECK(mgpu::stage::signal(gq, gf, f, both));   // a judged frame carries both raw copies as well
        for (int back = (f > 1 && (f - 1) % 5 == 2) ? 1 : 0; back >= 0; --back)   // the held frame first
        {
            const unsigned ff = f - back, kk = (ff - 1) % RING, jj = back ? ii ^ 1 : ii; const UINT64 o = (UINT64)kk * slot; const std::vector<unsigned> &A = back ? D0 : D, &B = back ? M0 : M; const UINT64 v = (UINT64)f * 2 - back;
            OK(ca->Reset()); OK(cl->Reset(ca, nullptr)); if (!same_list) mgpu::lanes::dec_copy(cl, jj, shared, o, false); OK(cl->Close()); OK(cq->Wait(gf, ff)); l = cl; cq->ExecuteCommandLists(1, &l); OK(cq->Signal(cf, v));
            OK(na->Reset()); OK(nl->Reset(na, nullptr)); if (same_list) mgpu::lanes::dec_copy(nl, jj, shared, o, true);
            mgpu::lanes::dec_record(nl, jj, want[0] ? tex[jj][0] : nullptr, want[1] ? tex[jj][1] : nullptr, f == frames ? 1200 : ff, freq);
            const bool split = f % 3 == 0;   // PK8 (SubmitEarly): what is recorded so far goes first, the same list and allocator carry on
            if (split) { OK(nl->Close()); OK(nq->Wait(cf, v)); l = nl; nq->ExecuteCommandLists(1, &l); OK(nl->Reset(na, nullptr)); }
            for (unsigned t = 0; t < 2; ++t)
            {
                D3D12_RESOURCE_BARRIER b{}; b.Transition.pResource = tex[jj][t]; b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES; b.Transition.StateBefore = want[t] ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COMMON; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE; nl->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION a{}, c{}; a.pResource = tex[jj][t]; a.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; c.pResource = rb; c.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; c.PlacedFootprint = fp; c.PlacedFootprint.Footprint.Format = fm[t]; c.PlacedFootprint.Offset = up512(raw) * t; nl->CopyTextureRegion(&c, 0, 0, 0, &a, nullptr);
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON; nl->ResourceBarrier(1, &b);
            }
            nl->CopyBufferRegion(whole, 0, shared, o, slot); OK(nl->Close()); if (!split) OK(nq->Wait(cf, v)); l = nl; nq->ExecuteCommandLists(1, &l); OK(nq->Signal(nf, v)); wait(nf, v);
            unsigned char *p = nullptr, *q = nullptr; OK(rb->Map(0, nullptr, (void **)&p)); OK(whole->Map(0, nullptr, (void **)&q));
            CHECK(q[0] == (unsigned char)ff && q[HEAD - 1] == (unsigned char)ff); if (!with_picture) CHECK(q[HEAD] == 90 && q[HEAD + pic - 1] == 90);   // the seal and the picture are where they were
            if (judge)
            {   // a judged frame, and one that was not handed over in its turn: both raw copies as staged. Any other: neither
                bool first = true; for (unsigned y = 0; y < h; ++y) first = first && memcmp(q + g.mvec_off + (size_t)y * pitch, &B[(size_t)y * w], w * 4u) == 0;
                const bool there = both || back; CHECK(first == there); CHECK((q[second] == (unsigned char)(ff + 100) && q[second + raw - 1] == (unsigned char)(ff + 100)) == there);
            }
            const unsigned *head = (const unsigned *)(q + g.depth_off), level = head[0]; CHECK(level < 15 || kd == NOISE); const double step = ldexp(1., (int)level - 10);
            double worst_d = 0, worst_m = 0; size_t odd = 0, over = 0; std::vector<unsigned> now[2]; now[0].resize((size_t)w * h); now[1].resize((size_t)w * h);
            for (unsigned y = 0; y < h; ++y) { memcpy(&now[0][(size_t)y * w], p + (size_t)y * pitch, w * 4u); memcpy(&now[1][(size_t)y * w], p + up512(raw) + (size_t)y * pitch, w * 4u); }
            for (unsigned t = 0; t < 2; ++t) { if (!want[t]) CHECK(!seen[jj][t] || keep[jj][t] == now[t]); else { keep[jj][t] = now[t]; seen[jj][t] = true; } }   // one that did not come is not touched
            for (size_t i = 0; i < now[0].size(); ++i)
            {
                float z, r; memcpy(&z, &A[i], 4); memcpy(&r, &now[0][i], 4); const unsigned m = B[i], n = now[1][i]; const double most = kd == METERS ? 5000. : 1.; const bool ok_z = z >= 0 && z <= most, ok_m = (m & 0x7C00) != 0x7C00 && (m & 0x7C000000) != 0x7C000000;
                if (want[0]) { if (!(r >= 0 && r <= most * (1 + step / 64.))) ++odd; else if (ok_z) { const double a = kd == AWAY ? 1. - z : z, b = kd == AWAY ? 1. - r : r; if (a > 1e-6) worst_d = std::max(worst_d, (fabs(a - b) - (kd == AWAY ? 1.3e-7 : 0)) / a); else if (b > 2e-6) ++odd; } }
                if (want[1]) { if ((n & 0x7C00) == 0x7C00 || (n & 0x7C000000) == 0x7C000000) ++odd; else if (ok_m) { const double q2 = std::max(fabsf(of_half(m & 65535) - of_half(n & 65535)), fabsf(of_half(m >> 16) - of_half(n >> 16))); worst_m = std::max(worst_m, q2); if (q2 > step * 1.01) ++over;   /* half a step, and as much again from the 16-bit float it goes into */ } }
            }
            CHECK(odd == 0); CHECK(worst_d <= step / 64. * 1.01); CHECK(over * 1000 <= now[1].size()); CHECK(worst_m <= step * 16);   // a block that ran out of room may take a coarser step
            if (kd != NOISE) CHECK(worst_m < .3);
            if (ff <= 2 || f == frames) printf("  %ux%u %s%s%s frame %u: motion step %.5f px, room used %u of %u words | worst motion error %.5f px, depth %.5f%%\n", w, h, names[kd], with_picture ? " + picture" : "", same_list ? " (inline)" : "", ff, step, head[1], (unsigned)(mgpu::lanes::packed_bytes(w, h) / 4), worst_m, worst_d * 100);
            D3D12_RANGE none{}; rb->Unmap(0, &none); whole->Unmap(0, &none);
        }
    }
    CHECK(g_said);
    up->Unmap(0, nullptr); mgpu::stage::release(); mgpu::lanes::dec_release(); CHECK(!mgpu::lanes::enc_active() && !mgpu::lanes::dec_active() && !mgpu::pack::enc_active());
    for (IUnknown *x : { (IUnknown *)gl, (IUnknown *)cl, (IUnknown *)nl, (IUnknown *)ga, (IUnknown *)ca, (IUnknown *)na, (IUnknown *)tex[0][0], (IUnknown *)tex[0][1], (IUnknown *)tex[1][0], (IUnknown *)tex[1][1], (IUnknown *)shared, (IUnknown *)up, (IUnknown *)rb, (IUnknown *)whole, (IUnknown *)gf, (IUnknown *)cf, (IUnknown *)nf, (IUnknown *)gq, (IUnknown *)cq, (IUnknown *)nq }) if (x) x->Release();
    return true;
}

int main()
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    ID3D12Debug *dbg = nullptr; const bool layer = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg))) && dbg; if (layer) dbg->EnableDebugLayer(); printf("debug layer: %s\n", layer ? "on" : "NOT AVAILABLE on this machine");
    IDXGIFactory4 *fac = nullptr; IDXGIAdapter *warp = nullptr; ID3D12Device *d = nullptr; if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) || FAILED(fac->EnumWarpAdapter(IID_PPV_ARGS(&warp))) || FAILED(D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) { printf("no software device\n"); return 2; }
    ID3D12InfoQueue *iq = nullptr; if (layer) d->QueryInterface(IID_PPV_ARGS(&iq));
    ini("StageCopy=1\r\nPackColor=1\r\nPackLanes=1\r\n");
    CHECK(run(d, 1280, 536, STREET, true, 23)); CHECK(run(d, 1000, 563, STREET, false, 9)); CHECK(run(d, 1280, 536, AWAY, true, 9)); CHECK(run(d, 640, 360, BROKEN, false, 9)); CHECK(run(d, 640, 360, NOISE, true, 9)); CHECK(run(d, 640, 360, METERS, false, 9)); CHECK(run(d, 640, 360, STREET, true, 14, true)); CHECK(run(d, 1000, 563, STREET, false, 9, true)); CHECK(run(d, 3408, 1440, STREET, true, 4));
    { mgpu::lanes::geom g; g.w = 1280; g.h = 536; g.depth_pitch = g.mvec_pitch = 5120; g.depth_fmt = DXGI_FORMAT_R32_FLOAT; g.mvec_fmt = DXGI_FORMAT_R16G16_FLOAT; g.depth_off = 512; g.mvec_off = 512 + 5120 * 536; g.end = g.mvec_off + 5120 * 536; CHECK(mgpu::lanes::fits(g)); auto b = g; b.depth_fmt = DXGI_FORMAT_R16_UNORM; CHECK(!mgpu::lanes::fits(b)); b = g; b.mvec_off = 1024; CHECK(!mgpu::lanes::fits(b)); b = g; b.w = 0; CHECK(!mgpu::lanes::fits(b)); }
    ini("StageCopy=1\r\nPackColor=1\r\nPackLanes=0\r\n"); CHECK(!mgpu::lanes::wanted()); ini("StageCopy=1\r\n"); CHECK(!mgpu::lanes::wanted());
    if (iq != nullptr)
    {
        const UINT64 n = iq->GetNumStoredMessages(); unsigned shown = 0, bad = 0;
        for (UINT64 i = 0; i < n; ++i) { SIZE_T z = 0; iq->GetMessage(i, nullptr, &z); std::vector<char> m(z); auto *p = (D3D12_MESSAGE *)m.data(); if (FAILED(iq->GetMessage(i, p, &z))) continue; if (p->Severity > D3D12_MESSAGE_SEVERITY_WARNING) continue; ++bad; if (shown++ < 25) printf("D3D12 says (%d): %s\n", (int)p->Severity, p->pDescription); }
        printf("D3D12 debug layer: %u error(s) or warning(s)\n", bad); if (bad) ++g_bad;
    }
    printf(g_bad ? "RESULT: %d problem(s)\n" : "RESULT: all good\n", g_bad); return g_bad ? 1 : 0;
}
