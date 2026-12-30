// PK10: ahead.cpp on a software device (WARP) with the debug layer on: the residual's own kernels, the move kernel, the states.
//   cl /std:c++17 /EHsc /O2 /DNOMINMAX /I src tests\ahead_test.cpp src\ahead.cpp /link d3d12.lib dxgi.lib
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>
#include "ahead.hpp"
#include "residual_kernels.hpp"

static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++bad; }
static ID3D12Device *dev; static ID3D12CommandQueue *q; static ID3D12CommandAllocator *al; static ID3D12GraphicsCommandList *cl; static ID3D12Fence *fe; static UINT64 fv = 0;
static const D3D12_RESOURCE_STATES U = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, R = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
static void go() { cl->Close(); ID3D12CommandList *l[1] = { cl }; q->ExecuteCommandLists(1, l); q->Signal(fe, ++fv); while (fe->GetCompletedValue() < fv) Sleep(1); al->Reset(); cl->Reset(al, nullptr); }
static void turn(ID3D12Resource *r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) { if (a == b) return; D3D12_RESOURCE_BARRIER x{}; x.Transition.pResource = r; x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES; x.Transition.StateBefore = a; x.Transition.StateAfter = b; cl->ResourceBarrier(1, &x); }
static ID3D12Resource *buf(UINT64 n, D3D12_HEAP_TYPE t) { D3D12_HEAP_PROPERTIES h{}; h.Type = t; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = n; d.Height = d.DepthOrArraySize = d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; ID3D12Resource *r = nullptr; dev->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, t == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r)); return r; }
static ID3D12Resource *tex(unsigned w, unsigned h, DXGI_FORMAT f, const std::vector<unsigned> &px, D3D12_RESOURCE_STATES rest)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h; d.DepthOrArraySize = d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1; d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource *t = nullptr; dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&t));
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 n = 0; dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &n); ID3D12Resource *u = buf(n, D3D12_HEAP_TYPE_UPLOAD); char *p = nullptr; u->Map(0, nullptr, (void **)&p); for (unsigned y = 0; y < h; ++y) memcpy(p + (size_t)y * fp.Footprint.RowPitch, &px[(size_t)y * w], (size_t)w * 4); u->Unmap(0, nullptr);
    D3D12_TEXTURE_COPY_LOCATION a{}, b{}; a.pResource = u; a.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; a.PlacedFootprint = fp; b.pResource = t; b.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; cl->CopyTextureRegion(&b, 0, 0, 0, &a, nullptr); turn(t, D3D12_RESOURCE_STATE_COPY_DEST, rest); go(); u->Release(); return t;
}
static std::vector<unsigned> read(ID3D12Resource *t, D3D12_RESOURCE_STATES st)
{
    const D3D12_RESOURCE_DESC d = t->GetDesc(); D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 n = 0; dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &n); ID3D12Resource *r = buf(n, D3D12_HEAP_TYPE_READBACK);
    turn(t, st, D3D12_RESOURCE_STATE_COPY_SOURCE); D3D12_TEXTURE_COPY_LOCATION a{}, b{}; a.pResource = t; a.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; b.pResource = r; b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; b.PlacedFootprint = fp; cl->CopyTextureRegion(&b, 0, 0, 0, &a, nullptr); turn(t, D3D12_RESOURCE_STATE_COPY_SOURCE, st); go();
    std::vector<unsigned> o((size_t)d.Width * d.Height); char *p = nullptr; r->Map(0, nullptr, (void **)&p); for (unsigned y = 0; y < d.Height; ++y) memcpy(&o[(size_t)y * d.Width], p + (size_t)y * fp.Footprint.RowPitch, (size_t)d.Width * 4); r->Unmap(0, nullptr); r->Release(); return o;
}
using fn = std::function<float(float, float, int)>;   // place, channel -> 0..1
static unsigned pk(float r, float g, float b) { auto c = [](float v) { return (unsigned)(std::min(std::max(v, 0.f), 1.f) * 1023.f + .5f); }; return c(r) | c(g) << 10 | c(b) << 20 | 3u << 30; }
static float un(unsigned v, int c) { return (float)(v >> (10 * c) & 1023u) / 1023.f; }
typedef HRESULT (WINAPI *pfn)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);

int main()
{
    ID3D12Debug *dbg = nullptr; const bool layer = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg))); if (layer) dbg->EnableDebugLayer();
    IDXGIFactory4 *fac = nullptr; IDXGIAdapter *warp = nullptr; CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)); fac->EnumWarpAdapter(IID_PPV_ARGS(&warp));
    if (FAILED(D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) { printf("no software device\n"); return 1; }
    ID3D12InfoQueue *iq = nullptr; dev->QueryInterface(IID_PPV_ARGS(&iq));
    D3D12_COMMAND_QUEUE_DESC qd{}; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)); dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al)); dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl)); dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe));
    // the residual's root signature and kernels, as residual.cpp makes them
    D3D12_DESCRIPTOR_RANGE rg[2] = {}; rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 4; rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 1; rg[1].OffsetInDescriptorsFromTableStart = 4;
    D3D12_ROOT_PARAMETER rp[2] = {}; rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants.Num32BitValues = 10; rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable.NumDescriptorRanges = 2; rp[1].DescriptorTable.pDescriptorRanges = rg;
    D3D12_STATIC_SAMPLER_DESC ss{}; ss.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR; ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP; ss.MaxLOD = D3D12_FLOAT32_MAX;
    D3D12_ROOT_SIGNATURE_DESC rd{}; rd.NumParameters = 2; rd.pParameters = rp; rd.NumStaticSamplers = 1; rd.pStaticSamplers = &ss; ID3DBlob *sig = nullptr, *er = nullptr; D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er);
    mgpu::ahead::kit k{}; k.dev = dev; dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&k.rs));
    const pfn comp = (pfn)(void *)GetProcAddress(LoadLibraryW(L"d3dcompiler_47.dll"), "D3DCompile"); const char *en[2] = { "CS_Down", "CS_Resolve" }; ID3D12PipelineState **ps[2] = { &k.down, &k.resolve };
    for (int i = 0; i < 2; ++i) { ID3DBlob *cs = nullptr; comp(mgpu::residual::kHLSL, strlen(mgpu::residual::kHLSL), "r", nullptr, nullptr, en[i], "cs_5_0", 0, 0, &cs, &er); D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = k.rs; pd.CS = { cs->GetBufferPointer(), cs->GetBufferSize() }; dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(ps[i])); }

    const unsigned W = 512, H = 256, w = 256, h = 128; const DXGI_FORMAT F = DXGI_FORMAT_R10G10B10A2_UNORM; k.nw = W; k.nh = H; k.ww = w; k.wh = h; k.raw = k.view = F; k.before_state = R; k.after_state = U;
    // a world that slides 8 pixels to the left a frame; the model lights it by place, so its change belongs to the surfaces
    fn world = [](float x, float y, int c) { return .42f + .16f * sinf(x * .11f + c) * cosf(y * .09f) + .08f * sinf(x * .031f + y * .05f); }, lit = [](float x, float y, int c) { return 1.f + .18f * sinf(x * .045f + 1) + (c == 0 ? .05f : -.03f) * cosf(y * .07f); };
    auto big = [&](float dx) { std::vector<unsigned> v((size_t)W * H); for (unsigned y = 0; y < H; ++y) for (unsigned x = 0; x < W; ++x) v[(size_t)y * W + x] = pk(world(x + dx, (float)y, 0), world(x + dx, (float)y, 1), world(x + dx, (float)y, 2)); return v; };
    auto down = [&](const std::vector<unsigned> &b) { std::vector<unsigned> v((size_t)w * h); for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x) { float a[3]; for (int c = 0; c < 3; ++c) a[c] = (un(b[(size_t)(2 * y) * W + 2 * x], c) + un(b[(size_t)(2 * y) * W + 2 * x + 1], c) + un(b[(size_t)(2 * y + 1) * W + 2 * x], c) + un(b[(size_t)(2 * y + 1) * W + 2 * x + 1], c)) / 4; v[(size_t)y * w + x] = pk(a[0], a[1], a[2]); } return v; };
    auto model = [&](const std::vector<unsigned> &s, float dx) { auto v = s; for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x) { unsigned &p = v[(size_t)y * w + x]; const float X = 2 * x + .5f + dx, Y = 2 * y + .5f; p = pk(un(p, 0) * lit(X, Y, 0), un(p, 1) * lit(X, Y, 1), un(p, 2) * lit(X, Y, 2)); } return v; };
    const auto A = big(0), B = big(8), sA = down(A), sB = down(B); std::vector<unsigned> mv((size_t)320 * 160);
    auto half = [](float f) { unsigned u; memcpy(&u, &f, 4); if (f == 0) return 0u; return ((u >> 16) & 0x8000u) | ((((u >> 23) & 255u) - 112u) << 10) | ((u >> 13) & 1023u); };
    for (auto &m : mv) m = half(8.f * 320 / W) | half(0.f) << 16;                      // in the vectors' own pixels: it was 8 to the right
    ID3D12Resource *tB = tex(W, H, F, B, R), *b0 = tex(w, h, F, sA, R), *a0 = tex(w, h, F, model(sA, 0), U), *b1 = tex(w, h, F, sB, R), *a1 = tex(w, h, F, model(sB, 8), U), *tm = tex(320, 160, DXGI_FORMAT_R16G16_FLOAT, mv, R);

    char why[240] = {}; check(!mgpu::ahead::up(), "nothing exists before create()"); check(mgpu::ahead::create(k, why, sizeof why), "create()"); if (why[0]) printf("  %s\n", why);
    auto shot = [&](ID3D12Resource *b, ID3D12Resource *a, ID3D12Resource *m, unsigned parity) { k.before = b; k.after = a; const bool ok = mgpu::ahead::record(cl, k, tB, m, 1.f / 320, 1.f / 160, parity); check(ok, "record()"); go(); return read(mgpu::ahead::out(), U); };
    auto off = [&](const std::vector<unsigned> &x, const std::vector<unsigned> &y, unsigned edge) { double s = 0; size_t n = 0; for (unsigned j = 8; j < H - 8; ++j) for (unsigned i = edge; i < W - edge; ++i) for (int c = 0; c < 3; ++c) { s += fabs(un(x[(size_t)j * W + i], c) - un(y[(size_t)j * W + i], c)); ++n; } return s / n * 1023; };
    const auto real = shot(b1, a1, nullptr, 0), ahead = shot(b0, a0, tm, 1), stuck = shot(b0, a0, nullptr, 0), again = shot(b0, a0, tm, 1);
    printf("  steps of 1/1023, on average: the model's change %.1f | shown ahead against the real thing %.2f | without following the vectors %.1f\n", off(real, B, 24), off(ahead, real, 24), off(stuck, real, 24));
    check(off(real, B, 24) > 30, "the change is there"); check(off(ahead, real, 24) < 2.5, "moved along, it is the change this frame gets"); check(off(stuck, real, 24) > 4 * off(ahead, real, 24), "and it does follow the vectors"); check(again == ahead, "the same again with the other descriptors");
    ID3D12Resource *odd = tex(320, 160, DXGI_FORMAT_R8G8B8A8_UNORM, mv, R); k.before = b0; k.after = a0; check(!mgpu::ahead::record(cl, k, tB, odd, 1, 1, 0), "vectors in a format it cannot read are refused");
    mgpu::ahead::release();
    {   // PK13: was it right? The model on the shown frame does what was expected, then the opposite, then nothing.
        namespace A = mgpu::ahead; auto done = [](unsigned long long v) -> bool { return fe->GetCompletedValue() >= v; }; A::match m; k.evals = 1;
        A::check(true, true); why[0] = 0; check(A::create(k, why, sizeof why) && why[0] == 0, "create() with the check"); if (why[0]) printf("  %s\n", why);
        unsigned long long f = 0; auto next = [&](ID3D12Resource *b, ID3D12Resource *a, unsigned evals) { k.before = b; k.after = a; k.evals += evals; const bool ok = A::record(cl, k, tB, tm, 1.f / 320, 1.f / 160, (unsigned)(f & 1u)); if (ok) A::sent(++f, fv + 1); go(); return ok; };
        check(next(b0, a0, 1) && !A::collect(done, m), "the first frame has nothing to be checked against");
        check(next(b1, a1, 1) && A::collect(done, m) && m.frame == 1, "the second carries the check of the first"); printf("  the model did what was expected: right %.1f%% (as it is %.1f%%), the change %.1f of 255, poor %.0f%%\n", 100 * m.shown, 100 * m.plain, 255 * m.change, 100 * m.poor);
        check(m.shown > .85f && fabsf(m.shown - m.plain) < .01f && m.change > .03f && m.poor < .15f, "and says that it was right"); printf("  the frame shown against the one the model had: %.5f\n", m.stale); check(m.stale < .0015f, "and that it was the same frame"); check(!A::collect(done, m), "a check is given out once");
        // from here on: before = B as the model got it, after = what it made of it, and the next frame shown is B again with B's vectors at rest
        auto opposite = [&](const std::vector<unsigned> &s, float dx) { auto good = model(s, dx), v = s; for (size_t i = 0; i < s.size(); ++i) { float c[3]; for (int j = 0; j < 3; ++j) c[j] = 2 * un(s[i], j) - un(good[i], j); v[i] = pk(c[0], c[1], c[2]); } return v; };
        ID3D12Resource *an = tex(w, h, F, opposite(sB, 8), U), *none = tex(w, h, F, sB, U); std::vector<unsigned> z((size_t)320 * 160); ID3D12Resource *still = tm; tm = tex(320, 160, DXGI_FORMAT_R16G16_FLOAT, z, R);
        const auto trusted = [&] { next(b1, a1, 1); return off(read(A::out(), U), B, 24); }(); for (int i = 0; i < 6; ++i) { next(b1, i & 1 ? a1 : an, 1); (void)A::collect(done, m); }
        next(b1, an, 1); check(A::collect(done, m), "a check every frame"); const double wary = off(read(A::out(), U), B, 24); printf("  the model turns about every frame: right %.1f%% (as it is %.1f%%), poor %.0f%% | the picture is moved from the game's own by %.1f, before by %.1f\n", 100 * m.shown, 100 * m.plain, 100 * m.poor, wary, trusted);
        check(m.shown < .2f && m.poor > .8f && m.shown >= m.plain, "it sees that nothing was right"); check(wary < .45 * trusted, "and relies on the change less");
        A::check(true, false); next(b1, a1, 1); check(off(read(A::out(), U), B, 24) > .95 * trusted, "with the map off the change is used as it is"); A::check(true, true);
        for (int i = 0; i < 8; ++i) next(b1, a1, 1); check(off(read(A::out(), U), B, 24) > .9 * trusted, "the trust comes back"); next(b1, none, 1); while (A::collect(done, m)) {} next(b1, none, 1); while (A::collect(done, m)) {} check(m.change < .002f, "a frame the model leaves alone has no change to be right about");
        const unsigned long long at = f; next(b1, a1, 2); check(!A::collect(done, m), "an evaluate in between: nothing is compared"); next(b1, a1, 1); check(A::collect(done, m) && m.frame == at + 1, "and then again");
        next(b0, a0, 1); check(A::collect(done, m) && m.stale > .02f && m.shown < .3f, "a picture shown ahead that was another frame is found out"); printf("  another frame: %.5f, right %.1f%%\n", m.stale, 100 * m.shown); next(b1, a1, 1); check(A::collect(done, m) && m.stale < .0015f, "and only that one");
        for (int i = 0; i < 9; ++i) { k.evals += 1; (void)A::record(cl, k, tB, tm, 0, 0, i & 1); go(); } next(b1, a1, 1); next(b1, a1, 1); check(A::collect(done, m), "lists that were never sent do not use the read-backs up");
        {   // PK15: a trail in the dark. Something a shade lighter than the wall stood there and is gone; the model had lit it up
            std::vector<unsigned> wall((size_t)W * H, pk(.10f, .10f, .10f)), sa((size_t)w * h), oa(sa), sb((size_t)w * h, pk(.10f, .10f, .10f)); std::vector<float> dn((size_t)320 * 160, .010f), dw(dn);
            auto there = [](unsigned x, unsigned ww) { return x * 4 >= ww && x * 2 < ww; };
            for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x) { const bool o = there(x, w); sa[(size_t)y * w + x] = o ? pk(.12f, .12f, .12f) : pk(.10f, .10f, .10f); oa[(size_t)y * w + x] = o ? pk(.30f, .30f, .30f) : pk(.11f, .11f, .11f); }
            for (unsigned y = 0; y < 160; ++y) for (unsigned x = 0; x < 320; ++x) if (there(x, 320)) dw[(size_t)y * 320 + x] = .030f;
            auto bits = [](const std::vector<float> &f) { std::vector<unsigned> u(f.size()); memcpy(u.data(), f.data(), f.size() * 4); return u; };
            ID3D12Resource *tw = tex(W, H, F, wall, R), *ba = tex(w, h, F, sa, R), *aa = tex(w, h, F, oa, U), *now = tex(320, 160, DXGI_FORMAT_R32_FLOAT, bits(dn), R), *was = tex(320, 160, DXGI_FORMAT_R32_FLOAT, bits(dw), R); ID3D12Resource *const keep = tB; tB = tw; (void)sb;
            auto trail = [&](ID3D12Resource *d0, ID3D12Resource *d1) { k.depth = d0; k.depth_was = d1; k.mvec_was = tm; next(ba, aa, 2); const auto o = read(A::out(), U); double e = 0; unsigned n = 0; for (unsigned y = 64; y < 192; ++y) for (unsigned x = 0; x < W; ++x) if (there(x, W)) { e += un(o[(size_t)y * W + x], 0) - .10; ++n; } return e / n; };
            const double plain = trail(nullptr, nullptr), seen = trail(now, was), same = trail(now, now); k.depth = k.depth_was = k.mvec_was = nullptr; tB = keep;
            printf("  a trail in the dark: %.3f too light without depth, %.3f with it\n", plain, seen); check(plain > .12, "without depth it is taken for the wall"); check(seen < .02, "with depth nothing of it stays"); check(same > .12, "and where nothing was hidden nothing is taken away");
            next(b1, a1, 1); while (A::collect(done, m)) {}
            // the camera's way, and vectors of the frame before: only that the lists are right (the debug layer) and the numbers sound
            std::vector<unsigned> quick((size_t)320 * 160, half(24.f * 320 / W)); ID3D12Resource *const run = tex(320, 160, DXGI_FORMAT_R16G16_FLOAT, quick, R); k.depth = now; k.depth_was = was; k.mvec_was = run; next(b1, a1, 1); check(A::collect(done, m) && m.moved > .9f && m.lag_size > 0.f && fabsf(m.lag / m.lag_size) < .06f, "a model without a memory does not lag"); printf("  moved %.2f, lag %.4f\n", m.moved, m.lag / m.lag_size); k.depth = k.depth_was = k.mvec_was = nullptr;
            A::scale_trial t; A::match v; v.moved = .9f; v.lag_size = 1.f; unsigned turns[2] = {}, frames = 0; bool said = false;
            while (!said && frames < 5000) { const unsigned arm = t.next(); ++frames; ++turns[arm]; v.lag = arm ? -.002f : .088f; if (t.settled()) said = t.add(arm, v); } check(said && t.pick && turns[0] > 900 && turns[1] > 900 && frames < 2600 && t.next() == 1u, "the scale with which the memory does not lag is taken");
            A::scale_trial u; for (frames = 0, said = false; !said && frames < 5000; ++frames) { const unsigned arm = u.next(); v.lag = arm ? -.098f : -.002f; if (u.settled()) said = u.add(arm, v); } check(said && !u.pick && u.next() == 0u, "or the game's own stays");
            A::scale_trial x; for (frames = 0, said = false; !said && frames < 5000; ++frames) { const unsigned arm = x.next(); v.lag = arm ? .001f : .004f; if (x.settled()) said = x.add(arm, v); } check(said && !x.pick, "and it does when nothing lags"); v.moved = .1f; A::scale_trial z; for (frames = 0; frames < 5000; ++frames) if (z.add(z.next(), v)) ++bad; check(!z.over, "a still picture settles nothing"); check(!A::scale_trial::not_here(true, 5120, 2160, 3408, 1440) && A::scale_trial::not_here(false, 5120, 2160, 3408, 1440) && A::scale_trial::not_here(true, 5120, 2160, 0, 0) && A::scale_trial::not_here(true, 5120, 2160, 5120, 2160), "and it says when there is nothing to try");
        }
        tm = still; A::tally t; m = A::match{}; m.change = .001f; check(!t.add(m) && t.n == 0, "a still frame does not count"); m.change = .05f; m.shown = .8f; m.plain = .7f; for (unsigned i = 1; i < A::tally::WINDOW; ++i) if (t.add(m)) ++bad; check(t.add(m) && t.helps(), "a full window, and the map helps"); t.clear(); m.shown = .6f; t.add(m); check(!t.helps(), "or does not");
    }
    mgpu::ahead::release(); check(!mgpu::ahead::up(), "release()");
    if (iq != nullptr) { const UINT64 n = iq->GetNumStoredMessages(); unsigned e = 0; for (UINT64 i = 0; i < n; ++i) { SIZE_T z = 0; iq->GetMessage(i, nullptr, &z); std::vector<char> m(z); auto *p = (D3D12_MESSAGE *)m.data(); iq->GetMessage(i, p, &z); if (p->Severity <= D3D12_MESSAGE_SEVERITY_ERROR) { ++e; printf("  %s\n", p->pDescription); } } printf("  debug layer: %u error(s) in %llu message(s)\n", e, (unsigned long long)n); check(e == 0, "the debug layer has no complaint"); }
    else check(!layer, "the debug layer is on but its messages cannot be read");
    printf(bad ? "%d FAILED\n" : "RESULT: all good\n", bad); return bad != 0;
}
