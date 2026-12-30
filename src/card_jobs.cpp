// MGPU Bridge - PK18. See card_jobs.hpp.
#include "card_jobs.hpp"
#include "diag.hpp"
#include <atomic>
#include <cstdio>
#include <mutex>

namespace mgpu::jobs
{
namespace
{
bool g_on = false;
std::atomic<bool> g_shows{false};
ID3D12CommandQueue *g_q = nullptr, *g_cq = nullptr;      // AddRef'd
ID3D12QueryHeap *g_heap = nullptr; ID3D12Resource *g_read = nullptr;
unsigned g_seen = 0u;                                    // bit m: mark m was made in this frame
double g_handed = 0.0, g_copy_end = 0.0, g_seen_at = 0.0;
double g_gpu_ms = 0.0, g_cq_ms = 0.0, g_qpc_ms = 0.0;    // a tick of each clock, in ms
double g_zero = 0.0, g_cq_zero = 0.0;                    // counter ms = tick * its ms + zero
struct window { double v[12] = {}; unsigned n = 0u; } g_w;
std::mutex g_m; shares g_last{}; bool g_have = false;

// the presents: a ring of their own. Eight later one has long run
const unsigned RING = 8u;
ID3D12QueryHeap *g_sheap = nullptr; ID3D12Resource *g_sread = nullptr; unsigned g_s = 0u; unsigned long long g_sn = 0ull; double g_s_ms = 0.0; bool g_s_failed = false, g_s_open = false;
std::atomic<long long> g_show_us{0}, g_show_n{0};

HRESULT buffer(ID3D12Device *dev, UINT64 bytes, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = bytes; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(out));
}

HRESULT heap(ID3D12Device *dev, unsigned n, ID3D12QueryHeap **out) { D3D12_QUERY_HEAP_DESC d{}; d.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; d.Count = n; return dev->CreateQueryHeap(&d, IID_PPV_ARGS(out)); }

bool calibrate(ID3D12CommandQueue *q, double tick_ms, double &zero)
{
    UINT64 g = 0, c = 0; if (q == nullptr || tick_ms <= 0.0 || FAILED(q->GetClockCalibration(&g, &c))) return false;
    zero = (double)c * g_qpc_ms - (double)g * tick_ms; return true;
}

template <class T> void drop(T *&p) { if (p != nullptr) { p->Release(); p = nullptr; } }

void tell()
{
    if (g_w.n == 0u) return;
    const double k = 1.0 / g_w.n; float v[12]; for (unsigned i = 0u; i < 12u; ++i) v[i] = (float)(g_w.v[i] * k);
    shares s{ v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], 0.0f, 0.0f, g_w.n };
    const long long us = g_show_us.exchange(0ll), n = g_show_n.exchange(0ll);
    s.present = (float)((double)us / 1000.0 * k); s.presents = (float)((double)n * k);
    char l[620];
    snprintf(l, sizeof l, "[MGPU][PK18] THE NEURAL CARD'S TIME, last %u frames, ms per frame: %.2f from handed over to seen done = %.2f until its first job starts (%.2f of that for its copy) + unpacking %.2f + "
             "the picture shown ahead %.2f + frame generation %.2f + before the model %.2f + the model %.2f + after it %.2f + nothing between the jobs %.2f + %.2f until the processor saw it | beside it %.1f presents, %.2f",
             s.frames_n, s.all, s.wait, s.copy, s.unpack, s.ahead, s.frames, s.before, s.model, s.after, s.between, s.seen, s.presents, s.present);
    mgpu::diag::info(l);
    std::lock_guard<std::mutex> lk(g_m); g_last = s; g_have = true;
}
}

void arm(ID3D12CommandQueue *neural, ID3D12CommandQueue *copy, bool on)
{
    release();
    if (!on || neural == nullptr) return;
    LARGE_INTEGER f{}; QueryPerformanceFrequency(&f); g_qpc_ms = f.QuadPart > 0 ? 1000.0 / (double)f.QuadPart : 0.0;
    ID3D12Device *dev = nullptr; UINT64 hz = 0; HRESULT h = neural->GetDevice(IID_PPV_ARGS(&dev));
    if (SUCCEEDED(h)) h = heap(dev, MARKS, &g_heap);
    if (SUCCEEDED(h)) h = buffer(dev, MARKS * 8ull, &g_read);
    if (SUCCEEDED(h)) h = neural->GetTimestampFrequency(&hz);
    if (dev != nullptr) dev->Release();
    g_gpu_ms = hz > 0 ? 1000.0 / (double)hz : 0.0;
    if (FAILED(h) || g_gpu_ms <= 0.0 || !calibrate(neural, g_gpu_ms, g_zero))
    {
        char l[160]; snprintf(l, sizeof l, "[MGPU][PK18] CardTimes=1, but the neural card's clock could not be set up (0x%08X). Nothing else changes.", (unsigned)h);
        mgpu::diag::warn(l); drop(g_heap); drop(g_read); return;
    }
    neural->AddRef(); g_q = neural;
    if (copy != nullptr && SUCCEEDED(copy->GetTimestampFrequency(&hz)) && hz > 0) { g_cq_ms = 1000.0 / (double)hz; if (calibrate(copy, g_cq_ms, g_cq_zero)) { copy->AddRef(); g_cq = copy; } }
    g_on = true; g_shows.store(true, std::memory_order_release);
    mgpu::diag::info("[MGPU][PK18] CardTimes=1: every job of a frame on the neural card is timed. One line every 1200 frames. READ-ONLY.");
}

void frame() { g_seen = 0u; g_handed = g_copy_end = g_seen_at = 0.0; }

void at(ID3D12GraphicsCommandList *cl, mark m) { if (g_on && cl != nullptr) { cl->EndQuery(g_heap, D3D12_QUERY_TYPE_TIMESTAMP, m); g_seen |= 1u << m; } }

void resolve(ID3D12GraphicsCommandList *cl)
{
    if (!g_on || cl == nullptr) return;
    for (unsigned m = 0u; m < MARKS; ++m) if ((g_seen & (1u << m)) == 0u) cl->EndQuery(g_heap, D3D12_QUERY_TYPE_TIMESTAMP, m);   // a job this frame did not have: every one resolved has to be written
    cl->ResolveQueryData(g_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, MARKS, g_read, 0);
}

void unmade(mark a, mark b) { g_seen &= ~((1u << a) | (1u << b)); }
static double now() { LARGE_INTEGER q{}; QueryPerformanceCounter(&q); return (double)q.QuadPart * g_qpc_ms; }
void handed() { if (g_on && g_handed == 0.0) g_handed = now(); }
void seen() { if (g_on) g_seen_at = now(); }
void copied(unsigned long long ticks) { if (g_on && g_cq != nullptr) g_copy_end = (double)ticks * g_cq_ms + g_cq_zero; }

void done()
{
    const double t = g_seen_at;
    if (!g_on || t == 0.0 || g_handed == 0.0 || (g_seen & (1u << LIST0)) == 0u || (g_seen & (1u << LIST1)) == 0u) return;
    const UINT64 *p = nullptr; D3D12_RANGE r{ 0, MARKS * 8u }, none{ 0, 0 };
    if (FAILED(g_read->Map(0, &r, (void **)&p)) || p == nullptr) return;
    double at_[MARKS]; for (unsigned i = 0u; i < MARKS; ++i) at_[i] = (double)p[i] * g_gpu_ms + g_zero;
    g_read->Unmap(0, &none);
    auto has = [](mark m) { return (g_seen & (1u << m)) != 0u; };
    const bool un = has(UNPACK0) && has(UNPACK1), ah = has(AHEAD0) && has(AHEAD1), fr = ah && has(FRAMES1), mo = has(MODEL0) && has(MODEL1);
    const double first = un ? at_[UNPACK0] : ah ? at_[AHEAD0] : at_[LIST0], all = t - g_handed;
    const double ahead_end = fr ? at_[FRAMES1] : ah ? at_[AHEAD1] : 0.0;
    double v[12] = {};
    v[0] = all; v[1] = first - g_handed; v[2] = g_copy_end > g_handed ? (g_copy_end < first ? g_copy_end : first) - g_handed : 0.0;
    v[3] = un ? at_[UNPACK1] - at_[UNPACK0] : 0.0;
    v[5] = ah ? at_[AHEAD1] - at_[AHEAD0] : 0.0; v[6] = fr ? at_[FRAMES1] - at_[AHEAD1] : 0.0;
    v[7] = mo ? at_[MODEL0] - at_[LIST0] : 0.0; v[8] = mo ? at_[MODEL1] - at_[MODEL0] : at_[LIST1] - at_[LIST0]; v[9] = mo ? at_[LIST1] - at_[MODEL1] : 0.0;
    double gap = 0.0; if (un) gap += (ah ? at_[AHEAD0] : at_[LIST0]) - at_[UNPACK1]; if (ah) gap += at_[LIST0] - ahead_end;
    v[4] = gap; v[10] = t - at_[LIST1];
    bool sound = all > 0.0 && all < 200.0; for (unsigned i = 1u; i < 11u; ++i) if (!(v[i] > -1.0) || v[i] > 200.0) sound = false;   // the clocks agree to a few hundredths; more is a wrapped or a stale one
    if (!sound) return;
    for (unsigned i = 0u; i < 11u; ++i) g_w.v[i] += v[i];
    if (++g_w.n < 1200u) return;
    tell(); g_w = window{};
    (void)calibrate(g_q, g_gpu_ms, g_zero); if (g_cq != nullptr) (void)calibrate(g_cq, g_cq_ms, g_cq_zero);          // the clocks drift apart by a few us a second
}

bool shows() { return g_shows.load(std::memory_order_acquire); }
void show_begin(ID3D12GraphicsCommandList *cl, ID3D12Device *dev, ID3D12CommandQueue *queue)
{
    g_s_open = false;
    if (!g_shows.load(std::memory_order_acquire) || g_s_failed || cl == nullptr) return;
    if (g_sheap == nullptr)
    {
        UINT64 hz = 0; HRESULT h = heap(dev, 2u * RING, &g_sheap); if (SUCCEEDED(h)) h = buffer(dev, 16ull * RING, &g_sread); if (SUCCEEDED(h)) h = queue->GetTimestampFrequency(&hz);
        if (FAILED(h) || hz == 0) { drop(g_sheap); drop(g_sread); g_s_failed = true; return; }
        g_s_ms = 1000.0 / (double)hz; g_s = 0u; g_sn = 0ull;
    }
    if (g_sn >= RING)
    {   // what lies here is eight presents old
        const UINT64 *p = nullptr; D3D12_RANGE r{ g_s * 16u, g_s * 16u + 16u }, none{ 0, 0 };
        if (SUCCEEDED(g_sread->Map(0, &r, (void **)&p)) && p != nullptr)
        {
            const double ms = p[g_s * 2u + 1u] > p[g_s * 2u] ? (double)(p[g_s * 2u + 1u] - p[g_s * 2u]) * g_s_ms : 0.0; g_sread->Unmap(0, &none);
            if (ms < 100.0) { g_show_us.fetch_add((long long)(ms * 1000.0)); g_show_n.fetch_add(1ll); }
        }
    }
    cl->EndQuery(g_sheap, D3D12_QUERY_TYPE_TIMESTAMP, g_s * 2u); g_s_open = true;
}

void show_end(ID3D12GraphicsCommandList *cl)
{
    if (!g_s_open || cl == nullptr) return;
    g_s_open = false;
    cl->EndQuery(g_sheap, D3D12_QUERY_TYPE_TIMESTAMP, g_s * 2u + 1u);
    cl->ResolveQueryData(g_sheap, D3D12_QUERY_TYPE_TIMESTAMP, g_s * 2u, 2u, g_sread, g_s * 16ull);
    g_s = (g_s + 1u) % RING; ++g_sn;
}

void release()
{
    // The presents' heap stays: their thread may be in between. It is made once, for a device that lives as long as the add-on.
    if (g_on && g_w.n >= 100u) tell();
    g_on = false; g_shows.store(false, std::memory_order_release); g_w = window{}; g_seen = 0u;
    drop(g_heap); drop(g_read); drop(g_q); drop(g_cq);
}

bool last(shares &s) { std::lock_guard<std::mutex> lk(g_m); s = g_last; return g_have; }
}
