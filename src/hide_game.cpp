// MGPU Bridge - PK23. See hide_game.hpp.
#include "hide_game.hpp"
#include "hide_trial.hpp"
#include "diag.hpp"
#include "gpu1_context.hpp"
#include <windows.h>
#include <dxgi1_3.h>
#include <algorithm>
#include <atomic>
#include <cstdio>

namespace mgpu::hidegame
{
namespace
{
std::atomic<bool> g_on{false}, g_back{false};    // g_on: the game's thread has something to look after; g_back: keep its picture back
std::atomic<bool> g_changed{true}, g_no{false};  // g_no: this chain cannot
bool g_small = false;                            // the game's thread: what the chain was told last
unsigned g_said = 0u;
hidetrial::trial g_t;                            // bridge thread
double g_wait = 0.0, g_wait_w[hidetrial::WAYS] = {}; unsigned g_wait_n = 0u; ULONGLONG g_since = 0ull; unsigned g_frames = 0u;

const char *name(unsigned w) { return w == 0u ? "as before" : w == 1u ? "the game's picture kept back" : w == 2u ? "our work first" : "both"; }
void apply() { g_back.store((g_t.bits() & 1u) != 0u, std::memory_order_release); }
}

void arm(int hide, int first_, bool second_queue, bool timed)
{
    const unsigned on = (hide == 2 ? 1u : 0u) | (first_ == 2 && second_queue ? 2u : 0u), may = (hide == 1 ? 1u : 0u) | (first_ == 1 && second_queue ? 2u : 0u);
    g_t.begin(timed ? may : 0u, on); g_wait = 0.0; g_wait_n = g_frames = 0u; for (double &w : g_wait_w) w = 0.0; g_since = GetTickCount64();
    g_no.store(false); apply();
    if (hide != 0) g_on.store(true, std::memory_order_release);
    if ((on | may) == 0u) return;
    char l[420];
    snprintf(l, sizeof l, "[MGPU][PK23] HideGame=%d QueueFirst=%d%s. %s", hide, first_, first_ != 0 && !second_queue ? " (the second queue could not be made)" : "",
             may == 0u ? "On without asking." : timed ? "They are tried out: four ways in turns, about two minutes of play. What helps is kept."
                                                      : "Trying them out needs CardTimes=1: nothing is changed.");
    mgpu::diag::info(l);
}

void frame(double ms, double wait, bool generated)
{
    if (g_t.done) return;
    const bool was = g_t.running(); const unsigned r = g_t.round, p = g_t.place; const size_t n = g_t.block.size();
    const auto what = g_t.frame(ms, generated); ++g_frames;
    if (was && (g_t.block.size() != n || what > hidetrial::trial::BEGUN)) { g_wait += wait; ++g_wait_n; }
    if (what == hidetrial::trial::NOTHING) return;
    char l[640];
    if (what != hidetrial::trial::BEGUN)
    {
        const double w = g_wait_n != 0u ? g_wait / g_wait_n : 0.0; g_wait_w[g_t.last_way] += w / hidetrial::ROUNDS;
        const ULONGLONG now = GetTickCount64(); const double s = (double)(now - g_since) / 1000.0;
        snprintf(l, sizeof l, "[MGPU][PK23] round %u of %u, block %u (%s): %.2f ms on the neural card, %.2f of them before the first list starts, %.1f frames a second",
                 r + 1u, hidetrial::ROUNDS, p + 1u, name(g_t.last_way), g_t.last, w, s > 0.0 ? g_frames / s : 0.0);
        mgpu::diag::info(l);
    }
    g_wait = 0.0; g_wait_n = g_frames = 0u; g_since = GetTickCount64(); apply();
    if (what != hidetrial::trial::DONE) return;
    snprintf(l, sizeof l, "[MGPU][PK23] RESULT, ms a frame has the neural card (of them before its first list starts): as before %.2f (%.2f), the game's picture kept back %.2f (%.2f), "
             "our work first %.2f (%.2f), both %.2f (%.2f) | keeping the picture back: %+.2f +- %.2f, %s | our work first: %+.2f +- %.2f, %s",
             g_t.mean[0], g_wait_w[0], g_t.mean[1], g_wait_w[1], g_t.mean[2], g_wait_w[2], g_t.mean[3], g_wait_w[3],
             g_t.gain[0], g_t.err[0], (g_t.may & 1u) == 0u ? "not tried" : (g_t.kept & 1u) != 0u ? "KEPT" : "dropped",
             g_t.gain[1], g_t.err[1], (g_t.may & 2u) == 0u ? "not tried" : (g_t.kept & 2u) != 0u ? "KEPT" : "dropped");
    mgpu::diag::info(l);
}

bool first() { return (g_t.bits() & 2u) != 0u; }
void disarm() { g_t.begin(0u, 0u); apply(); }
void chain_changed() { g_changed.store(true, std::memory_order_release); }

void present(void *game_chain)
{
    if (!g_on.load(std::memory_order_acquire) || game_chain == nullptr) return;
    if (g_changed.exchange(false)) { g_small = false; g_no.store(false); }               // new buffers are shown whole
    const bool want = g_back.load(std::memory_order_acquire) && mgpu::gpu1::dcomp_visual_rooted();
    if (want == g_small || (want && g_no.load(std::memory_order_relaxed))) return;
    IDXGISwapChain2 *c = nullptr; DXGI_SWAP_CHAIN_DESC1 d{}; UINT w = 0u, h = 0u;
    HRESULT hr = static_cast<IUnknown *>(game_chain)->QueryInterface(IID_PPV_ARGS(&c));
    if (SUCCEEDED(hr)) hr = c->GetDesc1(&d);
    if (SUCCEEDED(hr))
    {
        w = want ? std::max<UINT>(d.Width / 32u, 8u) : d.Width; h = want ? std::max<UINT>(d.Height / 32u, 8u) : d.Height;
        hr = c->SetSourceSize(w, h);
    }
    if (c != nullptr) c->Release();
    if (FAILED(hr)) g_no.store(true); else g_small = want;
    if (SUCCEEDED(hr) && g_said >= 4u) return;                                           // 26 changes while it is tried out: the first few are enough
    ++g_said; char l[260];
    if (FAILED(hr)) snprintf(l, sizeof l, "[MGPU][PK23] the game's swap chain would not show %s of its picture (0x%08X). It is left as it is.", want ? "only a corner" : "all", (unsigned)hr);
    else snprintf(l, sizeof l, "[MGPU][PK23] the game's swap chain (%ux%u) now shows %ux%u of it: %s.", d.Width, d.Height, w, h, want ? "the neural picture lies over it" : "all of it again");
    if (FAILED(hr)) mgpu::diag::warn(l); else mgpu::diag::info(l);
}
}
