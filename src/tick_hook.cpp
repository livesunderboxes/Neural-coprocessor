// MGPU Bridge - PK9 FrameCapTick. See tick_hook.hpp.
#include <windows.h>
#include <unknwn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#include "auto_cap.hpp"
#include "diag.hpp"
#include "t119_keys.hpp"
#include "tick_hook.hpp"

#if defined(MGPU_ALT_HOOKS)
#include "safetyhook.hpp"
#endif

namespace mgpu::tickhook
{
#if defined(MGPU_ALT_HOOKS)
namespace
{
using pf_qi = void *(__cdecl *)(unsigned int);
using pf_mark = int (__cdecl *)(IUnknown *, void *);
constexpr unsigned int ID_MARKER = 0xD9984C05u;   // NvAPI_D3D_SetLatencyMarker; its parameters: version @0, frameID @8, markerType @16

safetyhook::InlineHook g_h{};
pf_mark g_real = nullptr;
std::atomic<bool> g_settled{false};
std::atomic<bool> g_seen{false};

int __cdecl det_mark(IUnknown *dev, void *params)
{
    if (params != nullptr)
    {
        std::uint64_t id = 0; std::uint32_t type = 0;
        std::memcpy(&id, static_cast<const char *>(params) + 8, sizeof id);
        std::memcpy(&type, static_cast<const char *>(params) + 16, sizeof type);
        if (type == 0u)
        {
            if (!g_seen.exchange(true, std::memory_order_relaxed))
                mgpu::diag::info("[MGPU][PK9] the game marks its steps for Reflex: the automatic cap can hold them before they read the input.");
            mgpu::autocap::tick((unsigned long long)id);
        }
        else if (type == 4u) mgpu::autocap::presenting((unsigned long long)id);
    }
    return g_real(dev, params);
}
}
#endif

void try_install()
{
#if defined(MGPU_ALT_HOOKS)
    if (g_settled.load(std::memory_order_relaxed)) return;
    HMODULE nv = GetModuleHandleW(L"nvapi64.dll");
    if (nv == nullptr) return;                                  // not loaded yet: asked again at the next present
    if (g_settled.exchange(true)) return;
    const pf_qi q = reinterpret_cast<pf_qi>(reinterpret_cast<void *>(GetProcAddress(nv, "nvapi_QueryInterface")));
    void *const target = q != nullptr ? q(ID_MARKER) : nullptr;
    if (target == nullptr) { mgpu::diag::warn("[MGPU][PK9] FrameCapTick=1, but this driver has no NvAPI_D3D_SetLatencyMarker. The automatic cap holds in Present."); return; }
    auto h = safetyhook::InlineHook::create(target, reinterpret_cast<void *>(&det_mark), safetyhook::InlineHook::StartDisabled);
    if (!h) { mgpu::diag::warn("[MGPU][PK9] FrameCapTick=1, but the marker function could not be hooked. The automatic cap holds in Present."); return; }
    g_h = std::move(*h);
    g_real = g_h.original<pf_mark>();                           // before enable(): another thread may be in it at once
    if (!g_h.enable().has_value()) { mgpu::diag::warn("[MGPU][PK9] FrameCapTick=1, but the marker function could not be patched. The automatic cap holds in Present."); return; }
    char l[200];
    snprintf(l, sizeof l, "[MGPU][PK9] FrameCapTick=1: hook live on NvAPI_D3D_SetLatencyMarker %p. Waiting for the game's markers.", target);
    mgpu::diag::info(l);
#else
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) mgpu::diag::warn("[MGPU][PK9] FrameCapTick=1, but this build carries no hook library. The automatic cap holds in Present.");
#endif
}

void uninstall()
{
#if defined(MGPU_ALT_HOOKS)
    if (g_settled.exchange(true)) g_h.reset();                  // the function gets its bytes back
#endif
}
}
