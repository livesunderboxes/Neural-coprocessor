// MGPU Bridge - PK4 LaneDump. See lane_dump.hpp.

#include "lane_dump.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cwchar>
#include <thread>
#include <vector>

#include "diag.hpp"

namespace mgpu::lanedump
{
namespace
{
unsigned g_left = 0u, g_done = 0u;
lane g_l[2];
unsigned g_w = 0u, g_h = 0u, g_x = 0u, g_y = 0u;
ID3D12Resource *g_rb = nullptr;
unsigned long long g_next = 600ull, g_recorded = 0ull;
std::thread *g_writer = nullptr;
std::atomic<bool> g_busy{false};

void join() { if (g_writer != nullptr) { g_writer->join(); delete g_writer; g_writer = nullptr; } }

void write(const unsigned char *data, size_t bytes, unsigned long long f, unsigned n)
{
    wchar_t dir[MAX_PATH] = {}, path[MAX_PATH + 64];
    const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", dir, MAX_PATH - 32);
    if (len != 0 && len < MAX_PATH - 32)
    {
        wcscat_s(dir, L"\\DualGPU-DLSS5"); CreateDirectoryW(dir, nullptr);
        wcscat_s(dir, L"\\lanes"); CreateDirectoryW(dir, nullptr);
        _snwprintf_s(path, _TRUNCATE, L"%ls\\sample-%02u.bin", dir, n);
        FILE *o = nullptr;
        if (_wfopen_s(&o, path, L"wb") == 0 && o != nullptr)
        {
            const unsigned head[16] = { 0x314C4B50u /* PKL1 */, g_w, g_h, (unsigned)g_l[0].fmt, (unsigned)g_l[1].fmt, g_l[0].w, g_l[0].h, g_x, g_y, (unsigned)f };
            const bool ok = fwrite(head, 1, sizeof head, o) == sizeof head && fwrite(data, 1, bytes, o) == bytes;
            fclose(o);
            char l[200];
            snprintf(l, sizeof l, "[MGPU][PK4] LaneDump: sample %u %s (f=%llu, %ux%u of %ux%u).", n, ok ? "written" : "could not be written", f, g_w, g_h, g_l[0].w, g_l[0].h);
            mgpu::diag::info(l);
        }
    }
    g_busy.store(false, std::memory_order_release);
}
}

void arm(ID3D12Device *ndev, unsigned samples, const lane &depth, const lane &vectors)
{
    release();
    if (samples == 0u || ndev == nullptr) return;
    g_l[0] = depth; g_l[1] = vectors;
    if (depth.w == 0u || depth.w != vectors.w || depth.h != vectors.h ||
        depth.fmt != DXGI_FORMAT_R32_FLOAT || vectors.fmt != DXGI_FORMAT_R16G16_FLOAT)
    {
        mgpu::diag::info("[MGPU][PK4] LaneDump: these lanes are not the kind it samples (32-bit depth and 16-bit vectors of one size) - off.");
        return;
    }
    g_w = std::min(depth.w, 2048u) & ~7u; g_h = std::min(depth.h, 1024u) & ~7u;
    g_x = ((depth.w - g_w) / 2u) & ~7u;   g_y = ((depth.h - g_h) / 2u) & ~7u;
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = (UINT64)g_w * g_h * 8u; d.Height = 1; d.DepthOrArraySize = 1;
    d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_rb))))
    { g_rb = nullptr; return; }
    g_left = std::min(samples, 16u); g_done = 0u; g_next = 600ull; g_recorded = 0ull;
    char l[200];
    snprintf(l, sizeof l, "[MGPU][PK4] LaneDump=%u: samples of the depth and vector lanes go to %%LOCALAPPDATA%%\\DualGPU-DLSS5\\lanes.", g_left);
    mgpu::diag::info(l);
}

void record(ID3D12GraphicsCommandList *cl, ID3D12Resource *nxfer, unsigned long long slot_off, unsigned long long f, bool fresh)
{
    if (g_left == 0u || g_rb == nullptr || !fresh || f < g_next || g_recorded != 0ull || g_busy.load(std::memory_order_acquire)) return;
    join();
    UINT64 at = 0;
    for (const lane &l : g_l)
        for (unsigned y = 0; y < g_h; ++y, at += (UINT64)g_w * 4u)
            cl->CopyBufferRegion(g_rb, at, nxfer, slot_off + l.off + (UINT64)(g_y + y) * l.pitch + (UINT64)g_x * 4u, (UINT64)g_w * 4u);
    g_recorded = f;
}

void finished(unsigned long long f)
{
    if (g_recorded == 0ull || g_recorded != f) return;
    g_recorded = 0ull; g_next = f + 300ull;
    void *p = nullptr;
    const size_t bytes = (size_t)g_w * g_h * 8u;
    const D3D12_RANGE all{ 0, bytes };
    if (FAILED(g_rb->Map(0, &all, &p)) || p == nullptr) { g_left = 0u; return; }
    --g_left; ++g_done;
    g_busy.store(true, std::memory_order_release);
    g_writer = new std::thread([p, bytes, f, n = g_done] { write((const unsigned char *)p, bytes, f, n); });   // mapped until release()
}

void release()
{
    join();
    if (g_rb != nullptr) { g_rb->Release(); g_rb = nullptr; }
    g_left = 0u; g_recorded = 0ull; g_busy.store(false);
}
}
