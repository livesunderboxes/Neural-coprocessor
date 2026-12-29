#pragma once

// PK1: the block format and both kernels (compiled at run time, cs_5_0; ENCODE defined for the packer).
//
// Every 8x8 block becomes exactly 64 bytes, whatever is in it: the volume on the bus is constant and any block can be
// read on its own. A block is one of two kinds; the packer works out the error of both and keeps the better one.
//
//   Bands (step 0..47). The colours become brightness and two colour differences, each goes through an 8x8 cosine
//   transform, and the 192 numbers fall into 19 frequency bands. A band is stored with as many bits as its largest
//   number needs. One step size is used for the whole block: the finest with which everything fits.
//     6 bits step | 19 x 4 bits width (0 = empty band, else width - 1) | the numbers, band after band, sign in bit 0
//   Lines (step = 63), for text and hard edges. Four 4x4 quarters, each two 10-bit end colours and 16 places between.
//     6 bits | 4 x ( 30 bits end 0 | 30 bits end 1 | 16 x 4 bits place )
//
// All 64 threads of a group work at once: each tries one step size, and each finds its own bits by arithmetic from
// the widths, never by reading along the block.

namespace mgpu::pack
{
const char kCodecHLSL[] = R"HLSL(
cbuffer C : register(b0) { uint W, H, Pitch, Kind; };   // Kind: 0 = 10:10:10:2, 1 = RGBA8, 2 = BGRA8
#define BITS 512
#define HDR 82
static const float CW = 0.5;                 // the eye is less sensitive to color differences
static const float YW = 1.2247449;           // brightness against them, so equal steps cost equal error
static const uint PLACE[64] = {0,257,514,4611,772,4869,8966,1046,4369,8722,12819,13076,17173,21286,5174,9223,16930,21027,25380,29477,33606,13398,17431,21543,25139,37684,41781,45926,25718,29751,33863,37896,49988,54085,58246,42134,46167,50279,54296,58408,62293,66470,62646,66679,70791,74808,78920,83032,70598,87254,91287,95399,99432,103544,107656,111768,115942,119991,124103,128168,132280,136392,140504,144616}; // band and place in the band, for brightness and for color
static const float BASIS[64] = {0.35355339,0.35355339,0.35355339,0.35355339,0.35355339,0.35355339,0.35355339,0.35355339,0.49039264,0.41573481,0.27778512,0.09754516,-0.09754516,-0.27778512,-0.41573481,-0.49039264,0.46193977,0.19134172,-0.19134172,-0.46193977,-0.46193977,-0.19134172,0.19134172,0.46193977,0.41573481,-0.09754516,-0.49039264,-0.27778512,0.27778512,0.49039264,0.09754516,-0.41573481,0.35355339,-0.35355339,-0.35355339,0.35355339,0.35355339,-0.35355339,-0.35355339,0.35355339,0.27778512,-0.49039264,0.09754516,0.41573481,-0.41573481,-0.09754516,0.49039264,-0.27778512,0.19134172,-0.46193977,0.46193977,-0.19134172,-0.19134172,0.46193977,-0.46193977,0.19134172,0.09754516,-0.27778512,0.41573481,-0.49039264,0.49039264,-0.41573481,0.27778512,-0.09754516};
static const uint CNT[19] = {1,2,3,4,5,6,15,13,15, 1,2,7,18,36, 1,2,7,18,36};
groupshared float3 g_a[64]; groupshared float3 g_b[64];
groupshared float3 g_c[64]; groupshared float3 g_e0[4]; groupshared float3 g_e1[4]; groupshared uint g_ea; groupshared uint g_eb; groupshared uint g_lines;
groupshared uint g_max[19]; groupshared uint g_step; groupshared uint g_words[16]; groupshared uint g_w[19]; groupshared uint g_off[19];
float basis(uint k, uint n) { return BASIS[k * 8 + n]; }
float stepOf(uint i) { return exp2(((float)i - 4.0) / 4.0); }
uint quant(float m, float s) { return (uint)floor(m / s + 0.5); }
uint widthOf(uint q) { return q ? firstbithigh(q) + 2 : 0; }
void place(uint t, out uint3 band, out uint3 rank)
{
  uint p = PLACE[t], c = (p >> 8) & 15; band = uint3(p & 15, 9 + c, 14 + c); rank = uint3((p >> 4) & 15, p >> 12, p >> 12);
}
uint pack10(float3 c) { uint3 u = (uint3)c; return u.r | (u.g << 10) | (u.b << 20); }
float3 unpack10(uint v) { return float3(v & 1023, (v >> 10) & 1023, (v >> 20) & 1023); }
)HLSL"
R"HLSL(#ifdef ENCODE
ByteAddressBuffer Src : register(t0);
RWByteAddressBuffer Dst : register(u0);
void put(uint at, uint w, uint code) { InterlockedOr(g_words[at >> 5], code << (at & 31)); if ((at & 31) + w > 32) InterlockedOr(g_words[(at >> 5) + 1], code >> (32 - (at & 31))); }
[numthreads(8, 8, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupIndex, uint3 tid : SV_GroupThreadID)
{
  uint i;
  if (t < 19) g_max[t] = 0; if (t < 16) g_words[t] = 0; if (t == 0) { g_step = 63; g_ea = 0; g_eb = 0; }
  uint2 at = min(g.xy * 8 + tid.xy, uint2(W - 1, H - 1)); uint raw = Src.Load(at.y * Pitch + at.x * 4); float3 c;
  if (Kind == 0) c = unpack10(raw);
  else { c = float3(raw & 255, (raw >> 8) & 255, (raw >> 16) & 255) * (1023.0 / 255.0); if (Kind == 2) c = c.bgr; }
  g_c[t] = c;
  float o = (c.r - c.b) * 0.70710678, m = (c.r + c.b) * 0.5;
  g_a[t] = float3((m + c.g) * 0.5 * YW, o * CW, (c.g - m) * CW);
  GroupMemoryBarrierWithGroupSync();
  float3 x = 0; [unroll] for (i = 0; i < 8; ++i) x += g_a[tid.y * 8 + i] * basis(tid.x, i);
  g_b[t] = x;
  GroupMemoryBarrierWithGroupSync();
  x = 0; [unroll] for (i = 0; i < 8; ++i) x += g_b[i * 8 + tid.x] * basis(tid.y, i);
  uint3 band, rank; place(t, band, rank);
  [unroll] for (i = 0; i < 3; ++i) InterlockedMax(g_max[band[i]], asuint(abs(x[i])));
  GroupMemoryBarrierWithGroupSync();
  if (t < 48) { uint n = HDR; float s = stepOf(t); bool ok = true; [loop] for (i = 0; i < 19; ++i) { uint w = widthOf(quant(asfloat(g_max[i]), s)); ok = ok && w <= 16; n += w * CNT[i]; } if (ok && n <= BITS) InterlockedMin(g_step, t); }
  GroupMemoryBarrierWithGroupSync();
  if (t < 4)
  { // the line through the 16 colors of a quarter: main direction by repeated multiplication
    uint2 q = uint2(t & 1, t >> 1) * 4; float3 m = 0, lo, hi; float3x3 V = 0; [loop] for (i = 0; i < 16; ++i) m += g_c[(q.y + (i >> 2)) * 8 + q.x + (i & 3)]; m /= 16.0;
    [loop] for (i = 0; i < 16; ++i) { float3 d = g_c[(q.y + (i >> 2)) * 8 + q.x + (i & 3)] - m; V[0] += d * d.x; V[1] += d * d.y; V[2] += d * d.z; }
    float3 a = (V[0].x >= V[1].y && V[0].x >= V[2].z) ? V[0] : V[1].y >= V[2].z ? V[1] : V[2]; a = normalize(a + 1e-6);
    [unroll] for (i = 0; i < 4; ++i) a = normalize(mul(V, a) + 1e-9);
    float mn = 1e9, mx = -1e9; [loop] for (i = 0; i < 16; ++i) { float d = dot(g_c[(q.y + (i >> 2)) * 8 + q.x + (i & 3)] - m, a); mn = min(mn, d); mx = max(mx, d); }
    g_e0[t] = clamp(floor(m + mn * a + 0.5), 0.0, 1023.0); g_e1[t] = clamp(floor(m + mx * a + 0.5), 0.0, 1023.0);
  }
  GroupMemoryBarrierWithGroupSync();
  float st = stepOf(g_step); float3 lost; // the transform keeps energy, so the error can be read off here without going back
  [unroll] for (i = 0; i < 3; ++i) lost[i] = abs(x[i]) - (float)quant(abs(x[i]), st) * st;
  lost *= sign(x) / float3(YW, CW, CW);
  InterlockedAdd(g_ea, (uint)min(4.0 * (3.0 * lost.x * lost.x - lost.x * lost.z + 0.75 * lost.z * lost.z + lost.y * lost.y), 6e7));
  uint part = (tid.x >> 2) + (tid.y >> 2) * 2, inner = (tid.y & 3) * 4 + (tid.x & 3); float3 e0 = g_e0[part], along = g_e1[part] - e0;
  uint idx = (uint)clamp(floor(dot(g_c[t] - e0, along) / max(dot(along, along), 1.0) * 15.0 + 0.5), 0.0, 15.0); float3 miss = floor(e0 + along * ((float)idx / 15.0) + 0.5) - g_c[t];
  InterlockedAdd(g_eb, (uint)min(4.0 * dot(miss, miss), 6e7));
  GroupMemoryBarrierWithGroupSync();
  if (t == 0)
  {
    g_lines = (g_step == 63 || g_eb < g_ea) ? 1 : 0; InterlockedOr(g_words[0], g_lines ? 63 : g_step);
    uint n = HDR; [loop] for (i = 0; i < 19; ++i) { uint w = widthOf(quant(asfloat(g_max[i]), st)); g_w[i] = w; g_off[i] = n; n += w * CNT[i]; }
  }
  GroupMemoryBarrierWithGroupSync();
  if (g_lines)
  {
    if (inner == 0) { put(6 + part * 124, 30, pack10(g_e0[part])); put(36 + part * 124, 30, pack10(g_e1[part])); }
    put(66 + part * 124 + inner * 4, 4, idx);
  }
  else
  {
    if (t < 19) { uint w = g_w[t]; put(6 + t * 4, 4, w ? w - 1 : 0); }
    [unroll] for (i = 0; i < 3; ++i) { uint w = g_w[band[i]]; if (w) put(g_off[band[i]] + rank[i] * w, w, (min(quant(abs(x[i]), st), (1u << (w - 1)) - 1) << 1) | (x[i] < 0 ? 1 : 0)); }
  }
  GroupMemoryBarrierWithGroupSync();
  if (t < 4) Dst.Store4((g.y * ((W + 7) / 8) + g.x) * 64 + t * 16, uint4(g_words[t * 4], g_words[t * 4 + 1], g_words[t * 4 + 2], g_words[t * 4 + 3]));
}
#else
ByteAddressBuffer Src : register(t0);
RWTexture2D<float4> Dst : register(u0);
uint bits(uint at, uint w) { uint v = g_words[at >> 5] >> (at & 31); if ((at & 31) + w > 32) v |= g_words[(at >> 5) + 1] << (32 - (at & 31)); return v & ((1u << w) - 1); }
[numthreads(8, 8, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupIndex, uint3 tid : SV_GroupThreadID)
{
  uint i;
  if (t < 4) { uint4 v = Src.Load4((g.y * ((W + 7) / 8) + g.x) * 64 + t * 16); g_words[t * 4] = v.x; g_words[t * 4 + 1] = v.y; g_words[t * 4 + 2] = v.z; g_words[t * 4 + 3] = v.w; }
  GroupMemoryBarrierWithGroupSync();
  if (t == 0) { uint n = HDR; [loop] for (i = 0; i < 19; ++i) { uint w = bits(6 + i * 4, 4); w = w ? w + 1 : 0; g_w[i] = w; g_off[i] = n; n += w * CNT[i]; } g_step = g_words[0] & 63; }
  GroupMemoryBarrierWithGroupSync();
  uint3 band, rank; place(t, band, rank); float st = stepOf(g_step); float3 x = 0;
  [unroll] for (i = 0; i < 3; ++i) { uint w = g_w[band[i]]; if (w) { uint c = bits(g_off[band[i]] + rank[i] * w, w); float q = (float)(c >> 1) * st; x[i] = (c & 1) ? -q : q; } }
  g_a[t] = x;
  GroupMemoryBarrierWithGroupSync();
  x = 0; [unroll] for (i = 0; i < 8; ++i) x += g_a[tid.y * 8 + i] * basis(i, tid.x);
  g_b[t] = x;
  GroupMemoryBarrierWithGroupSync();
  x = 0; [unroll] for (i = 0; i < 8; ++i) x += g_b[i * 8 + tid.x] * basis(i, tid.y);
  float y = x.x / YW, o = x.y / CW * 0.70710678, cg = x.z / CW, m = y - cg * 0.5;
  float3 rgb = float3(m + o, m + cg, m - o);
  if (g_step == 63) { uint part = (tid.x >> 2) + (tid.y >> 2) * 2; float3 e0 = unpack10(bits(6 + part * 124, 30)), e1 = unpack10(bits(36 + part * 124, 30)); rgb = floor(e0 + (e1 - e0) * ((float)bits(66 + part * 124 + ((tid.y & 3) * 4 + (tid.x & 3)) * 4, 4) / 15.0) + 0.5); }
  uint2 p = g.xy * 8 + tid.xy; if (p.x < W && p.y < H) Dst[p] = float4(saturate(rgb / 1023.0), 1);
}
#endif
)HLSL";
}
