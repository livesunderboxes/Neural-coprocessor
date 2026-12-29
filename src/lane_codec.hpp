#pragma once

// PK5: the depth and vector format and its kernels (compiled at run time, cs_5_0; MEASURE, PLAN, WRITE or DECODE defined).
// Not related to the picture's format in pack_codec.hpp, which stays as it is.
//
// WHY IT IS NOT "EVERY BLOCK THE SAME SIZE"
//   Most 8x8 blocks lie on one surface: a plane predicts their depth, and a plane plus their own depth predicts their
//   motion, nearly to the last bit. The few on hair, fences and leaves need ten times the room. So the FRAME has a fixed size -
//   the copy never changes - and its blocks share it: one accuracy for all of them, the finest with which everything fits.
//
// ACCURACY, level 0..15
//   The motion step is 2^(level - 10) pixels, the depth step the same power / 64 as a fraction of the value (depth is handled as
//   the integer behind the float, where equal steps are equal fractions). The error is at most half a step. Level 15 is the
//   floor: predictions only, three words a block, so a frame always fits.
//
// THE FRAME (32-bit words)
//   0 level | 1 words used | 2..3 zero
//   4 ..    for every 64 x 64 tile: where its data starts, then the size of its 64 blocks in words, a byte each (17 words)
//   then    the blocks
// THE BLOCK
//   header  bits 0-1 depth kind | 2-3 motion kind | 4-8, 9-13, 14-18 bits per value for depth, x, y | 19-22 motion level
//   depth   0: lowest value | 1: plane (value, two slopes relative to it) and lowest remainder | 2: near / far mask and two lowest values
//   motion  0: lowest x, y | 1: plane for each | 2: plane and a share of how far the depth is off its own plane | 3: lowest x, y
//           for the near and for the far pixels, told apart by the depth just decoded
//   values  64 of each, in row order
//
// The writer measures motion against the depth the other card will have, not against the original, and never uses more
// words than the block was given: if the rounding of the depth costs a bit, that block's motion takes a coarser step.

namespace mgpu::lanes
{
const char kLaneHLSL[] = R"HLSL(
cbuffer C : register(b0) { uint W, H, DPitch, MPitch, Room, Flags, Tiles, TilesX; };  // Room: words for the blocks. Flags: 1 = depth grows with distance, 2 = write depth, 4 = write motion
#define LO 0x33800000
#define DATA (4 + Tiles * 17)
static const float SXX = 336.0;   // the sum of x * x over a block, x = -3.5 .. 3.5
float2 at(uint i) { return float2((float)(i & 7) - 3.5, (float)(i >> 3) - 3.5); }
int order(float d) { uint r = asuint(d); return r >= 0x73800000 || r <= LO ? 0 : (int)(r - LO); }      // below 2^30 for all it takes, up to 2e31; negative, infinite and NaN: 0
float value(int v) { return v <= 0 ? 0.0 : asfloat((uint)v + LO); }
int depthShift(uint l) { return l < 15 ? (int)l + 7 : 31; }
float motionStep(uint l) { return l < 15 ? exp2((float)l - 10.0) : 1048576.0; }
uint len(uint v) { return v ? firstbithigh(v) + 1 : 0; }
uint quantD(uint r, int s) { return (r + (1u << (s - 1))) >> s; }
uint quantM(float r, float s) { return (uint)floor(max(r, 0.0) / s + 0.5); }
float hf(float v) { return f16tof32(f32tof16(v)); }
int planeD(float3 p, float2 x) { precise float v = p.x * (1.0 + p.y * x.x + p.z * x.y); return order(v); }
float2 planeM(float2 a, float2 b, float2 c, float2 x) { precise float2 v = a + b * x.x + c * x.y; return v; }

#ifndef DECODE
ByteAddressBuffer Depth : register(t0);
ByteAddressBuffer Motion : register(t1);
RWByteAddressBuffer Dst : register(u0);
RWByteAddressBuffer Tmp : register(u1);    // a block's size at every level (16 bytes), then every tile's (16 words)
#define TMP_TILES (Tiles * 1024)
int srcD(uint2 b, uint i) { uint2 p = min(b * 8 + uint2(i & 7, i >> 3), uint2(W - 1, H - 1)); float d = asfloat(Depth.Load(p.y * DPitch + p.x * 4)); return order((Flags & 1) ? 1.0 - d : d); }
float2 srcM(uint2 b, uint i)
{
  uint2 p = min(b * 8 + uint2(i & 7, i >> 3), uint2(W - 1, H - 1)); uint m = Motion.Load(p.y * MPitch + p.x * 4);
  if ((m & 0x7C00) == 0x7C00) m &= 0xFFFF0000; if ((m & 0x7C000000) == 0x7C000000) m &= 0xFFFF;         // infinity and NaN: 0
  return float2(f16tof32(m & 0xFFFF), f16tof32(m >> 16));
}
struct dfit { int lo, hi, mid, near0, far0, rest; float3 p; uint3 range; };                          // range: per depth kind
struct mfit { float2 lo, a, b, c, k, near0, far0, rest1, rest2, r0, r1, r2, r3, noise; };                // r0..r3: range per motion kind
#endif

// The depth's own plane and span: what motion kind 2 is built on. Both cards work it out from the same decoded depth.
struct lean { float d0, m, x, y, inv; };
lean leanOf(float d0, float3 s, int lo, int top) { lean n; n.d0 = d0; n.m = s.x / 64.0; n.x = s.y / SXX; n.y = s.z / SXX; n.inv = top > lo ? 1.0 / (value(top) - value(lo)) : 0.0; return n; }
float off(lean n, float d, float2 x) { precise float v = ((d - n.d0) - (n.m + n.x * x.x + n.y * x.y)) * n.inv; return v; }
)HLSL"
R"HLSL(
#if defined(MEASURE) || defined(WRITE)
#ifdef WRITE
groupshared int g_d[4096];     // the depth as the other card will have it
#define USED(b, t, i) g_d[(t) * 64 + (i)]
#else
#define USED(b, t, i) srcD(b, i)
#endif
dfit fitDepth(uint2 b)
{
  dfit r = (dfit)0; r.lo = 0x7FFFFFFF; uint i; float d0 = value(srcD(b, 0)); float3 s = 0;
  [loop] for (i = 0; i < 64; ++i) { int v = srcD(b, i); r.lo = min(r.lo, v); r.hi = max(r.hi, v); float d = value(v) - d0; s += d * float3(1.0, at(i)); }
  float a = d0 + s.x / 64.0; if (a > 1e-7) r.p = float3(a, hf(s.y / SXX / a), hf(s.z / SXX / a));
  r.mid = (r.lo + r.hi) >> 1; int4 e = int4(0x7FFFFFFF, -1, 0x7FFFFFFF, -1); int2 q = int2(2147483647, -2147483647);
  [loop] for (i = 0; i < 64; ++i)
  {
    int v = srcD(b, i), o = v - planeD(r.p, at(i)); q = int2(min(q.x, o), max(q.y, o));
    if (v > r.mid) e.xy = int2(min(e.x, v), max(e.y, v)); else e.zw = int2(min(e.z, v), max(e.w, v));
  }
  if (e.y < 0) e.xy = 0; if (e.w < 0) e.zw = 0; r.near0 = e.x; r.far0 = e.z; r.rest = q.x;
  r.range = uint3((uint)(r.hi - r.lo), (uint)(q.y - q.x), (uint)max(e.y - e.x, e.w - e.z)); return r;
}
mfit fitMotion(uint2 b, uint t, out lean n, out int mid)
{
  mfit r = (mfit)0; uint i; float2 m0 = srcM(b, 0), hi = m0, sm = 0, sx = 0, sy = 0; r.lo = m0; int v0 = USED(b, t, 0), lo = v0, top = v0; float d0 = value(v0); float3 s = 0;
  [loop] for (i = 0; i < 64; ++i)
  {
    float2 x = at(i), m = srcM(b, i), o = m - m0; r.lo = min(r.lo, m); hi = max(hi, m); sm += o; sx += o * x.x; sy += o * x.y;
    int v = USED(b, t, i); lo = min(lo, v); top = max(top, v); precise float3 d = (value(v) - d0) * float3(1.0, x); precise float3 e = s + d; s = e;
  }
  r.r0 = hi - r.lo; mid = (lo + top) >> 1; n = leanOf(d0, s, lo, top);
  r.a = m0 + sm / 64.0; r.b = float2(hf(sx.x / SXX), hf(sx.y / SXX)); r.c = float2(hf(sy.x / SXX), hf(sy.y / SXX));
  float2 p0 = 1e9, p1 = -1e9, a0 = 1e9, a1 = -1e9, b0 = 1e9, b1 = -1e9, nk = 0; float nn = 0;
  [loop] for (i = 0; i < 64; ++i)
  {
    float2 x = at(i), m = srcM(b, i), o = m - planeM(r.a, r.b, r.c, x); p0 = min(p0, o); p1 = max(p1, o); int v = USED(b, t, i);
    if (v > mid) { a0 = min(a0, m); a1 = max(a1, m); } else { b0 = min(b0, m); b1 = max(b1, m); }
    float z = off(n, value(v), x); nn += z * z; nk += z * (m - m0);
  }
  if (a1.x < a0.x) { a0 = 0; a1 = 0; } if (b1.x < b0.x) { b0 = 0; b1 = 0; }
  r.near0 = a0; r.far0 = b0; r.r3 = max(a1 - a0, b1 - b0); r.rest1 = p0; r.r1 = p1 - p0;
  if (nn > 1e-5) { float2 k = clamp(nk / nn, -60000.0, 60000.0); r.k = float2(hf(k.x), hf(k.y)); }
  p0 = 1e9; p1 = -1e9;
  [loop] for (i = 0; i < 64; ++i) { float2 x = at(i), o = srcM(b, i) - planeM(r.a, r.b, r.c, x) - r.k * off(n, value(USED(b, t, i)), x); p0 = min(p0, o); p1 = max(p1, o); }
  r.rest2 = p0; r.r2 = p1 - p0;
#ifdef MEASURE
  r.noise = abs(r.k) * n.inv * value(top) / 64.0;   // what the depth's own rounding, one step of it, will add to kind 2
#endif
  return r;
}
uint wordsD(dfit f, int s, out uint kind, out uint w)   // the depth's words in the block, without the header
{
  uint3 n = uint3(len(quantD(f.range.x, s)), len(quantD(f.range.y, s)), len(quantD(f.range.z, s))), c = uint3(1, 3, 4) + 2 * n;
  kind = c.y < c.x ? (c.z < c.y ? 2 : 1) : (c.z < c.x ? 2 : 0); w = kind == 0 ? n.x : kind == 1 ? n.y : n.z; return min(c.x, min(c.y, c.z));
}
uint2 lenM(float2 r, float s) { return uint2(len(quantM(r.x, s)), len(quantM(r.y, s))); }
uint wordsM(mfit f, float s, out uint kind, out uint2 w)
{
  uint2 n0 = lenM(f.r0, s), n1 = lenM(f.r1, s), n2 = lenM(f.r2 + f.noise * s, s), n3 = lenM(f.r3, s); uint4 c = uint4(1, 4, 5, 2) + 2 * uint4(n0.x + n0.y, n1.x + n1.y, n2.x + n2.y, n3.x + n3.y);
  uint m = min(min(c.x, c.y), min(c.z, c.w)); if (c.x == m) { kind = 0; w = n0; } else if (c.w == m) { kind = 3; w = n3; } else if (c.y == m) { kind = 1; w = n1; } else { kind = 2; w = n2; } return m;
}
#endif

#ifdef MEASURE
groupshared uint g_tot[16];
[numthreads(8, 8, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupIndex, uint3 tid : SV_GroupThreadID)
{
  if (t < 16) g_tot[t] = 0;
  GroupMemoryBarrierWithGroupSync();
  uint2 b = g.xy * 8 + tid.xy; uint tile = g.y * TilesX + g.x; uint size[4]; size[0] = size[1] = size[2] = size[3] = 0;
  if (b.x * 8 < W && b.y * 8 < H)
  {
    dfit d = fitDepth(b); lean n; int mid; mfit m = fitMotion(b, t, n, mid);
    [loop] for (uint l = 0; l < 16; ++l) { uint k, w; uint2 v; uint c = 1 + wordsD(d, depthShift(l), k, w) + wordsM(m, motionStep(l), k, v); size[l >> 2] |= c << ((l & 3) * 8); InterlockedAdd(g_tot[l], c); }
  }
  Tmp.Store4((tile * 64 + t) * 16, uint4(size[0], size[1], size[2], size[3]));
  GroupMemoryBarrierWithGroupSync();
  if (t < 16) Tmp.Store(TMP_TILES + (tile * 16 + t) * 4, g_tot[t]);
}
#endif

#ifdef PLAN
groupshared uint g_all[16]; groupshared uint g_part[64]; groupshared uint g_level;
[numthreads(64, 1, 1)]
void main(uint t : SV_GroupIndex)
{
  if (t < 16) g_all[t] = 0; if (t == 0) g_level = 15;
  GroupMemoryBarrierWithGroupSync();
  uint n = (Tiles + 63) / 64, from = min(t * n, Tiles), to = min(from + n, Tiles), i, l; uint own[16]; [unroll] for (l = 0; l < 16; ++l) own[l] = 0;
  [loop] for (i = from; i < to; ++i) { [unroll] for (l = 0; l < 4; ++l) { uint4 v = Tmp.Load4(TMP_TILES + i * 64 + l * 16); own[l * 4] += v.x; own[l * 4 + 1] += v.y; own[l * 4 + 2] += v.z; own[l * 4 + 3] += v.w; } }
  [unroll] for (l = 0; l < 16; ++l) InterlockedAdd(g_all[l], own[l]);
  GroupMemoryBarrierWithGroupSync();
  if (t < 16 && g_all[t] <= Room) InterlockedMin(g_level, t);
  GroupMemoryBarrierWithGroupSync();
  uint level = g_level, mine = 0; [unroll] for (l = 0; l < 16; ++l) if (l == level) mine = own[l]; g_part[t] = mine;
  GroupMemoryBarrierWithGroupSync();
  uint o = DATA; [loop] for (i = 0; i < t; ++i) o += g_part[i];
  [loop] for (i = from; i < to; ++i) { Dst.Store((4 + i * 17) * 4, o); o += Tmp.Load(TMP_TILES + (i * 16 + level) * 4); }
  if (t == 0) Dst.Store4(0, uint4(level, g_all[level], 0, 0));
}
#endif

#ifdef WRITE
groupshared uint g_size[64];
[numthreads(8, 8, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupIndex, uint3 tid : SV_GroupThreadID)
{
  uint2 b = g.xy * 8 + tid.xy; uint tile = g.y * TilesX + g.x, level = Dst.Load(0) & 15, i;
  uint size = (Tmp.Load((tile * 64 + t) * 16 + (level & 12)) >> ((level & 3) * 8)) & 255; g_size[t] = size;
  GroupMemoryBarrierWithGroupSync();
  uint o = Dst.Load((4 + tile * 17) * 4); [loop] for (i = 0; i < t; ++i) o += g_size[i];
  if (t < 16) Dst.Store((5 + tile * 17 + t) * 4, g_size[t * 4] | (g_size[t * 4 + 1] << 8) | (g_size[t * 4 + 2] << 16) | (g_size[t * 4 + 3] << 24));
  if (size != 0)
  {
    int s = depthShift(level); dfit f = fitDepth(b); uint kd, wd, at0 = o + 1, end = o + size; wordsD(f, s, kd, wd);
    uint2 mask = 0; uint acc = 0, n = 0, q;
    [loop] for (i = 0; i < 64; ++i) if (srcD(b, i) > f.mid) mask |= i < 32 ? uint2(1u << i, 0) : uint2(0, 1u << (i - 32));
    if (kd == 0) { Dst.Store(at0 * 4, (uint)f.lo); at0 += 1; }
    else if (kd == 1) { Dst.Store3(at0 * 4, uint3(asuint(f.p.x), f32tof16(f.p.y) | (f32tof16(f.p.z) << 16), asuint(f.rest))); at0 += 3; }
    else { Dst.Store4(at0 * 4, uint4(mask, (uint)f.near0, (uint)f.far0)); at0 += 4; }
    [loop] for (i = 0; i < 64; ++i)
    {
      int v = srcD(b, i), base = kd == 0 ? f.lo : kd == 1 ? planeD(f.p, at(i)) + f.rest : v > f.mid ? f.near0 : f.far0;
      q = quantD((uint)(v - base), s); g_d[t * 64 + i] = wd ? max(base + (int)(q << s), 0) : max(base, 0);
      if (wd) { acc |= q << n; n += wd; if (n >= 32) { Dst.Store(at0 * 4, acc); ++at0; n -= 32; acc = n ? q >> (wd - n) : 0; } }
    }
    lean e; int mid; mfit m = fitMotion(b, t, e, mid); uint km = 0, ml = level; uint2 wm = 0;
    [loop] for (; ml < 15; ++ml) { if (at0 + wordsM(m, motionStep(ml), km, wm) <= end) break; }
    if (ml == 15) { km = 0; wm = 0; }
    float z = motionStep(ml);
    if (km == 0) { Dst.Store(at0 * 4, f32tof16(m.lo.x) | (f32tof16(m.lo.y) << 16)); at0 += 1; }
    else if (km == 3) { Dst.Store2(at0 * 4, uint2(f32tof16(m.near0.x) | (f32tof16(m.near0.y) << 16), f32tof16(m.far0.x) | (f32tof16(m.far0.y) << 16))); at0 += 2; }
    else
    {
      m.a += km == 1 ? m.rest1 : m.rest2;
      Dst.Store4(at0 * 4, uint4(asuint(m.a.x), asuint(m.a.y), f32tof16(m.b.x) | (f32tof16(m.b.y) << 16), f32tof16(m.c.x) | (f32tof16(m.c.y) << 16))); at0 += 4;
      if (km == 2) { Dst.Store(at0 * 4, f32tof16(m.k.x) | (f32tof16(m.k.y) << 16)); at0 += 1; }
    }
    [loop] for (uint axis = 0; axis < 2; ++axis)
    {
      uint w = axis ? wm.y : wm.x; acc = 0; n = 0;
      if (w) [loop] for (i = 0; i < 64; ++i)
      {
        float2 x = at(i), p; int v = g_d[t * 64 + i];
        if (km == 0) p = m.lo; else if (km == 3) p = v > mid ? m.near0 : m.far0; else { p = planeM(m.a, m.b, m.c, x); if (km == 2) p += m.k * off(e, value(v), x); }
        float2 r = srcM(b, i) - p; q = min(quantM(axis ? r.y : r.x, z), (1u << w) - 1);
        acc |= q << n; n += w; if (n >= 32) { Dst.Store(at0 * 4, acc); ++at0; n -= 32; acc = n ? q >> (w - n) : 0; }
      }
    }
    Dst.Store(o * 4, kd | (km << 2) | (wd << 4) | (wm.x << 9) | (wm.y << 14) | (ml << 19));
  }
}
#endif
)HLSL"
R"HLSL(
#ifdef DECODE
ByteAddressBuffer Src : register(t0);
RWTexture2D<float> OutD : register(u0);
RWTexture2D<float2> OutM : register(u1);
groupshared uint g_word[16]; groupshared int g_d[4096];
uint word(uint i) { return Src.Load(min(i, DATA + Room - 1) * 4); }      // whatever arrives, nothing outside the frame is read
uint bits(uint o, uint i, uint w) { uint p = i * w, a = o + (p >> 5); p &= 31; uint v = word(a) >> p; if (p + w > 32) v |= word(a + 1) << (32 - p); return v & ((1u << w) - 1); }
float2 halves(uint v) { return float2(f16tof32(v & 0xFFFF), f16tof32(v >> 16)); }
float2 round16(float2 v) { float2 u = max(asfloat(asuint(v) & 0x7F800000), 6.103515625e-5) / 1024.0; return floor(v / u + 0.5) * u; }   // to the nearest value the texture can hold; the store would cut
[numthreads(8, 8, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupIndex, uint3 tid : SV_GroupThreadID)
{
  uint2 b = g.xy * 8 + tid.xy; uint tile = g.y * TilesX + g.x, level = word(0) & 15, i; if (t < 16) g_word[t] = word(5 + tile * 17 + t);
  GroupMemoryBarrierWithGroupSync();
  if (b.x * 8 < W && b.y * 8 < H)
  {
    uint o = word(4 + tile * 17); [loop] for (i = 0; i < t; ++i) o += (g_word[i >> 2] >> ((i & 3) * 8)) & 255;
    uint head = word(o), kd = head & 3, km = (head >> 2) & 3, wd = (head >> 4) & 31; uint2 wm = uint2((head >> 9) & 31, (head >> 14) & 31); o += 1;
    int s = depthShift(level), lo = 0x7FFFFFFF, top = 0, base = 0, base2 = 0; float3 p = 0; uint2 mask = 0;
    if (kd == 0) { base = (int)word(o); o += 1; } else if (kd == 1) { p = float3(asfloat(word(o)), halves(word(o + 1))); base = (int)word(o + 2); o += 3; } else { mask = uint2(word(o), word(o + 1)); base = (int)word(o + 2); base2 = (int)word(o + 3); o += 4; }
    float d0 = 0; float3 sum = 0;
    [loop] for (i = 0; i < 64; ++i)
    {
      float2 x = at(i); int v = kd == 0 ? base : kd == 1 ? planeD(p, x) + base : ((i < 32 ? mask.x : mask.y) >> (i & 31)) & 1 ? base : base2;
      if (wd) v += (int)(bits(o, i, wd) << s); v = max(v, 0); g_d[t * 64 + i] = v; lo = min(lo, v); top = max(top, v); float d = value(v); if (i == 0) d0 = d;
      precise float3 e = (d - d0) * float3(1.0, x); precise float3 u = sum + e; sum = u;
      uint2 at2 = b * 8 + uint2(i & 7, i >> 3); if ((Flags & 2) && at2.x < W && at2.y < H) OutD[at2] = (Flags & 1) ? 1.0 - d : d;
    }
    if (Flags & 4)
    {
      o += 2 * wd; lean n = leanOf(d0, sum, lo, top); int mid = (lo + top) >> 1; float z = motionStep((head >> 19) & 15); float2 a = 0, a2 = 0, sx = 0, sy = 0, k = 0;
      if (km == 0) { a = halves(word(o)); o += 1; } else if (km == 3) { a = halves(word(o)); a2 = halves(word(o + 1)); o += 2; }
      else { a = float2(asfloat(word(o)), asfloat(word(o + 1))); sx = halves(word(o + 2)); sy = halves(word(o + 3)); o += 4; if (km == 2) { k = halves(word(o)); o += 1; } }
      [loop] for (i = 0; i < 64; ++i)
      {
        float2 x = at(i), m = a; int v = g_d[t * 64 + i]; if (km == 3) { if (v <= mid) m = a2; } else if (km != 0) { m = planeM(a, sx, sy, x); if (km == 2) m += k * off(n, value(v), x); }
        if (wm.x) m.x += (float)bits(o, i, wm.x) * z; if (wm.y) m.y += (float)bits(o + 2 * wm.x, i, wm.y) * z;
        uint2 at2 = b * 8 + uint2(i & 7, i >> 3); if (at2.x < W && at2.y < H) OutM[at2] = round16(m);
      }
    }
  }
}
#endif
)HLSL";
}
