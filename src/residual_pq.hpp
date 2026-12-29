#pragma once

// PK3 (HdrFollow=1): the residual pass's kernels for a game that presents HDR10. Same entry points and bindings as kHLSL in
// residual.cpp; which pair is used is decided for every frame from the game's own chain.
// The model is trained on ordinary display pictures. Raw PQ code values look flat and pale to it, and a difference added
// back in PQ is the wrong size. These show it an sRGB picture instead (paper white 203 nits, highlights rolled off) and lay
// the relative change back on the untouched HDR picture. No change from the model means no change to the pixel.

namespace mgpu::residual
{
static const char kHLSL_PQ[] = R"(cbuffer C : register(b0)
{
  uint  gNativeWidth;  uint  gNativeHeight;
  uint  gDepthWidth;   uint  gDepthHeight;
  float gGain;         float gSharpness;
  uint  gMode;         float gColorStrength;
  uint  gHasDepth;     uint  gPad;
};
Texture2D<float4>   gT0 : register(t0);
Texture2D<float4>   gT1 : register(t1);
Texture2D<float4>   gT2 : register(t2);
Texture2D<float>    gT3 : register(t3);
RWTexture2D<float4> gU0 : register(u0);
SamplerState gLinear : register(s0);
static const float3 kLuma = float3(0.2126, 0.7152, 0.0722);
static const float WHITE = 203.0;
static const float KNEE = 0.6;
float3 fromPQ(float3 e)
{
  float3 p = pow(max(e, 1e-7), 1.0 / 78.84375);
  float3 n = pow(max((p - 0.8359375) / (18.8515625 - 18.6875 * p), 0.0), 1.0 / 0.1593017578125) * (10000.0 / WHITE);
  return float3(dot(n, float3(1.660491, -0.587641, -0.072850)), dot(n, float3(-0.124550, 1.132900, -0.008349)), dot(n, float3(-0.018151, -0.100579, 1.118730)));
}
float3 toPQ(float3 c)
{
  float3 n = float3(dot(c, float3(0.627404, 0.329283, 0.043313)), dot(c, float3(0.069097, 0.919540, 0.011362)), dot(c, float3(0.016391, 0.088013, 0.895595)));
  float3 y = pow(clamp(n * (WHITE / 10000.0), 1e-9, 1.0), 0.1593017578125);
  return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
}
float3 toSRGB(float3 c) { return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(max(c, 1e-6), 1.0 / 2.4) - 0.055; }
float3 fromSRGB(float3 c) { return c <= 0.04045 ? c / 12.92 : pow(max(c + 0.055, 1e-6) / 1.055, 2.4); }
float3 shown(float3 pq)
{
  float3 c = max(fromPQ(pq), 0.0);
  float m = max(c.r, max(c.g, c.b));
  float k = m > KNEE ? (KNEE + (1.0 - KNEE) * (m - KNEE) / (m + 1.0 - 2.0 * KNEE)) / m : 1.0;
  return c * k;
}
[numthreads(8, 8, 1)]
void CS_Down(uint3 id : SV_DispatchThreadID)
{
  if (id.x >= gDepthWidth || id.y >= gDepthHeight) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(gDepthWidth, gDepthHeight);
  gU0[id.xy] = float4(toSRGB(shown(gT0.SampleLevel(gLinear, uv, 0).rgb)), 1.0);
}
[numthreads(8, 8, 1)]
void CS_Resolve(uint3 id : SV_DispatchThreadID)
{
  if (id.x >= gNativeWidth || id.y >= gNativeHeight) return;
  int2 at = int2(id.xy);
  float2 uv = (float2(id.xy) + 0.5) / float2(gNativeWidth, gNativeHeight);
  float4 src = gT2.Load(int3(at, 0));
  float3 orig = fromPQ(src.rgb);
  float3 base = max(orig, 0.0);
  float3 a = fromSRGB(gT0.SampleLevel(gLinear, uv, 0).rgb);
  float3 b = fromSRGB(gT1.SampleLevel(gLinear, uv, 0).rgb);
  const float K = 0.004;
  float ya = dot(a, kLuma), yb = dot(b, kLuma), yo = dot(base, kLuma);
  float3 light = base * ((yb + K) / (ya + K));
  float3 full = max((base + K) * (b + K) / (a + K) - K, 0.0);
  float3 res = max(base + (lerp(light, full, saturate(gColorStrength)) - base) * gGain, 0.0);
  float yr = dot(res, kLuma), top = yo * 2.0 + 0.02;
  if (yr > top) { res *= top / yr; yr = top; }
  float3 beyond = min(orig, 0.0) * min(yr / max(yo, 1e-6), 1.0);
  float3 result = src.rgb + toPQ(res + beyond) - toPQ(orig);
  if (gSharpness > 0.001)
  {
    int2 hi = int2((int)gNativeWidth - 1, (int)gNativeHeight - 1);
    float3 e = gT2.Load(int3(min(at.x + 1, hi.x), at.y, 0)).rgb, w = gT2.Load(int3(max(at.x - 1, 0), at.y, 0)).rgb;
    float3 s = gT2.Load(int3(at.x, min(at.y + 1, hi.y), 0)).rgb, n = gT2.Load(int3(at.x, max(at.y - 1, 0), 0)).rgb;
    float le = dot(e, kLuma), lw = dot(w, kLuma), ls = dot(s, kLuma), ln = dot(n, kLuma), lm = dot(src.rgb, kLuma);
    float lo = min(lm, min(min(le, lw), min(ls, ln))), up = max(lm, max(max(le, lw), max(ls, ln)));
    result += (src.rgb - (e + w + s + n) * 0.25) * saturate(gSharpness) * (0.2 + 0.8 * saturate(1.0 - (up - lo) / (up + 1e-4)));
  }
  gU0[id.xy] = float4(saturate(result), src.a);
}
)";
}
