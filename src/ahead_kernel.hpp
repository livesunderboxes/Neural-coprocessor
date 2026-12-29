#pragma once

// PK10, PK13: the kernels of ahead.cpp. See ahead.hpp.
namespace mgpu::ahead
{
inline const char kMove[] = R"(
cbuffer C : register(b0) { uint gW; uint gH; uint gMw; uint gMh; float gUx; float gUy; float gAdvance; float gF3; uint gHasMv; uint gTrustOn; uint gHasDepth; uint gB3; };
Texture2D<float4>   gBefore : register(t0);
Texture2D<float4>   gAfter  : register(t1);
Texture2D<float4>   gNow    : register(t2);
Texture2D<float2>   gMv     : register(t3);
Texture2D<float>    gTrust  : register(t4);   // PK13: how far the change can be relied on, by place
Texture2D<float>    gDepth  : register(t5);   // PK15: this frame's depth and that of the frame the change belongs to
Texture2D<float>    gDepthWas : register(t6);
RWTexture2D<float4> gOut    : register(u0);
RWTexture2D<float>  gUsed   : register(u1);   // and how far it was, for the check that follows
SamplerState        gLinear : register(s0);

float top(float3 c) { return max(c.r, max(c.g, c.b)); }
// How different two colours look. In the dark two surfaces are a few hundredths apart, so there the difference counts for more, up to
// `most` times. A lot of that is right for choosing between places; to tell whether anything changed at all it is not: grain would.
float unlike(float3 a, float3 b, float most) { return top(abs(a - b)) * clamp(0.4 / (max(top(a), top(b)) + 0.03), 1.0, most); }
float unlike(float3 a, float3 b) { return unlike(a, b, 1.6); }

// PK15. Has something nearer gone from here? Depth is one over the distance (gHasDepth 2: one less that). What is here now was at a known
// distance a frame ago: the same, when it travels with the camera as the player's own car does, or by the way the camera went since
// when it stands. A thing in front of it that is gone was nearer than both by a good share - in any light. The farthest of nine: at an edge, and with the jitter, half a pixel is another surface.
// 0 it was there, 1 it was hidden.
float deep(float d) { return gHasDepth == 2 ? 1.0 - d : d; }
float hidden(float here, float2 at)
{
    uint w, h; gDepthWas.GetDimensions(w, h);
    const int2 c = int2(at * float2(w, h)); float was = 1e9;
    [loop] for (int y = -1; y <= 1; ++y) [loop] for (int x = -1; x <= 1; ++x)
        was = min(was, deep(gDepthWas.Load(int3(clamp(c + int2(x, y), 0, int2(w, h) - 1), 0))));
    const float then = here / max(1.0 + min(gAdvance, 0.0) * here, 0.25);
    return was > 1e-6 ? smoothstep(0.08, 0.18, 1.0 - then / was) : 0.0;
}

static const float2 RING[12] = { float2(3, 0), float2(-3, 0), float2(0, 3), float2(0, -3),
                                 float2(7, 7), float2(-7, 7), float2(7, -7), float2(-7, -7),
                                 float2(26, 0), float2(-26, 0), float2(0, 26), float2(0, -26) };

[numthreads(8, 8, 1)]
void CS_Move(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gW || id.y >= gH) return;
    const float2 size = float2(gW, gH), uv = (float2(id.xy) + 0.5) / size;
    const float3 now = gNow.Load(int3(id.xy, 0)).rgb;
    float2 at = uv;
    if (gHasMv != 0)
    {
        const int2 m = min(int2(uv * float2(gMw, gMh)), int2(gMw, gMh) - 1);
        const float2 v = gMv.Load(int3(m, 0));
        at = uv + v * float2(gUx, gUy);
        if (any(at != at)) at = uv;                      // not a number
    }
    float3 was = gBefore.SampleLevel(gLinear, at, 0).rgb;
    float far = unlike(was, now);
    // what does not move with the world - the map, a line of text - is where it was
    const float3 still = gBefore.SampleLevel(gLinear, uv, 0).rgb;
    const float farStill = unlike(still, now);
    if (farStill + 0.02 < far) { at = uv; was = still; far = farStill; }
    float3 change = gAfter.SampleLevel(gLinear, at, 0).rgb - was;
    {   // the same surface in another light: a flash, a shadow passing. Its change grows and shrinks with it.
        const float k = (dot(now, 1.0) + 0.01) / (dot(was, 1.0) + 0.01);
        const float lit = unlike(was * k, now) + 0.03;
        if (k > 0.5 && k < 2.0 && lit < far) { far = lit; change *= k; }
    }
    float here = 0;
    if (gHasDepth != 0)
    {
        uint w, h; gDepth.GetDimensions(w, h); here = deep(gDepth.Load(int3(min(int2(uv * float2(w, h)), int2(w, h) - 1), 0)));
        far = max(far, 0.13 * hidden(here, at));                      // whatever the two look like
    }
    if (far > 0.05)
    {   // something else was there: what do the places close by say that look like this one?
        float3 sum = 0; float all = 0;
        [loop] for (uint i = 0; i < 12; ++i)
        {
            const float2 q = at + RING[i] / size;
            const float3 b = gBefore.SampleLevel(gLinear, q, 0).rgb;
            const float d = unlike(b, now, 6.0) / 0.06; float w = exp2(-d * d);
            if (gHasDepth != 0) w *= 1.0 - hidden(here, q);
            sum += w * (gAfter.SampleLevel(gLinear, q, 0).rgb - b); all += w;
        }
        const float3 near = sum / max(all, 1e-4) * saturate(all * 1.5);
        change = lerp(change, near, smoothstep(0.05, 0.13, far));
    }
    const float trust = gTrustOn != 0 ? gTrust.SampleLevel(gLinear, at, 0) : 1.0;
    gUsed[id.xy] = trust;
    gOut[id.xy] = float4(saturate(now + change * trust), 1.0);
}
)";

// PK13. The model has worked on the frame that was shown ahead: what did it do to it, and what had been put there? In blocks of 32 x 32
// (every second pixel of each, 256 looks), and from that how far to rely on the moved change at that place in the next frame: the
// share of it that turned out right, over the last few frames. Where nothing changes there is nothing to learn, and it stays at one.
//
// PK15, two more things while it is at it. How far the camera came forward (one look a block, for the guard above, a frame later).
// And whether the model's own memory lags: what it blends in from the frame before belongs exactly where the vectors say. If it is
// told a motion that is too short, what it blends in is the picture from a little way back along the motion, and then its change
// goes with (the picture there) - (the picture as far ahead). gLag is how far that is, as a share of the motion.
inline const char kCheck[] = R"(
cbuffer C : register(b0) { uint gW; uint gH; uint gTw; uint gTh; float gUx; float gUy; float gKeep; float gLag; uint gOdd; uint gHasMvWas; uint gHasDepth; uint gHasMv; };
Texture2D<float4>   gBefore : register(t0);   // the frame as the model was given it
Texture2D<float4>   gAfter  : register(t1);   // what it made of it
Texture2D<float4>   gShown  : register(t2);   // what had been shown
Texture2D<float>    gUsed   : register(t3);   // how much of the moved change is in that
Texture2D<float4>   gGiven  : register(t4);   // PK14: the frame as the picture shown ahead was made from it. The same as gBefore, or something is wrong
Texture2D<float2>   gMvWas  : register(t5);   // the vectors of the frame that was checked
Texture2D<float2>   gMv     : register(t6);   // and of the one now, with its depth and the depth before
Texture2D<float>    gDepth  : register(t7);
Texture2D<float>    gDepthWas : register(t8);
SamplerState        gLinear : register(s0);
struct tile { float same, size; float off, offAll, change, n, stale, moved, lag, lagSize, advance, depth; };
RWStructuredBuffer<tile> gTiles : register(u0);
RWTexture2D<float>       gTrust : register(u1);
groupshared float4 gsA[256]; groupshared float3 gsB[256]; groupshared float3 gsC[256];
float deep(float d) { return gHasDepth == 2 ? 1.0 - d : d; }

[numthreads(16, 16, 1)]
void CS_Check(uint3 g : SV_GroupID, uint3 l : SV_GroupThreadID, uint i : SV_GroupIndex)
{
    const uint2 p = g.xy * 32 + l.xy * 2 + uint2(gOdd & 1, gOdd >> 1);
    gsA[i] = 0; gsB[i] = 0; gsC[i] = 0;
    if (p.x < gW && p.y < gH)
    {
        const float3 b = gBefore.Load(int3(p, 0)).rgb, made = gAfter.Load(int3(p, 0)).rgb - b, put = gShown.Load(int3(p, 0)).rgb - b;
        const float used = gUsed.Load(int3(p, 0));
        const float3 all = put / max(used, 0.1);                                    // the moved change itself
        gsA[i] = float4(dot(all, made), dot(all, all), dot(abs(put - made), 1), dot(abs(all - made), 1));
        gsB[i] = float3(dot(abs(made), 1), 1, dot(abs(gGiven.Load(int3(p, 0)).rgb - b), 1));
        if (gHasMvWas != 0)
        {
            uint w, h; gMvWas.GetDimensions(w, h); const float2 size = float2(gW, gH), uv = (float2(p) + 0.5) / size;
            const float2 v = gMvWas.Load(int3(min(int2(uv * float2(w, h)), int2(w, h) - 1), 0)) * float2(gUx, gUy);
            const float far = length(v * size);
            if (far > 6 && far < 200)
            {
                const float3 g = gBefore.SampleLevel(gLinear, uv - v * gLag, 0).rgb - gBefore.SampleLevel(gLinear, uv + v * gLag, 0).rgb;
                gsC[i] = float3(1, dot(made, g), dot(g, g));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (i != 0) return;
    float4 a = 0; float3 b = 0, c = 0;
    [loop] for (uint k = 0; k < 256; ++k) { a += gsA[k]; b += gsB[k]; c += gsC[k]; }
    const uint at = g.y * gTw + g.x; tile t = gTiles[at];
    t.same = t.same * gKeep + a.x; t.size = t.size * gKeep + a.y;
    t.off = a.z; t.offAll = a.w; t.change = b.x; t.n = b.y * 3; t.stale = b.z; t.moved = c.x; t.lag = c.y; t.lagSize = c.z; t.advance = 0; t.depth = 0;
    if (gHasDepth != 0)
    {
        uint w, h; gDepth.GetDimensions(w, h); const float2 uv = min((float2(g.xy) + 0.5) * 32, float2(gW, gH) - 1) / float2(gW, gH); const int2 q = min(int2(uv * float2(w, h)), int2(w, h) - 1);
        const float now = deep(gDepth.Load(int3(q, 0))); float2 v = 0;
        if (gHasMv != 0) { uint x, y; gMv.GetDimensions(x, y); v = gMv.Load(int3(min(int2(uv * float2(x, y)), int2(x, y) - 1), 0)) * float2(gUx, gUy); }
        const float2 from = uv + v;
        if (now > 1e-5 && all(from > 0) && all(from < 1)) { const float was = deep(gDepthWas.Load(int3(int2(from * float2(w, h)), 0))); if (was > 1e-5) { t.advance = 1 / was - 1 / now; t.depth = now; } }
    }
    gTiles[at] = t;
    const float calm = 0.05;                                                        // 256 looks at a change of 2 of 255
    gTrust[g.xy] = clamp((t.same + calm) / (t.size + calm) * 1.05, 0.25, 1.0);    // a change that is only finely noisy counts as right
}
)";
}
