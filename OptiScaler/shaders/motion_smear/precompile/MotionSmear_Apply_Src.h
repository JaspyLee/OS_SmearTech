#pragma once

// Generated from MotionSmear_Apply.hlsl by build_shaders.py
inline static const char MotionSmear_Apply_src[] =
R"HLSL(// Motion Smear - apply pass (output resolution, every present: real and generated frames)
//
// SmearTech's job is to hide frame drops and stutters under frame generation. Principles, mostly from
// stop motion's go-motion (blur matching the real time a frame covers) and the animator's smear frame
// (one stretched drawing that bridges a big jump):
//   - Blur length follows the measured motion: one base frame of displacement scaled to the shutter of an output
//     frame. After a hitch the motion vectors already cover the longer gap, and the stutter burst adds more.
//   - Trailing only: the trail runs back toward the previous position, the leading edge stays at the newest
//     position so nothing looks laggy. Camera and object motion are treated the same, pans judder the most.
//   - Gated by displacement so slow motion stays sharp, capped relative to the displacement, extra smear where
//     frame interpolation is unreliable, same treatment for real and generated frames (no 30 Hz pulsing).
//   - UI and the aim point are protected.
// Experiments (off by default, only active during a stutter burst or where FG confidence is low):
//   E1 ghost copies, E3 stretch, E4 streaky brush texture.

cbuffer Params : register(b0)
{
    float2 OutSize;
    float2 InvOutSize;
    float2 FieldUVScale; // output UV -> field texture UV
    float Strength;      // 0..1 from the frame time controller (max of low fps ramp and stutter burst)
    float BlurScale;     // shutter * (output frame time / base frame time)
    float MaskBoost;     // extra length multiplier at confidence 0
    float MaxBlurPx;     // length clamp in output pixels
    float DepthTolerance;
    float UiThreshold;   // color vs hudless difference treated as UI
    uint SampleCount;
    uint Flags;
    uint FrameIndex;
    uint DebugView;      // 0 off, 1 motion, 2 confidence, 3 smear length, 4 UI mask
    float2 RenderSize;
    float2 TileCount;
    float Burst;         // stutter burst 0..1
    float BurstBoost;    // extra length multiplier at a full burst
    float GateLowPx;     // displacement (output px per base frame) where smearing starts
    float GateHighPx;    // displacement for the full smear
    float MaxStretch;    // length cap relative to one base frame of displacement
    float AimProtect;    // 0..1 smear reduction at the screen center
    float AimRadiusPx;
    float BrushAmount;   // E4
};

#define TILE_SIZE 32.0f

#define FLAG_WRITE_UI_MASK 1 // real frame with hudless: detect UI from color vs hudless, store it
#define FLAG_READ_UI_MASK 2  // generated frame: reuse the mask of the last real frame
#define FLAG_EXP_GHOSTS 4    // E1
#define FLAG_EXP_STRETCH 8   // E3
#define FLAG_EXP_BRUSH 16    // E4

Texture2D<float4> Color : register(t0);
Texture2D<float4> Field : register(t1);
Texture2D<float4> Hudless : register(t2);
Texture2D<float> UiMaskIn : register(t3);
Texture2D<float2> Tile : register(t4);

SamplerState PointClamp : register(s0);
SamplerState LinearClamp : register(s1);

RWTexture2D<float4> Output : register(u0);
RWTexture2D<float> UiMaskOut : register(u1);

float UiAt(int2 p)
{
    if ((Flags & FLAG_WRITE_UI_MASK) != 0)
    {
        float3 d = abs(Color[p].rgb - Hudless[p].rgb);
        return step(UiThreshold, max(d.r, max(d.g, d.b)));
    }

    if ((Flags & FLAG_READ_UI_MASK) != 0)
        return UiMaskIn[p];

    return 0.0f;
}

// Smears can't reach further than the neighbour tiles the gather knows about
float MaxLengthPx() { return min(MaxBlurPx, 2.0f * TILE_SIZE * OutSize.x / max(RenderSize.x, 1.0f)); }

// Trail length in output pixels for a field sample
float TrailLengthPx(float4 field)
{
    float displacement = length(field.xy * OutSize); // one base frame of motion
    float gate = smoothstep(GateLowPx, max(GateHighPx, GateLowPx + 0.5f), displacement);
    float boost = (1.0f + MaskBoost * (1.0f - field.z)) * (1.0f + BurstBoost * Burst);
    float cap = MaxStretch;

    if ((Flags & FLAG_EXP_STRETCH) != 0)
    {
        // E3: stretch further during a burst so the next frame overlaps the previous position
        boost *= 1.0f + Burst;
        cap *= 1.0f + Burst;
    }

    float len = displacement * BlurScale * Strength * gate * boost;
    return min(min(len, displacement * cap), MaxLengthPx());
}

// How much a tap d pixels ahead (toward where things are now) smears back over this pixel
float TrailWeight(float2 forward, float d, float centerZ, float4 tapField)
{
    float2 tapForward = -tapField.xy * OutSize;
    float tapSpeed = length(tapForward);

    if (tapSpeed < 1e-3f)
        return 0.0f;

    // Only things moving this way leave a trail here, a leading edge has nothing ahead and stays sharp
    float aligned = saturate((dot(tapForward / tapSpeed, forward) - 0.7f) / 0.3f);
    float len = TrailLengthPx(tapField);
    float reach = d <= len ? saturate(1.0f - d / max(len, 1e-3f)) : 0.0f;

    // Trails pass over what's behind them, not over what's in front
    float rel = (tapField.w - centerZ) / max(max(tapField.w, centerZ), 1e-6f);
    float inFront = saturate(1.0f + rel / max(DepthTolerance, 1e-6f));

    return aligned * reach * inFront;
}

float InterleavedGradientNoise(float2 p, uint frame)
{
    p += 5.588238f * (float) (frame % 64);
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

float Hash(float n) { return frac(sin(n * 12.9898f) * 43758.5453f); }

float2 NeighborMax(float2 uv)
{
    int2 tile = int2(uv * RenderSize / TILE_SIZE);
    int2 maxTile = int2(TileCount) - 1;

    float2 best = 0.0f;
    float bestLen = 0.0f;

    [unroll]
    for (int y = -1; y <= 1; y++)
    {
        [unroll]
        for (int x = -1; x <= 1; x++)
        {
            float2 t = Tile[clamp(tile + int2(x, y), int2(0, 0), maxTile)];
            float len = dot(t * OutSize, t * OutSize);

            if (len > bestLen)
            {
                bestLen = len;
                best = t;
            }
        }
    }

    return best;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    int2 p = int2(dispatchThreadId.xy);
    int2 maxP = int2(OutSize) - 1;

    if (p.x > maxP.x || p.y > maxP.y)
        return;

    float2 uv = (float2(p) + 0.5f) * InvOutSize;
    float4 color = Color[p];
    float ui = UiAt(p);

    if ((Flags & FLAG_WRITE_UI_MASK) != 0)
        UiMaskOut[p] = ui;

    float4 field = Field.SampleLevel(LinearClamp, uv * FieldUVScale, 0);

    if (DebugView != 0)
    {
        float3 dbg = 0.0f;
        float lengthPx = TrailLengthPx(field);

        if (DebugView == 1)
            dbg = float3(saturate(0.5f + field.xy * OutSize / 64.0f), 0.5f);
        else if (DebugView == 2)
            dbg = lerp(float3(1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), field.z);
        else if (DebugView == 3)
            dbg = float3(saturate(lengthPx / max(MaxBlurPx, 1.0f)), saturate(lengthPx / 8.0f), Burst);
        else
            dbg = ui.xxx;

        Output[p] = float4(lerp(color.rgb, dbg, 0.75f), color.a);
        return;
    }

    float2 neighbor = NeighborMax(uv);
    float2 forward = -neighbor * OutSize;
    float speed = length(forward);
    float maxLen = MaxLengthPx();

    if (ui > 0.5f || speed < 1e-3f || Strength <= 0.0f)
    {
        Output[p] = color;
        return;
    }

    forward /= speed;
    maxLen = min(maxLen, TrailLengthPx(float4(neighbor, 0.0f, field.w)));

    if (maxLen < 0.5f)
    {
        Output[p] = color;
        return;
    }

    // Aim protection: shorter smears around the crosshair keep targets readable
    float aim = lerp(1.0f - AimProtect, 1.0f, smoothstep(AimRadiusPx, 2.0f * AimRadiusPx, length(float2(p) - OutSize * 0.5f)));

    // Experiments only kick in around hitches or where interpolation is unreliable
    float experiment = max(Burst, 1.0f - field.z);

    uint taps = clamp(SampleCount, 2u, 32u);
    float jitter = InterleavedGradientNoise(float2(p), FrameIndex) - 0.5f;

    if ((Flags & FLAG_EXP_GHOSTS) != 0 && experiment > )HLSL"
R"HLSL(0.3f)
    {
        // E1: a few faint copies at the in-between positions show a path instead of a teleport
        static const float opacity[3] = { 0.5f, 0.3f, 0.15f };

        [unroll]
        for (int k = 1; k <= 3; k++)
        {
            float d = maxLen * (float) k / 3.0f;
            int2 tapP = clamp(int2((uv + forward * d * InvOutSize) * OutSize), int2(0, 0), maxP);

            if (UiAt(tapP) > 0.5f)
                continue;

            float4 tapField = Field.SampleLevel(PointClamp, (float2(tapP) + 0.5f) * InvOutSize * FieldUVScale, 0);

            if (TrailWeight(forward, d * 0.5f, field.w, tapField) > 0.05f)
            {
                Output[p] = float4(lerp(color.rgb, Color[tapP].rgb, opacity[k - 1] * aim), color.a);
                return;
            }
        }
    }

    float3 sum = 0.0f;
    float weightSum = 0.0f;
    float tailDistance = 0.0f;

    for (uint i = 0; i < taps; i++)
    {
        float d = maxLen * ((float) i + 0.5f + jitter) / (float) taps;
        int2 tapP = clamp(int2((uv + forward * d * InvOutSize) * OutSize), int2(0, 0), maxP);

        if (UiAt(tapP) > 0.5f)
            continue;

        float4 tapField = Field.SampleLevel(PointClamp, (float2(tapP) + 0.5f) * InvOutSize * FieldUVScale, 0);
        float w = TrailWeight(forward, d, field.w, tapField);

        sum += Color[tapP].rgb * w;
        weightSum += w;
        tailDistance += d * w;
    }

    if (weightSum < 1e-4f)
    {
        Output[p] = color;
        return;
    }

    // Each tap stands for 1/taps of the trail, the rest of the pixel keeps its own color
    float coverage = saturate(weightSum / (float) taps) * aim;

    if ((Flags & FLAG_EXP_BRUSH) != 0)
    {
        // E4: streaks along the motion read as movement rather than defocus, keyed on the coordinate across the
        // motion so they hold still while moving along a line, stronger toward the tail
        float across = dot(float2(p), float2(-forward.y, forward.x));
        float bristle = smoothstep(0.25f, 0.75f, Hash(floor(across / 2.5f)));
        float tail = saturate(tailDistance / weightSum / maxLen + 0.3f);
        coverage *= lerp(1.0f, bristle, BrushAmount * tail * experiment);
    }

    Output[p] = float4(lerp(color.rgb, sum / weightSum, coverage), color.a);
}
)HLSL";
