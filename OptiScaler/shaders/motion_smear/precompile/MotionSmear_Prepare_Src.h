#pragma once

// Generated from MotionSmear_Prepare.hlsl by build_shaders.py
inline static const char MotionSmear_Prepare_src[] =
R"HLSL(// Motion Smear - prepare pass (render resolution, once per real frame)
//
// Builds the "smear field" consumed by the apply pass:
//   xy = motion in UV units, current -> previous frame (prevUV = uv + xy), dilated and temporally smoothed
//   z  = interpolation confidence, 1 = frame gen should be fine, 0 = likely artifacts (disocclusion / MV edges)
//   w  = inverse-z depth key (~near / z), larger is closer, scale invariant for relative compares

cbuffer Params : register(b0)
{
    float2 MvScaleUV;    // raw MV * MvScaleUV = UV-space motion
    float2 InvFieldSize;
    float2 FieldSize;    // render size, the field covers [0, FieldSize) of its texture
    float2 VelUVScale;   // field UV -> velocity texture UV
    float2 DepthUVScale; // field UV -> depth texture UV
    float2 HistUVScale;  // field UV -> history field texture UV
    float SmoothAlpha;   // 0 = raw MVs, 1 = full history
    float RejectThreshold; // relative MV change that drops history
    float DepthTolerance;  // relative inverse-z change treated as an edge
    float DivergencePx;    // neighbour MV difference (px) treated as fully unreliable
    uint Flags;
    float3 Padding;
};

#define FLAG_INVERTED_DEPTH 1
#define FLAG_HISTORY_VALID 2

Texture2D<float2> Velocity : register(t0);
Texture2D<float> Depth : register(t1);
Texture2D<float4> History : register(t2);

SamplerState PointClamp : register(s0);
SamplerState LinearClamp : register(s1);

RWTexture2D<float4> Field : register(u0);

float InverseZ(float deviceDepth)
{
    // Inverted depth already is ~near/z, regular depth is ~1 - near/z
    return (Flags & FLAG_INVERTED_DEPTH) ? deviceDepth : 1.0f - deviceDepth;
}

float2 LoadMv(float2 uv)
{
    return Velocity.SampleLevel(PointClamp, uv * VelUVScale, 0) * MvScaleUV;
}

float LoadInverseZ(float2 uv)
{
    return InverseZ(Depth.SampleLevel(PointClamp, uv * DepthUVScale, 0));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= (uint) FieldSize.x || dispatchThreadId.y >= (uint) FieldSize.y)
        return;

    float2 uv = (float2(dispatchThreadId.xy) + 0.5f) * InvFieldSize;

    float2 centerMv = LoadMv(uv);
    float centerZ = LoadInverseZ(uv);

    float2 closestMv = centerMv;
    float closestZ = centerZ;
    float maxMvDiffPx = 0.0f;
    float maxRelZ = 0.0f;

    [unroll]
    for (int y = -1; y <= 1; y++)
    {
        [unroll]
        for (int x = -1; x <= 1; x++)
        {
            if (x == 0 && y == 0)
                continue;

            float2 nuv = uv + float2(x, y) * InvFieldSize;
            float2 nmv = LoadMv(nuv);
            float nz = LoadInverseZ(nuv);

            maxMvDiffPx = max(maxMvDiffPx, length((nmv - centerMv) * FieldSize));
            maxRelZ = max(maxRelZ, abs(nz - centerZ) / max(max(nz, centerZ), 1e-6f));

            // Dilate: silhouettes take the closest neighbour's motion so foreground smears over background
            if (nz > closestZ)
            {
                closestZ = nz;
                closestMv = nmv;
            }
        }
    }

    float2 mv = closestMv;
    float motionPx = length(mv * FieldSize);

    // Diverging MVs break interpolation, depth edges only matter when something is moving
    float divergenceConfidence = saturate(1.0f - maxMvDiffPx / max(DivergencePx, 1e-3f));
    float edgeConfidence = saturate(1.0f - maxRelZ / max(DepthTolerance, 1e-6f));
    float confidence =
        divergenceConfidence * lerp(1.0f, edgeConfidence, saturate(motionPx / max(DivergencePx, 1e-3f)));

    if ((Flags & FLAG_HISTORY_VALID) != 0 && SmoothAlpha > 0.0f)
    {
        float2 prevUv = uv + mv;

        if (all(prevUv >= 0.0f) && all(prevUv <= 1.0f))
        {
            float4 history = History.SampleLevel(LinearClamp, prevUv * HistUVScale, 0);

            // Keep history only while motion stays coherent, so sudden direction changes aren't lagged
            float diffPx = length((history.xy - mv) * FieldSize);
            float trust = saturate(1.0f - diffPx / (max(RejectThreshold, 1e-3f) * max(motionPx, 1.0f)));

            mv = lerp(mv, history.xy, SmoothAlpha * trust);
        }
    }

    Field[dispatchThreadId.xy] = float4(mv, confidence, closestZ);
}
)HLSL";
