#pragma once

// Generated from MotionSmear_TileMax.hlsl by build_shaders.py
inline static const char MotionSmear_TileMax_src[] =
R"HLSL(// Motion Smear - tile max pass (render resolution, once per real frame after prepare)
//
// One group per 32x32 tile, stores the longest motion of the tile. The apply pass takes the max of the 3x3
// neighbouring tiles, so a pixel knows about anything moving close enough to smear over it, not just its own
// motion (McGuire et al. 2012 TileMax / NeighborMax).

#define TILE_SIZE 32
#define THREADS 8
#define PIXELS_PER_THREAD (TILE_SIZE / THREADS)

cbuffer Params : register(b0)
{
    float2 FieldSize;
    float2 Padding;
};

Texture2D<float4> Field : register(t0);

RWTexture2D<float2> Tile : register(u0);

groupshared float2 Best[THREADS * THREADS];

float LengthSq(float2 v) { return dot(v * FieldSize, v * FieldSize); }

[numthreads(THREADS, THREADS, 1)]
void CSMain(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID, uint groupIndex : SV_GroupIndex)
{
    float2 best = 0.0f;
    uint2 maxP = (uint2) FieldSize - 1;

    for (uint y = 0; y < PIXELS_PER_THREAD; y++)
    {
        for (uint x = 0; x < PIXELS_PER_THREAD; x++)
        {
            uint2 p = groupId.xy * TILE_SIZE + groupThreadId.xy * PIXELS_PER_THREAD + uint2(x, y);

            if (p.x > maxP.x || p.y > maxP.y)
                continue;

            float2 motion = Field[p].xy;

            if (LengthSq(motion) > LengthSq(best))
                best = motion;
        }
    }

    Best[groupIndex] = best;
    GroupMemoryBarrierWithGroupSync();

    if (groupIndex == 0)
    {
        float2 result = Best[0];

        for (uint i = 1; i < THREADS * THREADS; i++)
        {
            if (LengthSq(Best[i]) > LengthSq(result))
                result = Best[i];
        }

        Tile[groupId.xy] = result;
    }
}
)HLSL";
