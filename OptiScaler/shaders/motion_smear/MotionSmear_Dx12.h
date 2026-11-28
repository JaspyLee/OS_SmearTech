#pragma once

#include "MotionSmear_Controller.h"

#include <d3d12.h>
#include <d3dx/d3dx12.h>
#include <shaders/Shader_Dx12.h>

#include <mutex>

// SmearTech motion smear for OptiFG (FSR FG output)
//
// Hides frame drops and stutters under frame generation: when the base framerate drops, or a frame time spike
// hits, every presented frame (real and generated) gets a trailing motion smear sized to the measured motion,
// boosted where frame interpolation is likely to produce artifacts.
//
//  Prepare: once per real frame on the FG prepare command list, render resolution.
//           Dilates + temporally smooths the game MVs, estimates interpolation confidence, then reduces the
//           motion into 32px tiles.
//  Apply:   in the FSR FG present callback, output resolution. Smears into an internal buffer and copies it
//           to the swapchain buffer. Always writes the output, a plain copy when there is nothing to do.
class MotionSmear_Dx12 : public Shader_Dx12
{
  public:
    static constexpr UINT FieldCount = 4; // matches BUFFER_COUNT, indexed by frameID % FieldCount

    struct PrepareInputs
    {
        ID3D12Resource* velocity = nullptr;
        D3D12_RESOURCE_STATES velocityState = D3D12_RESOURCE_STATE_COMMON;
        ID3D12Resource* depth = nullptr;
        D3D12_RESOURCE_STATES depthState = D3D12_RESOURCE_STATE_COMMON;

        uint32_t renderWidth = 0;
        uint32_t renderHeight = 0;
        uint32_t displayWidth = 0;
        uint32_t displayHeight = 0;

        float mvScaleX = 1.0f; // FFX convention, raw MV * scale = pixels of the MV resolution
        float mvScaleY = 1.0f;
        bool displayResMVs = false;
        bool invertedDepth = false;
        bool reset = false; // camera cut, no smear for this frame
        float frameTimeMs = 0.0f;
    };

    struct ApplyInputs
    {
        ID3D12Resource* color = nullptr; // FG output or real frame
        D3D12_RESOURCE_STATES colorState = D3D12_RESOURCE_STATE_COMMON;
        ID3D12Resource* output = nullptr; // swapchain buffer
        D3D12_RESOURCE_STATES outputState = D3D12_RESOURCE_STATE_PRESENT;
        ID3D12Resource* hudless = nullptr; // optional, real frames only, enables UI protection
        D3D12_RESOURCE_STATES hudlessState = D3D12_RESOURCE_STATE_COMMON;
        bool generated = false;
        uint64_t frameId = 0;
    };

    bool Prepare(ID3D12GraphicsCommandList* InCmdList, UINT InFrameIndex, const PrepareInputs& InParams);
    bool Apply(ID3D12GraphicsCommandList* InCmdList, UINT InFrameIndex, const ApplyInputs& InParams);

    // Plain color -> output copy, for presents without a usable smear
    static bool CopyToOutput(ID3D12GraphicsCommandList* InCmdList, const ApplyInputs& InParams);

    MotionSmear_Dx12(std::string InName, ID3D12Device* InDevice);
    ~MotionSmear_Dx12();

  private:
    struct PrepareConstants
    {
        float MvScaleUV[2];
        float InvFieldSize[2];
        float FieldSize[2];
        float VelUVScale[2];
        float DepthUVScale[2];
        float HistUVScale[2];
        float SmoothAlpha;
        float RejectThreshold;
        float DepthTolerance;
        float DivergencePx;
        uint32_t Flags;
        float Padding[3];
    };

    struct TileMaxConstants
    {
        float FieldSize[2];
        float Padding[2];
    };

    struct ApplyConstants
    {
        float OutSize[2];
        float InvOutSize[2];
        float FieldUVScale[2];
        float Strength;
        float BlurScale;
        float MaskBoost;
        float MaxBlurPx;
        float DepthTolerance;
        float UiThreshold;
        uint32_t SampleCount;
        uint32_t Flags;
        uint32_t FrameIndex;
        uint32_t DebugView;
        float RenderSize[2];
        float TileCount[2];
        float Burst;
        float BurstBoost;
        float GateLowPx;
        float GateHighPx;
        float MaxStretch;
        float AimProtect;
        float AimRadiusPx;
        float BrushAmount;
    };

    static constexpr UINT TileSize = 32; // matches the shaders

    static constexpr UINT RootConstantCount =
        (UINT) (std::max({ sizeof(PrepareConstants), sizeof(TileMaxConstants), sizeof(ApplyConstants) }) /
                sizeof(uint32_t));

    // Every dispatch uses one table: 5 SRVs + 2 UAVs
    static constexpr UINT SrvCount = 5;
    static constexpr UINT UavCount = 2;
    static constexpr UINT TableSize = SrvCount + UavCount;
    // Tables: prepare and tile max per field, apply per field x (real, generated)
    static constexpr UINT PrepareTable(UINT index) { return index * TableSize; }
    static constexpr UINT TileMaxTable(UINT index) { return (FieldCount + index) * TableSize; }
    static constexpr UINT ApplyTable(UINT index, bool generated)
    {
        return (FieldCount * 2 + index * 2 + (generated ? 1 : 0)) * TableSize;
    }
    static constexpr UINT DescriptorCount = (FieldCount * 4) * TableSize;

    struct Texture
    {
        ID3D12Resource* resource = nullptr;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
        DXGI_FORMAT viewFormat = DXGI_FORMAT_UNKNOWN;
    };

    std::mutex _mutex; // prepare and apply run on different threads

    ID3D12PipelineState* _tileMaxPipeline = nullptr;
    ID3D12PipelineState* _applyPipeline = nullptr;
    ID3D12DescriptorHeap* _heap = nullptr;
    UINT _descriptorSize = 0;

    Texture _field[FieldCount];
    Texture _tile[FieldCount];
    bool _fieldValid[FieldCount] {};
    float _fieldUVScale[FieldCount][2] {};
    float _renderSize[FieldCount][2] {};
    UINT _tileCount[FieldCount][2] {};
    int _lastPrepared = -1;

    Texture _uiMask;
    bool _uiMaskValid = false;
    Texture _outputBuffer;

    DXGI_FORMAT _uavCheckedFormat = DXGI_FORMAT_UNKNOWN;
    bool _uavCheckedResult = false;

    MotionSmearController _controller;

    D3D12_CPU_DESCRIPTOR_HANDLE CpuHandle(UINT index) const;
    D3D12_GPU_DESCRIPTOR_HANDLE GpuHandle(UINT index) const;

    bool CreateRootSignature(ID3D12Device* InDevice);
    bool EnsureTexture(Texture& InTexture, UINT64 InWidth, UINT InHeight, DXGI_FORMAT InResourceFormat,
                       DXGI_FORMAT InViewFormat, const wchar_t* InName);
    bool SupportsTypedUavStore(DXGI_FORMAT InFormat);

    void WriteSrv(UINT InSlot, ID3D12Resource* InResource, DXGI_FORMAT InFormat);
    void WriteUav(UINT InSlot, ID3D12Resource* InResource, DXGI_FORMAT InFormat);
    void WriteNullSrv(UINT InSlot);
    void WriteNullUav(UINT InSlot);
    void WriteNullSrvs(UINT InTable, UINT InFirst);

    static void Transition(ID3D12GraphicsCommandList* InCmdList, ID3D12Resource* InResource,
                           D3D12_RESOURCE_STATES InBefore, D3D12_RESOURCE_STATES InAfter);
    static void Transition(ID3D12GraphicsCommandList* InCmdList, Texture& InTexture, D3D12_RESOURCE_STATES InAfter);

    // Shader readable format of a color resource, sRGB read as raw UNORM like the rest of the chain
    static DXGI_FORMAT ColorViewFormat(DXGI_FORMAT InFormat);
    // Resource format (for CopyResource compatibility) and UAV format of the internal output buffer
    static bool OutputBufferFormats(DXGI_FORMAT InFormat, DXGI_FORMAT& OutResource, DXGI_FORMAT& OutView);
    static DXGI_FORMAT DepthViewFormat(DXGI_FORMAT InFormat);
};
