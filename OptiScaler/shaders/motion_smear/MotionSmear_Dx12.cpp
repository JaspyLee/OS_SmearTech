#include "pch.h"
#include "MotionSmear_Dx12.h"

#include <Config.h>
#include <State.h>
#include <misc/DeferredRelease.h>

#include "precompile/MotionSmear_Prepare_Shader.h"
#include "precompile/MotionSmear_Prepare_Src.h"
#include "precompile/MotionSmear_TileMax_Shader.h"
#include "precompile/MotionSmear_TileMax_Src.h"
#include "precompile/MotionSmear_Apply_Shader.h"
#include "precompile/MotionSmear_Apply_Src.h"

using Microsoft::WRL::ComPtr;

namespace
{
// Shader flags, match the HLSL
constexpr uint32_t PrepareFlagInvertedDepth = 1;
constexpr uint32_t PrepareFlagHistoryValid = 2;
constexpr uint32_t ApplyFlagWriteUiMask = 1;
constexpr uint32_t ApplyFlagReadUiMask = 2;
constexpr uint32_t ApplyFlagExpGhosts = 4;
constexpr uint32_t ApplyFlagExpStretch = 8;
constexpr uint32_t ApplyFlagExpBrush = 16;

// Fixed tuning, the user facing knobs live in Config
constexpr float RejectThreshold = 0.5f;    // relative MV change that drops smoothing history
constexpr float DepthTolerance = 0.1f;     // 10% distance change counts as a depth edge
constexpr float DivergencePx = 4.0f;       // neighbour MV difference that zeroes confidence
constexpr float UiThreshold = 2.0f / 255;  // color vs hudless difference treated as UI
constexpr uint32_t SampleCount = 12;
constexpr float FgMultiplier = 2.0f;       // FSR FG presents one generated frame per real frame
constexpr float GateLowFraction = 0.003f;  // displacement per base frame, fraction of the output height
constexpr float GateHighFraction = 0.01f;  // where the smear reaches full length
constexpr float MaxStretch = 1.5f;         // length cap relative to one base frame of displacement
constexpr float AimRadiusFraction = 0.04f; // aim protection radius, fraction of the output height
constexpr float BrushAmount = 0.6f;        // E4 streak strength

bool IsReadOnlyShaderState(D3D12_RESOURCE_STATES InState)
{
    return (InState & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) != 0 &&
           (InState & ~(D3D12_RESOURCE_STATE_GENERIC_READ)) == 0;
}
} // namespace

D3D12_CPU_DESCRIPTOR_HANDLE MotionSmear_Dx12::CpuHandle(UINT index) const
{
    D3D12_CPU_DESCRIPTOR_HANDLE handle = _heap->GetCPUDescriptorHandleForHeapStart();
    handle.ptr += (SIZE_T) index * _descriptorSize;
    return handle;
}

D3D12_GPU_DESCRIPTOR_HANDLE MotionSmear_Dx12::GpuHandle(UINT index) const
{
    D3D12_GPU_DESCRIPTOR_HANDLE handle = _heap->GetGPUDescriptorHandleForHeapStart();
    handle.ptr += (UINT64) index * _descriptorSize;
    return handle;
}

DXGI_FORMAT MotionSmear_Dx12::ColorViewFormat(DXGI_FORMAT InFormat)
{
    switch (InFormat)
    {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
        return DXGI_FORMAT_B8G8R8X8_UNORM;
    default:
        return TranslateTypelessFormats(InFormat);
    }
}

DXGI_FORMAT MotionSmear_Dx12::DepthViewFormat(DXGI_FORMAT InFormat) { return TranslateTypelessFormats(InFormat); }

bool MotionSmear_Dx12::OutputBufferFormats(DXGI_FORMAT InFormat, DXGI_FORMAT& OutResource, DXGI_FORMAT& OutView)
{
    switch (InFormat)
    {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        OutResource = DXGI_FORMAT_R8G8B8A8_TYPELESS;
        OutView = DXGI_FORMAT_R8G8B8A8_UNORM;
        return true;

    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        OutResource = DXGI_FORMAT_B8G8R8A8_TYPELESS;
        OutView = DXGI_FORMAT_B8G8R8A8_UNORM;
        return true;

    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
        OutResource = DXGI_FORMAT_R10G10B10A2_TYPELESS;
        OutView = DXGI_FORMAT_R10G10B10A2_UNORM;
        return true;

    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
        OutResource = DXGI_FORMAT_R16G16B16A16_TYPELESS;
        OutView = DXGI_FORMAT_R16G16B16A16_FLOAT;
        return true;

    default:
        return false;
    }
}

bool MotionSmear_Dx12::SupportsTypedUavStore(DXGI_FORMAT InFormat)
{
    if (InFormat == _uavCheckedFormat)
        return _uavCheckedResult;

    D3D12_FEATURE_DATA_FORMAT_SUPPORT support { InFormat };
    bool result = SUCCEEDED(_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) &&
                  (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0 &&
                  (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0;

    if (!result)
        LOG_WARN("[{0}] No typed UAV store for format {1}, smear disabled", _name, (UINT) InFormat);

    _uavCheckedFormat = InFormat;
    _uavCheckedResult = result;
    return result;
}

bool MotionSmear_Dx12::CreateRootSignature(ID3D12Device* InDevice)
{
    CD3DX12_DESCRIPTOR_RANGE1 ranges[2];
    ranges[0].Init(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, SrvCount, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE);
    ranges[1].Init(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UavCount, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE);

    CD3DX12_ROOT_PARAMETER1 rootParameters[2];
    rootParameters[0].InitAsConstants(RootConstantCount, 0);
    rootParameters[1].InitAsDescriptorTable(_countof(ranges), ranges);

    CD3DX12_STATIC_SAMPLER_DESC samplers[2];
    samplers[0].Init(0, D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                     D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
    samplers[1].Init(1, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                     D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);

    CD3DX12_VERSIONED_ROOT_SIGNATURE_DESC rootSigDesc {};
    rootSigDesc.Init_1_1(_countof(rootParameters), rootParameters, _countof(samplers), samplers);

    ComPtr<ID3DBlob> errorBlob;
    ComPtr<ID3DBlob> signatureBlob;

    auto hr = D3D12SerializeVersionedRootSignature(&rootSigDesc, &signatureBlob, &errorBlob);

    if (FAILED(hr))
    {
        LOG_ERROR("[{0}] D3D12SerializeVersionedRootSignature error {1:x}", _name, hr);
        return false;
    }

    hr = InDevice->CreateRootSignature(0, signatureBlob->GetBufferPointer(), signatureBlob->GetBufferSize(),
                                       IID_PPV_ARGS(&_rootSignature));

    if (FAILED(hr))
    {
        LOG_ERROR("[{0}] CreateRootSignature error {1:x}", _name, hr);
        return false;
    }

    return true;
}

bool MotionSmear_Dx12::EnsureTexture(Texture& InTexture, UINT64 InWidth, UINT InHeight, DXGI_FORMAT InResourceFormat,
                                     DXGI_FORMAT InViewFormat, const wchar_t* InName)
{
    if (InTexture.resource != nullptr)
    {
        auto desc = InTexture.resource->GetDesc();

        if (desc.Width == InWidth && desc.Height == InHeight && desc.Format == InResourceFormat)
            return true;

        // In flight frames can still read it
        DeferredRelease::Release(InTexture.resource);
    }

    auto texDesc = CD3DX12_RESOURCE_DESC::Tex2D(InResourceFormat, InWidth, InHeight, 1, 1, 1, 0,
                                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto heapProps = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);

    auto hr = _device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &texDesc,
                                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                               IID_PPV_ARGS(&InTexture.resource));

    if (hr != S_OK)
    {
        LOG_ERROR("[{0}] CreateCommittedResource error {1:x}", _name, (unsigned int) hr);
        InTexture.resource = nullptr;
        return false;
    }

    InTexture.resource->SetName(InName);
    InTexture.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    InTexture.viewFormat = InViewFormat;

    LOG_DEBUG("[{0}] Created {1}x{2}", _name, InWidth, InHeight);
    return true;
}

void MotionSmear_Dx12::WriteSrv(UINT InSlot, ID3D12Resource* InResource, DXGI_FORMAT InFormat)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC desc {};
    desc.Format = InFormat;
    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    desc.Texture2D.MipLevels = 1;
    _device->CreateShaderResourceView(InResource, &desc, CpuHandle(InSlot));
}

void MotionSmear_Dx12::WriteUav(UINT InSlot, ID3D12Resource* InResource, DXGI_FORMAT InFormat)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC desc {};
    desc.Format = InFormat;
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    _device->CreateUnorderedAccessView(InResource, nullptr, &desc, CpuHandle(InSlot));
}

void MotionSmear_Dx12::WriteNullSrv(UINT InSlot) { WriteSrv(InSlot, nullptr, DXGI_FORMAT_R8G8B8A8_UNORM); }

void MotionSmear_Dx12::WriteNullUav(UINT InSlot) { WriteUav(InSlot, nullptr, DXGI_FORMAT_R8_UNORM); }

void MotionSmear_Dx12::WriteNullSrvs(UINT InTable, UINT InFirst)
{
    for (UINT i = InFirst; i < SrvCount; i++)
        WriteNullSrv(InTable + i);
}

void MotionSmear_Dx12::Transition(ID3D12GraphicsCommandList* InCmdList, ID3D12Resource* InResource,
                                  D3D12_RESOURCE_STATES InBefore, D3D12_RESOURCE_STATES InAfter)
{
    if (InResource == nullptr || InBefore == InAfter)
        return;

    auto barrier = CD3DX12_RESOURCE_BARRIER::Transition(InResource, InBefore, InAfter);
    InCmdList->ResourceBarrier(1, &barrier);
}

void MotionSmear_Dx12::Transition(ID3D12GraphicsCommandList* InCmdList, Texture& InTexture,
                                  D3D12_RESOURCE_STATES InAfter)
{
    Transition(InCmdList, InTexture.resource, InTexture.state, InAfter);
    InTexture.state = InAfter;
}

bool MotionSmear_Dx12::CopyToOutput(ID3D12GraphicsCommandList* InCmdList, const ApplyInputs& InParams)
{
    if (InCmdList == nullptr || InParams.color == nullptr || InParams.output == nullptr)
        return false;

    if (InParams.color == InParams.output)
        return true;

    auto colorDesc = InParams.color->GetDesc();
    auto outDesc = InParams.output->GetDesc();

    if (colorDesc.Width != outDesc.Width || colorDesc.Height != outDesc.Height)
    {
        LOG_WARN("Color {}x{} doesn't match output {}x{}", colorDesc.Width, colorDesc.Height, outDesc.Width,
                 outDesc.Height);
        return false;
    }

    Transition(InCmdList, InParams.color, InParams.colorState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(InCmdList, InParams.output, InParams.outputState, D3D12_RESOURCE_STATE_COPY_DEST);

    InCmdList->CopyResource(InParams.output, InParams.color);

    Transition(InCmdList, InParams.output, D3D12_RESOURCE_STATE_COPY_DEST, InParams.outputState);
    Transition(InCmdList, InParams.color, D3D12_RESOURCE_STATE_COPY_SOURCE, InParams.colorState);

    return true;
}

bool MotionSmear_Dx12::Prepare(ID3D12GraphicsCommandList* InCmdList, UINT InFrameIndex, const PrepareInputs& InParams)
{
    if (!_init || InCmdList == nullptr || InParams.velocity == nullptr || InParams.depth == nullptr ||
        InParams.renderWidth == 0 || InParams.renderHeight == 0)
    {
        return false;
    }

    std::lock_guard<std::mutex> lock(_mutex);

    auto config = Config::Instance();

    MotionSmearController::Settings settings {};
    settings.mode = config->FGMotionSmearMode.value_or_default();
    settings.enterFps = config->FGMotionSmearEnterFps.value_or_default();
    settings.exitFps = config->FGMotionSmearExitFps.value_or_default();
    settings.fullFps = config->FGMotionSmearFullFps.value_or_default();

    _controller.Update(InParams.frameTimeMs, settings);

    MotionSmearStatus::baseFps = _controller.SmoothedFps();
    MotionSmearStatus::strength = _controller.Strength();
    MotionSmearStatus::burst = _controller.Burst();
    MotionSmearStatus::engaged = _controller.Engaged();
    MotionSmearStatus::running = true;

    const UINT index = InFrameIndex % FieldCount;
    const UINT prev = (index + FieldCount - 1) % FieldCount;

    // Camera cut: motion vectors are meaningless, the presents of this frame get a plain copy
    if (InParams.reset)
    {
        _fieldValid[index] = false;
        _lastPrepared = -1;
        return false;
    }

    auto velocityDesc = InParams.velocity->GetDesc();
    auto depthDesc = InParams.depth->GetDesc();

    if ((velocityDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0 ||
        (depthDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0)
    {
        LOG_WARN("[{0}] Velocity or depth can't be read by shaders", _name);
        _fieldValid[index] = false;
        return false;
    }

    // Sized like depth, not the render size, so dynamic resolution doesn't recreate them every frame
    const UINT tilesX = (UINT) ((depthDesc.Width + TileSize - 1) / TileSize);
    const UINT tilesY = (depthDesc.Height + TileSize - 1) / TileSize;

    if (!EnsureTexture(_field[index], depthDesc.Width, depthDesc.Height, DXGI_FORMAT_R16G16B16A16_FLOAT,
                       DXGI_FORMAT_R16G16B16A16_FLOAT, L"MotionSmear_Field") ||
        !EnsureTexture(_tile[index], tilesX, tilesY, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16_FLOAT,
                       L"MotionSmear_Tile"))
    {
        _fieldValid[index] = false;
        return false;
    }

    const float renderWidth = (float) InParams.renderWidth;
    const float renderHeight = (float) InParams.renderHeight;
    const float mvWidth = InParams.displayResMVs ? (float) InParams.displayWidth : renderWidth;
    const float mvHeight = InParams.displayResMVs ? (float) InParams.displayHeight : renderHeight;

    const bool historyValid = _lastPrepared == (int) prev && _fieldValid[prev] && _field[prev].resource != nullptr;

    PrepareConstants constants {};
    constants.MvScaleUV[0] = InParams.mvScaleX / std::max(mvWidth, 1.0f);
    constants.MvScaleUV[1] = InParams.mvScaleY / std::max(mvHeight, 1.0f);
    constants.FieldSize[0] = renderWidth;
    constants.FieldSize[1] = renderHeight;
    constants.InvFieldSize[0] = 1.0f / renderWidth;
    constants.InvFieldSize[1] = 1.0f / renderHeight;
    constants.VelUVScale[0] = mvWidth / (float) velocityDesc.Width;
    constants.VelUVScale[1] = mvHeight / (float) velocityDesc.Height;
    constants.DepthUVScale[0] = renderWidth / (float) depthDesc.Width;
    constants.DepthUVScale[1] = renderHeight / (float) depthDesc.Height;
    constants.HistUVScale[0] = historyValid ? _fieldUVScale[prev][0] : 1.0f;
    constants.HistUVScale[1] = historyValid ? _fieldUVScale[prev][1] : 1.0f;
    constants.SmoothAlpha =
        std::clamp(config->FGMotionSmearSmoothing.value_or_default(), 0.0f, 0.95f) * _controller.EffectiveStrength();
    constants.RejectThreshold = RejectThreshold;
    constants.DepthTolerance = DepthTolerance;
    constants.DivergencePx = DivergencePx;
    constants.Flags = (InParams.invertedDepth ? PrepareFlagInvertedDepth : 0) |
                      (historyValid ? PrepareFlagHistoryValid : 0);

    const UINT prepareTable = PrepareTable(index);
    WriteSrv(prepareTable + 0, InParams.velocity, TranslateTypelessFormats(velocityDesc.Format));
    WriteSrv(prepareTable + 1, InParams.depth, DepthViewFormat(depthDesc.Format));

    if (historyValid)
        WriteSrv(prepareTable + 2, _field[prev].resource, _field[prev].viewFormat);
    else
        WriteNullSrv(prepareTable + 2);

    WriteNullSrvs(prepareTable, 3);
    WriteUav(prepareTable + SrvCount + 0, _field[index].resource, _field[index].viewFormat);
    WriteNullUav(prepareTable + SrvCount + 1);

    const UINT tileTable = TileMaxTable(index);
    WriteSrv(tileTable + 0, _field[index].resource, _field[index].viewFormat);
    WriteNullSrvs(tileTable, 1);
    WriteUav(tileTable + SrvCount + 0, _tile[index].resource, _tile[index].viewFormat);
    WriteNullUav(tileTable + SrvCount + 1);

    // Inputs that are already readable by compute are left alone
    const auto readState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const bool velocityNeedsBarrier = !IsReadOnlyShaderState(InParams.velocityState);
    const bool depthNeedsBarrier = !IsReadOnlyShaderState(InParams.depthState) && InParams.depth != InParams.velocity;

    if (velocityNeedsBarrier)
        Transition(InCmdList, InParams.velocity, InParams.velocityState, readState);

    if (depthNeedsBarrier)
        Transition(InCmdList, InParams.depth, InParams.depthState, readState);

    if (historyValid)
        Transition(InCmdList, _field[prev], readState);

    Transition(InCmdList, _field[index], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(InCmdList, _tile[index], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    InCmdList->SetDescriptorHeaps(1, &_heap);
    InCmdList->SetComputeRootSignature(_rootSignature);

    InCmdList->SetPipelineState(_pipelineState);
    InCmdList->SetComputeRoot32BitConstants(0, sizeof(constants) / sizeof(uint32_t), &constants, 0);
    InCmdList->SetComputeRootDescriptorTable(1, GpuHandle(prepareTable));
    InCmdList->Dispatch((InParams.renderWidth + 7) / 8, (InParams.renderHeight + 7) / 8, 1);

    Transition(InCmdList, _field[index], readState);

    TileMaxConstants tileConstants {};
    tileConstants.FieldSize[0] = renderWidth;
    tileConstants.FieldSize[1] = renderHeight;

    const UINT activeTilesX = (InParams.renderWidth + TileSize - 1) / TileSize;
    const UINT activeTilesY = (InParams.renderHeight + TileSize - 1) / TileSize;

    InCmdList->SetPipelineState(_tileMaxPipeline);
    InCmdList->SetComputeRoot32BitConstants(0, sizeof(tileConstants) / sizeof(uint32_t), &tileConstants, 0);
    InCmdList->SetComputeRootDescriptorTable(1, GpuHandle(tileTable));
    InCmdList->Dispatch(activeTilesX, activeTilesY, 1);

    // Apply runs on the present queue and expects everything readable
    Transition(InCmdList, _tile[index], readState);

    if (depthNeedsBarrier)
        Transition(InCmdList, InParams.depth, readState, InParams.depthState);

    if (velocityNeedsBarrier)
        Transition(InCmdList, InParams.velocity, readState, InParams.velocityState);

    _fieldValid[index] = true;
    _fieldUVScale[index][0] = renderWidth / (float) depthDesc.Width;
    _fieldUVScale[index][1] = renderHeight / (float) depthDesc.Height;
    _renderSize[index][0] = renderWidth;
    _renderSize[index][1] = renderHeight;
    _tileCount[index][0] = activeTilesX;
    _tileCount[index][1] = activeTilesY;
    _lastPrepared = (int) index;

    return true;
}

bool MotionSmear_Dx12::Apply(ID3D12GraphicsCommandList* InCmdList, UINT InFrameIndex, const ApplyInputs& InParams)
{
    if (InCmdList == nullptr || InParams.color == nullptr || InParams.output == nullptr)
        return false;

    if (!_init)
        return CopyToOutput(InCmdList, InParams);

    std::lock_guard<std::mutex> lock(_mutex);

    auto config = Config::Instance();
    const UINT index = InFrameIndex % FieldCount;
    const float strength = _controller.EffectiveStrength();
    const uint32_t debugView = (uint32_t) std::clamp(config->FGMotionSmearDebugView.value_or_default(), 0, 4);

    if (!_fieldValid[index] || _field[index].resource == nullptr || _tile[index].resource == nullptr ||
        (strength <= 0.001f && debugView == 0))
    {
        return CopyToOutput(InCmdList, InParams);
    }

    auto colorDesc = InParams.color->GetDesc();
    auto outDesc = InParams.output->GetDesc();

    DXGI_FORMAT bufferFormat = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT bufferViewFormat = DXGI_FORMAT_UNKNOWN;

    if (colorDesc.Width != outDesc.Width || colorDesc.Height != outDesc.Height ||
        (colorDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0 ||
        !OutputBufferFormats(outDesc.Format, bufferFormat, bufferViewFormat) ||
        !SupportsTypedUavStore(bufferViewFormat))
    {
        return CopyToOutput(InCmdList, InParams);
    }

    auto oldMask = _uiMask.resource;

    if (!EnsureTexture(_outputBuffer, outDesc.Width, outDesc.Height, bufferFormat, bufferViewFormat,
                       L"MotionSmear_Output") ||
        !EnsureTexture(_uiMask, outDesc.Width, outDesc.Height, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM,
                       L"MotionSmear_UiMask"))
    {
        return CopyToOutput(InCmdList, InParams);
    }

    if (oldMask != _uiMask.resource)
        _uiMaskValid = false;

    bool hudlessUsable = false;

    if (!InParams.generated && InParams.hudless != nullptr)
    {
        auto hudlessDesc = InParams.hudless->GetDesc();
        hudlessUsable = hudlessDesc.Width == outDesc.Width && hudlessDesc.Height == outDesc.Height &&
                        (hudlessDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0;
    }

    const bool writeMask = hudlessUsable;
    const bool readMask = InParams.generated && _uiMaskValid;

    const UINT table = ApplyTable(index, InParams.generated);
    WriteSrv(table + 0, InParams.color, ColorViewFormat(colorDesc.Format));
    WriteSrv(table + 1, _field[index].resource, _field[index].viewFormat);

    if (hudlessUsable)
        WriteSrv(table + 2, InParams.hudless, ColorViewFormat(InParams.hudless->GetDesc().Format));
    else
        WriteNullSrv(table + 2);

    if (readMask)
        WriteSrv(table + 3, _uiMask.resource, _uiMask.viewFormat);
    else
        WriteNullSrv(table + 3);

    WriteSrv(table + 4, _tile[index].resource, _tile[index].viewFormat);
    WriteUav(table + SrvCount + 0, _outputBuffer.resource, _outputBuffer.viewFormat);

    if (writeMask)
        WriteUav(table + SrvCount + 1, _uiMask.resource, _uiMask.viewFormat);
    else
        WriteNullUav(table + SrvCount + 1);

    const auto readState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const bool colorNeedsBarrier = !IsReadOnlyShaderState(InParams.colorState);
    const bool hudlessNeedsBarrier = hudlessUsable && !IsReadOnlyShaderState(InParams.hudlessState);

    if (colorNeedsBarrier)
        Transition(InCmdList, InParams.color, InParams.colorState, readState);

    if (hudlessNeedsBarrier)
        Transition(InCmdList, InParams.hudless, InParams.hudlessState, readState);

    Transition(InCmdList, _field[index], readState);
    Transition(InCmdList, _tile[index], readState);
    Transition(InCmdList, _outputBuffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    if (writeMask)
        Transition(InCmdList, _uiMask, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    else if (readMask)
        Transition(InCmdList, _uiMask, readState);

    const float outHeight = (float) outDesc.Height;

    ApplyConstants constants {};
    constants.OutSize[0] = (float) outDesc.Width;
    constants.OutSize[1] = outHeight;
    constants.InvOutSize[0] = 1.0f / (float) outDesc.Width;
    constants.InvOutSize[1] = 1.0f / outHeight;
    constants.FieldUVScale[0] = _fieldUVScale[index][0];
    constants.FieldUVScale[1] = _fieldUVScale[index][1];
    constants.Strength = strength;
    // The field holds one base frame of motion, the smear covers the shutter of one output frame
    constants.BlurScale = std::clamp(config->FGMotionSmearShutter.value_or_default(), 0.0f, 1.0f) / FgMultiplier;
    constants.MaskBoost = std::clamp(config->FGMotionSmearMaskBoost.value_or_default(), 0.0f, 4.0f);
    constants.MaxBlurPx = std::clamp(config->FGMotionSmearMaxBlur.value_or_default(), 1.0f, 128.0f);
    constants.DepthTolerance = DepthTolerance;
    constants.UiThreshold = UiThreshold;
    constants.SampleCount = SampleCount;
    constants.Flags = (writeMask ? ApplyFlagWriteUiMask : 0) | (readMask ? ApplyFlagReadUiMask : 0) |
                      (config->FGMotionSmearExpGhosts.value_or_default() ? ApplyFlagExpGhosts : 0) |
                      (config->FGMotionSmearExpStretch.value_or_default() ? ApplyFlagExpStretch : 0) |
                      (config->FGMotionSmearExpBrush.value_or_default() ? ApplyFlagExpBrush : 0);
    constants.FrameIndex = (uint32_t) (InParams.frameId * 2 + (InParams.generated ? 0 : 1));
    constants.DebugView = debugView;
    constants.RenderSize[0] = _renderSize[index][0];
    constants.RenderSize[1] = _renderSize[index][1];
    constants.TileCount[0] = (float) _tileCount[index][0];
    constants.TileCount[1] = (float) _tileCount[index][1];
    constants.Burst = _controller.Burst();
    constants.BurstBoost = std::clamp(config->FGMotionSmearStutterBoost.value_or_default(), 0.0f, 4.0f);
    constants.GateLowPx = GateLowFraction * outHeight;
    constants.GateHighPx = GateHighFraction * outHeight;
    constants.MaxStretch = MaxStretch;
    constants.AimProtect = std::clamp(config->FGMotionSmearAimProtect.value_or_default(), 0.0f, 1.0f);
    constants.AimRadiusPx = AimRadiusFraction * outHeight;
    constants.BrushAmount = BrushAmount;

    InCmdList->SetDescriptorHeaps(1, &_heap);
    InCmdList->SetComputeRootSignature(_rootSignature);
    InCmdList->SetPipelineState(_applyPipeline);
    InCmdList->SetComputeRoot32BitConstants(0, sizeof(constants) / sizeof(uint32_t), &constants, 0);
    InCmdList->SetComputeRootDescriptorTable(1, GpuHandle(table));
    InCmdList->Dispatch(((UINT) outDesc.Width + 7) / 8, (outDesc.Height + 7) / 8, 1);

    // A real frame without hudless leaves no reliable mask for the next generated frame
    if (!InParams.generated)
        _uiMaskValid = writeMask;

    if (hudlessNeedsBarrier)
        Transition(InCmdList, InParams.hudless, readState, InParams.hudlessState);

    if (colorNeedsBarrier)
        Transition(InCmdList, InParams.color, readState, InParams.colorState);

    Transition(InCmdList, _outputBuffer, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(InCmdList, InParams.output, InParams.outputState, D3D12_RESOURCE_STATE_COPY_DEST);

    InCmdList->CopyResource(InParams.output, _outputBuffer.resource);

    Transition(InCmdList, InParams.output, D3D12_RESOURCE_STATE_COPY_DEST, InParams.outputState);

    return true;
}

MotionSmear_Dx12::MotionSmear_Dx12(std::string InName, ID3D12Device* InDevice) : Shader_Dx12(InName, InDevice)
{
    if (InDevice == nullptr)
    {
        LOG_ERROR("InDevice is null!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    if (!CreateRootSignature(InDevice))
    {
        LOG_ERROR("[{0}] Failed to setup root signature", _name);
        return;
    }

    if (!CreateComputePipeline(InDevice, &_pipelineState, MotionSmear_Prepare_cso, sizeof(MotionSmear_Prepare_cso),
                               MotionSmear_Prepare_src) ||
        !CreateComputePipeline(InDevice, &_tileMaxPipeline, MotionSmear_TileMax_cso, sizeof(MotionSmear_TileMax_cso),
                               MotionSmear_TileMax_src) ||
        !CreateComputePipeline(InDevice, &_applyPipeline, MotionSmear_Apply_cso, sizeof(MotionSmear_Apply_cso),
                               MotionSmear_Apply_src))
    {
        LOG_ERROR("[{0}] Failed to create compute pipelines", _name);
        return;
    }

    {
        D3D12_DESCRIPTOR_HEAP_DESC desc = {};
        desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        desc.NumDescriptors = DescriptorCount;
        desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;

        ScopedSkipHeapCapture skipHeapCapture {};
        auto hr = InDevice->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&_heap));

        if (hr != S_OK)
        {
            LOG_ERROR("[{0}] CreateDescriptorHeap error {1:x}", _name, (unsigned int) hr);
            return;
        }
    }

    _descriptorSize = InDevice->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    _init = true;
}

MotionSmear_Dx12::~MotionSmear_Dx12()
{
    MotionSmearStatus::running = false;
    MotionSmearStatus::engaged = false;
    MotionSmearStatus::strength = 0.0f;
    MotionSmearStatus::burst = 0.0f;

    if (State::Instance().isShuttingDown)
        return;

    for (UINT i = 0; i < FieldCount; i++)
    {
        DeferredRelease::Release(_field[i].resource);
        DeferredRelease::Release(_tile[i].resource);
    }

    DeferredRelease::Release(_uiMask.resource);
    DeferredRelease::Release(_outputBuffer.resource);
    DeferredRelease::Release(_tileMaxPipeline);
    DeferredRelease::Release(_applyPipeline);
    DeferredRelease::Release(_heap);
}
