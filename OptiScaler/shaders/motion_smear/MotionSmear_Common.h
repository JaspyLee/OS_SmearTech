#pragma once

// Shared between the DX12 and Vulkan SmearTech passes: shader parameter layouts, tuning and config reading

#include "MotionSmear_Controller.h"

#include <Config.h>

#include <algorithm>
#include <cstdint>

namespace MotionSmear
{
constexpr uint32_t FieldCount = 4; // matches BUFFER_COUNT, indexed by frameID % FieldCount
constexpr uint32_t TileSize = 32;  // matches the shaders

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

// cbuffer layouts, 16 byte rows like HLSL packs them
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

static_assert(sizeof(PrepareConstants) % 16 == 0 && sizeof(ApplyConstants) % 16 == 0);

constexpr size_t MaxConstantsSize =
    std::max({ sizeof(PrepareConstants), sizeof(TileMaxConstants), sizeof(ApplyConstants) });

inline MotionSmearController::Settings ReadSettings()
{
    auto config = Config::Instance();

    MotionSmearController::Settings settings {};
    settings.mode = config->FGMotionSmearMode.value_or_default();
    settings.enterFps = config->FGMotionSmearEnterFps.value_or_default();
    settings.exitFps = config->FGMotionSmearExitFps.value_or_default();
    settings.fullFps = config->FGMotionSmearFullFps.value_or_default();
    return settings;
}

// Updates the controller with a real frame's time and publishes the status for the menu
inline void UpdateController(MotionSmearController& controller, float frameTimeMs)
{
    controller.Update(frameTimeMs, ReadSettings());

    MotionSmearStatus::baseFps = controller.SmoothedFps();
    MotionSmearStatus::strength = controller.Strength();
    MotionSmearStatus::burst = controller.Burst();
    MotionSmearStatus::engaged = controller.Engaged();
    MotionSmearStatus::running = true;
}

inline void ClearStatus()
{
    MotionSmearStatus::running = false;
    MotionSmearStatus::engaged = false;
    MotionSmearStatus::strength = 0.0f;
    MotionSmearStatus::burst = 0.0f;
}

inline uint32_t DebugView()
{
    return (uint32_t) std::clamp(Config::Instance()->FGMotionSmearDebugView.value_or_default(), 0, 4);
}

// Everything of the prepare constants except the per resource scales
inline void FillPrepareTuning(PrepareConstants& constants, const MotionSmearController& controller, bool invertedDepth,
                              bool historyValid)
{
    constants.SmoothAlpha = std::clamp(Config::Instance()->FGMotionSmearSmoothing.value_or_default(), 0.0f, 0.95f) *
                            controller.EffectiveStrength();
    constants.RejectThreshold = RejectThreshold;
    constants.DepthTolerance = DepthTolerance;
    constants.DivergencePx = DivergencePx;
    constants.Flags = (invertedDepth ? PrepareFlagInvertedDepth : 0) | (historyValid ? PrepareFlagHistoryValid : 0);
}

// Everything of the apply constants except the field / tile scales and the UI mask flags
inline void FillApplyTuning(ApplyConstants& constants, float outWidth, float outHeight,
                            const MotionSmearController& controller, uint64_t frameId, bool generated)
{
    auto config = Config::Instance();

    constants.OutSize[0] = outWidth;
    constants.OutSize[1] = outHeight;
    constants.InvOutSize[0] = 1.0f / outWidth;
    constants.InvOutSize[1] = 1.0f / outHeight;
    constants.Strength = controller.EffectiveStrength();
    // The field holds one base frame of motion, the smear covers the shutter of one output frame
    constants.BlurScale = std::clamp(config->FGMotionSmearShutter.value_or_default(), 0.0f, 1.0f) / FgMultiplier;
    constants.MaskBoost = std::clamp(config->FGMotionSmearMaskBoost.value_or_default(), 0.0f, 4.0f);
    constants.MaxBlurPx = std::clamp(config->FGMotionSmearMaxBlur.value_or_default(), 1.0f, 128.0f);
    constants.DepthTolerance = DepthTolerance;
    constants.UiThreshold = UiThreshold;
    constants.SampleCount = SampleCount;
    constants.Flags |= (config->FGMotionSmearExpGhosts.value_or_default() ? ApplyFlagExpGhosts : 0) |
                       (config->FGMotionSmearExpStretch.value_or_default() ? ApplyFlagExpStretch : 0) |
                       (config->FGMotionSmearExpBrush.value_or_default() ? ApplyFlagExpBrush : 0);
    constants.FrameIndex = (uint32_t) (frameId * 2 + (generated ? 0 : 1));
    constants.DebugView = DebugView();
    constants.Burst = controller.Burst();
    constants.BurstBoost = std::clamp(config->FGMotionSmearStutterBoost.value_or_default(), 0.0f, 4.0f);
    constants.GateLowPx = GateLowFraction * outHeight;
    constants.GateHighPx = GateHighFraction * outHeight;
    constants.MaxStretch = MaxStretch;
    constants.AimProtect = std::clamp(config->FGMotionSmearAimProtect.value_or_default(), 0.0f, 1.0f);
    constants.AimRadiusPx = AimRadiusFraction * outHeight;
    constants.BrushAmount = BrushAmount;
}
} // namespace MotionSmear
