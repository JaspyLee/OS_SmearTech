#pragma once

// Self contained (no pch) so it can be unit tested on its own

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

// Decides how much smear to apply from the real (base) frame times.
//
// SmearTech exists to hide frame drops and stutters under frame generation, so two signals drive it:
//  - Low framerate: hysteresis between an engage and a disengage threshold plus a rate limited ramp,
//    so the effect itself never pops on or off (that would read as a stutter too)
//  - Stutter bursts: a frame time spike over the running average triggers a short burst that decays over
//    2-4 frames, like an animator's smear on the one frame that bridges a big jump
class MotionSmearController
{
  public:
    struct Settings
    {
        int mode = 1;               // 0 off, 1 adaptive, 2 always on (full strength)
        float enterFps = 45.0f;     // engage below this base fps
        float exitFps = 50.0f;      // disengage above this base fps
        float fullFps = 30.0f;      // full strength at or below this base fps
        float rampPerSecond = 1.5f; // max strength change per second (~0.7 s full ramp)
        float timeConstantS = 0.5f; // frame time average, slow enough that spikes stand out
        float stutterThreshold = 0.25f; // relative frame time spike that starts a burst
        float stutterFull = 1.0f;       // relative spike for a full burst (frame took 2x the average)
        float burstDecay = 0.6f;        // per real frame
    };

    void Reset()
    {
        _smoothedFrameTimeMs = 0.0f;
        _engaged = false;
        _strength = 0.0f;
        _burst = 0.0f;
    }

    // Call once per real frame.
    void Update(float baseFrameTimeMs, const Settings& s)
    {
        // Pauses, loading screens and bogus deltas would yank the average around
        if (!(baseFrameTimeMs > 0.0f) || baseFrameTimeMs > 1000.0f)
            return;

        float spike = 0.0f;

        if (_smoothedFrameTimeMs <= 0.0f)
        {
            _smoothedFrameTimeMs = baseFrameTimeMs;
        }
        else
        {
            spike = (baseFrameTimeMs - _smoothedFrameTimeMs) / _smoothedFrameTimeMs;

            const float tau = std::max(s.timeConstantS, 1e-3f) * 1000.0f;
            const float a = 1.0f - std::exp(-baseFrameTimeMs / tau);
            _smoothedFrameTimeMs += (baseFrameTimeMs - _smoothedFrameTimeMs) * a;
        }

        // Stutter burst, only on slower than average frames
        const float spikeRange = std::max(s.stutterFull - s.stutterThreshold, 1e-3f);
        const float spikeBurst = std::clamp((spike - s.stutterThreshold) / spikeRange, 0.0f, 1.0f);
        _burst = s.mode == 0 ? 0.0f : std::max(_burst * std::clamp(s.burstDecay, 0.0f, 0.99f), spikeBurst);

        const float fps = SmoothedFps();
        const float exitFps = std::max(s.exitFps, s.enterFps);
        float target = 0.0f;

        switch (s.mode)
        {
        case 2:
            _engaged = true;
            target = 1.0f;
            break;

        case 1:
            if (!_engaged && fps < s.enterFps)
                _engaged = true;
            else if (_engaged && fps > exitFps)
                _engaged = false;

            if (_engaged)
                target = std::clamp((exitFps - fps) / std::max(exitFps - s.fullFps, 1.0f), 0.0f, 1.0f);
            break;

        default:
            _engaged = false;
            break;
        }

        const float maxStep = std::max(s.rampPerSecond, 0.0f) * baseFrameTimeMs / 1000.0f;
        _strength += std::clamp(target - _strength, -maxStep, maxStep);
    }

    // Low framerate strength 0..1, ramped
    float Strength() const { return _strength; }
    // Stutter burst 0..1, decays over a few frames
    float Burst() const { return _burst; }
    // What the shader uses: a burst smears even when the average framerate is fine
    float EffectiveStrength() const { return std::max(_strength, _burst); }

    bool Engaged() const { return _engaged; }
    float SmoothedFps() const { return _smoothedFrameTimeMs > 0.0f ? 1000.0f / _smoothedFrameTimeMs : 0.0f; }

  private:
    float _smoothedFrameTimeMs = 0.0f;
    bool _engaged = false;
    float _strength = 0.0f;
    float _burst = 0.0f;
};

// Read by the overlay menu
struct MotionSmearStatus
{
    static inline std::atomic<float> baseFps { 0.0f };
    static inline std::atomic<float> strength { 0.0f };
    static inline std::atomic<float> burst { 0.0f };
    static inline std::atomic<bool> engaged { false };
    static inline std::atomic<bool> running { false };
};
