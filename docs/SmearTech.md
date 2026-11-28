# SmearTech: Design Notes

> **Discipline:** the smear is there to catch frame drops, cover up stutters, and so create a smoother gameplay experience with frame generation. It is a stutter-masking tool, not a stylizer. Stylistic techniques stay as gated **Experiments**.

Implementation: OptiScaler fork, `OptiScaler/shaders/motion_smear/` + hooks in `framegen/ffx/FSRFG_Dx12.cpp` and `framegen/ffx/FSRFG_Vk.cpp` (FSR FG present callback, DX12 and Vulkan).

## 1. Lessons from animation & stop motion, reframed for stutter masking

| Source technique | Original purpose | What it teaches SmearTech |
|---|---|---|
| **Go-motion** (ILM/Phil Tippett: *Empire Strikes Back*, *Dragonslayer*) | Remove stop-motion strobing by moving the puppet during exposure | **Primary lesson.** Blur length = on-screen displacement over the time the frame actually represents |
| **Smear frame** (*The Dover Boys*, Chuck Jones 1942) | One stretched drawing bridges a big jump between poses | The frame **after a hitch** jumps further, so it gets the long smear, sized to the measured gap, then decays over 2–4 frames |
| **Smear only on fast in-betweens, holds stay crisp** | Contrast keeps poses readable | **Displacement gate**: slow motion stays sharp, so normal play doesn't look smeary |
| **Asymmetric smear** (leading edge on-model, trail behind) | Readability | **Trailing-only sampling** keeps the leading edge at the newest position, so the smear adds no perceived lag |
| **Image-based stop-motion blur** (Brostow & Essa, SIGGRAPH 2001) | Synthesize shutter blur from tracked motion | The basis of the reconstruction: per-pixel motion integrated along its path |
| **Film panning judder** | Cinematography rule | Camera pans are where judder shows most, so **camera motion is smeared too** (no camera/object separation needed) |
| **Animating on 2s** (*Spider-Verse*) | Stylized stepped motion | Warning: alternating crisp/smeared frames is itself a judder, so real and generated frames get the **same** treatment |

## 2. Core rules (implemented)

| # | Rule | Implementation | Payoff / Cost / Risk |
|---|---|---|---|
| C1 | Blur sized to measured motion | Length = one base frame of displacement × shutter ÷ FG multiplier. After a hitch the MVs already span the longer gap | High / Low / Low |
| C2 | Stutter burst | Frame-time spike over the running average (`(dt−avg)/avg > 0.25`, full at 2×) fires a burst that decays ×0.6 per real frame (2–4 frames). Burst raises strength and length (*Stutter boost*) | High / Low / Low |
| C3 | Trailing-only gather | Each pixel looks *ahead* (toward where things are now); taps count only if aligned with the motion, in front by depth, and their trail reaches back. Linear fade toward the tail | High / Low / Low–Med |
| C4 | Displacement gate | `smoothstep(0.3%, 1% of output height)` per base frame | High / Trivial / Low |
| C5 | Hysteresis + ramp | Engage < 45 fps, disengage > 50 fps, full at 30; strength ramps at 1.5/s (~0.7 s) so the effect never pops | High / Trivial / Low |
| C6 | Low-confidence boost | MV divergence + depth-edge confidence (disocclusions) lengthens the smear, hiding FG interpolation artifacts | High / Done / Low |
| C7 | Consistent real/generated | Same smear on all presents; generated frames differ only through the confidence mask | Med / Trivial / reduces risk |
| C8 | Neighbor-max tiles | 32px tile max + 3×3 neighbour max (McGuire 2012) so trails spread behind objects | Essential / Low / Low |
| C9 | Temporal MV smoothing | History-reprojected EMA with rejection on direction changes | Med / Low / Low |

### Guardrails
- Length capped at **1.5×** one base frame of displacement, the *Max length* setting, and tile reach, so large hitches don't turn into heavy smearing.
- **Camera cuts**: the game's FG reset flag disables the smear for that frame.
- **UI**: masked by comparing color against the hudless buffer on real frames; the mask is reused on generated frames.
- **Aim protection**: smears shortened around the screen center (radius ~4% of height).
- **Reprojection** takes the present callback when enabled; SmearTech steps aside.

## 3. Experiments (kept, off by default)

Every experiment has its own toggle and is only active **during a stutter burst or where FG confidence is low**, never during steady gameplay.

### E1. Ghost copies (multiples) ✅ toggle
- **Idea:** after a big jump, 2–3 faint copies at the expected in-between positions show a path instead of a teleport (stop-motion multiple exposure; *Spider-Verse* multiples).
- **Rule:** discrete taps at ⅓, ⅔, 1 of the trail, opacity 0.5 / 0.3 / 0.15, first hit wins.
- **Payoff / Cost / Risk:** Med / Low / Med–High (doubled vehicles, repeated textures).
- **Test:** does it read as smoother than the continuous smear after a hitch, or as a glitch?

### E2. Speed lines on trailing edges ⏭ not yet implemented
- **Idea:** short streaks behind fast silhouettes carry direction across a stutter.
- **Rule:** find depth/MV discontinuities whose edge normal faces away from the motion; march from the pixel to the edge; draw a line when a hash of the across-motion coordinate falls in a thin stripe. Lines start behind the object and never cross its front edge; tapered, hash-varied lengths.
- **Payoff / Cost / Risk:** Med / Med / High (shimmer, aliasing, foliage).
- **Must:** anchor stripes to object motion or they swim (Bénard et al., temporal coherence).

### E3. Squash/stretch ✅ stretch-only toggle
- **Idea:** stretch fast objects along their motion for a few frames after a hitch, so the next frame overlaps the previous position (Williams' overlap rule) and the jump stops reading as a break.
- **Implemented:** during a burst, trail length and its cap scale by `1 + burst`.
- **Not yet:** perpendicular narrowing (`1/sqrt(1+s)` toward the motion axis from a tile centroid) and squash on sharp deceleration.
- **Payoff / Cost / Risk:** Low–Med / Med–High for full warp (stretch alone is nearly free) / High (warps world geometry).

### E4. Streaky brush texture ✅ toggle
- **Idea:** streaks along the motion read as *movement* rather than *defocus* (cartoon dry brush), so stronger smears may be tolerable without looking blurry.
- **Rule:** coverage modulated by a hash of the across-motion coordinate (stable while moving along a line), stronger toward the tail, scaled by burst / low confidence.
- **Payoff / Cost / Risk:** Med / Trivial / Low–Med. Cheapest; try it first.

**Suggested order:** E4 → E3 (stretch) → E1 → E2.

## 4. A/B test plan
1. Force a hitch: artificial frame-time spike (e.g., a busy-wait in a test build, or a frame limiter toggle) at a steady 60 fps base.
2. Compare off / core / core + each experiment, with the debug views (*Motion*, *Confidence*, *Smear length*, *UI mask*).
3. Judge **smoothness and stutter visibility**, not style. Check aiming readability and UI sharpness.
4. Sweep base fps 60 → 30 for the adaptive ramp; confirm no popping at the thresholds.

## 5. Next upgrades
- Curved (arc) sampling from the previous motion field (low–medium priority).
- Detect FG-level hitches (repeated or late presents), not just base frame-time spikes.
- Auto camera-cut detection from whole-frame MV magnitude jumps for games that don't send the reset flag.
- 3×/4× FG: derive the multiplier from the FG configuration and add a small boost only on generated frames.

## Sources
- *The Dover Boys*: https://en.wikipedia.org/wiki/The_Dover_Boys
- Go motion: https://en.wikipedia.org/wiki/Go_motion
- Brostow & Essa, Image-Based Motion Blur for Stop Motion Animation, SIGGRAPH 2001: https://doi.org/10.1145/383259.383323
- McGuire et al., A Reconstruction Filter for Plausible Motion Blur, I3D 2012
- Basset, Bénard, Barla, SMEAR: Stylized Motion Exaggeration with ARt-direction, SIGGRAPH 2024
- Kawagishi et al., Cartoon Blur: Non-Photorealistic Motion Blur, CGI 2003
- Haller, Hanl & Diephuis, NPR Techniques for Motion in Computer Games, ACM CIE 2004
- Bénard et al., Temporal Coherence for Stylized Animations STAR, CGF 2011
- Motomura, Guilty Gear Xrd's Art Style, GDC 2015: https://www.gdcvault.com/play/1022031/
- Richard Williams, *The Animator's Survival Kit* (overlap rule)
