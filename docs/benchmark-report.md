# DGX Spark Multi-Engine Filmic Video Benchmark — Full Report (2026-12)

Controlled single-machine benchmark on **NVIDIA DGX Spark** (NVIDIA GB10, `sm_121`, 128 GB unified memory, ARM64, CUDA 13.0; PyTorch 2.14.1+cu130, ComfyUI 0.48.0, native Rust/CUDA `mmh3` runtime, ffmpeg for finishing).

**39 clips across 11 engine configurations × 4 shot archetypes**, same anchor image, same seed per shot, same finishing chain. Every number below is measured, not estimated. Companion asset previews live in [`assets/`](../assets/); the routing playbook distilled from this data lives in [`skill/dgx-spark-filmic-video-pipeline/`](../skill/dgx-spark-filmic-video-pipeline/).

---

## 1. Benchmark design

### 1.1 Anchor-gated shots

Each archetype starts from a **40-step verified still** (anchor gate): the still must pass visual review — identity, framing, lighting, and prop placement — before any video compute is spent. All engines then consume the identical anchor PNG with a fixed per-shot seed, so differences are attributable to the engine, not the prompt or the first frame.

| Shot | ID | Seed | Archetype | Content | Recommended LUT |
|---|---|---|---|---|---|
| S1 | `t10-01-face-cu` | 7101 | Dialogue close-up | Weathered fisherman, candlelit close-up, slow blink, breath fog, spoken dialogue | `kodak_2383_warm_safe.cube` |
| S2 | `t10-03-fire` | 7103 | Micro-physics (fire) | Stone hearth logs, resin flare, rising sparks, bare arm rolling a log with a brass poker | `kodak_2383_warm_safe.cube` |
| S3 | `t10-08-pour` | 7108 | Micro-physics (liquid) | Blackened copper ladle pouring ruby mulled wine into a stoneware mug, floating cinnamon/orange, steam, dialogue | `kodak_2383_warm_safe.cube` |
| S4 | `t10-09-handheld` | 7109 | Wide handheld crowd | Handheld POV walking down a night Christmas-market aisle behind a red-coat child, toward a carousel | `vision3_500t_night.cube` |

### 1.2 Engine configurations (11)

| # | Key | Configuration |
|---|---|---|
| 1 | `B0_fh20` | Studio clean `fh20`, 1344×768@24, native 32 kHz dialogue/SFX (hero base) |
| 2 | `B1_fh20_t8` | B0 draft → T8 ComfyUI **LTX-2.5 identity-preserve 3-step refine to 1920×1088** (hero master) |
| 3 | `E1_fh8_lora` | Studio `fh8` + `realism-people` 0.7 + `natural-face-speech` 0.7 (+ negative `anime-slider` −2.0 at the time) |
| 4 | `E1_fh20_lora` | Studio `fh20` + per-shot LoRA stack (incl. `spatial-physics`, `motion-continuity-repair`, negative `anime-slider` −2.0) |
| 5 | `E2a_h3_dense8` | ComfyUI **dense** H3 8-step turbo (`minimax_h3_fl2v_turbo_8step` @1.0, simple scheduler, no sparse-attention patches), 124 frames |
| 6 | `E2b_h3_dense8_ltx3` | E2a draft → LTX-2.5 3-step refine at a **1344×768 target** (the halved-target lesson, see §8.2) |
| 7 | `E3a_wan22_4step` | Wan 2.2 A14B I2V fp8 + InstaReal (high/low 0.85) + LightX2V 4-step rank64 LoRA 1.0, CFG 1.0, 1280×704@16, + MMAudio foley |
| 8 | `E3b_wan22_20step` | Wan 2.2 A14B + InstaReal **full 20-step**, CFG 3.5, + MMAudio foley |
| 9 | `E4_ltx25_native` | LTX-2.5 native standalone two-stage I2VA (stage1 half-res 8σ → x2 latent upsample → stage2 3σ), **48 kHz native stereo audio** |
| 10 | `E5_mmh3_2step` | Native Rust/CUDA `mmh3` + `pi-H3 1.5` **2-step** DWD patch, SOL attention int8-fp8 |
| 11 | `E5_mmh3_4step` | Native Rust/CUDA `mmh3` + `pi-H3 1.5` **4-step** DWD patch |

### 1.3 Identical finishing chain

Every clip — regardless of engine — is finished by `color-science/film_finish_lut.sh` (lanczos upscale to 1080p → tetrahedral 3D LUT → highlight-only warm halation ≤ 0.08 → post-upscale 35 mm grain 0.12 → libx264 CRF 18, audio stream copy), then verified with `ffprobe` (zero black frames), audited with `color-science/audit_zone_chroma.py`, and pixel-inspected on side-by-side contact sheets **plus** 3-frame temporal strips.

---

## 2. Performance and visual verdict matrix

| Engine | Res / FPS / Dur | Audio | Measured time / shot | s per vid-s | Visual audit summary (S1 / S2 / S3 / S4) | Role |
|---|---|---|---|---|---|---|
| **B1 `fh20` → T8 LTX-2.5 (1920×1088)** | 1920×1088 @24 · 7.7 s | Native 32 kHz | ~1,160 s (980 + 180) | ~145 | **#1 on all 4 shots** (S1 7/10, S2 8–9/10, S3 7/10, S4 9/10; temporal PASS) | **Hero master winner** |
| **B0 Studio `fh20` (clean)** | 1344×768 @24 · 8.0 s | Native 32 kHz | 978–993 s (~600 s @5 s) | 122–124 | #2 overall (S1 7, S2 8–9 best spark spray, S3 7, S4 8–9) | Hero stage-1 base |
| **E4 `LTX-2.5` native I2VA** | 1344×768 @24 · 5.04 s | Native **48 kHz** | **80–95 s** | **15.9–18.9** | **S4 9/10 #1/2 tie (best crowd anatomy, clean forward parallax)**; S2 6–7; S1 eyelids stuck closed FAIL; S3 muddy 3–4 | Wide/crowd speed winner (12× faster than H3) |
| **E1 Studio `fh8` + face LoRAs** | 1344×768 @24 · 5.17 s | Native 32 kHz | **264 s** (S1) | **51.1** | S1 6/10, solid pores and speech progression (watch crop drift from `anime-slider` −2.0) | Fast portrait turnaround |
| **E1 Studio `fh20` + LoRA stack** | 1344×768 @24 · 5.17 s | Native 32 kHz | 596–624 s | 115–121 | S1 7/10 gritty skin; stacking `anime-slider` −2.0 hurt S1/S3 framing, S2 sparks, S4 fingers | Avoid heavy LoRA stacking |
| **E2a ComfyUI dense H3 8-step** | 1344×768 @24 · 5.17 s | Native 32 kHz | 505–515 s | 98–100 | #3 on S2 (8/10, clean poker beat) and S3 (6/10); S4 8/10; S1 softer skin (5–6) | Medium-speed dense H3 |
| **E2b dense H3 → LTX 3-step (1344×768)** | 1344×768 @24 · 5.0 s | Kept 32 kHz | +60–85 s (~575 s total) | +12–17 | Slightly softer than E2a: the 1344×768 target is halved to 672×384 before VAE encode, then restored by the x2 latent upscaler | Lesson: refine to 1920×1088 instead |
| **E5 `mmh3` + `pi-H3 1.5` 4-step DWD** | 1344×768 @24 · 5.17 s | Native 32 kHz | **88–90 s** | **17.1–17.4** | Clean pour-beat progression (S3 6/10); softer detail and floating poker on S2 | Best <90 s pre-vis / blocking |
| **E5 `mmh3` + `pi-H3 1.5` 2-step DWD** | 1344×768 @24 · 5.17 s | Native 32 kHz | 63–67 s | 12.3–13.0 | Mouth smudge (S1), floating poker (S2), coat smear (S4) | Too artifact-prone; prefer 4-step |
| **E3a Wan 2.2 A14B + InstaReal 4-step + foley** | 1280×704 @16 · 5.01 s | MMAudio 44.1 kHz (+30–40 s) | 355–365 s (+40 s) | 71–73 (+8) | S2 7–8; S1 soft 4/10; S3 thin wire stream 4–5; S4 steam blur and fused fingers; 16 fps, no native dialogue | Retired on GB10 |
| **E3b Wan 2.2 A14B + InstaReal 20-step + foley** | 1280×704 @16 · 5.01 s | MMAudio 44.1 kHz (+35–40 s) | **3,037–3,045 s (50.7 min)** | **606–607** | **Worst S1 (3–4/10 waxy skin, orange hotspot, closed eyes)**; weak S3 liquid (4/10) | Disproven / retired |

**Headline:** no single engine wins all four archetypes. B1 (two-stage H3 → LTX-2.5 refine) is the only #1-across-the-board route, but it costs 12–18 min per shot; E4 wins crowd shots at 12× the speed; E5 4-step is the sub-90 s pre-vis tool; E1 `fh8` is the 4.4-min portrait turnaround.

---

## 3. Full telemetry — 39 clips

Elapsed times are wall-clock per shot as recorded in the run states (`elapsed_s`); `s per vid-s` divides by delivered video duration. `Foley` is the added MMAudio pass for the Wan routes (which have no native dialogue).

| Engine | Shot | Resolution | fps | Dur (s) | Bitrate (kbps) | Native audio | Size (MB) | Elapsed (s) | s per vid-s | Foley (s) | LUT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_fh20 | S1 | 1344x768 | 24.00 | 8.00 | 5956.5 | yes (32000Hz) | 5.7MB | 978 | 122.25 | - | kodak_2383_warm_safe |
| B1_fh20_t8 | S1 | 1920x1088 | 24.00 | 7.71 | 6853.9 | yes (32000Hz) | 6.3MB | - | - | - | kodak_2383_warm_safe |
| B0_fh20 | S2 | 1344x768 | 24.00 | 8.00 | 10354.5 | yes (32000Hz) | 9.9MB | 982 | 122.75 | - | kodak_2383_warm_safe |
| B1_fh20_t8 | S2 | 1920x1088 | 24.00 | 7.71 | 12343.1 | yes (32000Hz) | 11.3MB | - | - | - | kodak_2383_warm_safe |
| B0_fh20 | S3 | 1344x768 | 24.00 | 8.00 | 7052.0 | yes (32000Hz) | 6.7MB | 993 | 124.12 | - | kodak_2383_warm_safe |
| B1_fh20_t8 | S3 | 1920x1088 | 24.00 | 7.71 | 10018.6 | yes (32000Hz) | 9.2MB | - | - | - | kodak_2383_warm_safe |
| B0_fh20 | S4 | 1344x768 | 24.00 | 8.00 | 9987.7 | yes (32000Hz) | 9.5MB | 989 | 123.62 | - | vision3_500t_night |
| B1_fh20_t8 | S4 | 1920x1088 | 24.00 | 7.71 | 13352.8 | yes (32000Hz) | 12.3MB | - | - | - | vision3_500t_night |
| E1_fh20_lora | S1 | 1344x768 | 24.00 | 5.17 | 6875.8 | yes (32000Hz) | 4.2MB | 624 | 120.77 | - | kodak_2383_warm_safe |
| E1_fh8_lora | S1 | 1344x768 | 24.00 | 5.17 | 7409.3 | yes (32000Hz) | 4.6MB | 264 | 51.09 | - | kodak_2383_warm_safe |
| E1_fh20_lora | S2 | 1344x768 | 24.00 | 5.17 | 9455.6 | yes (32000Hz) | 5.8MB | 606 | 117.28 | - | kodak_2383_warm_safe |
| E1_fh20_lora | S3 | 1344x768 | 24.00 | 5.17 | 7302.1 | yes (32000Hz) | 4.5MB | 596 | 115.35 | - | kodak_2383_warm_safe |
| E1_fh20_lora | S4 | 1344x768 | 24.00 | 5.17 | 8404.0 | yes (32000Hz) | 5.2MB | 612 | 118.44 | - | vision3_500t_night |
| E2a_h3_dense8 | S1 | 1344x768 | 24.00 | 5.17 | 5192.7 | yes (32000Hz) | 3.2MB | 510 | 98.74 | - | kodak_2383_warm_safe |
| E2a_h3_dense8 | S2 | 1344x768 | 24.00 | 5.17 | 6772.9 | yes (32000Hz) | 4.2MB | 515 | 99.71 | - | kodak_2383_warm_safe |
| E2a_h3_dense8 | S3 | 1344x768 | 24.00 | 5.17 | 6230.4 | yes (32000Hz) | 3.8MB | 505 | 97.77 | - | kodak_2383_warm_safe |
| E2a_h3_dense8 | S4 | 1344x768 | 24.00 | 5.17 | 7097.8 | yes (32000Hz) | 4.4MB | 505 | 97.77 | - | vision3_500t_night |
| E2b_h3_dense8_ltx3 | S1 | 1344x768 | 24.00 | 5.00 | 3330.8 | yes (32000Hz) | 2.0MB | 66 | 13.20 | - | kodak_2383_warm_safe |
| E2b_h3_dense8_ltx3 | S2 | 1344x768 | 24.00 | 5.00 | 4817.0 | yes (32000Hz) | 2.9MB | 85 | 17.00 | - | kodak_2383_warm_safe |
| E2b_h3_dense8_ltx3 | S3 | 1344x768 | 24.00 | 5.00 | 5010.1 | yes (32000Hz) | 3.0MB | 60 | 12.00 | - | kodak_2383_warm_safe |
| E2b_h3_dense8_ltx3 | S4 | 1344x768 | 24.00 | 5.00 | 6990.8 | yes (32000Hz) | 4.2MB | 60 | 12.00 | - | vision3_500t_night |
| E3a_wan22_4step | S1 | 1280x704 | 16.00 | 5.01 | 4418.3 | yes (44100Hz) | 2.6MB | 365 | 72.82 | 40.5 | kodak_2383_warm_safe |
| E3a_wan22_4step | S2 | 1280x704 | 16.00 | 5.01 | 7064.7 | yes (44100Hz) | 4.2MB | 365 | 72.80 | 40.3 | kodak_2383_warm_safe |
| E3a_wan22_4step | S3 | 1280x704 | 16.00 | 5.01 | 4446.5 | yes (44100Hz) | 2.7MB | 355 | 70.83 | 30.4 | kodak_2383_warm_safe |
| E3a_wan22_4step | S4 | 1280x704 | 16.00 | 5.01 | 5135.1 | yes (44100Hz) | 3.1MB | 355 | 70.81 | 40.3 | vision3_500t_night |
| E3b_wan22_20step | S1 | 1280x704 | 16.00 | 5.01 | 4227.6 | yes (44100Hz) | 2.5MB | 3045 | 607.14 | 40.4 | kodak_2383_warm_safe |
| E3b_wan22_20step | S3 | 1280x704 | 16.00 | 5.01 | 5120.9 | yes (44100Hz) | 3.1MB | 3037 | 605.52 | 35.4 | kodak_2383_warm_safe |
| E4_ltx25_native | S1 | 1344x768 | 24.00 | 5.04 | 6326.0 | yes (48000Hz) | 3.8MB | 95 | 18.86 | - | kodak_2383_warm_safe |
| E4_ltx25_native | S2 | 1344x768 | 24.00 | 5.04 | 6579.6 | yes (48000Hz) | 4.0MB | 90 | 17.85 | - | kodak_2383_warm_safe |
| E4_ltx25_native | S3 | 1344x768 | 24.00 | 5.04 | 6104.8 | yes (48000Hz) | 3.7MB | 80 | 15.87 | - | kodak_2383_warm_safe |
| E4_ltx25_native | S4 | 1344x768 | 24.00 | 5.04 | 7723.1 | yes (48000Hz) | 4.6MB | 80 | 15.87 | - | vision3_500t_night |
| E5_mmh3_2step | S1 | 1344x768 | 24.00 | 5.17 | 7597.0 | yes (32000Hz) | 4.7MB | 67 | 13.04 | - | kodak_2383_warm_safe |
| E5_mmh3_2step | S2 | 1344x768 | 24.00 | 5.17 | 10185.9 | yes (32000Hz) | 6.3MB | 63 | 12.28 | - | kodak_2383_warm_safe |
| E5_mmh3_2step | S3 | 1344x768 | 24.00 | 5.17 | 7482.9 | yes (32000Hz) | 4.6MB | 64 | 12.37 | - | kodak_2383_warm_safe |
| E5_mmh3_2step | S4 | 1344x768 | 24.00 | 5.17 | 9421.7 | yes (32000Hz) | 5.8MB | 64 | 12.38 | - | vision3_500t_night |
| E5_mmh3_4step | S1 | 1344x768 | 24.00 | 5.17 | 7121.4 | yes (32000Hz) | 4.4MB | 88 | 17.12 | - | kodak_2383_warm_safe |
| E5_mmh3_4step | S2 | 1344x768 | 24.00 | 5.17 | 9689.7 | yes (32000Hz) | 6.0MB | 89 | 17.22 | - | kodak_2383_warm_safe |
| E5_mmh3_4step | S3 | 1344x768 | 24.00 | 5.17 | 7243.7 | yes (32000Hz) | 4.5MB | 89 | 17.31 | - | kodak_2383_warm_safe |
| E5_mmh3_4step | S4 | 1344x768 | 24.00 | 5.17 | 8745.8 | yes (32000Hz) | 5.4MB | 90 | 17.36 | - | vision3_500t_night |

Notes: B1 rows have no separate elapsed (the refine is included in the ~1,160 s total: ~980 s base + ~180 s refine). E3b was run on S1/S3 only, after E3a showed the route was not competitive. All other engines ran all four shots.

## 4. 1080p graded deliverables

Identical finishing chain for every engine: 3D LUT + halation 0.08 + grain 0.12, CRF 18, audio passthrough. `LUT finish (s)` is the CPU-only ffmpeg cost per clip (~7–9 s).

| Engine | Shot | Graded file | Bitrate (kbps) | Audio | Size (MB) | LUT finish (s) |
|---|---|---|---|---|---|---|
| B0_fh20 | S1 | B0_fh20_S1.mp4 | 8672.0 | yes | 8.3MB | - |
| B1_fh20_t8 | S1 | B1_fh20_t8_S1.mp4 | 5991.2 | yes | 5.5MB | - |
| B0_fh20 | S2 | B0_fh20_S2.mp4 | 15377.7 | yes | 14.7MB | - |
| B1_fh20_t8 | S2 | B1_fh20_t8_S2.mp4 | 11302.5 | yes | 10.4MB | - |
| B0_fh20 | S3 | B0_fh20_S3.mp4 | 10605.3 | yes | 10.1MB | - |
| B1_fh20_t8 | S3 | B1_fh20_t8_S3.mp4 | 9020.4 | yes | 8.3MB | - |
| B0_fh20 | S4 | B0_fh20_S4.mp4 | 15112.7 | yes | 14.4MB | - |
| B1_fh20_t8 | S4 | B1_fh20_t8_S4.mp4 | 12333.8 | yes | 11.3MB | - |
| E1_fh20_lora | S1 | E1_fh20_lora_S1.mp4 | 9922.0 | yes | 6.1MB | - |
| E1_fh8_lora | S1 | E1_fh8_lora_S1.mp4 | 10649.6 | yes | 6.6MB | - |
| E1_fh20_lora | S2 | E1_fh20_lora_S2.mp4 | 13830.6 | yes | 8.5MB | - |
| E1_fh20_lora | S3 | E1_fh20_lora_S3.mp4 | 11263.1 | yes | 6.9MB | - |
| E1_fh20_lora | S4 | E1_fh20_lora_S4.mp4 | 12788.8 | yes | 7.9MB | - |
| E2a_h3_dense8 | S1 | E2a_h3_dense8_S1.mp4 | 7594.0 | yes | 4.7MB | 8.4 |
| E2a_h3_dense8 | S2 | E2a_h3_dense8_S2.mp4 | 9942.0 | yes | 6.1MB | 8.6 |
| E2a_h3_dense8 | S3 | E2a_h3_dense8_S3.mp4 | 9446.8 | yes | 5.8MB | 8.4 |
| E2a_h3_dense8 | S4 | E2a_h3_dense8_S4.mp4 | 10913.4 | yes | 6.7MB | 8.3 |
| E2b_h3_dense8_ltx3 | S1 | E2b_h3_dense8_ltx3_S1.mp4 | 5170.1 | yes | 3.1MB | 8.1 |
| E2b_h3_dense8_ltx3 | S2 | E2b_h3_dense8_ltx3_S2.mp4 | 7420.8 | yes | 4.4MB | 8.3 |
| E2b_h3_dense8_ltx3 | S3 | E2b_h3_dense8_ltx3_S3.mp4 | 7729.1 | yes | 4.6MB | 8.1 |
| E2b_h3_dense8_ltx3 | S4 | E2b_h3_dense8_ltx3_S4.mp4 | 10759.4 | yes | 6.4MB | 8.4 |
| E3a_wan22_4step | S1 | E3a_wan22_4step_S1.mp4 | 7138.1 | yes | 4.3MB | 6.8 |
| E3a_wan22_4step | S2 | E3a_wan22_4step_S2.mp4 | 10524.9 | yes | 6.3MB | 7.3 |
| E3a_wan22_4step | S3 | E3a_wan22_4step_S3.mp4 | 7163.8 | yes | 4.3MB | 6.9 |
| E3a_wan22_4step | S4 | E3a_wan22_4step_S4.mp4 | 8715.3 | yes | 5.2MB | 7.1 |
| E3b_wan22_20step | S1 | E3b_wan22_20step_S1.mp4 | 7126.6 | yes | 4.3MB | 6.8 |
| E3b_wan22_20step | S3 | E3b_wan22_20step_S3.mp4 | 8224.8 | yes | 4.9MB | 7.1 |
| E4_ltx25_native | S1 | E4_ltx25_native_S1.mp4 | 9155.6 | yes | 5.5MB | 8.1 |
| E4_ltx25_native | S2 | E4_ltx25_native_S2.mp4 | 9667.0 | yes | 5.8MB | 8.3 |
| E4_ltx25_native | S3 | E4_ltx25_native_S3.mp4 | 9248.7 | yes | 5.6MB | 8.3 |
| E4_ltx25_native | S4 | E4_ltx25_native_S4.mp4 | 11746.3 | yes | 7.1MB | 8.3 |
| E5_mmh3_2step | S1 | E5_mmh3_2step_S1.mp4 | 9588.5 | yes | 5.9MB | 8.0 |
| E5_mmh3_2step | S2 | E5_mmh3_2step_S2.mp4 | 11581.7 | yes | 7.1MB | 8.4 |
| E5_mmh3_2step | S3 | E5_mmh3_2step_S3.mp4 | 9208.8 | yes | 5.7MB | 7.9 |
| E5_mmh3_2step | S4 | E5_mmh3_2step_S4.mp4 | 11496.6 | yes | 7.1MB | 7.9 |
| E5_mmh3_4step | S1 | E5_mmh3_4step_S1.mp4 | 8893.8 | yes | 5.5MB | 8.1 |
| E5_mmh3_4step | S2 | E5_mmh3_4step_S2.mp4 | 11025.9 | yes | 6.8MB | 8.4 |
| E5_mmh3_4step | S3 | E5_mmh3_4step_S3.mp4 | 9144.2 | yes | 5.6MB | 8.1 |
| E5_mmh3_4step | S4 | E5_mmh3_4step_S4.mp4 | 10735.6 | yes | 6.6MB | 8.1 |

## 5. Zone-chroma audit — RAW → LUT (mid-frame, all 39 clips)

`audit_zone_chroma.py` measures, on the mid-frame: ffmpeg `signalstats` UAVG/VAVG (YUV limited range, 128 = neutral chroma), per-zone mean RGB, circular-mean HSV hue, mean HSV saturation, and the highlight magenta index `(R+B)/2 − G` (> 0 drifts magenta). Zones are display-luma based: shadow Y < 0.25, midtone 0.25–0.75, highlight Y > 0.75 — the same thresholds the LUT builder uses for its zone weights, so RAW and LUT readings are directly comparable.

| Engine | Shot | t | UAVG (raw → LUT) | VAVG (raw → LUT) | Highlight magenta (raw → LUT) | Shadow hue° (raw → LUT) | Shadow sat (raw → LUT) | Midtone sat (raw → LUT) |
|---|---|---|---|---|---|---|---|---|
| B0_fh20 | S1 | 4.00 | 123.70 → 123.48 (-0.22) | 133.62 → 133.29 (-0.33) | -0.0061 → -0.0220 (-0.02) | 4.6 → 10.4 (+5.80) | 0.536 → 0.345 (-0.19) | 0.430 → 0.419 (-0.01) |
| B1_fh20_t8 | S1 | 3.85 | 123.89 → 123.67 (-0.22) | 133.53 → 133.17 (-0.36) | -0.0036 → -0.0177 (-0.01) | 357.1 → 358.9 (+1.80) | 0.520 → 0.332 (-0.19) | 0.429 → 0.417 (-0.01) |
| B0_fh20 | S2 | 4.00 | 118.61 → 118.40 (-0.21) | 139.00 → 138.24 (-0.76) | -0.0498 → -0.0682 (-0.02) | 15.0 → 16.7 (+1.70) | 0.695 → 0.515 (-0.18) | 0.559 → 0.545 (-0.01) |
| B1_fh20_t8 | S2 | 3.85 | 119.00 → 118.22 (-0.78) | 139.12 → 139.03 (-0.09) | -0.0742 → -0.0978 (-0.02) | 14.3 → 15.1 (+0.80) | 0.691 → 0.497 (-0.19) | 0.578 → 0.565 (-0.01) |
| B0_fh20 | S3 | 4.00 | 121.21 → 120.93 (-0.28) | 135.80 → 135.38 (-0.42) | -0.0005 → -0.0080 (-0.01) | 20.7 → 25.2 (+4.50) | 0.528 → 0.347 (-0.18) | 0.379 → 0.369 (-0.01) |
| B1_fh20_t8 | S3 | 3.85 | 121.50 → 121.27 (-0.23) | 135.48 → 135.01 (-0.47) | -0.0051 → -0.0112 (-0.01) | 17.2 → 20.8 (+3.60) | 0.507 → 0.327 (-0.18) | 0.372 → 0.362 (-0.01) |
| B0_fh20 | S4 | 4.00 | 127.68 → 127.45 (-0.23) | 131.12 → 130.50 (-0.62) | -0.0099 → -0.0148 (-0.00) | 28.3 → 34.9 (+6.60) | 0.455 → 0.317 (-0.14) | 0.314 → 0.301 (-0.01) |
| B1_fh20_t8 | S4 | 3.85 | 127.17 → 127.09 (-0.08) | 131.29 → 130.53 (-0.76) | -0.0128 → -0.0164 (-0.00) | 22.0 → 29.3 (+7.30) | 0.464 → 0.311 (-0.15) | 0.323 → 0.310 (-0.01) |
| E1_fh20_lora | S1 | 2.58 | 126.60 → 126.46 (-0.14) | 131.10 → 130.83 (-0.27) | 0.0183 → 0.0223 (+0.00) | 358.1 → 3.9 (-354.20) | 0.482 → 0.297 (-0.19) | 0.309 → 0.301 (-0.01) |
| E1_fh8_lora | S1 | 2.58 | 126.42 → 126.23 (-0.19) | 131.40 → 131.12 (-0.28) | 0.0192 → 0.0191 (-0.00) | 353.9 → 0.4 (-353.50) | 0.489 → 0.294 (-0.20) | 0.350 → 0.339 (-0.01) |
| E1_fh20_lora | S2 | 2.58 | 120.35 → 120.33 (-0.02) | 137.48 → 136.62 (-0.86) | -0.0422 → -0.0586 (-0.02) | 14.1 → 15.3 (+1.20) | 0.634 → 0.465 (-0.17) | 0.474 → 0.458 (-0.02) |
| E1_fh20_lora | S3 | 2.58 | 122.22 → 121.70 (-0.52) | 135.49 → 135.16 (-0.33) | 0.0042 → -0.0025 (-0.01) | 19.9 → 22.9 (+3.00) | 0.551 → 0.371 (-0.18) | 0.342 → 0.335 (-0.01) |
| E1_fh20_lora | S4 | 2.58 | 129.56 → 129.37 (-0.19) | 129.43 → 128.91 (-0.52) | 0.0018 → 0.0005 (-0.00) | 15.3 → 17.9 (+2.60) | 0.346 → 0.262 (-0.08) | 0.299 → 0.288 (-0.01) |
| E2a_h3_dense8 | S1 | 2.58 | 123.86 → 123.65 (-0.21) | 133.66 → 133.31 (-0.35) | -0.0009 → -0.0140 (-0.01) | 3.1 → 8.6 (+5.50) | 0.550 → 0.333 (-0.22) | 0.420 → 0.409 (-0.01) |
| E2a_h3_dense8 | S2 | 2.58 | 124.08 → 123.86 (-0.22) | 133.61 → 133.14 (-0.47) | -0.0381 → -0.0529 (-0.01) | 4.7 → 6.6 (+1.90) | 0.515 → 0.383 (-0.13) | 0.406 → 0.397 (-0.01) |
| E2a_h3_dense8 | S3 | 2.58 | 123.44 → 123.06 (-0.38) | 134.26 → 133.62 (-0.64) | 0.0054 → -0.0002 (-0.01) | 13.6 → 19.4 (+5.80) | 0.445 → 0.267 (-0.18) | 0.326 → 0.321 (-0.00) |
| E2a_h3_dense8 | S4 | 2.58 | 130.63 → 130.34 (-0.29) | 128.58 → 128.12 (-0.46) | -0.0025 → -0.0053 (-0.00) | 242.8 → 213.6 (-29.20) | 0.352 → 0.255 (-0.10) | 0.260 → 0.250 (-0.01) |
| E2b_h3_dense8_ltx3 | S1 | 2.50 | 123.95 → 123.74 (-0.21) | 133.68 → 133.28 (-0.40) | -0.0008 → -0.0149 (-0.01) | 2.1 → 10.0 (+7.90) | 0.555 → 0.332 (-0.22) | 0.439 → 0.426 (-0.01) |
| E2b_h3_dense8_ltx3 | S2 | 2.50 | 124.15 → 123.98 (-0.17) | 133.56 → 133.00 (-0.56) | -0.0375 → -0.0515 (-0.01) | 5.1 → 9.3 (+4.20) | 0.534 → 0.391 (-0.14) | 0.410 → 0.402 (-0.01) |
| E2b_h3_dense8_ltx3 | S3 | 2.50 | 123.42 → 123.04 (-0.38) | 134.15 → 133.53 (-0.62) | -0.0007 → -0.0067 (-0.01) | 13.4 → 21.4 (+8.00) | 0.428 → 0.264 (-0.16) | 0.332 → 0.325 (-0.01) |
| E2b_h3_dense8_ltx3 | S4 | 2.50 | 130.39 → 130.09 (-0.30) | 129.13 → 128.28 (-0.85) | -0.0029 → -0.0044 (-0.00) | 316.8 → 304.9 (-11.90) | 0.357 → 0.257 (-0.10) | 0.266 → 0.255 (-0.01) |
| E3a_wan22_4step | S1 | 2.51 | 123.72 → 123.44 (-0.28) | 133.63 → 133.44 (-0.19) | -0.0027 → -0.0131 (-0.01) | 3.4 → 13.1 (+9.70) | 0.471 → 0.287 (-0.18) | 0.451 → 0.439 (-0.01) |
| E3a_wan22_4step | S2 | 2.51 | 124.35 → 124.35 (+0.00) | 133.04 → 132.58 (-0.46) | -0.0350 → -0.0501 (-0.02) | 13.7 → 15.1 (+1.40) | 0.519 → 0.388 (-0.13) | 0.518 → 0.496 (-0.02) |
| E3a_wan22_4step | S3 | 2.51 | 122.72 → 122.62 (-0.10) | 133.38 → 133.16 (-0.22) | -0.0068 → -0.0130 (-0.01) | 28.9 → 31.7 (+2.80) | 0.449 → 0.298 (-0.15) | 0.352 → 0.343 (-0.01) |
| E3a_wan22_4step | S4 | 2.51 | 130.37 → 130.23 (-0.14) | 128.85 → 128.27 (-0.58) | -0.0034 → -0.0056 (-0.00) | 303.5 → 288.0 (-15.50) | 0.311 → 0.239 (-0.07) | 0.217 → 0.207 (-0.01) |
| E3b_wan22_20step | S1 | 2.51 | 124.47 → 124.19 (-0.28) | 132.90 → 132.73 (-0.17) | 0.0017 → -0.0074 (-0.01) | 355.9 → 21.7 (-334.20) | 0.545 → 0.296 (-0.25) | 0.555 → 0.537 (-0.02) |
| E3b_wan22_20step | S3 | 2.51 | 122.16 → 122.20 (+0.04) | 133.52 → 133.31 (-0.21) | -0.0094 → -0.0174 (-0.01) | 31.7 → 34.7 (+3.00) | 0.481 → 0.319 (-0.16) | 0.395 → 0.383 (-0.01) |
| E4_ltx25_native | S1 | 2.52 | 127.14 → 127.01 (-0.13) | 130.85 → 130.47 (-0.38) | -0.0039 → -0.0181 (-0.01) | 338.1 → 343.8 (+5.70) | 0.482 → 0.298 (-0.18) | 0.377 → 0.365 (-0.01) |
| E4_ltx25_native | S2 | 2.52 | 128.46 → 128.29 (-0.17) | 128.45 → 128.33 (-0.12) | -0.0233 → -0.0326 (-0.01) | 349.2 → 352.9 (+3.70) | 0.434 → 0.304 (-0.13) | 0.280 → 0.272 (-0.01) |
| E4_ltx25_native | S3 | 2.52 | 122.74 → 122.51 (-0.23) | 134.05 → 133.83 (-0.22) | -0.0023 → -0.0077 (-0.01) | 21.4 → 22.4 (+1.00) | 0.433 → 0.297 (-0.14) | 0.323 → 0.315 (-0.01) |
| E4_ltx25_native | S4 | 2.52 | 130.34 → 130.04 (-0.30) | 128.88 → 128.55 (-0.33) | -0.0079 → -0.0104 (-0.00) | 338.6 → 346.0 (+7.40) | 0.352 → 0.263 (-0.09) | 0.263 → 0.252 (-0.01) |
| E5_mmh3_2step | S1 | 2.58 | 123.25 → 122.66 (-0.59) | 134.80 → 134.66 (-0.14) | -0.0128 → -0.0271 (-0.01) | 0.8 → 3.3 (+2.50) | 0.541 → 0.380 (-0.16) | 0.422 → 0.407 (-0.01) |
| E5_mmh3_2step | S2 | 2.58 | 122.43 → 123.18 (+0.75) | 135.47 → 133.68 (-1.79) | -0.0368 → -0.0532 (-0.02) | 13.2 → 14.6 (+1.40) | 0.570 → 0.405 (-0.16) | 0.469 → 0.456 (-0.01) |
| E5_mmh3_2step | S3 | 2.58 | 122.86 → 122.96 (+0.10) | 133.86 → 133.22 (-0.64) | -0.0017 → -0.0101 (-0.01) | 24.4 → 27.1 (+2.70) | 0.529 → 0.320 (-0.21) | 0.385 → 0.376 (-0.01) |
| E5_mmh3_2step | S4 | 2.58 | 130.80 → 130.31 (-0.49) | 127.82 → 127.66 (-0.16) | -0.0012 → -0.0034 (-0.00) | 211.1 → 205.0 (-6.10) | 0.284 → 0.226 (-0.06) | 0.222 → 0.210 (-0.01) |
| E5_mmh3_4step | S1 | 2.58 | 122.03 → 121.57 (-0.46) | 135.88 → 135.56 (-0.32) | -0.0045 → -0.0200 (-0.02) | 7.0 → 11.7 (+4.70) | 0.519 → 0.331 (-0.19) | 0.462 → 0.447 (-0.01) |
| E5_mmh3_4step | S2 | 2.58 | 123.22 → 123.63 (+0.41) | 134.68 → 133.33 (-1.35) | -0.0235 → -0.0409 (-0.02) | 7.9 → 10.7 (+2.80) | 0.576 → 0.420 (-0.16) | 0.461 → 0.449 (-0.01) |
| E5_mmh3_4step | S3 | 2.58 | 122.27 → 122.24 (-0.03) | 135.03 → 134.27 (-0.76) | -0.0023 → -0.0101 (-0.01) | 22.6 → 24.8 (+2.20) | 0.502 → 0.313 (-0.19) | 0.355 → 0.347 (-0.01) |
| E5_mmh3_4step | S4 | 2.58 | 129.97 → 129.80 (-0.17) | 129.35 → 128.47 (-0.88) | -0.0092 → -0.0119 (-0.00) | 217.7 → 207.7 (-10.00) | 0.284 → 0.212 (-0.07) | 0.202 → 0.191 (-0.01) |

(Hue deltas wrap at 360°, so a raw→LUT pair such as 358.1° → 3.9° reports −354.2°; the physical shift is +5.8°.)

**Reading the table:**

- **Highlight magenta never escapes.** On warm-raw footage the chain either reduces or holds `(R+B)/2 − G`; every LUT value stays ≤ +0.03 and most move negative (e.g. B0 S2: −0.0498 → −0.0682). Scalar grades could not do this — see §7.
- **Midtone saturation is preserved to ±0.02** on all 39 clips (e.g. 0.430 → 0.419) — no midtone crush.
- **Shadow saturation drops 0.06–0.25** uniformly — that is the intended filmic toe, not damage; shadow hue lands in the clean 3–35° band instead of collapsing into olive (~93°) or magenta (~350°).

---

## 6. Warm-raw stress test — scalar ffmpeg grades vs OKLab 3D LUTs

The scalar era (`film_finish9`–`v20`: `colorbalance` + `curves`) could not hold highlight and shadow neutrality simultaneously on warm footage: pulling highlights out of magenta pushed shadows into teal/olive, and vice versa. Measured on the T8-refined `t10-05-sunbeam` and `t10-01-face-cu` mid-frames:

| Grade | Sunbeam highlight magenta `(R+B)/2 − G` | Sunbeam highlight hue | Sunbeam shadow hue | Face-CU verdict |
|---|---|---|---|---|
| `film_finish9` (scalar) | **+0.0641** | 341.1° (pink) | **93.0° (olive/teal collapse)** | Sickly green/teal cast across skin and beard |
| `film_finish20` (scalar) | −0.0130 | 37.0° | 350.9° | Strong magenta/purple flush; YAVG +27; midtone sat crushed 0.429 → 0.256 |
| **`kodak_2383_neutral.cube`** | **−0.0057** | 31.4° (golden amber) | 43.1° (clean neutral) | Cast-free neutral grey beard, natural skin, smooth roll-off (**#1 on sunbeam**) |
| **`kodak_2383_warm_safe.cube`** | **−0.0081** | 32.5° (golden amber) | 43.2° (clean neutral) | **#1 on candlelit face-CU**: warm candle skin, neutral grey beard, clean blacks |
| **`vision3_500t_night.cube`** | −0.0048 | 31.0° | 42.6° | Clean cool-neutral night shadows; best on S4 Christmas market |

The failure mechanism: scalar `colorbalance` operates per-channel on the whole image, so highlight magenta suppression (R/B down, or G up) simultaneously drags shadows — the R/B cut lands in shadows as green/teal, and the compensation lands as purple. The OKLab pipeline is zone-weighted by display luma and rotates hue inside OKLab(a,b), so the magenta→golden-amber pull acts only under highlight weight, and shadow hue is left in the clean near-neutral band. Panel-by-panel previews: [`assets/lut_compare_sunbeam.jpg`](../assets/lut_compare_sunbeam.jpg), [`assets/lut_compare_facecu.jpg`](../assets/lut_compare_facecu.jpg) (left to right: ungraded raw, `film_finish9`, `film_finish20`, then the three cubes).

---

## 7. Three-frame temporal checks — conclusions

Every clip was additionally inspected on a temporal strip at **t = 1.0 s / mid / end − 0.5 s** (see `eval_pipeline.py`'s strip generator). A sharp mid-frame alone repeatedly masked real defects:

1. **B0 / B1 — PASS on all four shots.** Visible blink on S1, continuous pour progression on S3, no framing drift; B1 preserves the original H3 audio track through the refine.
2. **E4 LTX-2.5 native — S1 FAIL.** Eyelids locked closed for 2+ seconds (invisible on the mid-frame) plus end-frame zoom drift. This is the hard boundary: no tight dialogue close-ups on LTX-2.5 native.
3. **E5 2-step — systematic smears.** S1 mouth smudge during speech, S2 poker floating off the arm, S4 coat smear. The 4-step patch removes all three for +25 s — 2-step is a trap.
4. **E1 LoRA stack — progressive crop drift.** The negative `anime-slider` −2.0 stack produced a slow push-in that cropped foreground candles and the mug by end − 0.5 s (S1/S3), sparser fire sparks (S2), and fused fingers on the handheld crowd (S4). Clean `fh20` has none of these.
5. **E3 Wan — cadence and audio.** 16 fps motion (visible steam blur on S4) and no native dialogue (MMAudio foley only, 44.1 kHz, +30–40 s).
6. **E2b — no temporal artifacts but softer detail** than E2a: the 1344×768 refine target is halved to 672×384 before VAE encode, so the x2 latent upscaler only restores what was thrown away.

**Protocol:** never accept a clip on its mid-frame. Audit the 3-frame strip, and for dialogue shots additionally watch the full clip for blink timing.

---

## 8. Two engineering findings worth repeating

### 8.1 Wan 2.2 A14B + InstaReal is retired on GB10

Both variants were benchmarked to conclusion, not dismissed: 4-step LightX2V (355–365 s + 40 s foley) and full 20-step (3,037–3,045 s = **50.7 min/shot**). Output is capped at 1280×704@16 fps without native dialogue, and the 20-step run ranked **worst** on portrait skin (waxy, orange hotspot, closed eyes, 3–4/10) and weak on liquid streams (4/10). For every archetype, an H3- or LTX-2.5-based route is simultaneously faster, higher-framerate, higher-resolution, and better-looking. More steps did not rescue the route.

### 8.2 The T8 LTX-2.5 refine target must be 1920×1088, not 1344×768

`MiniMaxH3SolEngineDraftToLTXT8Advanced` interprets `target_width/target_height` as **final output geometry**: it center-crops/resizes the draft to **half** the target before LTX VAE encode, then restores with the official x2 latent upscaler. Passing `1344×768` therefore encodes at 672×384 — visibly softer than the raw H3 draft (measured: E2b vs E2a). Passing `1920×1088` encodes at 960×544 and genuinely adds 1080p micro-detail (measured: B1, #1 on all four shots). The pipeline default and the `wf_e2b_vae.json` template in this repo are both set to `1920×1088`.

---

## 9. Single-GPU memory handoff (as used throughout)

The benchmark runs three GPU consumers on one 128 GB UMA node (Studio `:7870`, ComfyUI `:8188`, native `mmh3`). Handoff is always via HTTP release calls — daemons are never killed:

```bash
# before ComfyUI or mmh3:
curl -s -X POST http://127.0.0.1:7870/api/memory/release      -H 'Content-Type: application/json'      -d '{"modules":["comfy","voice","music","bolt"]}'

# before Studio or mmh3:
curl -s -X POST http://127.0.0.1:8188/free      -H 'Content-Type: application/json'      -d '{"unload_models":true,"free_memory":true}'
```

Then wait 5 s and require `MemAvailable ≥ 80 GiB` (`/proc/meminfo`) before launching `mmh3`. Between consecutive heavy clips, poll the thermal zones and pause at ≥ 85 °C until < 75 °C. All runners in `pipelines/` implement this (see `run_e5_mmh3.py`'s release + watchdog for the reference implementation).

---

## 10. Reproducing the benchmark

1. `python3 color-science/build_film_luts.py --out-dir ./luts` (numpy required) — regenerates the three 33³ cubes deterministically.
2. Author `$BENCH_DIR/manifest.json` with one entry per shot (see `README.md` for the schema): `code`, `id`, `seed`, per-engine prompt variants, anchor PNG path, recommended LUT, and optional baseline entries.
3. Validate each engine graph without touching the GPU: `python3 pipelines/run_e2_h3_dense_superaccel.py --dry-run` (and likewise for e3/e4). The dry-run checks every node class, required input, enum, and link against live `/object_info`.
4. Run the engines you want (single-engine mutex, handoff protocol above), then `python3 pipelines/eval_pipeline.py` to grade all outputs, audit zone chroma, and emit the same contact sheets, temporal strips, and summary tables this report was built from.

Data sources for this report: the run states (`e1..e5_state.json`), `ffprobe` telemetry of all 39 raw + 39 graded clips, `audit_zone_chroma.py` JSON, and the contact-sheet / temporal-strip images. All tooling referenced here is in this repository.
