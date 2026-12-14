# DGX Spark Multi-Engine Filmic Video Benchmark (2026-12)

Controlled single-machine empirical matrix on **NVIDIA DGX Spark** (`GB10 sm_121`, 128 GB UMA, ARM64, CUDA 13.0, PyTorch 2.14.1+cu130, ComfyUI 0.48.0, native Rust/CUDA `mmh3`).

## Benchmark Design

- **4 verified archetype anchors** (40-step stills, anchor-gate PASS, identical starting PNG & fixed seed per shot):
  - **S1 (`t10-01-face-cu`, seed 7101)**: weathered fisherman candlelit close-up, slow blink, breath fog, spoken dialogue (`kodak_2383_warm_safe.cube`).
  - **S2 (`t10-03-fire`, seed 7103)**: stone hearth logs, resin flare, rising sparks, bare arm with brass poker rolling a log (`kodak_2383_warm_safe.cube`).
  - **S3 (`t10-08-pour`, seed 7108)**: blackened copper ladle pouring ruby mulled wine into a stoneware mug, floating cinnamon/orange, steam, dialogue (`kodak_2383_warm_safe.cube`).
  - **S4 (`t10-09-handheld`, seed 7109)**: handheld POV walking down a night Christmas-market aisle behind a red-coat child holding hands toward a carousel (`vision3_500t_night.cube`).
- **39 clips evaluated** across 11 engine configurations, all finished with the identical 3D LUT chain (`color-science/film_finish_lut.sh`, `grain=0.12`, `hal=0.08`), `ffprobe` verified, zero black frames, audited with `color-science/audit_zone_chroma.py`, and pixel-inspected via side-by-side contact sheets and 3-frame temporal strips (`1.0 s / mid / end-0.5 s`).

## Measured Performance & Visual Verdict Table

| Engine | Res / FPS / Dur | Audio | Measured Time / Shot | Sec / Vid-Sec | Visual Audit Summary (S1 / S2 / S3 / S4) | Role |
|---|---|---|---|---|---|---|
| **B1 `fh20` → T8 LTX-2.5 (1920×1088)** | 1920×1088 @24 · 7.7s | Native 32 kHz | ~1,160 s (980+180) | ~145 | **#1 on ALL 4 shots** (S1 7/10, S2 8–9/10, S3 7/10, S4 9/10; temporal PASS) | **Hero Master Winner** |
| **B0 Studio `fh20` (clean)** | 1344×768 @24 · 8.0s | Native 32 kHz | 978–993 s (~600 s @5s) | 122–124 | **#2 overall** (S1 7, S2 8–9 best spark spray, S3 7, S4 8–9) | **Hero Stage-1 Base** |
| **E4 `LTX-2.5` Native I2VA** | 1344×768 @24 · 5.04s | Native **48 kHz** | **80–95 s** | **15.9–18.9** | **S4 9/10 #1/2 tie (best crowd + clean parallax!)**; S2 6–7; S1 eye-stuck-closed FAIL; S3 muddy 3–4 | **Wide/Crowd Speed Winner (12× faster)** |
| **E1 Studio `fh8` + Face LoRAs** | 1344×768 @24 · 5.17s | Native 32 kHz | **264 s** (S1) | **51.1** | S1 6/10 solid pores & speech progression (watch crop drift from `anime-slider -2.0`) | **Fast Portrait Turnaround** |
| **E1 Studio `fh20` + Stacked LoRAs** | 1344×768 @24 · 5.17s | Native 32 kHz | 596–624 s | 115–121 | S1 7/10 gritty skin; stacking `anime-slider -2.0` hurt S1/S3 framing, S2 sparks, S4 fingers | Avoid heavy LoRA stacking |
| **E2a ComfyUI Dense H3 8-step** | 1344×768 @24 · 5.17s | Native 32 kHz | 505–515 s | 98–100 | **#3 on S2 (8/10, clean poker beat) & S3 (6/10)**, S4 8/10; S1 softer skin (5–6) | Medium-speed dense H3 |
| **E2b Dense H3 8-step → LTX 3-step (1344×768)** | 1344×768 @24 · 5.0s | Kept 32 kHz | +60–85 s (~575 s total) | +12–17 | Slightly softer than E2a because the `1344×768` target is halved to `672×384` before the x2 upscaler; use `1920×1088` instead | Lesson: always refine to 1920×1088 |
| **E5 `mmh3` + `pi-H3 1.5` 4-step DWD** | 1344×768 @24 · 5.17s | Native 32 kHz | **88–90 s** | **17.1–17.4** | Clean pour beat progression (S3 6/10); softer detail & floating poker on S2 | **Best <90 s Pre-vis / Blocking** |
| **E5 `mmh3` + `pi-H3 1.5` 2-step DWD** | 1344×768 @24 · 5.17s | Native 32 kHz | **63–67 s** | **12.3–13.0** | Mouth smudge (S1), floating poker (S2), coat smear (S4) | Too artifact-prone; prefer 4-step |
| **E3a Wan 2.2 A14B + InstaReal 4-step + Foley** | 1280×704 @16 · 5.01s | MMAudio 44.1 kHz (+30–40 s) | 355–365 s (+40 s) | 71–73 (+8) | S2 7–8; S1 soft 4/10; S3 thin wire stream 4–5; S4 steam blur & fused fingers; 16 fps no dialogue | Retired on GB10 |
| **E3b Wan 2.2 A14B + InstaReal 20-step + Foley** | 1280×704 @16 · 5.01s | MMAudio 44.1 kHz (+35–40 s) | **3,037–3,045 s (50.7 min)** | **606–607** | **Worst S1 (3–4/10 waxy, orange hotspot, closed eyes)**; weak S3 liquid (4/10) | Disproven / Retired |

## 3D LUT Color Science Proof (Warm-Raw Stress Test)

Measured on `t10-05-sunbeam` and `t10-01-face-cu` (T8 refined clips, mid-frame):

| Grade | Sunbeam Highlight Magenta `(R+B)/2 - G` | Sunbeam Highlight Hue | Sunbeam Shadow Hue | Face-CU Visual Verdict |
|---|---|---|---|---|
| `film_finish9` (scalar) | **+0.0641** | 341.1° (pink) | **93.0° (olive/teal collapse)** | Sickly green/teal cast across skin & beard |
| `film_finish20` (scalar) | −0.0130 | 37.0° | 350.9° | Strong magenta/purple flush; YAVG +27, midtone Sat crushed 0.429→0.256 |
| **`kodak_2383_neutral.cube`** | **−0.0057** | 31.4° (golden amber) | 43.1° (clean neutral) | Cast-free neutral grey beard, natural skin & smooth roll-off (#1 on sunbeam) |
| **`kodak_2383_warm_safe.cube`** | **−0.0081** | 32.5° (golden amber) | 43.2° (clean neutral) | **#1 on candlelit face-CU**: warm candle skin, neutral grey beard, clean blacks |
| **`vision3_500t_night.cube`** | −0.0048 | 31.0° | 42.6° | Clean cool-neutral night shadows, best on S4 Christmas market |

Panel-by-panel previews of both stress frames (raw vs both scalar grades vs all three cubes): `assets/lut_compare_sunbeam.jpg`, `assets/lut_compare_facecu.jpg`.

## Ready-to-Use Tools in This Repository

- **3D LUT tooling**: `color-science/build_film_luts.py` (regenerates all three 33³ cubes), `color-science/film_finish_lut.sh` (finish chain), `color-science/audit_zone_chroma.py` (zone-chroma grade auditor), `color-science/luts/{kodak_2383_neutral,kodak_2383_warm_safe,vision3_500t_night}.cube`.
- **Native `mmh3` engine inputs** (external to this repo): `mmh3` release binary (`$MMH3_BIN`), `pi-H3 1.5` DWD patches for 2/4-step (`$MMH3_PATCHES_DIR`), shared ComfyUI model dir read-only (`$COMFY_MODELS_DIR`).
- **Reusable benchmark & production runners** (`pipelines/`):
  - `manifest.json` schema (documented in the repository README) — per-shot prompt variants, seeds, anchors, recommended LUTs.
  - `run_e1_studio_loras.py` — Studio `:7870` LoRA batch runner.
  - `run_e2_h3_dense_superaccel.py` — ComfyUI dense H3 8-step + LTX-2.5 3-step runner (default refine target `1920×1088`, the measured optimum).
  - `run_e3_wan22_instareal.py` — Wan 2.2 + InstaReal runner (retained for reproducibility of the negative result).
  - `run_e4_ltx25_native.py` — ComfyUI LTX-2.5 native standalone two-stage I2VA runner (48 kHz audio).
  - `run_e5_mmh3.py` — `mmh3` + `pi-H3 1.5` runner with safe HTTP GPU release and thermal watchdog.
  - `eval_pipeline.py` — automated 3D LUT grade + zone-chroma audit + contact sheets + 3-frame temporal strips + summary tables.
- **ComfyUI API graph templates** (`workflows/`): `wf_e2a.json`, `wf_e2b_vae.json` (refine target already set to `1920×1088`), `wf_e3a.json`, `wf_e3b.json`, `wf_e4.json`.
- **Full measured report**: `docs/benchmark-report.md` (39-clip telemetry, graded-output stats, RAW→LUT zone-chroma for all 39 clips, temporal-check conclusions).
