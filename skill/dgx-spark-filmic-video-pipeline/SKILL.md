---
name: dgx-spark-filmic-video-pipeline
description: Use when choosing or running optimal video engines on a DGX Spark (GB10) class node.
version: 1.0.0
license: MIT
metadata:
  hermes:
    tags: [video, filmic, multi-engine, dgx-spark, lut3d, h3, ltx25, mmh3]
---

# DGX Spark Multi-Engine Filmic Video Pipeline

## When to Use

- Choosing which local video engine combination (Studio H3, ComfyUI dense H3, LTX-2.5 native, T8 two-stage refine, `mmh3` + `pi-H3 1.5`) best fits a specific filmic or MV shot type (dialogue close-up, fire/liquid micro-physics, wide handheld crowd, fast pre-vis).
- Applying or auditing the OKLab 3D LUT film color-science pipeline (`color-science/film_finish_lut.sh`) on video renders.
- Handing off single-GPU memory cleanly across Studio `:7870`, ComfyUI `:8188`, and native `mmh3` on a GB10-class 128 GB UMA node.

Empirically verified multi-engine routing and film color science playbook for single-node **NVIDIA DGX Spark (GB10 `sm_121`, 128 GB UMA, ARM64, CUDA 13.0)**. Full 11-engine × 4-archetype (39-clip) benchmark data: `references/benchmark-2026-12.md`; the complete measured report: `docs/benchmark-report.md` (repo root).

## Shot-Archetype Optimal Router (No Single Engine Wins All)

Route each shot to the engine proven to win its archetype on GB10:

### 1. Storyboard / Pre-vis / Audio-Beat Blocking (< 90 s/shot)

- **Engine**: Native Rust/CUDA **`mmh3` + `pi-H3 1.5` 4-step DWD** (binary `$MMH3_BIN`, patch `$MMH3_PATCHES_DIR/minimax_h3_pih3_1_5_4step_dwd.safetensors`, `--models $COMFY_MODELS_DIR` read-only).
- **Measured**: **88–90 s** per 5.17 s 1344×768@24fps clip with native 32 kHz stereo dialogue/SFX.
- **Why 4-step, never 2-step**: 2-step (63 s) creates mouth-smudge artifacts, floating props, and coat smear; 4-step removes those defects for +25 s and preserves action-beat timing (e.g. liquid pour progression) reliably.
- **Boundary**: use for seed scouting, blocking, and dialogue pacing — never as final hero delivery (fine skin/fabric stays softer than 20-pass H3).

### 2. Wide / Handheld Crowd / Street / Architectural Atmosphere (80–95 s/shot, 12× faster than H3)

- **Engine**: **LTX-2.5 Native Standalone Two-Stage I2VA** on ComfyUI `:8188` (`ltx-2.5-22b-dev-transformer-comfy-int8-convrot` + `ltx-2.5-22b-distilled-lora-450-bf16` + `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot` + `ltx-2.5-video-vae-conv-bf16` + `ltx-2.5-audio-vae-bf16` + `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0`). Runner: `pipelines/run_e4_ltx25_native.py`; graph template: `workflows/wf_e4.json`.
- **Measured**: **80–95 s** per 5.04 s 1344×768@24fps clip with **48 kHz native stereo audio**. Tied #1 on complex handheld night crowd POV (9/10 filmic realism, 9/10 sharpness, best crowd anatomy, clean forward parallax).
- **Hard boundary**: never use LTX-2.5 native for **micro-physics liquids/flames** (turns ruby liquid muddy/opaque, 3–4/10) or **tight dialogue close-ups requiring natural blinks** (can lock eyelids closed for 2+ seconds + end-frame zoom drift).

### 3. Fast-Turnaround Portrait / Dialogue / MV B-Roll (~4.5 min/shot)

- **Engine**: Studio `:7870` **`fh8` + targeted single/pair LoRA** (`realism-people` 0.65–0.70 and/or `natural-face-speech` 0.65–0.70 — **omit `anime-slider`**) → optional T8 ComfyUI **LTX-2.5 identity-preserve 3-step at `1920×1088`** (~70 s) → **3D LUT finish**.
- **Measured**: `fh8` + LoRA renders 5.17 s 1344×768@24fps + 32 kHz audio in **264 s** (42% of `fh20`), holding strong facial identity, weathered pores, and coherent speech visemes.
- **Alternative for medium-speed fire/liquid B-roll (~8.4 min)**: ComfyUI **dense H3 8-step** (`pipelines/run_e2_h3_dense_superaccel.py --stage e2a`, **505–515 s**, zero sparse-attention artifacts, 8/10 fire & poker beat continuity).

### 4. Hero Master Delivery — Close-Up Dialogue, Micro-Physics (Fire/Sparks/Liquid), Flagship MV (12–18 min/shot, #1 across all 4 archetypes)

- **Stage 1 (Anchor)**: 40-step sectioned film prompt → verified still → visual anchor gate (never render video from an unverified still).
- **Stage 2 (Base Video + Audio)**: Studio `:7870` **clean `fh20`** (`preset: native` 1344×768@24fps, 32 kHz native dialogue/SFX; ~600 s for 5 s, ~980 s for 8 s). Keep LoRAs off by default; add only single `natural-face-speech` (0.65) when dialogue close-ups need extra lip realism.
- **Stage 3 (True 1080p Two-Stage Refine)**: T8 ComfyUI `:8188` **LTX-2.5 identity-preserve 3-step** (`sigmas 0.5, 0.412, 0.350`, `target_width=1920, target_height=1088`, ~70–150 s, preserves the original H3 audio).
- **Stage 4 (3D LUT Film Finish)**: `color-science/film_finish_lut.sh` (~7–8 s CPU, audio stream copy).

## 3D LUT Film Color Science (Supersedes Scalar `film_finish9..v20`)

Scalar ffmpeg `colorbalance` + `curves` cannot prevent pink/magenta highlight drift and olive/teal shadow collapse simultaneously on warm-raw footage. Always finish with the OKLab parametric 33³ `.cube` 3D LUT chain:

```bash
color-science/film_finish_lut.sh <IN.mp4> <OUT.mp4> <LUT.cube> [grain=0.12] [hal=0.08]
```

Pipeline order: `scale=1920:1080:flags=lanczos` → `lut3d=interp=tetrahedral` → highlight-only (>0.78) warm-orange halation (clamped ≤0.08) → post-upscale temporal 35mm grain (`noise=alls=0.12:allf=t+u`) → `libx264 -crf 18 -c:a copy`.

LUT selection by shot lighting (pre-built in `color-science/luts/`, regenerated via `color-science/build_film_luts.py --out-dir ./luts`):

- **Warm practical / candle / hearth / sunbeam / fire**: `kodak_2383_warm_safe.cube` (clamps highlight magenta back to golden amber while preserving neutral grey/white & skin warmth).
- **Daylight / overcast / neutral interior**: `kodak_2383_neutral.cube` (cast-free filmic S-curve, clean lifted toe without purple veil).
- **Night street / mixed tungsten + cool ambient**: `vision3_500t_night.cube` (amber practicals, clean neutral-cool deep shadows).

Verify any new grade with `color-science/audit_zone_chroma.py <video.mp4>` (checks `signalstats` UAVG/VAVG + shadow/midtone/highlight RGB, Hue°, Sat, and the highlight magenta index `(R+B)/2 - G`, which must stay ≤ 0.01 on warm highlights — measured scalar grades hit +0.0641, the cubes land at −0.005 to −0.008).

## Single-GPU Handoff & Safety Rules (GB10 128 GB UMA)

- **Strict single-engine mutex**: never run Studio `:7870`, ComfyUI `:8188`, and `mmh3` concurrently.
- **Safe HTTP memory release (never kill daemons)**:
  - Before ComfyUI or `mmh3`: `curl -s -X POST http://127.0.0.1:7870/api/memory/release -H 'Content-Type: application/json' -d '{"modules":["comfy","voice","music","bolt"]}'`
  - Before Studio or `mmh3`: `curl -s -X POST http://127.0.0.1:8188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}'`
  - Wait 5 s and confirm `/proc/meminfo` `MemAvailable >= 80 GiB` before launching `mmh3`.
- **Thermal courtesy gate**: between consecutive ComfyUI or `mmh3` clips, poll `/sys/class/thermal/thermal_zone*/temp`; pause if any zone ≥ 85 °C until all drop < 75 °C.
- **Venv integrity**: a serving ComfyUI often shares one venv (e.g. PyTorch 2.14.1+cu130 + matching triton). Never upgrade or reinstall packages inside it.
- **Model downloads behind a mirror**: prefix HuggingFace commands with `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1` when that mirror is the reachable route.

## Empirical Pitfalls & Disproven Routes

- **Target 1920×1088 in the T8 LTX-2.5 refine — never 1344×768**: `MiniMaxH3SolEngineDraftToLTXT8Advanced` halves `target_width/target_height` before VAE encode and relies on the x2 latent upscaler to restore target size. Passing `1344×768` compresses the draft to `672×384` first, producing softer output than the raw H3 draft; passing `1920×1088` encodes at `960×544` and genuinely adds 1080p micro-detail.
- **Do not use Wan 2.2 A14B I2V + InstaReal on GB10 for filmic MV work**: benchmarked both 4-step LightX2V (355–365 s + 40 s MMAudio foley) and full 20-step (3,037–3,045 s = 50.7 min/shot). Output is capped at 1280×704@16fps without native dialogue, and visual inspection ranked the 20-step run worst on portrait skin (waxy, orange hotspot, closed eyes) and weak on liquid streams. H3 + LTX-2.5 outclass it on quality, speed, framerate, and audio.
- **Avoid stacking multiple H3 LoRAs or negative `anime-slider -2.0`**: stacking `anime-slider -2.0` with `spatial-physics` / `motion-continuity-repair` caused excessive push-in crop drift (cropping foreground candles/mugs), sparser fire sparks, and fused fingers on handheld crowd shots compared to clean `fh20`.
- **Always audit 3-frame temporal strips (`1.0 s / mid / end-0.5 s`), never mid-frame alone**: a sharp mid-frame can mask stuck-closed eyelids (seen on LTX-2.5 S1) or progressive end-frame framing drift.
- **Adapt prompts per engine**: feed H3 sectioned prompts (`SUBJECT/BEATS/.../<d>`) to Studio/ComfyUI-H3/`mmh3`, but strip H3-only tags into clean natural prose (with explicit `Audio:` cues) for LTX-2.5 native.

## Repository Map

- `color-science/` — `build_film_luts.py` (OKLab LUT generator), `film_finish_lut.sh` (finish chain), `audit_zone_chroma.py` (grade auditor), `luts/*.cube` (three pre-built LUTs).
- `pipelines/` — benchmark/production runners `run_e1_studio_loras.py` … `run_e5_mmh3.py` + `eval_pipeline.py` (grade → audit → contact sheets → temporal strips → summary).
- `workflows/` — five ComfyUI native-node API templates (`wf_e2a.json`, `wf_e2b_vae.json`, `wf_e3a.json`, `wf_e3b.json`, `wf_e4.json`).
- `docs/benchmark-report.md` — full 39-clip measured report.
- `assets/` — LUT comparison strips and per-archetype cross-engine contact sheets.

All machine-specific paths are environment variables with safe defaults (`BENCH_DIR`, `LUTS_DIR`, `COMFYUI_HOME`, `COMFY_MODELS_DIR`, `MMH3_BIN`, `MMH3_PATCHES_DIR`, `STUDIO_RENDER_ROOT`, `STUDIO_API_URL`, `COMFY_API_URL`) — see the repository README.
