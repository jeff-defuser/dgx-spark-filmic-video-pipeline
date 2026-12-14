# DGX Spark Filmic Video Pipeline

Multi-engine filmic video generation on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB unified memory, ARM64, CUDA 13.0) — an 11-engine × 4-archetype controlled benchmark (**39 clips, same anchor, same seed**), the routing conclusions drawn from it, and an **OKLab 3D LUT** color-science suite that finishes every deliverable.

The core result: **no single engine wins all four shot archetypes.** One hero route (H3 base → LTX-2.5 refine) takes every quality crown but costs 12–18 minutes per shot; two cheaper routes win speed-sensitive archetypes at 12× less compute; and one popular route (Wan 2.2 + InstaReal) loses on every axis we measured and is retired. Everything below is measured on real renders, not inferred.

| Archetype | Optimal route (measured) | Per ~5 s clip | Audio |
|---|---|---|---|
| **Pre-vis / storyboard / audio-beat blocking** | Native `mmh3` + `pi-H3 1.5` **4-step** DWD | **89 s** | Native 32 kHz stereo |
| **Wide / handheld crowd / street atmosphere** | **LTX-2.5 native two-stage I2VA** | **80–95 s** | **Native 48 kHz stereo** |
| **Fast portrait / dialogue turnaround** | Studio **`fh8`** + light face LoRA | **264 s** | Native 32 kHz |
| **Hero master** (close-up dialogue, fire/liquid micro-physics, flagship MV) | Studio clean **`fh20`** → T8 **LTX-2.5 3-step refine @ 1920×1088** → **OKLab 3D LUT** | **~1,160 s** | Native 32 kHz, preserved through refine |

Everything in this repo runs on the machine you own: the LUT builder and finish chain are pure CPU (numpy + ffmpeg), the runners are stdlib Python talking HTTP to local services, and the five ComfyUI workflow templates are plain API JSON.

---

## What is in this repository

```
├── README.md / README.zh-CN.md      ← this document (EN) + native Chinese edition
├── docs/benchmark-report.md         ← full 39-clip measured report
├── color-science/
│   ├── build_film_luts.py           ← OKLab parametric 33³ .cube generator (3 film stocks)
│   ├── film_finish_lut.sh           ← 1080p film finish chain (LUT → halation → grain → x264)
│   ├── audit_zone_chroma.py          ← zone-chroma grade auditor (magenta index, hue, sat)
│   └── luts/                        ← kodak_2383_neutral / kodak_2383_warm_safe / vision3_500t_night (.cube)
├── pipelines/
│   ├── run_e1_studio_loras.py        ← Studio H3 + LoRA matrix runner
│   ├── run_e2_h3_dense_superaccel.py ← dense H3 8-step + LTX-2.5 refine (target 1920×1088)
│   ├── run_e3_wan22_instareal.py     ← Wan 2.2 + InstaReal (retained: negative result)
│   ├── run_e4_ltx25_native.py        ← LTX-2.5 native two-stage I2VA (48 kHz audio)
│   ├── run_e5_mmh3.py                ← mmh3 + pi-H3 1.5 runner (thermal watchdog, safe release)
│   └── eval_pipeline.py              ← grade → audit → contact sheets → temporal strips → summary
├── workflows/                       ← wf_e2a / wf_e2b_vae / wf_e3a / wf_e3b / wf_e4 (ComfyUI API JSON)
├── skill/dgx-spark-filmic-video-pipeline/   ← portable agent skill (routing playbook)
└── assets/                          ← compressed JPG previews (sheets + LUT comparisons)
```

The four shot archetypes used throughout (fixed seeds, identical anchor stills):

| Shot | Archetype | Seed | Content |
|---|---|---|---|
| S1 `t10-01-face-cu` | Dialogue close-up | 7101 | Weathered fisherman, candlelit, slow blink, breath fog, spoken line |
| S2 `t10-03-fire` | Fire micro-physics | 7103 | Hearth logs, resin flare, rising sparks, arm rolling a log with a brass poker |
| S3 `t10-08-pour` | Liquid micro-physics | 7108 | Copper ladle pouring ruby mulled wine, floating cinnamon/orange, steam |
| S4 `t10-09-handheld` | Wide handheld crowd | 7109 | Handheld POV through a night Christmas market toward a carousel |

---

## Key findings (what the measurements changed)

### 1. Wan 2.2 A14B + InstaReal is retired — more steps made it worse

Both variants were benchmarked to conclusion, not dismissed early: 4-step LightX2V (355–365 s + 40 s MMAudio foley) and **full 20-step (3,037–3,045 s = 50.7 min/shot)**. Output is capped at 1280×704@**16 fps** with **no native dialogue** (foley only), and the 20-step run ranked **worst of all 39 clips on portrait skin** — waxy surface, orange hotspot, closed eyes (3–4/10) — and weak on liquid streams (4/10). For every archetype, an H3- or LTX-2.5-based route is simultaneously faster, higher-framerate, higher-resolution, and better-looking. The step count did not rescue it; `run_e3_wan22_instareal.py` is kept in the repo so the negative result stays reproducible.

### 2. The LTX-2.5 refine target must be 1920×1088, not 1344×768

`MiniMaxH3SolEngineDraftToLTXT8Advanced` interprets `target_width/target_height` as **final output geometry**: it center-crops/resizes the draft to **half** the target before LTX VAE encode, then restores it with the official x2 latent upscaler.

- Passing `1344×768` → the draft is squeezed to **672×384** before encoding → the "refined" clip is *softer than the raw H3 draft* (measured: E2b vs E2a, −1 on visual score, bitrate 3.3–5.0 Mbps vs 5.2–7.1).
- Passing `1920×1088` → encodes at **960×544** → genuinely adds 1080p micro-detail. This is the B1 hero route, **#1 on all four shots**.

The runner default (`--final-width 1920 --final-height 1088`) and `workflows/wf_e2b_vae.json` in this repo are both set to the measured optimum.

### 3. LoRA stacking + negative `anime-slider -2.0` damages framing and hands

Stacking `anime-slider -2.0` (a negative-direction style suppressor) on top of `spatial-physics` / `motion-continuity-repair` caused: progressive push-in **crop drift** (foreground candles and mug cropped by clip end on S1/S3), **sparser fire sparks** (S2), and **fused fingers** on the handheld crowd (S4) — versus clean `fh20`, which has none of these. For portrait work, one or two light LoRAs (`realism-people` 0.65–0.70, `natural-face-speech` 0.65–0.70) at `fh8` deliver a 264 s turnaround with solid pores and coherent visemes; omit `anime-slider`.

### 4. Scalar ffmpeg `colorbalance` is superseded by OKLab 3D LUTs

The scalar grade family (`film_finish9..v20`: `colorbalance` + `curves`) cannot hold highlight and shadow neutrality at once on warm footage — the per-channel math couples them:

- `film_finish9`: sunbeam highlights go pink — magenta index **(R+B)/2−G = +0.0641**, hue 341° — while shadows collapse into olive/teal (hue **93°**). Sickly green cast on the candlelit face.
- `film_finish20`: shadows recover but the whole frame flushes magenta/purple, YAVG +27, midtone saturation crushed 0.429 → 0.256.

The OKLab 3D LUT chain is zone-weighted by display luma and rotates hue inside OKLab(a,b), so the magenta→golden-amber pull acts only under highlight weight: all three cubes land the highlight magenta index at **−0.005 to −0.008**, highlights at golden amber (31–33°), shadows clean neutral (43°), and midtone saturation preserved to ±0.02 across all 39 clips. That is the end of the highlight-magenta / shadow-teal conflict, and it is verifiable per clip with `audit_zone_chroma.py`.

### 5. Two smaller rules that keep biting

- **`mmh3` 2-step is a trap.** It saves 25 s (63–67 s vs 88–90 s) and returns mouth smudge, floating props, and coat smear. 4-step removes all three; never ship 2-step.
- **Never judge a clip by its mid-frame.** LTX-2.5's S1 close-up looks sharp at mid-frame while the eyelids are locked shut for 2+ seconds, plus end-frame zoom drift. Audit 3-frame temporal strips (`1.0 s / mid / end−0.5 s`) — `eval_pipeline.py` generates them automatically.

---

## Visual evidence

### OKLab 3D LUT vs scalar grades (same frame, six grades, left to right: raw → `film_finish9` → `film_finish20` → three cubes)

![Sunbeam frame: scalar grades vs OKLab 3D LUTs](assets/lut_compare_sunbeam.jpg)

*Candlelit sunbeam frame — scalar `film_finish9` pushes highlights pink and shadows olive; `film_finish20` flushes magenta; the three cubes hold golden-amber highlights with clean neutral shadows.*

![Candlelit face close-up: scalar grades vs OKLab 3D LUTs](assets/lut_compare_facecu.jpg)

*Candlelit dialogue close-up — the same split: green/teal skin under `film_finish9`, magenta flush under `film_finish20`, `kodak_2383_warm_safe` keeps warm skin with a neutral grey beard.*

### Cross-engine contact sheets (one archetype per sheet, LUT-graded mid-frames)

| S1 — dialogue close-up | S2 — fire micro-physics |
|:---:|:---:|
| ![S1 cross-engine sheet](assets/sheet_S1_face.jpg) | ![S2 cross-engine sheet](assets/sheet_S2_fire.jpg) |

| S3 — liquid micro-physics | S4 — handheld night crowd |
|:---:|:---:|
| ![S3 cross-engine sheet](assets/sheet_S3_pour.jpg) | ![S4 cross-engine sheet](assets/sheet_S4_crowd.jpg) |

Each cell is the mid-frame of the LUT-graded clip with engine, measured elapsed, and audio flags printed above it. Full numbers behind these sheets: [`docs/benchmark-report.md`](docs/benchmark-report.md).

---

## Quick start

### 0. Requirements

- **Finishing/color science (CPU only)**: Python 3.10+ with `numpy` + `Pillow`, `ffmpeg`/`ffprobe` with `lut3d` support.
- **Generation (GB10-class GPU node)**: local ComfyUI (0.48.x, PyTorch 2.14+cu130) on `:8188`, a Studio-style H3 service on `:7870`, and optionally a native `mmh3` binary. Model files listed in the runners (H3, LTX-2.5, Wan 2.2 families).

### 1. Generate the 3D LUTs (deterministic, ~30 s CPU)

```bash
python3 color-science/build_film_luts.py --out-dir ./luts
```

Writes `kodak_2383_neutral.cube`, `kodak_2383_warm_safe.cube`, `vision3_500t_night.cube` (33³, tetrahedral-friendly) and self-checks them against eight probe colors (black/white/gray, warm & magenta highlights, skin mid, cool & olive shadows). The three pre-built cubes ship in `color-science/luts/`, so this step is only needed to regenerate or retune.

### 2. Finish a render

```bash
color-science/film_finish_lut.sh IN.mp4 OUT.mp4 color-science/luts/kodak_2383_warm_safe.cube [grain=0.12] [hal=0.08]
```

Lanczos upscale to 1080p → tetrahedral 3D LUT → highlight-only (>0.78) warm halation (hard-clamped ≤ 0.08) → post-upscale 35 mm temporal grain → libx264 CRF 18, audio stream copy (~7–8 s per clip).

### 3. Audit the grade

```bash
python3 color-science/audit_zone_chroma.py OUT.mp4            # mid-frame
python3 color-science/audit_zone_chroma.py OUT.mp4 2.5 out.json
```

Prints signalstats UAVG/VAVG plus per-zone RGB, circular-mean hue, saturation, and the highlight magenta index `(R+B)/2 − G`. Accept warm shots at magenta ≤ +0.01 with midtone saturation within ±0.02 of raw.

### 4. Run an engine pipeline

All runners read a shot manifest from `$BENCH_DIR` (default `./bench2026`) and write state + outputs under it. Author `manifest.json` first:

```json
{
  "shots": [
    {
      "code": "S1",
      "id": "t10-01-face-cu",
      "seed": 7101,
      "h3_prompt": "…sectioned H3 prompt (SUBJECT / BEATS / … / <d>)…",
      "ltx_prompt": "…clean natural-prose variant with explicit 'Audio:' cues…",
      "wan_prompt": "…variant with the InstaReal trigger word…",
      "anchor_png_abs": "/path/to/anchors/S1.png",
      "anchor_png_studio_rel": "relative/path/under/STUDIO_RENDER_ROOT.png",
      "recommended_lut": "color-science/luts/kodak_2383_warm_safe.cube",
      "baseline_b0_fh20_abs": "/path/to/baseline/B0_S1.mp4",
      "baseline_b0_elapsed_s": 978,
      "baseline_b1_t8_abs": "/path/to/baseline/B1_S1.mp4",
      "baseline_b1_elapsed_s": 1160
    }
  ]
}
```

Only `code`, `seed`, the prompts, `anchor_png_abs` and `recommended_lut` are required by the engine runners; the `baseline_*` fields feed `eval_pipeline.py`'s summary. Then validate without spending GPU time — every runner supports `--dry-run`, which checks the full node graph against live `/object_info` (class types, required inputs, enum values, link slots) and never POSTs a prompt:

```bash
python3 pipelines/run_e2_h3_dense_superaccel.py --dry-run     # dense H3 + LTX refine
python3 pipelines/run_e4_ltx25_native.py --dry-run            # LTX-2.5 native I2VA
python3 pipelines/run_e5_mmh3.py --dry-run                     # native mmh3 CLI check
python3 pipelines/run_e2_h3_dense_superaccel.py --shots S1 --stage both   # real run
python3 pipelines/eval_pipeline.py                            # grade + audit + sheets
```

All runners are resumable (state JSONs under `$BENCH_DIR`), re-check the thermal gate between clips, and release GPU memory via HTTP on every exit path.

### 5. ComfyUI workflow templates

`workflows/wf_*.json` are the raw API prompts (the exact graphs the runners build), useful for pasting into a ComfyUI API client or for reading the node wiring: `wf_e2a` (dense H3 8-step), `wf_e2b_vae` (LTX-2.5 3-step identity-preserve refine, **target 1920×1088**), `wf_e3a`/`wf_e3b` (Wan 2.2 4-step / 20-step), `wf_e4` (LTX-2.5 native two-stage I2VA with audio VAE). Media inputs are referenced as `bench2026/<name>` files staged into ComfyUI's `input/` directory — the runners do this automatically via `stage_media()`.

### 6. Single-GPU memory handoff (the safety protocol)

Three GPU consumers share one node. Hand off **via HTTP release calls — never kill daemons**:

```bash
# before ComfyUI (:8188) or native mmh3:
curl -s -X POST http://127.0.0.1:7870/api/memory/release \
     -H 'Content-Type: application/json' \
     -d '{"modules":["comfy","voice","music","bolt"]}'
sleep 5   # then require MemAvailable >= 80 GiB in /proc/meminfo before launching mmh3

# before Studio (:7870) or native mmh3:
curl -s -X POST http://127.0.0.1:8188/free \
     -H 'Content-Type: application/json' \
     -d '{"unload_models":true,"free_memory":true}'
```

Between consecutive heavy clips, poll `/sys/class/thermal/thermal_zone*/temp` and pause at ≥ 85 °C until every zone is < 75 °C. `run_e5_mmh3.py` implements the full protocol (release → memory floor check → SIGSTOP/SIGCONT thermal watchdog) and is the reference implementation.

---

## Environment variables

All machine-specific paths are environment-overridable with portable defaults; nothing is hardcoded to a home directory or host.

| Variable | Used by | Default |
|---|---|---|
| `BENCH_DIR` | all runners, `eval_pipeline.py` | `./bench2026` |
| `LUTS_DIR` | `build_film_luts.py` (default `--out-dir`) | `./luts` |
| `FILM_FINISH_LUT` | `eval_pipeline.py` | `<repo>/color-science/film_finish_lut.sh` |
| `AUDIT_ZONE_CHROMA` | `eval_pipeline.py` | `<repo>/color-science/audit_zone_chroma.py` |
| `COMFYUI_HOME` | e2/e3/e4 runners (input/output dirs) | `~/comfyui` |
| `COMFY_API_URL` | e2/e3/e4/e5 runners | `http://127.0.0.1:8188` |
| `STUDIO_API_URL` | e1/e2/e3/e4/e5 runners | `http://127.0.0.1:7870` |
| `STUDIO_RENDER_ROOT` | `run_e1_studio_loras.py` (relative outputs) | `~/ImaginationStudio` |
| `MMH3_BIN` | `run_e5_mmh3.py` | `~/mmh3/src/target/release/mmh3` |
| `MMH3_PATCHES_DIR` | `run_e5_mmh3.py` (pi-H3 DWD patches) | `~/mmh3/models/patches` |
| `COMFY_MODELS_DIR` | `run_e5_mmh3.py` (read-only model reuse) | `~/comfyui/models` |

## Models referenced by the runners

- **H3 family**: `minimax_h3_fl2va_pruned_int8_convrot.safetensors`, `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`, `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`, `minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`.
- **LTX-2.5 family**: `ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors`, `ltx-2.5-22b-distilled-lora-450-bf16.safetensors`, `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors`, `ltx-2.5-video-vae-conv-bf16.safetensors`, `ltx-2.5-audio-vae-bf16.safetensors`, `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`, `taeltx2_3_wide.pth`.
- **Wan 2.2 family** (negative-result route): `wan2.2_i2v_{high,low}_noise_14B_fp8_scaled.safetensors`, `Instareal_{high,low}.safetensors`, `wan2.2_i2v_A14b_{high,low}_noise_lora_rank64_lightx2v_4step_1022.safetensors`, `umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `wan_2.1_vae.safetensors`.
- **`mmh3` pi-H3 1.5 DWD patches**: `minimax_h3_pih3_1_5_{2,4}step_dwd.safetensors`.

---

## Documentation map

- [`docs/benchmark-report.md`](docs/benchmark-report.md) — full 39-clip report: telemetry, verdicts, graded-output stats, RAW→LUT zone chroma for all 39 clips, temporal-check conclusions, reproduction steps.
- [`README.zh-CN.md`](README.zh-CN.md) — native Chinese edition of this document.
- [`skill/dgx-spark-filmic-video-pipeline/`](skill/dgx-spark-filmic-video-pipeline/) — a portable agent skill that encodes the routing playbook and the color-science/GPU-handoff rules, with its own benchmark reference.

## License

MIT — see [`LICENSE`](LICENSE). The benchmark numbers, routing conclusions, and LUT parameters are published so they can be re-run, contested, or reused on other hardware; treat them as measurements from one specific GB10 node (CUDA 13.0 stack) rather than universal constants.
