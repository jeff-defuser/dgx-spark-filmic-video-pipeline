# DGX Spark 电影感视频多引擎管线

在单台 **NVIDIA DGX Spark**（GB10，`sm_121`，128 GB 统一内存，ARM64，CUDA 13.0）上完成的多引擎写实电影感视频生成实测总结——**11 组引擎配置 × 4 类镜头原型，共 39 条同锚点同种子样片**，以及由此得出的镜头路由结论和一套 **OKLab 3D LUT** 胶片调色工具链。

核心结论：**没有任何单一引擎能通吃 4 类镜头。** 一条旗舰路线（H3 底片 → LTX-2.5 精修）拿下全部画质第一，但单条成本 12–18 分钟；两条更快的路线在对时效敏感的镜头类型上以约 12 倍的效率取胜；而一条流行路线（Wan 2.2 + InstaReal）在我们测过的每个维度上都落败，已淘汰。下文所有数字均来自真实渲染的实测，不是推断。

| 镜头类型 | 实测最优路由 | 单条约 5 s 成本 | 音频 |
|---|---|---|---|
| **预演 / 分镜 / 音频节拍打点** | 原生 `mmh3` + `pi-H3 1.5` **4 步** DWD | **89 s** | 原生 32 kHz 立体声 |
| **大场面 / 手持人群 / 街景氛围** | **LTX-2.5 原生两阶段 I2VA** | **80–95 s** | **原生 48 kHz 立体声** |
| **快速人像 / 对白 turnaround** | Studio **`fh8`** + 轻量人脸 LoRA | **264 s** | 原生 32 kHz |
| **旗舰级成片**（对白特写、火/液体微物理、主打 MV） | Studio 干净 **`fh20`** → T8 **LTX-2.5 三步精修 @ 1920×1088** → **OKLab 3D LUT** | **约 1,160 s** | 原生 32 kHz，精修全程保留 |

本仓库所有内容都在你自己的机器上运行：LUT 生成与成片链是纯 CPU（numpy + ffmpeg），执行器是只依赖标准库的 Python、通过 HTTP 调用本地服务，5 个 ComfyUI 工作流模板是纯 API JSON。

---

## 仓库内容

```
├── README.md / README.zh-CN.md      ← 本文档（中文版）+ 英文原版
├── docs/benchmark-report.md         ← 完整 39 条实测报告
├── color-science/
│   ├── build_film_luts.py           ← OKLab 参数化 33³ .cube 生成器（3 种胶片风格）
│   ├── film_finish_lut.sh           ← 1080p 胶片成片链（LUT → halation → 颗粒 → x264）
│   ├── audit_zone_chroma.py          ← 分区色度审计（品红指数、色相、饱和度）
│   └── luts/                        ← kodak_2383_neutral / kodak_2383_warm_safe / vision3_500t_night
├── pipelines/
│   ├── run_e1_studio_loras.py        ← Studio H3 + LoRA 矩阵执行器
│   ├── run_e2_h3_dense_superaccel.py ← 稠密 H3 8 步 + LTX-2.5 精修（目标 1920×1088）
│   ├── run_e3_wan22_instareal.py     ← Wan 2.2 + InstaReal（保留：反面结论）
│   ├── run_e4_ltx25_native.py        ← LTX-2.5 原生两阶段 I2VA（48 kHz 音频）
│   ├── run_e5_mmh3.py                ← mmh3 + pi-H3 1.5 执行器（热保护 + 安全释放）
│   └── eval_pipeline.py              ← 调色 → 审计 → 对比板 → 时序条 → 汇总
├── workflows/                       ← wf_e2a / wf_e2b_vae / wf_e3a / wf_e3b / wf_e4（ComfyUI API JSON）
├── skill/dgx-spark-filmic-video-pipeline/   ← 可移植 Agent Skill（路由手册）
└── assets/                          ← 压缩 JPG 预览图（对比板 + LUT 对比条）
```

贯穿全部实验的 4 类镜头原型（固定种子、相同锚点静帧）：

| 镜头 | 原型 | 种子 | 内容 |
|---|---|---|---|
| S1 `t10-01-face-cu` | 对白特写 | 7101 | 烛光下饱经风霜的渔夫，缓慢眨眼，呼吸雾气，口述台词 |
| S2 `t10-03-fire` | 火焰微物理 | 7103 | 石砌壁炉木柴、树脂爆燃、上升火星，赤臂用黄铜拨火棍翻动木柴 |
| S3 `t10-08-pour` | 液体微物理 | 7108 | 黑化铜勺倾倒宝石红热红酒，漂浮肉桂与橙片，蒸汽 |
| S4 `t10-09-handheld` | 大场面手持人群 | 7109 | 手持 POV 穿过夜间圣诞集市巷道走向旋转木马 |

---

## 关键实测发现

### 1. Wan 2.2 A14B + InstaReal 已淘汰——步数加多反而更差

两个变体都跑到了终点才下结论：4 步 LightX2V（355–365 s + 40 s MMAAudio 拟音）与**完整 20 步（3,037–3,045 s = 单条 50.7 分钟）**。输出上限 1280×704@**16 fps**，**没有原生对白**（只有拟音），且 20 步版本在人像皮肤上拿到 **39 条里最差**的评分——蜡像质感、橙色过曝热点、闭眼（3–4/10），液体流也偏弱（4/10）。在每一类镜头上，H3 或 LTX-2.5 路线都同时更快、帧率更高、分辨率更高、观感更好。加步数救不了这条路线；`run_e3_wan22_instareal.py` 保留在仓库里，让这个反面结论可复现。

### 2. LTX-2.5 精修目标必须是 1920×1088，而不是 1344×768

`MiniMaxH3SolEngineDraftToLTXT8Advanced` 的 `target_width/target_height` 语义是**最终输出几何**：节点会先把草稿居中裁切/缩放到目标的**一半**再送入 LTX VAE 编码，之后由官方 x2 潜空间上采样器还原到目标尺寸。

- 传 `1344×768` → 草稿先被压到 **672×384** → "精修"结果比原始 H3 草稿**更软**（实测：E2b 对比 E2a，视觉评分 −1，码率 3.3–5.0 Mbps 对 5.2–7.1）。
- 传 `1920×1088` → 以 **960×544** 编码 → 真正补上 1080p 级微细节。这就是 B1 旗舰路线，**4 个镜头全部第一**。

仓库中执行器默认值（`--final-width 1920 --final-height 1088`）与 `workflows/wf_e2b_vae.json` 都已设为实测最优。

### 3. 多 LoRA 强叠 + 负向 `anime-slider -2.0` 会伤画面与手部

在 `spatial-physics` / `motion-continuity-repair` 之上再叠 `anime-slider -2.0`（负向风格压制）带来：持续性推进**裁切漂移**（S1/S3 前景蜡烛与马克杯到片尾被裁掉）、火星**变稀**（S2）、手持人群**手指粘连**（S4）——而干净 `fh20` 完全没有这些问题。人像场景，一到两个轻量 LoRA（`realism-people` 0.65–0.70、`natural-face-speech` 0.65–0.70）配 `fh8` 即可 264 s 出片，毛孔与口型连贯性都过关；不要挂 `anime-slider`。

### 4. 标量 ffmpeg `colorbalance` 被 OKLab 3D LUT 彻底取代

标量调色家族（`film_finish9..v20`：`colorbalance` + `curves`）在暖光素材上无法同时稳住高光与阴影——逐通道的数学把两者耦合在一起：

- `film_finish9`：日光束高光发粉——品红指数 **(R+B)/2−G = +0.0641**、色相 341°——同时阴影塌成橄榄/青绿（色相 **93°**），烛光人脸整体呈病态绿调。
- `film_finish20`：阴影救回来了，但全画面品红/紫调冲高，YAVG +27，中间调饱和度从 0.429 压到 0.256。

OKLab 3D LUT 链按显示亮度分区加权、在 OKLab(a,b) 平面内旋转色相，品红→金琥珀的拉回只在**高光权重**下生效：三个 LUT 的高光品红指数全部落在 **−0.005 到 −0.008**，高光金琥珀（31–33°），阴影干净中性（43°），39 条样片的中间调饱和度全程保持在 ±0.02 以内。高光品红与阴影青绿的冲突就此终结，而且每一条都能用 `audit_zone_chroma.py` 客观复核。

### 5. 两条反复出现的小规则

- **`mmh3` 2 步是陷阱。** 省 25 s（63–67 s 对 88–90 s），换来嘴部涂抹、道具漂浮、衣料拖影。4 步全部消除；2 步永远不要交付。
- **绝不能只看中段帧判断质量。** LTX-2.5 的 S1 特写中段帧很锐，但眼皮连续闭合 2 秒以上，还有片尾变焦漂移。必须审计三帧时序条（`1.0 s / mid / end−0.5 s`）——`eval_pipeline.py` 会自动生成。

---

## 视觉证据

### OKLab 3D LUT 对比标量调色（同一帧，从左到右：RAW → `film_finish9` → `film_finish20` → 三个 LUT）

![日光束帧：标量调色对比 OKLab 3D LUT](assets/lut_compare_sunbeam.jpg)

*烛光日光束帧——标量 `film_finish9` 高光发粉、阴影发橄榄；`film_finish20` 全画面品红冲高；三个 LUT 高光保持金琥珀、阴影干净中性。*

![烛光人脸特写：标量调色对比 OKLab 3D LUT](assets/lut_compare_facecu.jpg)

*烛光对白特写——同样的分裂：`film_finish9` 下皮肤发绿/青，`film_finish20` 下品红冲高，`kodak_2383_warm_safe` 保持暖调皮肤与中性灰胡须。*

### 跨引擎对比板（每类镜头一张，均为 LUT 调色后中段帧）

| S1 — 对白特写 | S2 — 火焰微物理 |
|:---:|:---:|
| ![S1 跨引擎对比板](assets/sheet_S1_face.jpg) | ![S2 跨引擎对比板](assets/sheet_S2_fire.jpg) |

| S3 — 液体微物理 | S4 — 手持夜间人群 |
|:---:|:---:|
| ![S3 跨引擎对比板](assets/sheet_S3_pour.jpg) | ![S4 跨引擎对比板](assets/sheet_S4_crowd.jpg) |

每格上方标注引擎、实测耗时与音频规格。对比板背后的完整数字见 [`docs/benchmark-report.md`](docs/benchmark-report.md)。

---

## 快速上手

### 0. 依赖

- **调色/色彩科学（纯 CPU）**：Python 3.10+，`numpy` + `Pillow`，带 `lut3d` 滤镜的 `ffmpeg`/`ffprobe`。
- **生成（GB10 级 GPU 节点）**：本地 ComfyUI（0.48.x，PyTorch 2.14+cu130）跑在 `:8188`，Studio 风格 H3 服务跑在 `:7870`，可选原生 `mmh3` 二进制。所需模型文件清单见各执行器头部常量（H3、LTX-2.5、Wan 2.2 三个家族）。

### 1. 生成 3D LUT（确定性输出，约 30 s CPU）

```bash
python3 color-science/build_film_luts.py --out-dir ./luts
```

写出 `kodak_2383_neutral.cube`、`kodak_2383_warm_safe.cube`、`vision3_500t_night.cube`（33³，适配四面体插值），并用八个探针色（黑/白/灰、暖高光、品红高光、肤色中间调、冷阴影、橄榄阴影）做自检。三个成品 LUT 已随仓库放在 `color-science/luts/`，此步仅用于重新生成或调参。

### 2. 成片

```bash
color-science/film_finish_lut.sh IN.mp4 OUT.mp4 color-science/luts/kodak_2383_warm_safe.cube [grain=0.12] [hal=0.08]
```

Lanczos 放大到 1080p → 四面体 3D LUT → 仅高光区（>0.78）暖橙 halation（硬钳制 ≤ 0.08）→ 放大后 35 mm 时间颗粒 → libx264 CRF 18，音频直通（单条约 7–8 s）。

### 3. 审计调色结果

```bash
python3 color-science/audit_zone_chroma.py OUT.mp4            # 中段帧
python3 color-science/audit_zone_chroma.py OUT.mp4 2.5 out.json
```

输出 signalstats UAVG/VAVG 及分区 RGB、圆周均值色相、饱和度、高光品红指数 `(R+B)/2 − G`。暖光镜头的验收线：品红 ≤ +0.01，中间调饱和度与 RAW 相差 ±0.02 以内。

### 4. 跑引擎管线

所有执行器从 `$BENCH_DIR`（默认 `./bench2026`）读取镜头清单 `manifest.json`，状态与产物也写在该目录下。先写好清单：

```json
{
  "shots": [
    {
      "code": "S1",
      "id": "t10-01-face-cu",
      "seed": 7101,
      "h3_prompt": "……H3 分段式提示词（SUBJECT / BEATS / … / <d>）……",
      "ltx_prompt": "……干净自然语句变体，含显式 'Audio:' 提示……",
      "wan_prompt": "……含 InstaReal 触发词的变体……",
      "anchor_png_abs": "/path/to/anchors/S1.png",
      "anchor_png_studio_rel": "STUDIO_RENDER_ROOT 下的相对路径.png",
      "recommended_lut": "color-science/luts/kodak_2383_warm_safe.cube",
      "baseline_b0_fh20_abs": "/path/to/baseline/B0_S1.mp4",
      "baseline_b0_elapsed_s": 978,
      "baseline_b1_t8_abs": "/path/to/baseline/B1_S1.mp4",
      "baseline_b1_elapsed_s": 1160
    }
  ]
}
```

引擎执行器只要求 `code`、`seed`、各提示词、`anchor_png_abs` 与 `recommended_lut`；`baseline_*` 字段供 `eval_pipeline.py` 汇总使用。然后先做零 GPU 消耗的校验——每个执行器都支持 `--dry-run`，会把完整节点图对着实时 `/object_info` 逐项检查（节点类、必填输入、枚举值、连线槽位），绝不提交 prompt：

```bash
python3 pipelines/run_e2_h3_dense_superaccel.py --dry-run     # 稠密 H3 + LTX 精修
python3 pipelines/run_e4_ltx25_native.py --dry-run            # LTX-2.5 原生 I2VA
python3 pipelines/run_e5_mmh3.py --dry-run                     # 原生 mmh3 CLI 校验
python3 pipelines/run_e2_h3_dense_superaccel.py --shots S1 --stage both   # 真实执行
python3 pipelines/eval_pipeline.py                             # 调色 + 审计 + 出板
```

全部执行器支持断点续跑（状态 JSON 在 `$BENCH_DIR`）、逐条热保护门控，并在任何退出路径上通过 HTTP 释放显存。

### 5. ComfyUI 工作流模板

`workflows/wf_*.json` 是执行器构建的原始 API prompt（节点图与执行器完全一致），可以直接投给 ComfyUI API 客户端，也可以用来阅读节点接线：`wf_e2a`（稠密 H3 8 步）、`wf_e2b_vae`（LTX-2.5 三步身份保持精修，**目标 1920×1088**）、`wf_e3a`/`wf_e3b`（Wan 2.2 4 步 / 20 步）、`wf_e4`（LTX-2.5 原生两阶段 I2VA 含音频 VAE）。媒体输入统一以 `bench2026/<name>` 引用、由执行器的 `stage_media()` 自动暂存到 ComfyUI 的 `input/` 目录。

### 6. 单卡显存交接协议（安全规程）

三个 GPU 使用者共享一台节点，交接**只走 HTTP 释放接口，绝不 kill 守护进程**：

```bash
# 启动 ComfyUI (:8188) 或原生 mmh3 之前：
curl -s -X POST http://127.0.0.1:7870/api/memory/release \
     -H 'Content-Type: application/json' \
     -d '{"modules":["comfy","voice","music","bolt"]}'
sleep 5   # 随后确认 /proc/meminfo 的 MemAvailable >= 80 GiB 再启动 mmh3

# 启动 Studio (:7870) 或原生 mmh3 之前：
curl -s -X POST http://127.0.0.1:8188/free \
     -H 'Content-Type: application/json' \
     -d '{"unload_models":true,"free_memory":true}'
```

连续重负载片段之间轮询 `/sys/class/thermal/thermal_zone*/temp`，任一温度区 ≥ 85 °C 即暂停，全部降到 < 75 °C 再继续。`run_e5_mmh3.py` 实现了完整协议（释放 → 内存下限校验 → SIGSTOP/SIGCONT 热保护看门狗），可作为参考实现。

---

## 环境变量

所有机器相关路径都可用环境变量覆盖，默认值保持可移植；没有任何硬编码的家目录或主机名。

| 变量 | 使用者 | 默认值 |
|---|---|---|
| `BENCH_DIR` | 全部执行器、`eval_pipeline.py` | `./bench2026` |
| `LUTS_DIR` | `build_film_luts.py`（默认 `--out-dir`） | `./luts` |
| `FILM_FINISH_LUT` | `eval_pipeline.py` | `<仓库>/color-science/film_finish_lut.sh` |
| `AUDIT_ZONE_CHROMA` | `eval_pipeline.py` | `<仓库>/color-science/audit_zone_chroma.py` |
| `COMFYUI_HOME` | e2/e3/e4 执行器（input/output 目录） | `~/comfyui` |
| `COMFY_API_URL` | e2/e3/e4/e5 执行器 | `http://127.0.0.1:8188` |
| `STUDIO_API_URL` | e1/e2/e3/e4/e5 执行器 | `http://127.0.0.1:7870` |
| `STUDIO_RENDER_ROOT` | `run_e1_studio_loras.py`（相对输出根） | `~/ImaginationStudio` |
| `MMH3_BIN` | `run_e5_mmh3.py` | `~/mmh3/src/target/release/mmh3` |
| `MMH3_PATCHES_DIR` | `run_e5_mmh3.py`（pi-H3 DWD 补丁） | `~/mmh3/models/patches` |
| `COMFY_MODELS_DIR` | `run_e5_mmh3.py`（只读复用模型目录） | `~/comfyui/models` |

## 执行器引用的模型清单

- **H3 家族**：`minimax_h3_fl2va_pruned_int8_convrot.safetensors`、`minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`、`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`、`minimax_h3_video_vae_fp16.safetensors`、`minimax_h3_audio_vae_fp32.safetensors`。
- **LTX-2.5 家族**：`ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors`、`ltx-2.5-22b-distilled-lora-450-bf16.safetensors`、`gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors`、`ltx-2.5-video-vae-conv-bf16.safetensors`、`ltx-2.5-audio-vae-bf16.safetensors`、`ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`、`taeltx2_3_wide.pth`。
- **Wan 2.2 家族**（反面结论路线）：`wan2.2_i2v_{high,low}_noise_14B_fp8_scaled.safetensors`、`Instareal_{high,low}.safetensors`、`wan2.2_i2v_A14b_{high,low}_noise_lora_rank64_lightx2v_4step_1022.safetensors`、`umt5_xxl_fp8_e4m3fn_scaled.safetensors`、`wan_2.1_vae.safetensors`。
- **`mmh3` pi-H3 1.5 DWD 补丁**：`minimax_h3_pih3_1_5_{2,4}step_dwd.safetensors`。

---

## 文档导航

- [`docs/benchmark-report.md`](docs/benchmark-report.md)——完整 39 条实测报告：遥测、评分、成片统计、全部 39 条的 RAW→LUT 分区色度、三帧时序检查结论与复现步骤。
- [`README.md`](README.md)——本文档的英文原版。
- [`skill/dgx-spark-filmic-video-pipeline/`](skill/dgx-spark-filmic-video-pipeline/)——可移植 Agent Skill，封装了路由手册、色彩科学与 GPU 交接规程，附独立的基准参考文档。

## 许可

MIT——见 [`LICENSE`](LICENSE)。基准数字、路由结论与 LUT 参数公开发布，供在其他硬件上复测、质疑或复用；请将它们视为来自一台具体 GB10 节点（CUDA 13.0 软件栈）的测量值，而非普适常数。
