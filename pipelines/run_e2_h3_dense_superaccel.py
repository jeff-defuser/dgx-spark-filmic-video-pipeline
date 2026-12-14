#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E2 批处理：Dense H3 8-step Turbo 草稿 + LTX-2.5 3-step Identity-Preserve 精修。

  E2a  minimax_h3_fl2va_pruned_int8_convrot + minimax_h3_fl2v_turbo_8step(1.0)
       BasicScheduler simple/8 步、BasicGuider(cfg 隐式 1.0)、res_multistep、
       1344x768 / 124 帧(17k+5) / 24fps / 原生音频。纯 dense attention，
       不进任何 SolAttnPatch / VSA 稀疏补丁节点。
  E2b  把 E2a 的 MP4 灌回已验证的 T8 LTX-2.5 identity-preserve 3-step 低 sigma
       (0.5/0.412/0.350) 路线：DraftToLTX -> VAEEncode -> 可选 latent x2 上采样 ->
       dev transformer + distilled-450 LoRA 0.8 -> IdentityRefinerSetup -> CFG 1.0 采样 ->
       解码 -> 用源片音频回接（H3 原生音频保留）。

只读约束：--dry-run 仅 GET /object_info，绝不 POST /prompt。
用法：
  python3 run_e2_h3_dense_superaccel.py --dry-run
  python3 run_e2_h3_dense_superaccel.py --shots S1 --stage both
"""
# -*- coding: utf-8 -*-
import argparse, atexit, glob, json, os, re, shutil, sys, time, urllib.error, urllib.request
from pathlib import Path

COMFY = Path(os.environ.get("COMFYUI_HOME", os.path.expanduser("~/comfyui")))
COMFY_API = os.environ.get("COMFY_API_URL", "http://127.0.0.1:8188")
STUDIO_API = os.environ.get("STUDIO_API_URL", "http://127.0.0.1:7870")
BENCH = Path(os.environ.get("BENCH_DIR", "./bench2026"))
MANIFEST = BENCH / "manifest.json"
OUTPUTS = BENCH / "outputs"
INBOX = COMFY / "input" / "bench2026"
OUTPUT_CLASSES = {"SaveVideo", "SaveImage", "SaveAudio", "PreviewImage"}
DRY = False  # True 时 submit() 直接抛错：干跑绝不 POST /prompt


def log(msg):
    print(msg, flush=True)


def die(msg, code=2):
    log("ERROR: " + str(msg))
    sys.exit(code)


def http(method, url, body=None, timeout=60):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return {"raw": raw[:400].decode("utf-8", "replace")}


def object_info(timeout=120):
    return http("GET", COMFY_API + "/object_info", timeout=timeout)


# ---------------- schema helpers ----------------

def spec_meta(spec):
    if isinstance(spec, list) and spec:
        meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        return spec[0], meta
    return spec, {}


def spec_kind(spec):
    t, _ = spec_meta(spec)
    if isinstance(t, list):
        return "COMBO"
    return str(t)


def enum_options(spec):
    t, meta = spec_meta(spec)
    if isinstance(t, list):
        return list(t)
    if t == "COMBO":
        return list(meta.get("options") or [])
    if t == "COMFY_DYNAMICCOMBO_V3":
        return [o.get("key") for o in (meta.get("options") or []) if isinstance(o, dict)]
    return None


def type_ok(expected, provided):
    if not expected or not provided:
        return True
    e = set(x.strip() for x in str(expected).split(",") if x.strip())
    p = set(x.strip() for x in str(provided).split(",") if x.strip())
    if "COMFY_MATCHTYPE_V3" in e or "COMFY_MATCHTYPE_V3" in p or "*" in e or "*" in p:
        return True
    return bool(e & p)


def enum_hint(opts, n=6):
    if not opts:
        return "(空)"
    head = ", ".join(str(o) for o in opts[:n])
    return head + (", ... 共 %d 项" % len(opts) if len(opts) > n else "")


# ---------------- graph validator (dry-run) ----------------

def validate_graph(label, prompt, oi, media=None, strict_media=False):
    media = media or {}
    rep = {"label": label, "nodes": 0, "checks": 0, "enums": 0, "links": 0,
           "fail": [], "warn": [], "staged": [], "pending": [], "rows": []}

    def bad(nid, cls, msg):
        rep["fail"].append((nid, cls, msg))

    for nid, node in prompt.items():
        cls = node.get("class_type")
        inputs = node.get("inputs") or {}
        rep["nodes"] += 1
        if cls not in oi:
            bad(nid, cls, "class_type 不在 /object_info 中")
            rep["rows"].append((nid, cls, "FAIL", "unknown class_type"))
            continue
        entry = oi[cls]
        req = (entry.get("input") or {}).get("required") or {}
        opt = (entry.get("input") or {}).get("optional") or {}
        ok = True
        notes = []
        for name in req:
            rep["checks"] += 1
            if name not in inputs:
                ok = False
                bad(nid, cls, "缺少必填输入 " + name)
                notes.append("missing:" + name)
        for name, val in inputs.items():
            spec = req.get(name) if name in req else opt.get(name)
            if spec is None:
                rep["warn"].append((nid, cls, "schema 中不存在的输入 " + name))
                continue
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                rep["links"] += 1
                src = prompt.get(val[0])
                if src is None:
                    ok = False
                    bad(nid, cls, "输入 %s 指向不存在的节点 %s" % (name, val[0]))
                    notes.append("dangling:" + name)
                    continue
                outs = (oi.get(src["class_type"]) or {}).get("output") or []
                if val[1] < 0 or val[1] >= len(outs):
                    ok = False
                    bad(nid, cls, "输入 %s 槽位 %s 越界（%s 只有 %d 个输出）" % (name, val[1], src["class_type"], len(outs)))
                    continue
                if not type_ok(spec_kind(spec), outs[val[1]]):
                    ok = False
                    bad(nid, cls, "输入 %s 类型不匹配：期望 %s 实得 %s" % (name, spec_kind(spec), outs[val[1]]))
                continue
            opts = enum_options(spec)
            if opts is not None:
                rep["enums"] += 1
                plan = media.get((str(nid), name))
                if plan is not None:
                    if plan.get("pending"):
                        rep["pending"].append((nid, cls, "%s = %r ← 待 %s 产出" % (name, val, plan.get("note", ""))))
                        notes.append("pending:" + name)
                        if strict_media:
                            ok = False
                            bad(nid, cls, "输入 %s 依赖的产物尚不存在（%s）" % (name, plan.get("note", "")))
                    else:
                        src = plan.get("src")
                        if src and not os.path.exists(src):
                            ok = False
                            bad(nid, cls, "输入 %s 的源文件不存在：%s" % (name, src))
                            notes.append("nosrc:" + name)
                        else:
                            rep["staged"].append((nid, cls, "%s = %r ← 运行前从 %s 拷入 input/bench2026/" % (name, val, src)))
                            notes.append("staged:" + name)
                    continue
                if val not in opts:
                    ok = False
                    bad(nid, cls, "输入 %s 的值 %r 不在 enum 内（%s）" % (name, val, enum_hint(opts)))
                    notes.append("enum:" + name)
                continue
            kind = spec_kind(spec)
            _, meta = spec_meta(spec)
            if kind in ("INT", "FLOAT") and isinstance(val, (int, float)) and not isinstance(val, bool):
                lo, hi = meta.get("min"), meta.get("max")
                if lo is not None and val < lo:
                    ok = False
                    bad(nid, cls, "输入 %s=%s 低于下限 %s" % (name, val, lo))
                if hi is not None and val > hi:
                    ok = False
                    bad(nid, cls, "输入 %s=%s 高于上限 %s" % (name, val, hi))
        rep["rows"].append((nid, cls, "PASS" if ok else "FAIL", ", ".join(notes)))

    if not any((n.get("class_type") in OUTPUT_CLASSES) for n in prompt.values()):
        rep["fail"].append(("-", "-", "图中没有输出节点（SaveVideo/SaveImage/SaveAudio）"))
    return rep


def print_report(reps, title):
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)
    for rep in reps:
        log("--- %s  (%d nodes) ---" % (rep["label"], rep["nodes"]))
        for nid, cls, status, notes in rep["rows"]:
            log("  [%s] %-3s %-46s %s" % (status, nid, cls, notes))
        for nid, cls, msg in rep["fail"]:
            log("  !! FAIL  node %s %s: %s" % (nid, cls, msg))
    for rep in reps:
        for nid, cls, msg in rep["staged"]:
            log("  [STAGED ] %s(node %s): %s" % (cls, nid, msg))
        for nid, cls, msg in rep["pending"]:
            log("  [PENDING] %s(node %s): %s" % (cls, nid, msg))
        for nid, cls, msg in rep["warn"]:
            log("  [WARN   ] %s(node %s): %s" % (cls, nid, msg))
    agg = lambda k: sum(r[k] for r in reps)
    fails = sum(len(r["fail"]) for r in reps)
    log("")
    log("汇总: 图 %d | 节点 %d | 必填输入检查 %d | enum 文件名检查 %d | 连接/槽位检查 %d"
        % (len(reps), agg("nodes"), agg("checks"), agg("enums"), agg("links")))
    log("      STAGED %d | PENDING %d | WARN %d | FAIL %d"
        % (sum(len(r["staged"]) for r in reps), sum(len(r["pending"]) for r in reps),
           sum(len(r["warn"]) for r in reps), fails))
    log("结论: " + ("全部节点 / 必填输入 / enum 文件名 / 类型连接 校验通过" if fails == 0 else "存在 %d 项校验失败，禁止提交" % fails))
    return fails


# ---------------- 环境：热保护 / 显存 ----------------

def temps():
    vals = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            vals.append(int(open(p).read().strip()) / 1000.0)
        except Exception:
            pass
    return vals


def thermal_gate(max_c=85.0, cool_c=75.0, label=""):
    vals = temps()
    if not vals:
        log("[thermal] 无 thermal_zone 读数，跳过热保护")
        return
    hot = max(vals)
    if hot < max_c:
        log("[thermal] 最热 %.1fC < %.0fC，继续 (%s)" % (hot, max_c, label))
        return
    log("[thermal] 最热 %.1fC >= %.0fC，暂停散热，等降到 %.0fC 以下 (%s)" % (hot, max_c, cool_c, label))
    while True:
        time.sleep(20)
        hot = max(temps() or [0.0])
        if hot < cool_c:
            log("[thermal] 已降到 %.1fC，继续 (%s)" % (hot, label))
            return


def release_studio(why):
    try:
        r = http("POST", STUDIO_API + "/api/memory/release", {"modules": ["comfy"], "why": why}, timeout=60)
        log("[studio] 已请求释放显存: %s" % json.dumps(r.get("released", r), ensure_ascii=False)[:300])
    except Exception as e:
        log("[studio] 释放显存失败（继续）: %s" % e)


def free_comfy():
    try:
        http("POST", COMFY_API + "/free", {"unload_models": True, "free_memory": True}, timeout=120)
        log("[comfy] 已请求 /free 释放模型显存")
    except Exception as e:
        log("[comfy] /free 失败: %s" % e)


# ---------------- 提交 / 轮询 / 定位输出 ----------------

def submit(prompt, client_id="bench2026"):
    if DRY:
        raise RuntimeError("dry-run 禁止 POST /prompt")
    r = http("POST", COMFY_API + "/prompt", {"prompt": prompt, "client_id": client_id}, timeout=120)
    pid = r.get("prompt_id")
    if not pid:
        raise RuntimeError("提交被拒: %s" % json.dumps(r, ensure_ascii=False)[:900])
    return pid


def wait_prompt(pid, timeout_s, poll=5):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            h = http("GET", COMFY_API + "/history/" + pid, timeout=60)
        except Exception:
            time.sleep(poll)
            continue
        ent = h.get(pid)
        if ent:
            msgs = [m[0] for m in ((ent.get("status") or {}).get("messages") or [])]
            if "execution_success" in msgs:
                return {"ok": True, "entry": ent, "elapsed": time.time() - t0, "error": None}
            if "execution_error" in msgs or "execution_interrupted" in msgs:
                err = ""
                for m in ((ent.get("status") or {}).get("messages") or []):
                    if m[0] in ("execution_error", "execution_interrupted"):
                        err = json.dumps(m[1], ensure_ascii=False)[:900]
                return {"ok": False, "entry": ent, "elapsed": time.time() - t0, "error": err or "execution_error"}
        time.sleep(poll)
    return {"ok": False, "entry": None, "elapsed": time.time() - t0, "error": "timeout after %ss" % timeout_s}


def collect_outputs(ent, prefix, t0):
    """坑点：/history/<pid> 有时 outputs 为空 -> 同时按输出目录通配扫描。"""
    files = []
    for _nid, o in ((ent or {}).get("outputs") or {}).items():
        for _k, v in o.items():
            items = v if isinstance(v, list) else [v]
            for it in items:
                if isinstance(it, dict) and it.get("filename"):
                    files.append(COMFY / "output" / (it.get("subfolder") or "") / it["filename"])
    files = [p for p in files if p.exists()]
    if not files:
        cand = sorted(glob.glob(str(COMFY / "output" / prefix) + "*"), key=os.path.getmtime, reverse=True)
        files = [Path(c) for c in cand if os.path.getmtime(c) >= (t0 - 20) and Path(c).is_file()]
    return files


def stage_media(src, name):
    src = Path(src)
    if not src.exists():
        raise RuntimeError("待送显存的文件不存在: %s" % src)
    INBOX.mkdir(parents=True, exist_ok=True)
    dst = INBOX / name
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
        shutil.copy2(src, dst)
    return "bench2026/" + name


def execute(label, prompt, prefix, timeout_s, out_dir, out_name):
    thermal_gate(85.0, 75.0, label)
    t0 = time.time()
    try:
        pid = submit(prompt, "bench2026-" + label)
    except Exception as e:
        log("[%s] 提交失败: %s" % (label, e))
        return {"status": "failed", "prompt_id": None, "elapsed_s": 0.0,
                "comfy_output": None, "deliver": None, "error": "submit: %s" % e}
    log("[%s] 已提交 prompt_id=%s（队列等 GPU）" % (label, pid))
    r = wait_prompt(pid, timeout_s)
    files = collect_outputs(r["entry"], prefix, t0)
    dest = None
    if r["ok"] and files:
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / out_name
        shutil.copy2(files[0], dest)
        log("[%s] 成功 %.1fs -> %s" % (label, r["elapsed"], dest))
    else:
        log("[%s] 失败 %.1fs: %s（捕获输出 %d 个）" % (label, r["elapsed"], r["error"], len(files)))
    return {"status": "done" if (r["ok"] and dest) else "failed", "prompt_id": pid,
            "elapsed_s": round(r["elapsed"], 1),
            "comfy_output": str(files[0]) if files else None,
            "deliver": str(dest) if dest else None,
            "error": r["error"] if not r["ok"] else (None if dest else "no output file located")}


# ---------------- 状态 ----------------

def load_state(path):
    if Path(path).exists():
        try:
            return json.loads(Path(path).read_text("utf-8"))
        except ValueError:
            log("[state] %s 解析失败，重建" % path)
    return {"benchmark_id": "dgx_spark_video_opt_2026_12", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": {}}


def save_state(path, st):
    st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(st, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, path)


# ---------------- manifest ----------------

def load_manifest():
    if not MANIFEST.exists():
        die("找不到 manifest: %s" % MANIFEST)
    return json.loads(MANIFEST.read_text("utf-8"))


def select_shots(manifest, arg):
    shots = manifest["shots"]
    if not arg:
        return shots
    want = [s.strip().upper() for s in arg.split(",") if s.strip()]
    by = {s["code"].upper(): s for s in shots}
    missing = [w for w in want if w not in by]
    if missing:
        die("--shots 里有未知镜头: %s（可选 %s）" % (",".join(missing), ",".join(by)))
    return [by[w] for w in want]



def emit_templates(graphs, outdir):
    """把每阶段首个镜头的 API prompt 落盘，便于人工审阅（不提交 GPU）。"""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for g in graphs:
        m = re.search(r"decode=(\w+)", g["label"])
        tag = g["stage"] + (("_" + m.group(1)) if m else "")
        if tag in seen:
            continue
        seen.add(tag)
        p = out / ("wf_%s.json" % tag)
        p.write_text(json.dumps({"prompt": g["prompt"]}, ensure_ascii=False, indent=1), "utf-8")
        log("[emit] %s" % p)


def common_args(desc):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="只做 /object_info 校验，绝不 POST /prompt")
    ap.add_argument("--shots", default="", help="只跑部分镜头，如 S1,S3")
    ap.add_argument("--force", action="store_true", help="忽略 e*_state.json 里已完成记录，重跑")
    ap.add_argument("--strict-media", action="store_true", help="dry-run 时把 PENDING 的依赖产物也算 FAIL")
    ap.add_argument("--timeout", type=int, default=0, help="单任务超时秒数（默认按阶段）")
    ap.add_argument("--seed-offset", type=int, default=0, help="在 manifest seed 上加偏移")
    ap.add_argument("--emit-dir", default="", help="把本阶段首镜头的 API prompt 写成 wf_*.json 模板")
    return ap


# ---------------- 模型清单（均已由 /object_info 确认） ----------------
H3_UNET = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_LORA_8STEP = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
H3_CLIP = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
H3_VAE = "minimax_h3_video_vae_fp16.safetensors"
H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
LTX_UNET = "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors"
LTX_LORA = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
LTX_CLIP = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
LTX_VAE = "ltx-2.5-video-vae-conv-bf16.safetensors"
LTX_UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
TAEHV = "taeltx2_3_wide.pth"
SIGMA_PRESET = "identity_preserve_0p5"   # 0.5 / 0.412 / 0.350
MANUAL_SIGMAS = "0.5, 0.412, 0.350, 0"
STATE = BENCH / "e2_state.json"


def stage_anchor(shot):
    src = shot["anchor_png_abs"]
    name = "%s_h3_anchor.png" % shot["code"]
    return name


def build_e2a(shot, args, manifest_fps=24.0):
    frames = args.h3_frames
    if (frames - 5) % 17 != 0 or frames < 5:
        die("--h3-frames 必须是 17k+5（如 124），当前 %s" % frames)
    if frames > 3600:
        die("--h3-frames 超出 H3 length 上限 3600")
    w, h = args.h3_width, args.h3_height
    if w % 32 or h % 32:
        die("H3 宽高需为 32 的倍数，当前 %sx%s" % (w, h))
    anchor_name = stage_anchor(shot)
    seed = int(shot["seed"]) + args.seed_offset
    p = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": H3_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "lora_name": H3_LORA_8STEP, "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": H3_CLIP, "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": H3_VAE}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": H3_AUDIO_VAE}},
        "6": {"class_type": "LoadImage", "inputs": {"image": "bench2026/" + anchor_name}},
        "7": {"class_type": "MiniMaxH3ImageToVideo",
              "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": shot["h3_prompt"],
                         "width": w, "height": h, "length": frames, "first_frame": ["6", 0]}},
        "8": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["7", 0]}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "10": {"class_type": "BasicScheduler",
               "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": args.h3_steps, "denoise": 1.0}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "12": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["11", 0], "guider": ["8", 0], "sampler": ["9", 0],
                          "sigmas": ["10", 0], "latent_image": ["7", 1]}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}},
        "14": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["12", 0], "vae": ["5", 0]}},
        "15": {"class_type": "CreateVideo",
               "inputs": {"images": ["13", 0], "audio": ["14", 0], "fps": 24.0}},
        "16": {"class_type": "SaveVideo",
               "inputs": {"video": ["15", 0],
                          "filename_prefix": "bench2026/e2a/%s_h3_dense8" % shot["code"],
                          "format": "auto", "codec": "auto"}},
    }
    media = {("6", "image"): {"src": shot["anchor_png_abs"], "name": anchor_name}}
    return {"label": "E2a %s %s" % (shot["code"], shot["id"]), "prompt": p, "media": media,
            "prefix": "bench2026/e2a/%s_h3_dense8" % shot["code"],
            "out_dir": OUTPUTS / "e2a", "out_name": "%s_h3_dense8.mp4" % shot["code"],
            "stage": "e2a", "shot": shot}


def build_e2b(shot, args, draft_abs, decode):
    fw, fh = args.final_width, args.final_height
    # 修复（2026-12-14 实测）：MiniMaxH3SolEngineDraftToLTXT8Advanced 的
    # target_width/target_height 语义是“最终输出几何”——节点内部会 center-crop/resize
    # 到 target 的一半再交给 LTX VAE 编码，之后由官方 x2 latent upsampler 还原到 target。
    # 旧代码把已减半的 (fw/2, fh/2) 当 target 传入，被节点再次减半成 336x192，
    # 最终产出仅 640x384。latent 上采样开启时应直接传 final 尺寸；
    # 关闭时传 2x final，使节点在 final 分辨率编码。
    if fw % 32 or fh % 32:
        die("final 分辨率需为 32 的倍数，当前 %sx%s" % (fw, fh))
    if args.latent_upscale:
        if (fw // 2) % 32 or (fh // 2) % 32:
            die("latent 上采样开启时 final 需为 64 的倍数（半分辨率编码需 32 对齐），当前 %sx%s" % (fw, fh))
        tw, th = fw, fh
    else:
        tw, th = fw * 2, fh * 2
    draft_name = "%s_e2a_draft.mp4" % shot["code"]
    seed = int(shot["seed"]) + args.seed_offset
    text = shot["h3_prompt"] if args.refine_prompt == "h3" else shot["ltx_prompt"]

    p = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": "bench2026/" + draft_name}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "MiniMaxH3SolEngineDraftToLTXT8Advanced",
              "inputs": {"frames": ["2", 0], "fps": ["2", 2], "target_width": tw, "target_height": th,
                         "frame_policy": "trim_to_8n_plus_1"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": LTX_VAE}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["3", 0], "vae": ["4", 0]}},
        "8": {"class_type": "UNETLoader", "inputs": {"unet_name": LTX_UNET, "weight_dtype": "default"}},
        "9": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["8", 0], "lora_name": LTX_LORA, "strength_model": 0.8}},
        "10": {"class_type": "MiniMaxH3SolEngineLTXIdentityRefinerSetupT8Advanced",
               "inputs": {"model": ["9", 0], "enabled": True, "schedule_mode": SIGMA_PRESET,
                          "manual_sigmas": MANUAL_SIGMAS, "attention_backend": "dense_reference",
                          "min_tokens": 4096, "kernel_precision": "bf16_official", "verbose": False}},
        "11": {"class_type": "CLIPLoader",
               "inputs": {"clip_name": LTX_CLIP, "type": "ltxv", "device": "default"}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["11", 0], "text": text}},
        "13": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["11", 0], "text": ""}},
        "14": {"class_type": "LTXVConditioning",
               "inputs": {"positive": ["12", 0], "negative": ["13", 0], "frame_rate": 24.0}},
        "15": {"class_type": "CFGGuider",
               "inputs": {"model": ["10", 0], "positive": ["14", 0], "negative": ["14", 1], "cfg": 1.0}},
        "16": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "17": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["16", 0], "guider": ["15", 0], "sampler": ["10", 1],
                          "sigmas": ["10", 2], "latent_image": ["5", 0]}},
    }
    if args.latent_upscale:
        p["6"] = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": LTX_UPSCALER}}
        p["7"] = {"class_type": "LTXVLatentUpsampler",
                  "inputs": {"samples": ["5", 0], "upscale_model": ["6", 0], "vae": ["4", 0]}}
        p["17"]["inputs"]["latent_image"] = ["7", 0]
    if decode == "taehv":
        p["24"] = {"class_type": "MiniMaxH3SolEngineTAEHVLoaderT8Advanced", "inputs": {"model_name": TAEHV}}
        p["19"] = {"class_type": "MiniMaxH3SolEngineTAEHVDecodeT8Advanced",
                   "inputs": {"latent": ["17", 0], "taehv": ["24", 0],
                              "execution_mode": "auto_official", "precision": "bf16_official"}}
    else:
        p["19"] = {"class_type": "VAEDecodeTiled",
                   "inputs": {"samples": ["17", 0], "vae": ["4", 0], "tile_size": 512,
                              "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}}
    p["18"] = {"class_type": "MiniMaxH3OutputTrimT8",
               "inputs": {"frames": ["19", 0], "start_seconds": 0.0,
                          "duration_seconds": float(args.duration), "fps": ["2", 2], "audio": ["2", 1]}}
    p["20"] = {"class_type": "CreateVideo",
               "inputs": {"images": ["18", 0], "audio": ["18", 1], "fps": ["2", 2]}}
    p["21"] = {"class_type": "SaveVideo",
               "inputs": {"video": ["20", 0],
                          "filename_prefix": "bench2026/e2b/%s_ltx3step_%s" % (shot["code"], decode),
                          "format": "auto", "codec": "auto"}}
    media = {("1", "file"): {"src": draft_abs, "name": draft_name,
                             "pending": not (draft_abs and os.path.exists(draft_abs)),
                             "note": "E2a 草稿 %s" % (OUTPUTS / "e2a" / ("%s_h3_dense8.mp4" % shot["code"]))}}
    return {"label": "E2b %s %s (decode=%s)" % (shot["code"], shot["id"], decode), "prompt": p, "media": media,
            "prefix": "bench2026/e2b/%s_ltx3step_%s" % (shot["code"], decode),
            "out_dir": OUTPUTS / "e2b", "out_name": "%s_ltx3step.mp4" % shot["code"],
            "stage": "e2b", "shot": shot}


def draft_path(shot):
    return OUTPUTS / "e2a" / ("%s_h3_dense8.mp4" % shot["code"])


def main():
    global DRY
    ap = common_args(__doc__)
    ap.add_argument("--stage", choices=["e2a", "e2b", "both"], default="both")
    ap.add_argument("--h3-width", type=int, default=1344)
    ap.add_argument("--h3-height", type=int, default=768)
    ap.add_argument("--h3-frames", type=int, default=124, help="17k+5 网格，124≈5.17s@24fps")
    ap.add_argument("--h3-steps", type=int, default=8)
    ap.add_argument("--final-width", type=int, default=1920,
                    help="E2b 精修目标宽；实测最优 1920（GB10 上验证）")
    ap.add_argument("--final-height", type=int, default=1088,
                    help="E2b 精修目标高；实测最优 1088：DraftToLTX 节点先减半再编码，传 1344x768 只会得到 672x384 草稿")
    ap.add_argument("--no-latent-upscale", dest="latent_upscale", action="store_false",
                    help="跳过 LTX latent x2 上采样（直接在 final 分辨率精修）")
    ap.add_argument("--decode", choices=["vae", "taehv"], default="vae")
    ap.add_argument("--refine-prompt", choices=["h3", "ltx"], default="h3")
    ap.add_argument("--duration", type=float, default=5.0)
    ap.set_defaults(latent_upscale=True)
    args = ap.parse_args()
    DRY = args.dry_run

    manifest = load_manifest()
    shots = select_shots(manifest, args.shots)

    if args.dry_run:
        oi = object_info()
        if "SaveVideo" not in oi:
            die("/object_info 不可用或内容异常，无法校验")
        graphs = []
        if args.stage in ("e2a", "both"):
            graphs += [build_e2a(s, args) for s in shots]
        if args.stage in ("e2b", "both"):
            for s in shots:
                for dec in ("vae", "taehv"):
                    graphs.append(build_e2b(s, args, str(draft_path(s)), dec))
        reps = [validate_graph(g["label"], g["prompt"], oi, g["media"], args.strict_media) for g in graphs]
        log("manifest: %s | 镜头: %s | 阶段: %s" % (MANIFEST, ",".join(s["code"] for s in shots), args.stage))
        log("H3: %dx%d %d 帧 24fps %d 步 turbo LoRA=1.0 dense attention(无 SolAttnPatch/VSA)"
            % (args.h3_width, args.h3_height, args.h3_frames, args.h3_steps))
        log("E2b: 目标 %dx%d | latent 上采样=%s | 编码 %dx%d | sigma 0.5/0.412/0.350 | decode=%s(另校验备用路线)"
            % (args.final_width, args.final_height, args.latent_upscale,
               args.final_width // (2 if args.latent_upscale else 1),
               args.final_height // (2 if args.latent_upscale else 1), args.decode))
        if args.emit_dir:
            emit_templates(graphs, args.emit_dir)
        fails = print_report(reps, "DRY-RUN 校验报告（E2）")
        for g in graphs:
            if any(n.get("class_type") in ("SolAttnPatch", "SolAttnMiniMax", "MiniMaxH3LowVRAMAttentionT8Advanced")
                   for n in g["prompt"].values()):
                log("  !! 发现稀疏 attention 补丁节点，与 Dense 路线不符")
                fails += 1
        log("")
        log("dry-run 结束：POST /prompt 调用 0 次，GPU 未被占用。")
        sys.exit(0 if fails == 0 else 1)

    # ---------- 真正执行 ----------
    atexit.register(free_comfy)  # 任何退出路径都释放 ComfyUI 显存
    release_studio("bench2026 E2 开始前让出显存")
    st = load_state(STATE)
    for stage in ("e2a", "e2b"):
        st["stages"].setdefault(stage, {})
    timeout_a = args.timeout or 2400
    timeout_b = args.timeout or 2400
    log("=== E2 运行开始 %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))

    if args.stage in ("e2a", "both"):
        for shot in shots:
            code = shot["code"]
            prev = st["stages"]["e2a"].get(code) or {}
            if prev.get("status") == "done" and prev.get("deliver") and Path(prev["deliver"]).exists() and not args.force:
                log("[E2a %s] 已完成，跳过（--force 可重跑）" % code)
                continue
            g = build_e2a(shot, args)
            key = list(g["media"].keys())[0]
            g["prompt"]["6"]["inputs"]["image"] = stage_media(shot["anchor_png_abs"], g["media"][key]["name"])
            res = execute("E2a " + code, g["prompt"], g["prefix"], timeout_a, g["out_dir"], g["out_name"])
            res.update({"stage": "e2a", "shot": code, "seed": int(shot["seed"]) + args.seed_offset,
                        "width": args.h3_width, "height": args.h3_height, "frames": args.h3_frames,
                        "steps": args.h3_steps, "done_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            st["stages"]["e2a"][code] = res
            save_state(STATE, st)

    if args.stage in ("e2b", "both"):
        for shot in shots:
            code = shot["code"]
            prev = st["stages"]["e2b"].get(code) or {}
            if prev.get("status") == "done" and prev.get("deliver") and Path(prev["deliver"]).exists() and not args.force:
                log("[E2b %s] 已完成，跳过（--force 可重跑）" % code)
                continue
            draft = draft_path(shot)
            if not draft.exists():
                log("[E2b %s] 缺少 E2a 草稿 %s，跳过" % (code, draft))
                st["stages"]["e2b"][code] = {"status": "skipped", "error": "no e2a draft", "deliver": None}
                save_state(STATE, st)
                continue
            g = build_e2b(shot, args, str(draft), args.decode)
            g["prompt"]["1"]["inputs"]["file"] = stage_media(draft, "%s_e2a_draft.mp4" % code)
            res = execute("E2b " + code, g["prompt"], g["prefix"], timeout_b, g["out_dir"], g["out_name"])
            res.update({"stage": "e2b", "shot": code, "seed": int(shot["seed"]) + args.seed_offset,
                        "sigmas": MANUAL_SIGMAS, "decode": args.decode,
                        "latent_upscale": args.latent_upscale,
                        "final_width": args.final_width, "final_height": args.final_height,
                        "prompt_source": args.refine_prompt, "done_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            st["stages"]["e2b"][code] = res
            save_state(STATE, st)

    free_comfy()
    log("")
    for stage in ("e2a", "e2b"):
        for code, v in sorted(st["stages"][stage].items()):
            log("  %s %s: %s %.1fs %s" % (stage, code, v.get("status"), v.get("elapsed_s") or 0, v.get("deliver")))
    log("state -> %s" % STATE)


if __name__ == "__main__":
    main()
