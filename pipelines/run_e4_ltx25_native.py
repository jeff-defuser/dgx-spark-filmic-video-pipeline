#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E4 批处理：LTX-2.5 原生独立两阶段 I2VA（带原生音频）。

由 blueprints/Image to Video (LTX-2.5).json 展平成纯原生节点图，并按盘上真实文件替换：
  ltx-2.5-22b-dev-transformer-comfy-int8-convrot + ltx-2.5-22b-distilled-lora-450(0.8)
  gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot（CLIP，type=ltxv）
  ltx-2.5-video-vae-conv-bf16 / ltx-2.5-audio-vae-bf16
  ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0

两阶段：
  stage1 半分辨率 EmptyLTXVLatentVideo(<w/2>,<h/2>,121) + EmptyLatentAudio -> ImgToVideoInplace(0.7)
         -> ConcatAV -> DualCFGGuider(1,1) -> ManualSigmas 1.0..0.421875 (8 步)
  stage2 SeparateAV -> LTXVLatentUpsampler(x2) -> ImgToVideoInplace(1.0) -> ConcatAV（沿用 stage1 音频潜变量）
         -> ManualSigmas 0.85/0.725/0.4219/0（3 步） -> VAEDecodeTiled + AudioVAEDecode -> CreateVideo

只读约束：--dry-run 仅 GET /object_info，绝不 POST /prompt。
用法：
  python3 run_e4_ltx25_native.py --dry-run
  python3 run_e4_ltx25_native.py --shots S1,S2
"""# -*- coding: utf-8 -*-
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


LTX_UNET = "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors"
LTX_LORA = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
LTX_CLIP = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
LTX_VAE = "ltx-2.5-video-vae-conv-bf16.safetensors"
LTX_AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
LTX_UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
SIGMAS_STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
SIGMAS_STAGE2 = "0.85, 0.7250, 0.4219, 0.0"
NEG_PROMPT = "pc game, console game, video game, cartoon, childish, ugly"
STATE = BENCH / "e4_state.json"


def build(shot, args):
    w, h, frames = args.width, args.height, args.frames
    if w % 64 or h % 64:
        die("LTX 两阶段要求宽高为 64 的倍数（stage1 用 w/2,h/2 且需 32 对齐），当前 %sx%s" % (w, h))
    if (frames - 1) % 8 or frames < 9:
        die("EmptyLTXVLatentVideo 长度需为 8n+1（如 121），当前 %s" % frames)
    seed = int(shot["seed"]) + args.seed_offset
    p = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": LTX_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "lora_name": LTX_LORA, "strength_model": args.lora_strength}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": LTX_CLIP, "type": "ltxv", "device": "default"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": shot["ltx_prompt"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": NEG_PROMPT}},
        "6": {"class_type": "LTXVConditioning",
              "inputs": {"positive": ["4", 0], "negative": ["5", 0], "frame_rate": float(args.fps)}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": LTX_VAE}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": LTX_AUDIO_VAE}},
        "9": {"class_type": "LoadImage", "inputs": {"image": "bench2026/%s_ltx_anchor.png" % shot["code"]}},
        "10": {"class_type": "LTXVPreprocess", "inputs": {"image": ["9", 0], "img_compression": 18}},
        "11": {"class_type": "EmptyLTXVLatentVideo",
               "inputs": {"width": w // 2, "height": h // 2, "length": frames, "batch_size": 1}},
        "12": {"class_type": "LTXVEmptyLatentAudio",
               "inputs": {"frames_number": frames, "frame_rate": float(args.fps), "batch_size": 1,
                          "audio_vae": ["8", 0]}},
        "13": {"class_type": "LTXVImgToVideoInplace",
               "inputs": {"vae": ["7", 0], "image": ["10", 0], "latent": ["11", 0],
                          "strength": args.stage1_strength, "bypass": False}},
        "14": {"class_type": "LTXVConcatAVLatent",
               "inputs": {"video_latent": ["13", 0], "audio_latent": ["12", 0]}},
        "15": {"class_type": "LTXVDualCFGGuider",
               "inputs": {"model": ["2", 0], "positive": ["6", 0], "negative": ["6", 1],
                          "video_cfg": 1.0, "audio_cfg": 1.0}},
        "16": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "17": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS_STAGE1}},
        "18": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "19": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["18", 0], "guider": ["15", 0], "sampler": ["16", 0],
                          "sigmas": ["17", 0], "latent_image": ["14", 0]}},
        "20": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["19", 0]}},
        "21": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": LTX_UPSCALER}},
        "22": {"class_type": "LTXVLatentUpsampler",
               "inputs": {"samples": ["20", 0], "upscale_model": ["21", 0], "vae": ["7", 0]}},
        "23": {"class_type": "LTXVImgToVideoInplace",
               "inputs": {"vae": ["7", 0], "image": ["10", 0], "latent": ["22", 0],
                          "strength": 1.0, "bypass": False}},
        "24": {"class_type": "LTXVConcatAVLatent",
               "inputs": {"video_latent": ["23", 0], "audio_latent": ["20", 1]}},
        "25": {"class_type": "LTXVDualCFGGuider",
               "inputs": {"model": ["2", 0], "positive": ["6", 0], "negative": ["6", 1],
                          "video_cfg": 1.0, "audio_cfg": 1.0}},
        "26": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "27": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS_STAGE2}},
        "28": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed + 1}},
        "29": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["28", 0], "guider": ["25", 0], "sampler": ["26", 0],
                          "sigmas": ["27", 0], "latent_image": ["24", 0]}},
        "30": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["29", 0]}},
        "31": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["30", 0], "vae": ["7", 0], "tile_size": 512, "overlap": 64,
                          "temporal_size": 64, "temporal_overlap": 16}},
        "32": {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["30", 1], "audio_vae": ["8", 0]}},
        "33": {"class_type": "CreateVideo",
               "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": float(args.fps)}},
        "34": {"class_type": "SaveVideo",
               "inputs": {"video": ["33", 0],
                          "filename_prefix": "bench2026/e4/%s_ltx25_native" % shot["code"],
                          "format": "auto", "codec": "auto"}},
    }
    media = {("9", "image"): {"src": shot["anchor_png_abs"], "name": "%s_ltx_anchor.png" % shot["code"]}}
    return {"label": "E4 %s %s" % (shot["code"], shot["id"]), "prompt": p, "media": media,
            "prefix": "bench2026/e4/%s_ltx25_native" % shot["code"],
            "out_dir": OUTPUTS / "e4", "out_name": "%s_ltx25_native.mp4" % shot["code"],
            "stage": "e4", "shot": shot}


def main():
    global DRY
    ap = common_args(__doc__)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--frames", type=int, default=121, help="8n+1，121 ≈ 5.04s @24fps")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--lora-strength", type=float, default=0.8)
    ap.add_argument("--stage1-strength", type=float, default=0.7, help="stage1 ImgToVideoInplace 强度")
    args = ap.parse_args()
    DRY = args.dry_run

    manifest = load_manifest()
    shots = select_shots(manifest, args.shots)

    if args.dry_run:
        oi = object_info()
        if "SaveVideo" not in oi:
            die("/object_info 不可用或内容异常，无法校验")
        graphs = [build(s, args) for s in shots]
        reps = [validate_graph(g["label"], g["prompt"], oi, g["media"], args.strict_media) for g in graphs]
        log("manifest: %s | 镜头: %s" % (MANIFEST, ",".join(s["code"] for s in shots)))
        log("LTX-2.5 原生两阶段 I2VA: 输出 %dx%d | %d 帧 @%dfps (%.2fs) | stage1 %dx%d 半分辨率"
            % (args.width, args.height, args.frames, args.fps, args.frames / float(args.fps),
               args.width // 2, args.height // 2))
        log("  stage1 sigma %s + stage2 sigma %s | distilled LoRA %.2f | 原生音频 VAE 解码"
            % (SIGMAS_STAGE1, SIGMAS_STAGE2, args.lora_strength))
        if args.emit_dir:
            emit_templates(graphs, args.emit_dir)
        fails = print_report(reps, "DRY-RUN 校验报告（E4）")
        log("")
        log("dry-run 结束：POST /prompt 调用 0 次，GPU 未被占用。")
        sys.exit(0 if fails == 0 else 1)

    atexit.register(free_comfy)  # 任何退出路径都释放 ComfyUI 显存
    release_studio("bench2026 E4 开始前让出显存")
    st = load_state(STATE)
    st["stages"].setdefault("e4", {})
    log("=== E4 运行开始 %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))

    for shot in shots:
        code = shot["code"]
        prev = st["stages"]["e4"].get(code) or {}
        if prev.get("status") == "done" and prev.get("deliver") and Path(prev["deliver"]).exists() and not args.force:
            log("[E4 %s] 已完成，跳过（--force 可重跑）" % code)
            continue
        g = build(shot, args)
        g["prompt"]["9"]["inputs"]["image"] = stage_media(shot["anchor_png_abs"], "%s_ltx_anchor.png" % code)
        res = execute("E4 " + code, g["prompt"], g["prefix"], args.timeout or 3600,
                      g["out_dir"], g["out_name"])
        res.update({"stage": "e4", "shot": code, "seed": int(shot["seed"]) + args.seed_offset,
                    "width": args.width, "height": args.height, "frames": args.frames, "fps": args.fps,
                    "sigmas_stage1": SIGMAS_STAGE1, "sigmas_stage2": SIGMAS_STAGE2,
                    "distill_lora": args.lora_strength,
                    "done_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        st["stages"]["e4"][code] = res
        save_state(STATE, st)

    free_comfy()
    log("")
    for code, v in sorted(st["stages"]["e4"].items()):
        log("  e4 %s: %s %.1fs %s" % (code, v.get("status"), v.get("elapsed_s") or 0, v.get("deliver")))
    log("state -> %s" % STATE)


if __name__ == "__main__":
    main()
